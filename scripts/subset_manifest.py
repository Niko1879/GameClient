"""Experiment manifests over an uploaded bundle's shards: no new shards, no upload.

A subset manifest keeps the source dataset's validation entries unchanged (one
yardstick for every experiment) and filters its training entries. It is written
next to the source manifest, because shard paths resolve against the manifest's
own directory.

  # locally, once: the curated gamereplays.org match keys (catalogue read)
  python -B scripts/subset_manifest.py curated-keys --output curated-keys.json
  # on the instance
  python -B code/subset_manifest.py subset --source data/dataset.json \\
      --output data/curated.json --min-rating 1400 --include curated-keys.json
  # a rung of the rating ladder. The user's rungs are shares of ALL replays (GO + GenTool + gamereplays), not of
  # the bundle, so use the fixed cuts from 12 Nov: top 10% = --min-rating 1574, top 20% = --min-rating 1356.
  # --top-fraction ranks only the bundle's own training matches; use it only on a bundle of the whole pool.
  python -B code/subset_manifest.py subset --source data/dataset.json \\
      --output data/top10.json --min-rating 1574
  python -B code/subset_manifest.py subset --source data/dataset.json \\
      --output data/wide.json --widths '{"map_hidden": 64}'
  # the other size of cloud_bundle.py, or one faction's players for a fine-tune, from the same shards and annotation;
  # then RUN=run-medium DATASET=data/medium.json EPOCHS=1 bash train.sh
  python -B code/subset_manifest.py subset --source data/dataset.json --output data/medium.json --size medium
  python -B code/subset_manifest.py subset --source data/dataset.json --output data/china.json --base-faction China
  # elite play only, for a fine-tune: each player's own confirmed rating, in the validation games too
  python -B code/subset_manifest.py subset --source data/dataset.json --output data/elite.json --elite 2000
  # the games that have arrived so far, to try speed and memory while the rest is still being pulled
  python -B code/subset_manifest.py subset --source data/dataset.json --output data/first.json --present
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from event_store import DATA_CONFIG, model_only


def match_rating(entry):
    """The match's rating for the ladder: the highest pre-match rating among the players whose play
    the shard holds (its China players), None when none has one.

    The same rule the export queue is ordered by (highest China rating first). A rating is
    replay_cleaning.player_ratings' {'rating': value, 'estimated': bool}; estimates count.
    The opponent's rating says nothing about the demonstrations, so it is not used.
    """
    ratings = entry.get('ratings', {})
    values = [ratings[player]['rating'] for player in {str(episode['player']) for episode in entry['episodes']}
              if ratings.get(player) is not None and ratings[player]['rating'] is not None]
    return max(values) if values else None


def top_fraction_rating(document, fraction):
    """The rating at or above which the top `fraction` of rated training matches lie.

    Cuts are nested: a larger fraction keeps every match a smaller one keeps."""
    if not 0 < fraction <= 1:
        raise ValueError('The top fraction must be in (0, 1]')
    ratings = sorted((rating for entry in document['entries'] if entry['split'] == 'train'
                      and (rating := match_rating(entry)) is not None), reverse=True)
    if not ratings:
        raise ValueError('No rated training matches')
    return ratings[max(1, round(fraction*len(ratings)))-1]


def elite_players(document, floor):
    """The document with only the players whose own confirmed (not estimated) rating is at least `floor`, in every split.

    Below-floor players of a kept game are listed in excluded_players, which the reader skips, so the shards and the
    order-cleaning annotation stay valid. Validation is filtered too: best.npz follows its loss, and over all players
    that would favour the checkpoint the fine-tune changed least."""
    entries, counts = [], {}
    for entry in document['entries']:
        excluded = set(entry.get('excluded_players', ()))
        players = {str(episode['player']) for episode in entry['episodes']}-excluded
        kept = {player for player in players if (rating := entry.get('ratings', {}).get(player)) is not None
                and rating['rating'] is not None and not rating['estimated'] and rating['rating'] >= floor}
        if not kept:
            continue
        out = sorted(excluded | (players-kept))
        entries.append({**entry, 'excluded_players': out} if out else entry)
        count = counts.setdefault(entry['split'], {'games': 0, 'players': 0})
        count['games'] += 1; count['players'] += len(kept)
    return {**document, 'entries': entries}, counts


def subset(document, *, min_rating=None, top_fraction=None, include=(), widths=None, snapshot_rate=None, base_faction=None,
           present=None, elite=None):
    """A new dataset document: every validation entry, the training entries that pass. base_faction keeps only that
    faction's players, in the validation games too (the shared model's by_general scores the same decisions). present:
    the shard names there are; other games go, in validation too. elite: elite_players' floor."""
    include = set(include)
    if present is not None:
        document = {**document, 'entries': [entry for entry in document['entries'] if entry['path'] in present]}
    if widths and not model_only(widths):
        raise ValueError('Only model settings may change, not: '+', '.join(sorted(set(widths) & DATA_CONFIG)))
    if top_fraction is not None:
        if min_rating is not None:
            raise ValueError('Give a minimum rating or a top fraction, not both')
        min_rating = top_fraction_rating(document, top_fraction)
    kept, counts = [], {'validation': 0, 'rated': 0, 'included': 0}
    for entry in document['entries']:
        if entry['split'] != 'train':
            kept.append(entry); counts['validation'] += 1
            continue
        rating = match_rating(entry)
        if min_rating is None or (rating is not None and rating >= min_rating):
            kept.append(entry); counts['rated'] += 1
        elif entry['match_key'] in include:
            kept.append(entry); counts['included'] += 1
    result = {**document, 'entries': kept, 'config': {**document['config'], **(widths or {})}}
    if snapshot_rate is not None:  # No-op rows kept per second (event_dataset thins at load).
        result['snapshot_rate'] = snapshot_rate
    if base_faction is not None:
        from run_prepared_training import keep_base
        result['entries'] = [dict(entry) for entry in kept]
        counts['base_faction'] = keep_base(result, base_faction)
    if elite is not None:
        result, counts['elite'] = elite_players(result, elite)
    result['selection'] = {**document.get('selection', {}),
                           'subset': dict(min_rating=min_rating, top_fraction=top_fraction, elite=elite, include_sha256=hashlib.sha256(
                               json.dumps(sorted(include)).encode()).hexdigest(), widths=widths or {}, counts=counts)}
    return result


def curated_keys(catalog):
    """Match keys of the curated gamereplays.org archive (run_prepared_training.ARCHIVE_SOURCES)."""
    import sqlite3
    from run_prepared_training import ARCHIVE_SOURCES
    db = sqlite3.connect(f'file:{Path(catalog).as_posix()}?mode=ro', uri=True, timeout=30)
    try:
        rows = db.execute('SELECT DISTINCT match_key FROM conversion_job WHERE instr(source_path,?)>0',
                          (ARCHIVE_SOURCES['curated'],)).fetchall()
    finally:
        db.close()
    return sorted(key for (key,) in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    keys = sub.add_parser('curated-keys')
    keys.add_argument('--catalog', default='replays/catalog/replay-catalog.sqlite3')
    keys.add_argument('--output', required=True)
    make = sub.add_parser('subset')
    make.add_argument('--source', required=True)
    make.add_argument('--output', required=True)
    make.add_argument('--min-rating', type=float,
                      help="Training matches whose highest China player's rating is at least this")
    make.add_argument('--top-fraction', type=float,
                      help='Instead: the top share of training matches by that rating, e.g. 0.1 (nested cuts)')
    make.add_argument('--include', help='JSON list of match keys kept in training regardless of rating')
    make.add_argument('--widths', help='JSON object of model-only widths')
    make.add_argument('--size', choices=('medium', 'large'), help='The network of this size (cloud_bundle.SIZES)')
    make.add_argument('--base-faction', choices=('China', 'USA', 'GLA'), help="Only this faction's players (a fine-tune)")
    make.add_argument('--snapshot-rate', type=float, help='Thin the no-op rows to this many per second of game time')
    make.add_argument('--elite', type=float,
                      help='Only players whose own confirmed rating is at least this, in validation too (a fine-tune)')
    make.add_argument('--present', action='store_true', help='Only games whose shard is already next to the source')
    args = parser.parse_args()
    if args.command == 'curated-keys':
        found = curated_keys(args.catalog)
        Path(args.output).write_text(json.dumps(found))
        print(json.dumps({'curated_keys': len(found)}))
        return
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    if output.parent != source.parent or output == source:
        raise ValueError('Write the subset next to (not over) its source: shard paths are relative to it')
    document = json.loads(source.read_text())
    from cloud_bundle import SIZES
    widths = {**(SIZES[args.size] if args.size else {}), **(json.loads(args.widths) if args.widths else {})}
    result = subset(document, min_rating=args.min_rating, top_fraction=args.top_fraction,
                    include=json.loads(Path(args.include).read_text()) if args.include else (),
                    widths=widths, snapshot_rate=args.snapshot_rate, base_faction=args.base_faction,
                    present=set(os.listdir(source.parent)) if args.present else None, elite=args.elite)
    output.write_text(json.dumps(result))
    print(json.dumps(result['selection']['subset']))


if __name__ == '__main__':
    main()
