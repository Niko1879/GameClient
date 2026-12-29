"""A critic for a generation's own games without ever scoring a game it trained on (28 Dec 2026, RL generation 0):
the games are split into folds by match, one critic is trained per fold on the other folds' decided games, and each
scores only the games it never saw.

Both kinds of game go in together, both armies visible to the critic (each side's own snapshot, critic.py):
- against the script AI: our side only (the label's 'ours');
- self-play: either side, drawn at random per snapshot (no 'ours'; critic_train.pairs_of_game).
Time limits have no result: never trained on or judged, but scored (their return is the critic's last value).

    python -B scripts/critic_crossfit.py prepare OUT RUN [RUN ...] [--folds 3]     RUN: play_vs_hard_ai output folders
    python -B scripts/critic_train.py --init POLICY --games OUT/games --labels OUT/fold0.jsonl --output OUT/critic0 ...
    python -B scripts/critic_crossfit.py score OUT --init POLICY [--device cuda]   once per fold trained

OUT/games.json: every game (key, fold, kind, both armies, us, them, won or null, minutes). OUT/values.npz: per game its
frames, P(we win) and the time-discounted result's share (critic.timed_target). OUT/report.json: calibration per minute band, by kind of game, by our army and by theirs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
FPS = 60


def fold_of(key, folds):
    """A game's fold: fixed by its key, so a rerun with more games moves none."""
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % folds


def games_of(run):
    """[game] of a play_vs_hard_ai run whose critic snapshots are on disk."""
    from play_vs_hard_ai import our_player
    run, games = Path(run), []
    for result in json.loads((run/'results.json').read_text(encoding='utf-8')):
        game = result['game']
        source = run/'critic'/f"{game['name']}.jsonl.gz"
        summary = run/'games'/game['name']/'summary.json'
        if result['outcome'] not in ('win', 'loss', 'time limit') or not source.exists() or not summary.exists():
            continue
        summary = json.loads(summary.read_text(encoding='utf-8'))
        us = our_player(game, summary)
        them, = (int(player) for player in summary['rewards'] if int(player) != us)
        won = {'win': 1, 'loss': 0}.get(result['outcome'])
        games.append(dict(key=f"{run.name}~{game['name']}", source=str(source.resolve()), us=us, them=them, won=won,
                          kind='self' if game.get('self_play') else 'ai', own=game['own'], enemy=game['faction'],
                          minutes=float(result['minutes'])))
    return games


def label(game):
    """critic_train's label row of a decided game."""
    row = dict(match_key=game['key'], replay_sha256=game['key'],
               won={str(game['us']): game['won'], str(game['them']): 1-game['won']})
    return row if game['kind'] == 'self' else dict(row, ours=game['us'])


def prepare(out, runs, folds):
    out = Path(out)
    (out/'games').mkdir(parents=True, exist_ok=True)
    games = [game for run in runs for game in games_of(run)]
    if len({game['key'] for game in games}) != len(games):
        raise SystemExit('Two runs of the same name: their games would be mixed up')
    for game in games:
        target = out/'games'/f"{game['key']}.jsonl.gz"
        if not target.exists():
            os.link(game['source'], target)
        game.update(fold=fold_of(game['key'], folds), path=str(target.resolve()))
    for fold in range(folds):
        rows = [label(game) for game in games if game['won'] is not None and game['fold'] != fold]
        (out/f'fold{fold}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    (out/'games.json').write_text(json.dumps(dict(folds=folds, games=games), indent=1), encoding='utf-8')
    return games


def by_group(values, games):
    """{group: {games, won, first_minutes (mean P over minutes 0-3), log_loss}} over decided games, a game one vote."""
    groups = defaultdict(list)
    for i, game in enumerate(games):
        if game['won'] is None or i not in values:
            continue
        frames, _, p = values[i]
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1-1e-6)
        early = p[np.asarray(frames) < 3*60*FPS]
        entry = (game['won'], float(early.mean()) if len(early) else float('nan'),
                 float(-np.log(p if game['won'] else 1-p).mean()))
        for name in ('kind '+game['kind'], f"{game['kind']}: as {game['own']}", f"{game['kind']}: against {game['enemy']}"):
            groups[name].append(entry)
    return {name: dict(games=len(rows), won=round(float(np.mean([r[0] for r in rows])), 3),
                       first_minutes=round(float(np.nanmean([r[1] for r in rows])), 3),
                       log_loss=round(float(np.mean([r[2] for r in rows])), 4)) for name, rows in sorted(groups.items())}


def score(out, init, device, workers, interval_ms, limit=None):
    import critic as cr
    from critic_compare import learned_predictions
    from critic_window_sweep import metrics
    out = Path(out)
    document = json.loads((out/'games.json').read_text(encoding='utf-8'))
    games, values, timed = document['games'][:limit], {}, {}
    for fold in range(document['folds']):
        held = [i for i, game in enumerate(games) if game['fold'] == fold]
        trained = {json.loads(line)['match_key'] for line in (out/f'fold{fold}.jsonl').read_text(encoding='utf-8').splitlines()}
        if trained & {games[i]['key'] for i in held}:
            raise SystemExit(f'fold {fold}: a held-out game was trained on')
        if not held:
            continue
        model, reference, _ = cr.load_critic(out/f'critic{fold}'/'critic.npz', device=device, init=init)
        predictions = learned_predictions(model, reference.config, [games[i] for i in held], workers,
                                          interval_frames=interval_ms*FPS//1000, timed=True)
        for i, (frames, last, both) in predictions.items():
            both = np.asarray(both)
            values[held[i]], timed[held[i]] = (frames, last, both[:, 0].tolist()), both[:, 1]
        del model
    np.savez(out/'values.npz', **{f"{part}:{games[i]['key']}": np.asarray(value)
                                  for i, (frames, _, p) in values.items()
                                  for part, value in (('frames', frames), ('p', p), ('timed', timed[i]))})
    decided = [i for i in sorted(values) if games[i]['won'] is not None]
    bands, overall = metrics({n: values[i] for n, i in enumerate(decided)}, [games[i] for i in decided])
    report = dict(games=len(games), scored=len(values), decided=len(decided), overall_log_loss=overall, bands=bands,
                  groups=by_group(values, games))
    (out/'report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest='action', required=True)
    first = actions.add_parser('prepare')
    first.add_argument('out')
    first.add_argument('runs', nargs='+')
    first.add_argument('--folds', type=int, default=3)
    second = actions.add_parser('score')
    second.add_argument('out')
    second.add_argument('--init', required=True)
    second.add_argument('--device', default='cuda')
    second.add_argument('--workers', type=int, default=8)
    second.add_argument('--interval-ms', type=int, default=2000)
    second.add_argument('--limit', type=int, help='score the first N games only (trials)')
    args = parser.parse_args()
    if args.action == 'prepare':
        games = prepare(args.out, args.runs, args.folds)
        print(json.dumps(dict(games=len(games), decided=sum(g['won'] is not None for g in games),
                              folds=[sum(g['fold'] == f for g in games) for f in range(args.folds)])))
    else:
        print(json.dumps(score(args.out, args.init, args.device, args.workers, args.interval_ms, args.limit), indent=1))


if __name__ == '__main__':
    main()
