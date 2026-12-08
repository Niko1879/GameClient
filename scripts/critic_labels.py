"""Win/loss labels for the critic export (notes/README.md, "Critic export"): who won each exported game, by player index.

For every exported match in .cache/critic-export/done.jsonl: the ladder listing's result (replays/catalog/
match-results.jsonl, by slot), else the replay's own rules (match-outcomes.jsonl: surrender, quit, idle). Slots map to
the exporter's player indices through match-outcomes' per-match players. No player names are read or written.

Output: .cache/critic-export/labels.jsonl, one row per labelled match:
  {replay_sha256, match_key, source: listing|<rule>, won: {player_index: 1|0}, ratings: {player_index: before|null}}

    python -B scripts/critic_labels.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'.cache/critic-export'
CATALOG = ROOT/'replays/catalog'


def read_jsonl(path):
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def listing_results():
    """match_key -> {slot: (won, rating_before)} for two-player listings with exactly one winner."""
    results = {}
    for row in read_jsonl(CATALOG/'match-results.jsonl'):
        players = row.get('players') or []
        if len(players) != 2 or sorted(p.get('result') for p in players) != ['lost', 'won']:
            continue
        results[row['match_key']] = {p['slot']: (p['result'] == 'won', p.get('rating_before')) for p in players}
    return results


def label(done_row, listing, outcome):
    """(won {index: 0/1}, ratings {index: rating}, source) or None."""
    indices = sorted(int(i) for i in done_row['snapshots'])
    if len(indices) != 2:
        return None
    slots = {p['slot']: p['player_index'] for p in outcome['players']} if outcome else {}
    if listing and set(slots) == set(listing) and sorted(slots.values()) == indices:
        won = {slots[s]: int(w) for s, (w, _) in listing.items()}
        ratings = {slots[s]: r for s, (_, r) in listing.items()}
        return won, ratings, 'listing'
    if outcome and outcome.get('winner_player_index') in indices:
        winner = outcome['winner_player_index']
        return {i: int(i == winner) for i in indices}, {i: None for i in indices}, outcome['rule']
    return None


def main():
    listing = listing_results()
    outcomes = {row['match_key']: row for row in read_jsonl(CATALOG/'match-outcomes.jsonl')}
    counts, agree = Counter(), Counter()
    temporary = OUT/'labels.jsonl.part'
    with temporary.open('w', encoding='utf-8') as stream:
        for row in read_jsonl(OUT/'done.jsonl'):
            if row.get('status') != 'exported':
                continue
            key = row['match_key']
            outcome = outcomes.get(key)
            result = label(row, listing.get(key), outcome)
            if result is None:
                counts['unlabelled'] += 1
                continue
            won, ratings, source = result
            counts[source if source == 'listing' else 'rules'] += 1
            # Where both exist: how often the replay's rules agree with the listing (a label-noise check).
            if source == 'listing' and outcome and outcome.get('winner_player_index') is not None:
                agree[won[outcome['winner_player_index']] == 1] += 1
            stream.write(json.dumps(dict(replay_sha256=row['replay_sha256'], match_key=key, source=source,
                                         won={str(i): w for i, w in won.items()},
                                         ratings={str(i): r for i, r in ratings.items()})) + '\n')
    temporary.replace(OUT/'labels.jsonl')
    print(json.dumps(dict(counts, rules_agree_with_listing=agree[True], rules_disagree=agree[False])))


if __name__ == '__main__':
    sys.exit(main())
