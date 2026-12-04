"""Who won each match, from the replay itself (3 Dec 2026): the critic's labels where the ladder listing has no result
and the engine's playback ended undecided.

A recording is the local player's own (header local_player). Generals Online games mostly end with a player leaving:
a surrender records MSG_SELF_DESTRUCT; a plain quit just ends the quitter's recording. Rules, each checked against the
ladder listing on older Generals Online games (notes/results.md, 3 Dec):
  - exactly one player surrendered: that player lost (98%); both did (retail and special, where the winner also
    leaves that way): the first lost (85 of 85 listed GO cases);
  - no surrender, last orders within 5 s of each other: the recording player quit, and lost (98.7%);
  - no surrender, the recording player stopped ordering first (gap under 30 s): they lost (99.4%);
  - no surrender, one player gave no orders for the last 30 s or more before the other: they lost (96%);
  - otherwise (the opponent stopped 5-30 s before the recorder: 77%) no label.
Times are seconds, so 30 Hz retail and 60 Hz Generals Online recordings share the rules.

Output: replays/catalog/match-outcomes.jsonl, one row per match in the cleaning metrics: winner/loser slot and
player index, and the rule. Labels at training time: the listing result, else the engine's decided outcome, else this.

    python -B scripts/match_outcomes.py [--keys selection.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
OUT = ROOT/'replays/catalog/match-outcomes.jsonl'
TOGETHER, IDLE = 5, 30  # seconds


def decide(players, local_slot, rate):
    """(loser's slot, rule) from two players' metrics (slot, self_destruct, last_order), or (None, reason)."""
    if len(players) != 2:
        return None, 'not two players'
    quitters = [p for p in players if p['self_destruct'] is not None]
    if len(quitters) == 1:
        return quitters[0]['slot'], 'surrender'
    if quitters:
        # Retail and special recordings: the winner also leaves through surrender once the game is over (85 of 85
        # listed GO cases: the first to surrender lost).
        first, second = sorted(quitters, key=lambda p: p['self_destruct'])
        if first['self_destruct'] == second['self_destruct']:
            return None, 'surrendered together'
        return first['slot'], 'first surrender'
    if any(p['last_order'] is None for p in players):
        return None, 'no orders'
    if local_slot not in {p['slot'] for p in players}:
        return None, 'observer recording'  # the recording's end says nothing about either player
    early, late = sorted(players, key=lambda p: p['last_order'])
    gap = (late['last_order']-early['last_order'])/rate
    if gap < TOGETHER:
        return local_slot, 'recorder quit'
    if gap >= IDLE:
        return early['slot'], 'idle'
    if early['slot'] == local_slot:
        return local_slot, 'recorder stopped first'
    return None, 'opponent stopped first'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--keys', help='JSON list of match keys (default: every match in the metrics)')
    args = parser.parse_args()
    from harvest_china_replays import parse_replay
    from replay_cleaning import METRICS
    keys = set(json.loads(Path(args.keys).read_text())) if args.keys else None
    counts, rows = Counter(), {}
    with open(METRICS, encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if 'error' in row or (keys is not None and row['match_key'] not in keys) or row['match_key'] in rows:
                continue
            path = ROOT/row['path']
            if not path.is_file():
                counts['replay missing'] += 1
                continue
            local = parse_replay(path.read_bytes())['local_player']
            players = row['players']
            loser, rule = decide(players, local, row['rate'])
            index = {p['slot']: p['player_index'] for p in players}
            result = dict(match_key=row['match_key'], local_slot=local, rule=rule, loser_slot=loser,
                          players=[dict(slot=p['slot'], player_index=p['player_index']) for p in players])
            if loser is not None:
                winner = next(p['slot'] for p in players if p['slot'] != loser)
                result.update(winner_slot=winner, winner_player_index=index[winner],
                              loser_player_index=index[loser])
            rows[row['match_key']] = result
            counts[rule] += 1
    temporary = OUT.with_suffix('.part')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows.values():
            stream.write(json.dumps(row)+'\n')
    temporary.replace(OUT)
    print(json.dumps(dict(matches=len(rows), rules=dict(counts.most_common())), indent=1))


if __name__ == '__main__':
    main()
