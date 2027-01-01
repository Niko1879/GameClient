"""Hand-made numbers for the critic (user's idea, 31 Dec 2026): what each side's things cost, what it has lost and what it has earned.
The critic sees neither prices nor earnings. On 3,994 games it had not seen, a fit on its score plus these beat its score alone by 0.0065+-0.0011
log loss. Never for the policy: the earnings of an enemy are hidden from a player.

GAME.jsonl.gz gets GAME.tallies.npz beside it: frames{player}, tallies{player} (rows, len(NAMES)), dollars.
critic_tallies.py GAMES_DIR [--workers N]: writes the missing ones."""
from __future__ import annotations

import argparse
import functools
import gzip
import json
import os
import re
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

NAMES = ('army', 'buildings', 'gatherers', 'cash', 'lost', 'lost_last_minute', 'earned', 'earned_last_minute')
MINUTE = 3600  # Frames.
_GATHERER = re.compile('Dozer|Worker|Chinook|SupplyTruck')
_NO_ARMY = re.compile('Drone|Crate|Bomb$|Hulk|Radar|Hacker|Pilot')


@functools.cache
def _costs():
    return json.loads(Path(__file__).with_name('build_costs.json').read_text(encoding='utf-8'))


@functools.cache
def price(template):
    """Dollars; a general's own version costs what the plain one does unless listed; 0 when unknown."""
    name = re.sub(r'Chassis\w+$', '', template)
    return 0 if 'Pilot' in name else _costs().get(name, _costs().get(name.split('_', 1)[-1], 0))


@functools.cache
def group(template):
    if _GATHERER.search(template):
        return 'gatherers'
    if 'Vehicle' in template or 'Infantry' in template or 'Tank' in template or 'Jet' in template:
        return None if _NO_ARMY.search(template) else 'army'
    return 'buildings'


class Tally:
    """One player's numbers, sample by sample."""

    def __init__(self):
        self.army, self.lost, self.past = {}, 0, deque()

    def add(self, frame, observation, earned):
        totals, army = dict(army=0, buildings=0, gatherers=0), {}
        for entity in observation['own_entities']:
            kind = group(entity['type'])
            if kind is None or entity['construction_percent'] >= 0:
                continue
            cost = price(entity['type'])
            totals[kind] += cost
            if kind == 'army':
                army[entity['id']] = cost
        self.lost += sum(cost for unit, cost in self.army.items() if unit not in army)
        self.army = army
        self.past.append((frame, self.lost, earned))
        while frame-self.past[0][0] > MINUTE:
            self.past.popleft()
        _, lost, before = self.past[0]
        return [*totals.values(), observation['player']['cash'], self.lost, self.lost-lost, earned, earned-before]


_HEAD = re.compile(r'\{"record":"sample","frame":(\d+),"player_index":(\d+),.*?"money_earned":(-?\d+),.*?"cash":(-?\d+)')
_OWN = re.compile(r'\{"id":(\d+),"type":"([^"]+)","owner":')
_BUILT = re.compile(r'"construction_percent":(-?[\d.eE+-]+)')


def parse(line):
    """What Tally.add reads of a sample's line, without decoding the rest (a game is ~70 MB of JSON, and that was nearly all the time)."""
    frame, player, earned, cash = map(int, _HEAD.match(line).groups())
    own = line[line.index('"own_entities":['):line.index('"known_nonowned_entities":')]
    units, built = _OWN.findall(own), _BUILT.findall(own)
    if len(units) != len(built):
        raise ValueError('The snapshot format changed: one construction_percent per own entity expected')
    return frame, player, earned, dict(player=dict(cash=cash), own_entities=[
        dict(id=int(i), type=kind, construction_percent=float(done)) for (i, kind), done in zip(units, built)])


def tallies_path(game):
    return Path(str(game).removesuffix('.jsonl.gz')+'.tallies.npz')


def write(game):
    """The tallies of one game, beside it."""
    players, target = {}, tallies_path(game)
    with gzip.open(game, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if not line.startswith('{"record":"sample"'):
                continue
            frame, player, earned, observation = parse(line)
            tally, frames, rows = players.setdefault(player, (Tally(), [], []))
            frames.append(frame)
            rows.append(tally.add(frame, observation, earned))
    arrays = {}
    for player, (_, frames, rows) in players.items():
        arrays[f'frames{player}'], arrays[f'tallies{player}'] = np.asarray(frames), np.asarray(rows, np.float32)
    part = target.with_name(target.name+'.part')
    with open(part, 'wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(part, target)


def read(game):
    """{player: {frame: the model's input row}}: dollars on a log scale, so a difference is a ratio."""
    with np.load(tallies_path(game)) as arrays:
        return {int(name[6:]): dict(zip(arrays[name].tolist(), np.log1p(np.maximum(arrays['tallies'+name[6:]], 0)/1000)))
                for name in arrays.files if name.startswith('frames')}


def _start():
    from engine_runtime import disable_power_throttling
    disable_power_throttling()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('games')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    missing = [str(path) for path in sorted(Path(args.games).glob('*.jsonl.gz')) if not tallies_path(path).exists()]
    with ProcessPoolExecutor(args.workers, initializer=_start) as pool:
        for _ in pool.map(write, missing, chunksize=4):
            pass
    print(json.dumps(dict(written=len(missing))))


if __name__ == '__main__':
    main()
