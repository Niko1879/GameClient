"""Repeat-order cleaning at load (user, 30 Nov 2026): orders that do not change what the units are doing.

Measured on 300 shards of the 80b222b0 export (144.5k orders), the rules below drop or merge about a third of all
orders. Each is decided from the state before the order (the row's own observation), so no time window is needed
where the game state already says what the units are doing:
- same_destination: a move / attack-move to units already moving that way (same task) whose click lands within
  max(SAME_WORLD, SAME_SHARE x remaining distance) of their current destination.
- chain: a click in the same direction (within CHAIN_DEGREES) past the current destination: the earlier order that
  set that destination is retargeted to this click and this one dropped (the player meant the far point).
- same_target: an attack on the target every selected unit is already attacking.
- rally_repeat: a rally point within RALLY_WORLD of the rally point every selected building already has.
- unfinished_rally: a rally on a structure that never completes (cancelled, destroyed or still a scaffold when the
  game ends): the Barracks scaffold scouting trick, ~9 rallies per scaffold. Rallies on scaffolds that complete
  are kept (v1 dropped every rally on a scaffold).
- cancelled_structure: the build and the cancel_construction of a structure cancelled within CANCEL_QUICK_TICKS of
  placing it (a change of mind; ~1.2% of builds), before CANCEL_EARLY_TICKS of game time, or after it got a rally.
  These two look across the player's whole episode (chunks are 32-64 rows and a scaffold outlives them): the
  annotation pass decides them (episode_drops) and stores them per chunk in the manifest (user, 30 Nov).
- queue_cancel: a cancel_production within QUEUE_CANCEL_TICKS of a train at the same building: both dropped.
- disarm_as_move: Command_DisarmMinesAtPosition by dozers only becomes a move to the same point (the user: it is used
  for its pathing, never for mines; the engine fires one shot when no mine is near).
- duplicate: any other kind except train/build/upgrade repeated with the same selection and target within
  DUPLICATE_TICKS (stop, scatter, evacuate, guard ... spam).

Config 'order_cleaning': true switches it on (model-only, so no feature key includes it). Lanes need every chunk's
row count before decoding, so a manifest is annotated once (`python scripts/order_cleaning.py annotate MANIFEST`):
each episode gets 'cleaned_rows' [rows kept per chunk] and 'cleaned_drops' {chunk member: [[row, rule]]} (the
episode-wide rules), the document 'order_cleaning' = VERSION, and the reader
checks each chunk against it. APM input stays the human rate: pace learns kept orders relative to it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from unit_tasks import TASKS

RULES = ('same_destination', 'chain', 'same_target', 'rally_repeat', 'unfinished_rally', 'cancelled_structure',
         'queue_cancel', 'disarm_as_move', 'duplicate')
SAME_WORLD, SAME_SHARE = 60.0, 0.15
CHAIN_DEGREES = 15.0
# The earlier order a chain extends: its click within this of the units' current destination.
CHAIN_MATCH_WORLD = 100.0
RALLY_WORLD = 100.0
QUEUE_CANCEL_TICKS = 5*60
CANCEL_QUICK_TICKS = 2*30
CANCEL_EARLY_TICKS = 2*60*30
# A build click and the scaffold it placed: within this many click pixels.
BUILD_MATCH_PIXELS = 3
DUPLICATE_TICKS = 30
DUPLICATE_PIXELS = 2
# Selected units' positions (map fractions) that count as the same selection between two rows.
SAME_POSITION = 0.01
NOT_DUPLICATES = ('train', 'build', 'upgrade', 'move', 'attack_move', 'attack', 'rally', 'cancel_production')
VERSION = 'order-cleaning-v2'
DISARM = 'Command_DisarmMinesAtPosition'

_DEST = len(TASKS)+2  # destination present, then its point (x, y), as unit_tasks.NUMERIC lays it out
_TASK = {'move': TASKS.index('move'), 'attack_move': TASKS.index('attack_move')}
_RALLY = 2  # extra columns: rally set, its x, y
_OWN, _CONSTRUCTED = 5, 8  # generals_policy OWN_COLUMN, CONSTRUCTED_COLUMN (1: complete)


def enabled(config):
    return bool(config.get('order_cleaning', False))


def _world(encoded, xy):
    return np.asarray(encoded['low'], float)+np.asarray(encoded['span'], float)*np.asarray(xy, float)


def _click(config, encoded, target):
    return _world(encoded, (np.asarray([target['x'], target['y']], float)+.5)/config['position_bins'])


def _set_click(config, target, x, y):
    fine = config['position_bins']//config['map_side']
    target.update(x=int(x), y=int(y), cell=int((y//fine)*config['map_side']+x//fine), offset=int((y % fine)*fine+x % fine))


class _Chunk:
    def __init__(self, config, rows, counts, live=False, drops=None):
        self.config, self.rows, self.counts, self.live = config, rows, counts, live
        self.dropped = [False]*len(rows)
        for index, rule in (drops or {}).items():  # episode_drops' decisions for this chunk
            self.drop(index, rule)
        self.dozers = {i for i, name in enumerate(config['types']) if 'Dozer' in name}
        commands = config.get('commands', [])
        self.disarm = commands.index(DISARM) if DISARM in commands else None

    def drop(self, index, rule):
        self.dropped[index] = True
        self.counts[rule] += 1

    def previous(self, index, predicate):
        for j in range(index-1, -1, -1):
            if not self.dropped[j] and self.rows[j]['target']['kind'] != 'wait' and predicate(j):
                return j
        return None

    def run(self):
        for i, row in enumerate(self.rows):
            kind = row['target']['kind']
            if kind == 'wait' or not row['target'].get('selection') or self.dropped[i]:
                continue
            if kind == 'ability':
                self.disarm_as_move(i)
                kind = row['target']['kind']
            rule = {'move': self.movement, 'attack_move': self.movement, 'attack': self.same_target,
                    'rally': self.rally, 'cancel_production': self.queue_cancel}.get(kind)
            if rule is not None:
                rule(i)
            elif kind not in NOT_DUPLICATES:
                self.duplicate(i)
        return [row for row, dropped in zip(self.rows, self.dropped) if not dropped]

    def disarm_as_move(self, i):
        target, encoded = self.rows[i]['target'], self.rows[i]['encoded']
        verb = encoded['_training_legality'].get('verb')
        from generals_policy import KINDS
        if (self.disarm is None or target.get('command') != self.disarm or 'x' not in target
                or verb is None or not verb[KINDS.index('move')]):
            return
        types = np.asarray(encoded['types'])[target['selection']]
        if all(int(t) in self.dozers for t in types):
            del target['command']
            target['kind'] = 'move'
            self.counts['disarm_as_move'] += 1

    def movement(self, i):
        row = self.rows[i]
        target, encoded = row['target'], row['encoded']
        if 'x' not in target:
            return
        selection = target['selection']
        tasks = np.asarray(encoded['task_numeric'])[selection]
        if not ((tasks[:, _TASK[target['kind']]] > 0) & (tasks[:, _DEST] > 0)).all():
            return
        here = _world(encoded, np.asarray(encoded['numeric'])[selection, :2]).mean(0)
        destination = _world(encoded, tasks[:, _DEST+1:_DEST+3]).mean(0)
        click = _click(self.config, encoded, target)
        remaining = float(np.linalg.norm(destination-here))
        if np.linalg.norm(click-destination) < max(SAME_WORLD, SAME_SHARE*remaining):
            self.drop(i, 'same_destination')
            return
        if self.live:  # live, the far click is the order to send; there is no earlier row to move
            return
        ahead, reach = destination-here, click-here
        cosine = ahead@reach/max(np.linalg.norm(ahead)*np.linalg.norm(reach), 1e-9)
        if np.linalg.norm(reach) <= remaining or math.degrees(math.acos(np.clip(cosine, -1, 1))) >= CHAIN_DEGREES:
            return
        # The order that set the destination: the latest kept one of this kind and size whose click is there.
        size = len(selection)
        j = self.previous(i, lambda j: self.rows[j]['target']['kind'] == target['kind'] and 'x' in self.rows[j]['target']
                          and len(self.rows[j]['target']['selection']) == size)
        if j is None:
            return
        earlier = self.rows[j]
        if np.linalg.norm(_click(self.config, earlier['encoded'], earlier['target'])-destination) >= CHAIN_MATCH_WORLD:
            return
        legal = earlier['encoded']['_training_legality']
        moved = dict(earlier['target'])
        _set_click(self.config, moved, target['x'], target['y'])
        if not (legal['cell'][moved['cell']] and legal['offset'][moved['offset']]):
            return
        earlier['target'].update(moved)  # the same dict as the legality mask's teacher
        self.drop(i, 'chain')

    def same_target(self, i):
        target, encoded = self.rows[i]['target'], self.rows[i]['encoded']
        if 'target' not in target:
            return
        selection = target['selection']
        relations = np.asarray(encoded['task_relations'])[selection, 0]
        valid = np.asarray(encoded['task_relation_valid'])[selection, 0]
        if (valid & (relations == target['target'])).all():
            self.drop(i, 'same_target')

    def rally(self, i):
        target, encoded = self.rows[i]['target'], self.rows[i]['encoded']
        selection = target['selection']
        extra = np.asarray(encoded['extra_numeric'])[selection]
        if 'x' in target and (extra[:, _RALLY] > 0).all():
            current = _world(encoded, extra[:, _RALLY+1:_RALLY+3]).mean(0)
            if np.linalg.norm(_click(self.config, encoded, target)-current) < RALLY_WORLD:
                self.drop(i, 'rally_repeat')

    def _buildings(self, i):
        row = self.rows[i]
        return {tuple(np.round(np.asarray(row['encoded']['numeric'])[s, :2], 4)) for s in row['target']['selection']}

    def queue_cancel(self, i):
        row, places = self.rows[i], self._buildings(i)
        j = self.previous(i, lambda j: self.rows[j]['target']['kind'] == 'train' and bool(self._buildings(j) & places))
        if j is not None and row['frame']-self.rows[j]['frame'] <= QUEUE_CANCEL_TICKS:
            self.drop(j, 'queue_cancel')
            self.drop(i, 'queue_cancel')

    def _signature(self, i):
        row = self.rows[i]
        target, encoded = row['target'], row['encoded']
        numeric = np.asarray(encoded['numeric'])
        place = numeric[target['selection'], :2]
        aim = numeric[target['target'], :2] if 'target' in target else None
        return target['kind'], target.get('command'), target.get('template'), place, aim, target.get('x'), target.get('y')

    def duplicate(self, i):
        kind, command, template, place, aim, x, y = self._signature(i)
        frame = self.rows[i]['frame']
        j = self.previous(i, lambda j: True)
        if j is None or frame-self.rows[j]['frame'] > DUPLICATE_TICKS or not self.rows[j]['target'].get('selection'):
            return  # (the last: a science purchase, which has no units to compare)
        k2, c2, t2, p2, a2, x2, y2 = self._signature(j)
        if (k2, c2, t2) != (kind, command, template) or p2.shape != place.shape or np.abs(p2-place).max() > SAME_POSITION:
            return
        if (aim is None) != (a2 is None) or (aim is not None and np.abs(aim-a2).max() > SAME_POSITION):
            return
        if (x is None) != (x2 is None) or (x is not None and max(abs(x-x2), abs(y-y2)) > DUPLICATE_PIXELS):
            return
        self.drop(i, 'duplicate')


def clean(rows, config, counts=None, drops=None):
    """One chunk's rows (event_dataset.chunk_rows, after no-op thinning) without the repeat orders; targets of
    merged chains are rewritten in place. counts (a Counter) gets one entry per dropped or rewritten order.
    drops: {row index: rule}, this chunk's part of episode_drops (from the manifest)."""
    return _Chunk(config, rows, Counter() if counts is None else counts, drops=drops).run()


def episode_drops(config, chunks):
    """unfinished_rally and cancelled_structure over one player's episode: chunks = its chunks' rows in order (as
    clean takes them). Returns one {row index: rule} per chunk."""
    rows = [(c, k, row) for c, chunk in enumerate(chunks) for k, row in enumerate(chunk)]
    drops = [{} for _ in chunks]
    numeric = lambda n: np.asarray(rows[n][2]['encoded']['numeric'])
    same = lambda a, b: np.abs(np.asarray(a)-np.asarray(b)).max(-1) <= SAME_POSITION

    def cancelled_at(n):
        target = rows[n][2]['target']
        if target.get('kind') != 'cancel_construction' or not target.get('selection'):
            return None
        return numeric(n)[target['selection'][0], :2]

    def completes(n, place, kind):
        """Whether the own structure of this type at place, a scaffold at row n, is ever complete later."""
        for m in range(n+1, len(rows)):
            cancelled = cancelled_at(m)
            if cancelled is not None and same(cancelled, place):
                return False
            values, types = numeric(m), np.asarray(rows[m][2]['encoded']['types'])
            here = same(values[:, :2], place) & (values[:, _OWN] > .5) & (types == kind)
            if not here.any():
                return False  # destroyed
            if (values[here, _CONSTRUCTED] > .5).any():
                return True
        return False  # still a scaffold when the game ends

    rallied = []  # (row, place) of each unfinished rally
    for n, (c, k, row) in enumerate(rows):
        target = row['target']
        if target.get('kind') != 'rally' or not target.get('selection'):
            continue
        values, types = numeric(n), np.asarray(row['encoded']['types'])
        selection = target['selection']
        if (values[selection, _CONSTRUCTED] < .5).all() and not any(
                completes(n, values[s, :2], types[s]) for s in selection):
            drops[c][k] = 'unfinished_rally'
            rallied += [(n, values[s, :2]) for s in selection]

    bins = config['position_bins']
    for n, (c, k, row) in enumerate(rows):
        place = cancelled_at(n)
        if place is None:
            continue
        built = None  # the latest build placed here
        for m in range(n-1, -1, -1):
            target = rows[m][2]['target']
            if (target.get('kind') == 'build' and 'x' in target
                    and max(abs((target['x']+.5)/bins-place[0]), abs((target['y']+.5)/bins-place[1])) < BUILD_MATCH_PIXELS/bins):
                built = m
                break
        quick = built is not None and row['frame']-rows[built][2]['frame'] <= CANCEL_QUICK_TICKS
        early = row['frame'] <= CANCEL_EARLY_TICKS
        was_rallied = any((built is None or r > built) and r < n and same(p, place) for r, p in rallied)
        if quick or early or was_rallied:
            drops[c][k] = 'cancelled_structure'
            if built is not None:
                drops[rows[built][0]][rows[built][1]] = 'cancelled_structure'
    return drops


LIVE_RULES = ('same_destination', 'same_target', 'rally_repeat', 'duplicate')
# Sent orders a live guard keeps for the duplicate rule (it compares with the last one only).
LIVE_HISTORY = 2


def redundant(config, history, row):
    """Live guard: the rule that would have dropped this order from training (one of LIVE_RULES), or None.

    row = {'frame', 'target': the decide trace (kind, selection, target, x/y, command, template), 'encoded'};
    history = the last sent orders as such rows, oldest first. A model trained with cleaning never learned
    these orders, so live play does not send them either (no chain merge, queue cancel or disarm rewrite)."""
    kind = row['target'].get('kind')
    if kind in (None, 'wait') or not row['target'].get('selection'):
        return None
    chunk = _Chunk(config, [*history, row], Counter(), live=True)
    i = len(history)
    rule = {'move': chunk.movement, 'attack_move': chunk.movement, 'attack': chunk.same_target,
            'rally': chunk.rally}.get(kind)
    if rule is not None:
        rule(i)
    elif kind not in NOT_DUPLICATES:
        chunk.duplicate(i)
    return next(iter(chunk.counts), None) if chunk.dropped[i] else None


def dozer_disarm(config, encoded, action):
    """A live move by dozers only, sent as Command_DisarmMinesAtPosition to the same point (user, 30 Nov: dozers
    path better that way; with no mine near, the engine walks there and fires once). Other actions unchanged."""
    if action.get('kind') != 'move' or 'position' not in action:
        return action
    types = {entity['id']: entity['type'] for entity in encoded['entities']}
    if not all('Dozer' in types.get(unit, '') for unit in action['units']):
        return action
    return {**action, 'kind': 'ability', 'command': DISARM}


_ANNOTATING = None


def _start_annotating(path, header, wait):
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    global _ANNOTATING
    _ANNOTATING = path, header, wait


def _annotate_entry(entry):
    """(the entry as training uses it, with its annotation; what was cleaned). One game at a time: a worker never holds
    the manifest (one worker per CPU thread each loading it ran past a rented machine's memory)."""
    from event_dataset import EventDataset, descriptor_of
    path, header, wait = _ANNOTATING
    while wait and not (path.parent/entry['path']).exists():
        time.sleep(1)
    dataset, counts = EventDataset.of_document(path, {**header, 'entries': [entry]}, annotating=True), Counter()
    entry = dataset.entries[0]
    for episode in entry['episodes']:
        descriptors = [descriptor_of(episode, number) for number in range(len(episode['rows']))]
        chunks = [dataset.read((0, episode['shared'], descriptor), raw=True) for descriptor in descriptors]
        episode['cleaned_rows'], episode['cleaned_drops'] = [], {}
        for descriptor, rows, drops in zip(descriptors, chunks, episode_drops(dataset.config, chunks)):
            if drops:
                episode['cleaned_drops'][descriptor['member']] = sorted([index, rule] for index, rule in drops.items())
            episode['cleaned_rows'].append(len(clean(rows, dataset.config, counts, drops)))
    return entry, counts


def annotate(manifest, workers, shards=None, wait=False):
    """Write each entry's kept rows per chunk (excluded players' chunks too: chunks() skips them anyway). `wait`: the
    shards are still being pulled (cloud_storage.py gives each its name once it is whole); take them in the pull's order."""
    from concurrent.futures import ProcessPoolExecutor
    path = Path(manifest)
    document = json.loads(path.read_text())
    if not enabled(document['config']):
        raise SystemExit("The manifest's config has no 'order_cleaning': true")
    header, entries, totals = {**document, 'entries': []}, document['entries'], Counter()
    # Shards may be kept apart from the manifest (a cloud bundle's data/ holds none).
    beside = (path.resolve().parent if shards is None else Path(shards))/path.name
    order = sorted(range(len(entries)), key=lambda number: (entries[number].get('offloaded', ''), entries[number]['path']))
    with ProcessPoolExecutor(workers, initializer=_start_annotating, initargs=(beside, header, wait)) as pool:
        for number, (entry, counts) in enumerate(pool.map(_annotate_entry, [entries[at] for at in order], chunksize=8)):
            entries[order[number]] = entry
            totals.update(counts)
            if (number+1) % 1000 == 0:
                print(f'{number+1} of {len(entries)}', flush=True)
    document['order_cleaning'] = VERSION
    document['order_cleaning_counts'] = dict(totals)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document))
    os.replace(temporary, path)
    print(json.dumps(dict(totals)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('annotate')
    a.add_argument('manifest')
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--shards', help="Shard folder when it is not the manifest's own (default: next to it)")
    a.add_argument('--wait', action='store_true', help='Run beside cloud_storage.py pull: wait for each shard to arrive')
    c = sub.add_parser('annotated', help='Exit 0 when the manifest needs no annotation, 3 when it does')
    c.add_argument('manifest')
    args = parser.parse_args()
    if args.command == 'annotated':
        document = json.loads(Path(args.manifest).read_text())
        raise SystemExit(3 if enabled(document['config']) and document.get('order_cleaning') != VERSION else 0)
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    annotate(args.manifest, args.workers, args.shards, args.wait)
