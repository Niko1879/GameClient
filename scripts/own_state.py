"""What a player's own orders set in motion that one look does not show (user, 31 Dec 2026). The policy has no memory, so:

- strikes: where its own general's powers and superweapons were aimed, and how long ago (the engine draws a marker there; no look has it);
- guard: which place a guarding unit guards (its task says only 'guard');
- ability: which button a unit is carrying out (its task says only 'attack' or 'ability');
- capture: how long a capture, hack or laser has been on a unit or building;
- power: the balance once everything under construction stands.

All of it follows from the player's earlier orders and looks, which stored games keep: training reads them from a game's earlier rows and
live play from the actor's own, through the one class here. Nothing here is stored, so it is outside the feature key. Config 'own_state'
(model-only); its weights start at zero, so a model given the entry plays as before (event_policy.with_own_state)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np

from generals_policy import CONSTRUCTED_COLUMN, ENTITY_FEATURES, MAP_POOL, OWN_COLUMN, SCATTER_SCALE, STATUS_FIELDS
from unit_tasks import TASKS

# Per unit: guard known, offset to its place (x, y), nearness; a strike under way, offset to the nearest, nearness, age; under capture, age.
ENTITY_VALUES = 11
# The unit inputs' hidden layer.
HIDDEN = 128
# The player: the coming balance / 100 and / 5 (capped), whether it will be short, whether that is new.
SCALAR_VALUES = 4
# The map: own strikes under way, painted as discs; and the same fading with age.
MAP_VALUES = 2

STRIKE_SECONDS, CAPTURE_SECONDS, ABILITY_SECONDS, GRACE_SECONDS = 25., 20., 60., 1.
STRIKE_RADIUS = 150.  # world units: about the Daisy Cutter's, between a barrage's and a nuke's
NEAR = 300.
TARGETED_COLUMN = ENTITY_FEATURES-len(STATUS_FIELDS)+STATUS_FIELDS.index('ability_targeted')
CONSTRUCTION_COLUMN = CONSTRUCTED_COLUMN+1

# Buttons (without 'Command_' and a general's prefix) that strike a place.
STRIKES = frozenset({'A10ThunderboltMissileStrike', 'AnthraxBomb', 'ArtilleryBarrage', 'BattleshipFireViaSpecialPower', 'CarpetBomb',
                     'ChinaCarpetBomb', 'ClusterMines', 'CruiseMissile', 'DaisyCutter', 'EMPPulse', 'FireParticleUplinkCannon', 'LeafletDrop',
                     'NapalmStrike', 'NeutronMissile', 'ScudStorm', 'SpectreGunship'})
# Buttons that are over at once, or that no unit carries out.
INSTANT = frozenset({'AmericaRangerSwitchToFlagBangGrenades', 'AmericaRangerSwitchToMachineGun', 'BombTruckDetonateNow', 'CIAAgentDetonateCharges',
                     'CIAIntelligence', 'CashHack', 'ChinaNeutronWarhead', 'CrateDrop', 'DetonateDemoTrap', 'EmergencyRepair', 'Frenzy',
                     'GLAAnthraxWarhead', 'GPSScrambler', 'KellDetonateCharges', 'Overcharge', 'Paradrop', 'RadarVanScan',
                     'SetDemoTrapManualDetonation', 'SneakAttack', 'SpyDrone', 'SpySatelliteScan', 'TankParadrop', 'TertiarySuicide', 'Ambush'})
INSTANT_STARTS = ('Upgrade', 'Construct', 'InitiateBattlePlan', 'BecomeReal', 'Demo_Upgrade')
# Orders to buildings and queues: whoever gets one keeps what it was doing.
KEEPS = frozenset({'wait', 'science', 'train', 'rally', 'sell', 'upgrade', 'cancel_production', 'cancel_construction'})
# The tasks a guarding unit, and one carrying out an ability, can show; any other, after a moment's grace, ends it.
GUARDING = np.isin(TASKS, ('guard', 'make_way', 'deploying', 'packing', 'deployed', 'take_off', 'landing', 'landed', 'attack', 'ability'))
CARRYING_OUT = ~np.isin(TASKS, ('idle', 'collect', 'return_supplies', 'dock', 'produce', 'construct', 'repair', 'guard'))


def map_side(config):
    """The map encoder's grid."""
    return config['map_side']*SCATTER_SCALE//MAP_POOL


def button(name):
    return name.rpartition('Command_')[2]


def energy_table(types):
    """By type index: the power each type gives (+) or uses (-) once built, and what control rods add to it, bought plant by plant
    (building_power.json: the game's INI, EnergyProduction and EnergyBonus). What stands, rods and overcharge included, is in the balance."""
    values = json.loads(Path(__file__).with_name('building_power.json').read_text())
    return [np.asarray([values[part].get(name, 0) for name in types], dtype=float) for part in ('built', 'control_rods')]


class OwnState:
    """One player's, over one game. Per row in order: view(...) before the order, then order(...). `tracks`: a stable number per unit."""

    def __init__(self, config):
        names = [button(name) for name in config['commands']]
        self.strike = np.asarray([name in STRIKES for name in names])
        self.carried = np.asarray([name not in STRIKES and name not in INSTANT and not name.startswith(INSTANT_STARTS) for name in names])
        self.bins, (self.energy, self.rods) = config['position_bins'], energy_table(config['types'])
        self.rod_upgrades = [i+1 for i, name in enumerate(config['upgrades']) if name.endswith('AdvancedControlRods')]
        self.guards, self.abilities, self.captures, self.strikes = {}, {}, {}, []

    def state(self):
        return dict(self.guards), dict(self.abilities), dict(self.captures), list(self.strikes)

    def restore(self, state):
        self.guards, self.abilities, self.captures, self.strikes = dict(state[0]), dict(state[1]), dict(state[2]), list(state[3])

    def view(self, encoded, tracks, seconds, side):
        """{own_entities, own_buttons, own_strikes, own_map, own_scalars} for one look: positions are the encoder's own (mirrored) map fractions."""
        numeric, span = np.asarray(encoded['numeric']), np.asarray(encoded['span'], dtype=float)
        count, tracks = len(numeric), np.asarray(tracks).tolist()
        tasks = np.asarray(encoded['task_numeric'])[:, :len(TASKS)]
        known, task = tasks.any(axis=1), tasks.argmax(axis=1)
        values, buttons, struck = np.zeros((count, ENTITY_VALUES)), np.zeros(count, dtype=np.int64), np.zeros(count, dtype=np.int64)
        places = numeric[:, :2]
        present = {track: index for index, track in enumerate(tracks)}
        for held, doing in ((self.guards, GUARDING), (self.abilities, CARRYING_OUT)):
            for track, entry in list(held.items()):
                index = present.get(track)
                if index is None or known[index] and seconds-entry[0] > GRACE_SECONDS and not doing[task[index]]:
                    del held[track]
                elif held is self.guards:
                    offset = (np.asarray(entry[1])-places[index])*span
                    values[index, :4] = 1, *(offset/1000), np.exp(-np.hypot(*offset)/NEAR)
                elif seconds-entry[0] <= ABILITY_SECONDS:
                    buttons[index] = entry[1]+1
        self.strikes = [item for item in self.strikes if seconds-item[0] <= STRIKE_SECONDS]
        painted = np.zeros((MAP_VALUES, side, side))
        if self.strikes:
            offsets = (np.asarray([item[1] for item in self.strikes])[None]-places[:, None])*span
            distance = np.hypot(offsets[..., 0], offsets[..., 1])
            nearest, rows = distance.argmin(axis=1), np.arange(count)
            ages = np.asarray([seconds-item[0] for item in self.strikes])/STRIKE_SECONDS
            values[:, 4], values[:, 5:7] = 1, offsets[rows, nearest]/1000
            values[:, 7], values[:, 8] = np.exp(-distance[rows, nearest]/NEAR), ages[nearest]
            struck[:] = np.asarray([item[2]+1 for item in self.strikes])[nearest]
            centres = (np.arange(side)+.5)/side
            for (_, (x, y), _), age in zip(self.strikes, ages):
                gap = np.hypot((centres[None, :]-x)*span[0], (centres[:, None]-y)*span[1])
                disc = np.clip(1.5-gap/STRIKE_RADIUS, 0, 1)
                painted[0], painted[1] = np.maximum(painted[0], disc), np.maximum(painted[1], disc*(1-age))
        targeted = {tracks[index] for index in np.flatnonzero(numeric[:, TARGETED_COLUMN] > .5).tolist()}
        self.captures = {track: self.captures.get(track, seconds) for track in targeted}
        for track, since in self.captures.items():
            values[present[track], 9:] = 1, min((seconds-since)/CAPTURE_SECONDS, 1.5)
        rising = (numeric[:, OWN_COLUMN] > .5) & (numeric[:, CONSTRUCTED_COLUMN] < .5)
        types = np.asarray(encoded['types'])
        change = self.energy[types[rising]].sum()+self.rods[types[np.isin(encoded['queue_upgrades'], self.rod_upgrades).any(axis=1)]].sum()
        now = float(np.asarray(encoded['scalars'])[1])*100
        coming = now+change
        scalars = np.asarray([change/100, np.clip(coming/5, -4, 4) if change else 0, change != 0 and coming < 0, coming < 0 <= now], dtype=float)
        if not np.asarray(encoded['own']).any():
            values[:], scalars[:] = 0, 0
        return {'own_entities': values, 'own_buttons': buttons, 'own_strikes': struck, 'own_map': painted, 'own_scalars': scalars}

    def order(self, target, tracks, seconds):
        """The order given at the look last viewed: a stored row's target, or decide's trace."""
        kind, selection = target['kind'], target.get('selection') or ()
        if kind in KEEPS or not selection:
            return
        place = ((target['x']+.5)/self.bins, (target['y']+.5)/self.bins) if 'x' in target else None
        command = target.get('command')
        if kind == 'ability' and self.strike[command]:
            if place is not None:
                self.strikes.append((seconds, place, command))
            return
        units = [int(tracks[index]) for index in selection]
        for unit in units:
            self.guards.pop(unit, None)
            if kind != 'ability' or self.carried[command]:
                self.abilities.pop(unit, None)
            if kind in ('guard', 'guard_air') and place is not None:
                self.guards[unit] = seconds, place
            elif kind == 'ability' and self.carried[command]:
                self.abilities[unit] = seconds, command


def active(view):
    """Which of the inputs say something at a look: {name: bool}."""
    values = view['own_entities']
    return {'strike': bool(values[:, 4].any()), 'guard': bool(values[:, 0].any()), 'ability': bool(view['own_buttons'].any()),
            'capture': bool(values[:, 9].any()), 'power': bool(view['own_scalars'].any())}


_ANNOTATING = None


def _start(path, header, wait):
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    global _ANNOTATING
    _ANNOTATING = path, header, wait


def _annotate_entry(entry):
    from event_dataset import EventDataset, descriptor_of
    path, header, wait = _ANNOTATING
    while wait and not (path.parent/entry['path']).exists():
        time.sleep(1)
    dataset, counts = EventDataset.of_document(path, {**header, 'entries': [entry]}), Counter()
    entry = dataset.entries[0]
    for episode in entry['episodes']:
        episode.pop('own_rows', None)
        kept = []
        for number in range(len(episode['rows'])):
            views = [active(row['encoded']['own_state']) for row in dataset.read((0, episode['shared'], descriptor_of(episode, number)))]
            kept.append([index for index, view in enumerate(views) if any(view.values())])
            counts['rows'] += len(views)
            counts['kept'] += len(kept[-1])
            for view in views:
                counts.update(name for name, on in view.items() if on)
        episode['own_rows'] = kept
    return entry, counts


def annotate(manifest, workers, shards=None, wait=False):
    """Keep only the looks where an input is active, for training the new weights alone (train_events --only own_): on any other look they
    compute nothing and get no gradient. After order_cleaning.annotate; writes each episode's kept rows per chunk."""
    from concurrent.futures import ProcessPoolExecutor
    path = Path(manifest)
    document = json.loads(path.read_text())
    header, entries, totals = {**document, 'entries': []}, document['entries'], Counter()
    beside = (path.resolve().parent if shards is None else Path(shards))/path.name
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(beside, header, wait)) as pool:
        for number, (entry, counts) in enumerate(pool.map(_annotate_entry, entries, chunksize=8)):
            entries[number] = entry
            totals.update(counts)
    document['own_rows'] = dict(totals)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(document))
    os.replace(temporary, path)
    print(json.dumps(dict(totals)))


def convert(source, destination):
    """A checkpoint with this module's weights added at zero: it plays as `source` does."""
    from event_policy import with_own_state
    from generals_policy import NeuralPolicy
    policy, _, document = NeuralPolicy.load(source)
    added = with_own_state(policy)
    metadata = {name: value for name, value in document['metadata'].items() if name not in ('event_optimizer_steps',)}
    added.save(destination, None, metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('annotate')
    a.add_argument('manifest')
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--shards', help="Shard folder when it is not the manifest's own (default: next to it)")
    a.add_argument('--wait', action='store_true', help='Wait for each shard to arrive')
    c = sub.add_parser('convert')
    c.add_argument('source')
    c.add_argument('destination')
    args = parser.parse_args()
    if args.command == 'convert':
        convert(args.source, args.destination)
    else:
        annotate(args.manifest, args.workers, args.shards, args.wait)
