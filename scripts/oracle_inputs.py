"""Belief pilot, oracle test (notes/README.md, "Belief network"): the opponent's true state as extra policy inputs.

Config entry 'oracle' (model-only: not in event_store.DATA_CONFIG, so no feature key includes it):
- 'truth': each policy row gets the belief labels (scripts/belief_data.py) of the latest snapshot at or before
  its frame: what a perfect belief network would say.
- 'zero': the same inputs, all zero (the control: same network, same parameters, nothing to read).
The npz files are read from GENERALS_ORACLE_DATA (default .cache/belief-pilot/data), one per match
(pgo:N -> match_N.npz). A row with no snapshot (no file, other player, before the first or long after the last
snapshot) gets zeros with the presence flag clear. Training only: live play never sets it.

Inputs, in the belief exporter's canonical grid (generals_policy.Encoder's, flat y*16+x):
- scalars: presence, army value, income over the last minute, cash, dozers, command centres, barracks, war
  factories, airfields, rank, rank progress; then sqrt counts of the opponent's units per config type;
- planes (ORACLE_PLANES x 256): infantry/vehicle/air counts (log1p), structures the player does not know by
  category (7), supply piles the opponent mines now, tech buildings the opponent owns.
"""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODES = ('truth', 'zero')
SIDE = 16
CELLS = SIDE*SIDE
SCALAR_NAMES = ('present', 'army_value', 'income_minute', 'cash', 'dozers', 'command_centers', 'barracks',
                'war_factories', 'airfields', 'rank', 'rank_progress')
ORACLE_PLANES = 3+7+2
# A row more than this many seconds after the last snapshot has none (a trimmed belief export).
STALE_SECONDS = 2.0
CACHED_MATCHES = 8


def mode(config):
    """The config's oracle mode, or None when the switch is off."""
    value = config.get('oracle')
    if value is not None and value not in MODES:
        raise ValueError(f'oracle must be one of {MODES}, not {value!r}')
    return value


def scalar_width(config):
    return len(SCALAR_NAMES)+len(config['types'])


def data_directory():
    return Path(os.environ.get('GENERALS_ORACLE_DATA') or ROOT/'.cache/belief-pilot/data')


def match_file(directory, match_key):
    """match_N.npz for a Generals Online key pgo:N; None for any other source."""
    source, _, number = str(match_key).partition(':')
    return Path(directory)/f'match_{number}.npz' if source == 'pgo' and number.isdigit() else None


class _Player:
    """One player's labels from one match file, with lookups by frame."""

    def __init__(self, data, prefix, frames, ticks, types):
        self.frames, self.ticks = frames, ticks
        names = list(data['y_scalar_names'])
        scalar = data[prefix+'y_scalar'].astype(np.float64)
        self.scalar = {name: scalar[:, names.index(name)] for name in names}
        self.units, self.unknown = data[prefix+'y_units'], data[prefix+'y_unknown']
        self.collect, self.tech = data[prefix+'y_collect'], data[prefix+'y_tech']
        self.pile_cells, self.tech_cells = data[prefix+'pile_cells'].astype(np.int64), data[prefix+'tech_cells'].astype(np.int64)
        comp = data[prefix+'y_comp']
        lookup = {name: types.get(name, 0) for name in data['type_names']}
        index = np.asarray([lookup[name] for name in data['type_names']], dtype=np.int64)
        self.comp_t, self.comp_type, self.comp_count = comp[:, 0], index[comp[:, 1]], comp[:, 2].astype(np.float64)
        self.type_count = len(types)

    def at(self, frame):
        """Index of the latest snapshot at or before frame, or None."""
        t = int(np.searchsorted(self.frames, frame, side='right'))-1
        if t < 0 or frame-self.frames[t] > STALE_SECONDS*self.ticks:
            return None
        return t

    def inputs(self, t):
        s = self.scalar
        earned = s['money_earned']
        back = int(np.searchsorted(self.frames, self.frames[t]-60*self.ticks, side='left'))
        minutes = max((self.frames[t]-self.frames[back])/(60*self.ticks), 1/60)
        income = (earned[t]-earned[back])/minutes
        scalars = np.zeros(len(SCALAR_NAMES)+self.type_count)
        scalars[:len(SCALAR_NAMES)] = (
            1, np.log1p(s['army_value'][t]/1000), income/1000, np.log1p(s['cash'][t]/1000), s['dozers'][t]/5,
            s['command_centers'][t], s['barracks'][t]/3, s['war_factories'][t]/3, s['airfields'][t]/3,
            s['rank'][t]/5, s['rank_progress_milli'][t]/1000)
        lo, hi = np.searchsorted(self.comp_t, t, side='left'), np.searchsorted(self.comp_t, t, side='right')
        counts = np.bincount(self.comp_type[lo:hi], weights=self.comp_count[lo:hi], minlength=self.type_count)
        scalars[len(SCALAR_NAMES):] = np.sqrt(counts)
        planes = np.zeros((ORACLE_PLANES, CELLS))
        planes[:3] = np.log1p(self.units[t].astype(np.float64))  # uint8 alone would give float16
        planes[3:10] = self.unknown[t]
        np.maximum.at(planes[10], self.pile_cells[self.collect[t]], 1)
        np.maximum.at(planes[11], self.tech_cells[self.tech[t]], 1)
        return scalars, planes


class OracleSource:
    """Oracle inputs per (match, player, frame), from the belief pilot's npz files (a few matches cached)."""

    def __init__(self, config, directory=None):
        self.mode = mode(config)
        if self.mode is None:
            raise ValueError('oracle is off')
        self.directory = Path(directory) if directory is not None else data_directory()
        self.types = {name: i for i, name in enumerate(config['types'])}
        self.width = scalar_width(config)
        self.cache = OrderedDict()

    def empty(self):
        return np.zeros(self.width, dtype=np.float32), np.zeros((ORACLE_PLANES, CELLS), dtype=np.float32)

    def players(self, match_key):
        if match_key in self.cache:
            self.cache.move_to_end(match_key)
            return self.cache[match_key]
        path = match_file(self.directory, match_key)
        found = {}
        if path is not None and path.exists():
            with np.load(path) as data:
                frames, ticks = data['frames'].astype(np.int64), int(data['ticks_per_second'])
                for player in data['players'].tolist():
                    found[int(player)] = _Player(data, f'p{player}_', frames, ticks, self.types)
        self.cache[match_key] = found
        while len(self.cache) > CACHED_MATCHES:
            self.cache.popitem(last=False)
        return found

    def inputs(self, match_key, player, frame):
        """(scalars, planes) float32 for one row; zeros (presence clear) without a snapshot, or in 'zero' mode."""
        if self.mode == 'zero':
            return self.empty()
        found = self.players(match_key).get(int(player))
        t = None if found is None else found.at(int(frame))
        if t is None:
            return self.empty()
        scalars, planes = found.inputs(t)
        return scalars.astype(np.float32), planes.astype(np.float32)

    def coverage(self, match_key, player):
        """Whether a match has snapshots for this player (for the dataset report)."""
        return int(player) in self.players(match_key)
