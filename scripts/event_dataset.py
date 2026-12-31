"""Prepared event datasets: verified shard reads and the deterministic training sampler.

Reading and sampling never change prepared data, so this module is outside the
feature identity (event_store.FEATURE_SOURCES) and can change without invalidating
the corpus.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
import functools
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np

import order_cleaning
from event_store import SCHEMA
from generals_policy import (ARCHITECTURE, HEALTH_COLUMN, OWN_COLUMN, UNDER_ATTACK_COLUMN, UNDER_ATTACK_TICKS, UNRATED,
                             apm_inputs, drop_unbuyable, paced_network, rating_inputs, unbuyable_sciences)
from prepared_io import COMMON_FIELDS, _digest, _dtype, _json_bytes
from tensor_replay_store import ARRAY_FIELDS, LIST_FIELDS, MASK_FIELDS, VERSION, decode_columns


class _Views:
    """A stored column (tensor_replay_store.Column), its ragged index as Python lists: one conversion per chunk."""
    __slots__ = ('data', 'ids', 'offsets', 'shapes', 'orders')

    def __init__(self, data, ids, offsets, shapes, orders):
        self.data, self.ids, self.offsets = data, ids.tolist(), offsets.tolist()
        self.shapes = [tuple(shape) for shape in shapes.tolist()]
        self.orders = ['F' if order else 'C' for order in orders.tolist()]

    def at(self, row):
        index = self.ids[row]
        if index < 0:
            return None
        return self.data[self.offsets[index]:self.offsets[index+1]].reshape(self.shapes[index], order=self.orders[index])


_stored_dtype = functools.lru_cache(maxsize=None)(_dtype)


def read_columns(raw):
    """({name: _Views}, row metadata) of a stored member: tensor_replay_store.decode_columns without its checks of every
    column's ragged index, 0.7 ms a chunk instead of 4.5 (24 Dec 2026). An archive's hash is checked before its first
    chunk is used, and the annotation pass runs the full decoder once on every chunk (EventDataset._read)."""
    length, = struct.unpack_from('<Q', raw)
    header = json.loads(raw[8:8+length])
    if header['version'] != VERSION:
        raise ValueError('Unsupported training column version')
    base = 8+length

    def array(part):
        dtype, shape, offset, size, packed = part
        if packed:
            values = np.unpackbits(np.frombuffer(raw, np.uint8, size, base+offset), count=math.prod(shape),
                                   bitorder='little').view(bool)
            values.flags.writeable = False  # As every other column: rows share these arrays.
        else:
            dtype = _stored_dtype(dtype)
            values = np.frombuffer(raw, dtype, size//dtype.itemsize, base+offset)
        return values.reshape(shape)
    return {name: _Views(*(array(parts[field]) for field in _Views.__slots__))
            for name, parts in header['columns'].items()}, header['rows']


def member_table(path):
    """{member: (offset, stored bytes, method, CRC)} of a zip archive."""
    with zipfile.ZipFile(path) as archive:
        return {item.filename: (item.header_offset, item.compress_size, item.compress_type, item.CRC)
                for item in archive.infolist()}


def read_member(path, place):
    """A member's bytes from its member_table entry, so a reader parses an archive's directory once a game instead of
    once a chunk."""
    offset, size, method, crc = place
    with open(path, 'rb') as stream:
        stream.seek(offset)
        stream.seek(offset+30+sum(struct.unpack('<HH', stream.read(30)[26:])))  # The local header's name and extra field.
        data = stream.read(size)
    if method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -zlib.MAX_WBITS)
    elif method != zipfile.ZIP_STORED:
        raise ValueError('Unsupported event shard compression')
    if zlib.crc32(data) != crc:
        raise ValueError('Damaged event shard member')
    return data


def chunk_rows(views, metadata, common, key):
    """Every row of a chunk (read_columns), equal to tensor_replay_store.TensorRows' views.

    TensorRows is a feature source (editing it changes the feature key), so the
    training reader builds the same rows here in one pass over the chunk.
    test_event_dataset pins the two to identical rows on stored shards.
    """
    encoded_fields = [(name, views['e/'+name]) for name in ARRAY_FIELDS if 'e/'+name in views]
    mask_fields = [(name, views['l/'+name]) for name in MASK_FIELDS if 'l/'+name in views]
    list_fields = [(name, views['l/'+name]) for name in LIST_FIELDS if 'l/'+name in views]
    variants = {}
    for name in views:
        if '|' in name:
            variants.setdefault(name.partition('|')[0], []).append(views[name])
    result = []
    for item, meta in enumerate(metadata):
        encoded = {}
        for name, view in encoded_fields:
            value = view.at(item)
            if value is not None:
                encoded[name] = value
        chosen = {}
        for name, candidates in variants.items():
            values = [value for view in candidates if (value := view.at(item)) is not None]
            if len(values) > 1:
                raise ValueError('Overlapping training column variants')
            if values:
                chosen[name] = values[0]
        encoded.update({name[2:]: value for name, value in chosen.items() if name.startswith('e/')})
        encoded.update(meta['encoded'])
        for name in COMMON_FIELDS:
            if name not in encoded and name in common:
                encoded[name] = common[name]
        target = meta['row']['target']
        mask = {'key': key, 'teacher': target}
        mask.update({name[2:]: value for name, value in chosen.items() if name.startswith('l/')})
        for name, view in mask_fields:
            value = view.at(item)
            if value is not None:
                mask[name] = value
        for name, view in list_fields:
            value = view.at(item)
            if value is not None:
                mask[name] = value.tolist()
        encoded['_training_legality'] = mask
        result.append({**meta['row'], 'encoded': encoded})
    return result


def player_rating_inputs(ratings):
    """{player index: model rating inputs}: own rating first, then the other player's."""
    return {player: rating_inputs(rating, next((other for key, other in ratings.items() if key != player), None))
            for player, rating in ratings.items()}


# The APM input: hidden for this share of player-games (so the model also plays without it) and for games with
# too few commands to have a pace.
APM_BLANK, APM_SALT, APM_MIN_COMMANDS = .15, 'apm-blank-v1', 50
THINNING_SALT = 'noop-thinning-v1'
# The pace target (network='paced', user 26 Nov): the delay from each order to the player's next one, capped like
# AlphaStar's delay head (~6 s; longer gaps count as "at least the cap").
DELAY_CAP = 360


def episode_apm(episode):
    """A player's retained commands per minute over the episode, or None below APM_MIN_COMMANDS."""
    if episode['commands'] < APM_MIN_COMMANDS or episode['ticks'] <= 0:
        return None
    return episode['commands']*3600/episode['ticks']


def apm_blanked(match_key, player):
    """Deterministic per player-game: APM_BLANK of them train without the APM input."""
    digest = hashlib.sha256(f'{APM_SALT}|{match_key}|{player}'.encode()).digest()
    return int.from_bytes(digest[:8], 'little') < APM_BLANK*2**64


def delay_targets(rows, end_frame=None):
    """Set row['delay'] = (canonical ticks to the player's next order, observed) on each order row; gaps over
    DELAY_CAP are (DELAY_CAP, False): at least the cap. A player's last order in the chunk has no next one here: it is
    censored at the chunk's end, (min(end_frame - frame, DELAY_CAP), False), since no order of theirs follows inside
    the chunk. end_frame is the chunk's last stored row (no-op rows included, before thinning).

    Fixed 20 Dec 2026: that order was (DELAY_CAP, False), "at least 6 s", where its true delay is mostly well under a
    second (chunks hold ~10 orders after no-op thinning): 9.5% of human order rows (true median 1.05 s) and 7% of RL
    rows, which fitted the constant order rate 31% (human) / 35% (RL) too slow; part of why play needed pace bias 0.85.
    Without end_frame (old callers) the cap stands in for it."""
    by_player = {}
    for row in rows:
        if row['target']['kind'] != 'wait':
            by_player.setdefault(row['player'], []).append(row)
    for group in by_player.values():
        group.sort(key=lambda row: row['frame'])
        for row, following in zip(group, group[1:]+[None]):
            if following is None:
                left = DELAY_CAP if end_frame is None else end_frame-row['frame']
                row['delay'] = (min(max(left, 0), DELAY_CAP), False)
                continue
            gap = following['frame']-row['frame']
            row['delay'] = (gap, True) if gap <= DELAY_CAP else (DELAY_CAP, False)


# Retail 1.04 stamps a unit's last-damage time when it is healed as well (ActiveBody::attemptHealing, kept for its
# CRCs), so its 'under attack' is mostly false: 6.4% of own units against 2.2% on Generals Online, half of them at full
# health (24 Dec 2026, 60 games each). Stored rows link units (entity_tracks), so health tells the two apart.
RETAIL_TICKS = 30
FULL_HEALTH = .9999


def repair_under_attack(rows):
    """Clear retail rows' false 'under attack' flags, in place: one player's rows of a chunk, in order.

    A flag stays while the unit is hurt and, as far as these rows show, was hit within UNDER_ATTACK_TICKS. A unit seen
    for half that long without losing health counts as healed, not hit."""
    seen, hit = {}, {}  # track -> (first frame, health) ; track -> frame its health last fell
    cleared = 0
    for row in rows:
        encoded, now = row['encoded'], row['frame']
        numeric, tracks = np.asarray(encoded['numeric']), encoded.get('entity_tracks')
        if row['source_ticks_per_second'] != RETAIL_TICKS or tracks is None or numeric.ndim != 2:
            continue
        clear = []
        for index in np.nonzero(numeric[:, OWN_COLUMN] > .5)[0].tolist():
            track, health = int(tracks[index]), float(numeric[index, HEALTH_COLUMN])
            first, before = seen.get(track, (now, health))
            if health < before-1e-4:
                hit[track] = now
            seen[track] = first, health
            if numeric[index, UNDER_ATTACK_COLUMN] > .5 and (
                    health >= FULL_HEALTH
                    or now-max(hit.get(track, first), first) >= (UNDER_ATTACK_TICKS if track in hit else UNDER_ATTACK_TICKS//2)):
                clear.append(index)
        if clear:
            numeric = numeric.copy()
            numeric[clear, UNDER_ATTACK_COLUMN] = 0
            encoded['numeric'] = numeric
            cleared += len(clear)
    return cleared


def thinned_rows(match_key, player, descriptor, share):
    """Which of a chunk's rows remain when each no-op row is kept with probability `share`, or None for all.

    A row's draw never changes, so a lower share keeps a subset, and it is independent of every row's
    content: a thinned constant-rate process is still constant-rate. Commands always remain."""
    if share >= 1:
        return None
    count = descriptor['rows']
    noops = np.unpackbits(np.frombuffer(bytes.fromhex(descriptor['noops']), dtype=np.uint8), count=count).astype(bool)
    digest = hashlib.sha256(f'{THINNING_SALT}|{match_key}|{player}|{descriptor["start"]}'.encode()).digest()
    return ~noops | (np.random.default_rng(int.from_bytes(digest[:8], 'little')).random(count) < share)


# Games' shared map data kept decoded (~0.5 MB each): sequence training reads one game per lane at a time.
SHARED_GAMES = 256
# Episodes whose own_state is kept from chunk to chunk: more than a reader's lanes.
OWN_EPISODES = 4096
# A decoded chunk's cost to the readers' caches: its stored arrays, plus Python's rows and labels around them.
DECODED_COST = 3
# windows() groups chunks before opening them: ~45 KB of arrays a row.
ROW_BYTES = 45_000


def training_entry(entry):
    """A prepared shard's entry as training uses it: the shard's index becomes each episode's rows per chunk.

    A full index is ~18 KB of JSON a game (every chunk's name and hash, the export's audit): for the 165,000 games of
    24 Dec 2026 a 3 GB manifest that took 7.7 GB in every reader process. What is left out follows from the counts
    (checked here) or is covered by the archive's hash, which a reader checks before its first read. Catalogue and
    ingestion manifests keep the full index: it is their proof."""
    index = entry['index']
    if hashlib.sha256(_json_bytes(index)).hexdigest() != entry['index_sha256']:
        raise ValueError('Event dataset index proof mismatch')
    episodes = []
    for episode in index['episodes']:
        kept = {name: episode.get(name) for name in ('player', 'slot', 'faction', 'commands', 'ticks', 'shared')}
        kept['rows'] = [chunk['rows'] for chunk in episode['chunks']]
        if any(chunk['noops'].strip('0') for chunk in episode['chunks']):
            kept['noops'] = [chunk['noops'] for chunk in episode['chunks']]
        if (index['shared'][episode['shared']]['member'] != shared_member(kept)
                or any(chunk[name] != value for number, chunk in enumerate(episode['chunks'])
                       for name, value in descriptor_of(kept, number).items())):
            raise ValueError('Event shard members are not where training looks for them')
        episodes.append(kept)
    return {**{name: value for name, value in entry.items() if name not in ('index', 'index_sha256')},
            'legality_key': index['legality_key'], 'episodes': episodes}


def _stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def shared_member(episode):
    return f"shared/{int(episode['shared']):04d}.bin"


def descriptor_of(episode, number):
    """Chunk `number` of a training entry's episode."""
    result = {'member': f"chunks/{int(episode['shared']):04d}/{number:06d}.bin", 'rows': episode['rows'][number]}
    if 'noops' in episode:
        result.update(start=sum(episode['rows'][:number]), noops=episode['noops'][number])
    return result


class EventDataset:
    def __init__(self, manifest, *, annotating=False):
        path = Path(manifest).resolve()
        self._open(path, json.loads(path.read_text()), annotating)
        self.digest = _digest(path)

    @classmethod
    def of_document(cls, path, document, *, annotating=False):
        """The dataset of a manifest already in memory; its shards are next to `path`."""
        dataset = cls.__new__(cls)
        dataset._open(Path(path).resolve(), document, annotating)
        dataset.digest = None
        return dataset

    def _open(self, path, document, annotating):
        self.path, self.document = path, document
        if (self.document.get('kind') != 'generals_event_dataset' or self.document.get('schema') != SCHEMA
                or self.document.get('complete') is False):
            raise ValueError('Unsupported event dataset')
        self.config = self.document['config']
        self.unbuyable = unbuyable_sciences(self.config)
        if self.config.get('architecture') != ARCHITECTURE:
            raise ValueError('Not an event policy dataset')
        # No-op rows kept per second of game time (subset_manifest --snapshot-rate), at most the stored rate.
        stored = self.config['snapshot_rate']
        self.snapshot_rate = self.document.get('snapshot_rate', stored)
        if not 0 < self.snapshot_rate <= stored:
            raise ValueError('A dataset can only thin its no-op rows')
        self.noop_share = self.snapshot_rate/stored
        if paced_network(self.config):  # Order rows only: no-op is never trained there.
            self.noop_share = 0.
        # Repeat-order cleaning (order_cleaning.py): chunk sizes come from the manifest's annotation, which
        # order_cleaning.py annotate writes (annotating=True is that pass: it reads without the counts).
        self.cleaning, self.annotating, self.cleaning_counts = order_cleaning.enabled(self.config), annotating, Counter()
        seen, keys = set(), set()
        self.entries = [training_entry(entry) if 'index' in entry else entry for entry in self.document['entries']]
        for entry in self.entries:
            match = entry['match_key']
            if match in seen or entry['split'] not in ('train', 'validation', 'test'):
                raise ValueError('Duplicate match or invalid whole-match split')
            seen.add(match); keys.add(entry['legality_key'])
        if len(keys) != 1:
            raise ValueError('Event dataset mixes feature identities')
        self.key = next(iter(keys))
        self.verified, self.shared = {}, OrderedDict()
        self._episodes, self._counts, self._chunks = {}, {}, OrderedDict()
        self.own_starts = OrderedDict()  # own_views: (entry, episode) -> {chunk: what was under way at its start}

    def shard_path(self, entry):
        path = (self.path.parent / entry['path']).resolve()
        if self.path.parent not in path.parents:
            raise ValueError('Event shard path escapes dataset directory')
        return path

    def matches(self, split):
        """The entries of a split, in index order. 'probe': a fixed random choice of training matches, as many as the
        validation split has. Scored the same way, they show what the network has memorised (train_events --probe)."""
        if split == 'probe':
            def draw(source):
                return hashlib.sha256(('probe|'+self.entries[source]['match_key']).encode()).digest()
            return sorted(sorted(self.matches('train'), key=draw)[:len(self.matches('validation'))])
        return [source for source, entry in enumerate(self.entries) if entry['split'] == split]

    def chunks(self, split):
        for source in self.matches(split):
            entry = self.entries[source]
            # Players below the selection's rating floor (run_prepared_training.selection, 17 Nov 2026): the floor is
            # per player, so a weaker China player in a China-vs-China match is not supervised.
            excluded = set(entry.get('excluded_players', ()))
            for episode in entry['episodes']:
                if str(episode['player']) in excluded:
                    continue
                for number in range(len(episode['rows'])):
                    yield source, episode['shared'], descriptor_of(episode, number)

    def episode(self, source, shared):
        return next(item for item in self.entries[source]['episodes'] if item['shared'] == shared)

    def kept_rows(self, reference):
        """thinned_rows of one chunk reference; None when the chunk has no no-op rows to thin."""
        source, shared, descriptor = reference
        if 'noops' not in descriptor:
            return None
        return thinned_rows(self.entries[source]['match_key'], self.episode(source, shared)['player'], descriptor,
                            self.noop_share)

    def chunk_sizes(self, source, episode):
        """Rows read() returns for each chunk of an episode, known before decoding any."""
        if 'own_rows' in episode:
            return [len(kept) for kept in episode['own_rows']]
        if self.cleaning:
            if self.document.get('order_cleaning') != order_cleaning.VERSION:
                raise ValueError(f'Order cleaning needs a manifest annotated with {order_cleaning.VERSION} '
                                 '(python scripts/order_cleaning.py annotate MANIFEST)')
            return episode['cleaned_rows']
        if 'noops' not in episode:
            return episode['rows']
        kept = (self.kept_rows((source, episode['shared'], descriptor_of(episode, number)))
                for number in range(len(episode['rows'])))
        return [rows if mask is None else int(mask.sum()) for rows, mask in zip(episode['rows'], kept)]

    def read(self, reference, cleaning_counts=None, raw=False):
        """raw: without order cleaning (the annotation pass cleans whole episodes itself)."""
        return self._read(reference, cleaning_counts, raw)[0]

    def _read(self, reference, cleaning_counts=None, raw=False):
        """(rows, bytes of the chunk's stored arrays)."""
        source, shared, descriptor = reference
        entry, episode = self.entries[source], self.episode(source, shared)
        if source not in self.verified:
            path = self.shard_path(entry)
            stamp = _stamp(path)
            if _digest(path) != entry['archive_sha256']:
                raise ValueError('Event shard integrity mismatch')
            self.verified[source] = path, stamp
        path, stamp = self.verified[source]
        if _stamp(path) != stamp:
            raise ValueError('Event shard changed while training')

        # The archive's hash covers every member; reading one checks its own CRC as well.
        identity = source, shared
        if identity not in self.shared:
            places = member_table(path)
            columns, meta = read_columns(read_member(path, places[shared_member(episode)]))
            common = {name: column.at(0) for name, column in columns.items()}
            common.update(meta[0])
            self.shared[identity] = common, places
            # Immutable map working sets, one per game a sequence lane may be reading.
            while len(self.shared) > SHARED_GAMES:
                self.shared.popitem(last=False)
        self.shared.move_to_end(identity)
        common, places = self.shared[identity]
        stored = read_member(path, places[descriptor['member']])
        if self.annotating:
            decode_columns(stored)  # Checks every column, once per chunk of the dataset.
        columns, metadata = read_columns(stored)
        if len(metadata) != descriptor['rows']:
            raise ValueError('Event column row count mismatch')
        rows = chunk_rows(columns, metadata, common, self.key)
        repair_under_attack(rows)
        for row in rows:
            drop_unbuyable(row['encoded'], self.unbuyable)
        if self.config.get('own_state'):  # Before thinning and cleaning: an order dropped from training was still given.
            self.own_views(reference, rows)
        end_frame = max((row['frame'] for row in rows), default=None)  # the chunk's span, before no-op thinning
        kept = self.kept_rows(reference)
        if kept is not None:
            rows = [row for row, keep in zip(rows, kept.tolist()) if keep]
        if self.cleaning and not raw:
            drops = {index: rule for index, rule in episode.get('cleaned_drops', {}).get(descriptor['member'], ())}
            rows = order_cleaning.clean(rows, self.config, self.cleaning_counts if cleaning_counts is None else cleaning_counts,
                                        drops)
            if not self.annotating and len(rows) != episode['cleaned_rows'][int(Path(descriptor['member']).stem)]:
                raise ValueError('Order cleaning disagrees with the manifest annotation')
        # After thinning (it drops no-op rows only) and cleaning: the delay runs to the next kept order.
        if paced_network(self.config):
            delay_targets(rows, end_frame)
            if 'drawn_waits' in entry:
                # RL games (28 Dec 2026): the wait the policy drew after each order (delays.json: [frame, bin,
                # probability]) is what it chose; the time to its next order also holds the looks' rounding and caps.
                drawn = {int(player): {int(wait[0]): int(wait[1]) for wait in waits}
                         for player, waits in entry['drawn_waits'].items()}
                for row in rows:
                    row.pop('delay', None)
                    if row['target']['kind'] != 'wait' and row['frame'] in drawn.get(row['player'], ()):
                        row['drawn_wait'] = drawn[row['player']][row['frame']]
        if 'own_rows' in episode and not raw:  # own_state.annotate: only the looks that say something to the new weights
            rows = [rows[index] for index in episode['own_rows'][int(Path(descriptor['member']).stem)]]
        # The acting player's own pace: the true value for reporting, the input unless blanked.
        pace = episode_apm(episode)
        shown = None if pace is None or apm_blanked(entry['match_key'], episode['player']) else pace
        if 'apm_input' in entry:
            # Self-play (RL) games: the APM input the policy was given in play, not its measured pace (6 Dec 2026).
            # By player when the armies' inputs differ (28 Dec 2026: all twelve, each side its own).
            shown = entry['apm_input']
            if isinstance(shown, dict):
                shown = shown[str(episode['player'])]
        # Not stored in the shard: run_prepared_training.selection adds both players' identities from the
        # replay; a row's enemy is the one that is not its own (mixed vanilla/Tank/Nuke matches, 13 Nov 2026).
        identities = [tuple(i) for i in (entry.get('faction_identities') or ())]
        # Pre-match ratings by player index (None: unrated), set by run_prepared_training.selection
        # like enemy_identity; each row is one player's view.
        inputs = player_rating_inputs(entry.get('ratings', {}))
        for row in rows:
            own = tuple(row['encoded']['player_identity'])
            row['encoded']['enemy_identity'] = (identities[1] if own == identities[0] else identities[0])                 if len(identities) == 2 and own in identities else (0, 0)
            row['encoded']['ratings'] = inputs.get(str(row['player']), UNRATED)
            row['apm'], row['encoded']['apm'] = pace, apm_inputs(shown)
            # The acting player's pre-match rating (estimated or not), for reporting only (train_events by_rating).
            rating = entry.get('ratings', {}).get(str(row['player']))
            row['rating'] = rating['rating'] if isinstance(rating, dict) else rating
            # Reporting only: names the match of an extreme-loss decision (train_events outliers).
            row['match_key'] = entry['match_key']
        return rows, len(stored)

    def own_views(self, reference, rows):
        """own_state's inputs on a chunk's stored rows. What the player had under way at a chunk's start is kept per episode as chunks
        are read in order; a chunk met without it has the episode's earlier ones read first."""
        from own_state import OwnState, map_side
        source, shared, descriptor = reference
        chunk = int(Path(descriptor['member']).stem)
        starts = self.own_starts.setdefault((source, shared), {0: None})
        self.own_starts.move_to_end((source, shared))
        while len(self.own_starts) > OWN_EPISODES:
            self.own_starts.popitem(last=False)
        state = OwnState(self.config)

        def play(rows, look):
            for row in rows:
                seconds, tracks = row['frame']/60, row['encoded']['entity_tracks']
                view = state.view(row['encoded'], tracks, seconds, map_side(self.config))
                if look:
                    row['encoded']['own_state'] = view
                state.order(row['target'], tracks, seconds)
        known = max(number for number in starts if number <= chunk)
        if starts[known] is not None:
            state.restore(starts[known])
        path, episode = self.verified[source][0], self.episode(source, shared)
        common, places = self.shared[(source, shared)]
        for number in range(known, chunk):
            play(chunk_rows(*read_columns(read_member(path, places[descriptor_of(episode, number)['member']])), common, self.key), False)
            starts[number+1] = state.state()
        play(rows, True)
        starts[chunk+1] = state.state()

    def windows(self, split, *, seed, epoch, buffer_bytes=64*1024*1024):
        """Shuffled chunk references grouped into byte-bounded windows.

        Windows are independent: each has its own deterministic RNG, so readers
        may decode different windows concurrently without changing any batch.
        """
        if buffer_bytes < 1:
            raise ValueError('Positive shuffle-buffer budget required')
        chunks = list(self.chunks(split))
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(chunks))
        windows, current, size = [], [], 0
        for ordinal in order:
            reference = chunks[int(ordinal)]
            estimate = reference[2]['rows']*ROW_BYTES*DECODED_COST
            if current and size+estimate > buffer_bytes:
                windows.append(current); current, size = [], 0
            current.append(reference); size += estimate
        if current:
            windows.append(current)
        return windows

    def window_batches(self, references, *, seed, epoch, window, batch_size=256, start=0):
        """One window's batches, as (rows, position after this batch), from `start`."""
        if batch_size < 1:
            raise ValueError('Positive batch budget required')
        rows = []
        for reference in references:
            rows.extend(self.read(reference))
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, window, 1]))
        # No entity-count sort (20 Nov 2026): it made each update single-phase (all early or all
        # late game), worse the larger the batch. microbatches() groups by size within an update.
        rng.shuffle(rows)
        batches = [rows[first:first+batch_size] for first in range(0, len(rows), batch_size)]
        positions = rng.permutation(len(batches))
        for position in range(start, len(positions)):
            yield batches[int(positions[position])], position+1

    def batches(self, split, *, seed, epoch, batch_size=256, buffer_bytes=64*1024*1024,
                cursor=(0, 0)):
        """Shuffle chunks, then shuffle rows within a byte-bounded window.

        Cursor is (window, batch). Rebuilding it needs neither earlier decoded
        data nor neural state. All windows use their own deterministic RNG.
        """
        if batch_size < 1 or buffer_bytes < 1:
            raise ValueError('Positive batch and shuffle-buffer budgets required')
        windows = self.windows(split, seed=seed, epoch=epoch, buffer_bytes=buffer_bytes)
        for window in range(cursor[0], len(windows)):
            start = cursor[1] if window == cursor[0] else 0
            for rows, position in self.window_batches(windows[window], seed=seed, epoch=epoch, window=window,
                                                      batch_size=batch_size, start=start):
                yield rows, (window, position)

    # Sequence training (notes/plan.md Â§2): lanes of consecutive decisions, one episode at a time.

    def episodes(self, split):
        """The split's training units in index order: ((entry, the episode's place in it), rows).

        An episode is one supervised player's decisions in one match; below-floor players'
        episodes stay skipped, as in chunks()."""
        cached = self._episodes.get(split)
        if cached is None:
            cached, counts = [], []
            for source in self.matches(split):
                entry = self.entries[source]
                excluded = set(entry.get('excluded_players', ()))
                for place, episode in enumerate(entry['episodes']):
                    if str(episode['player']) in excluded:
                        continue
                    sizes = self.chunk_sizes(source, episode)
                    if sum(sizes):
                        cached.append(((source, place), sum(sizes)))
                        counts.append(sizes)
            self._episodes[split], self._counts[split] = cached, counts
        return cached

    def lane_schedule(self, split, *, seed, epoch, lanes, steps, shuffle=True):
        """Every update of an epoch as int arrays (lanes, steps): (episode or -1 for no row, row
        within the episode, reset = an episode's first decision).

        Each lane plays one episode from its first decision to its last, then takes the next
        episode of a seeded permutation (index order with shuffle=False), so an update holds
        `lanes` different games at different phases. Lanes drain at the epoch's end. Without shuffle
        (validation) the last updates are partly empty; a training epoch ends at its last full update:
        the drain's updates (down to one game's 64 rows, at the full learning rate) collapsed the
        22 Nov 2026 run to always waiting. A pure function of the index: a cursor is an update number."""
        if lanes < 1 or steps < 1:
            raise ValueError('Positive lane and step counts required')
        episodes = self.episodes(split)
        order = (np.random.default_rng(np.random.SeedSequence([seed, epoch, 2])).permutation(len(episodes))
                 if shuffle else np.arange(len(episodes)))
        queue = iter(order.tolist())
        current = [None]*lanes
        first = True
        while True:
            episode = np.full((lanes, steps), -1, dtype=np.int64)
            row, reset = np.zeros((lanes, steps), dtype=np.int64), np.zeros((lanes, steps), dtype=bool)
            for lane in range(lanes):
                step = 0
                while step < steps:
                    if current[lane] is None:
                        following = next(queue, None)
                        if following is None:
                            break
                        current[lane] = (following, 0)
                    number, start = current[lane]
                    take = min(steps-step, episodes[number][1]-start)
                    episode[lane, step:step+take] = number
                    row[lane, step:step+take] = np.arange(start, start+take)
                    reset[lane, step] = start == 0
                    step += take
                    current[lane] = None if start+take == episodes[number][1] else (number, start+take)
            # A dataset too small for one full update still gets one.
            if (episode < 0).all() or (shuffle and not first and (episode < 0).any()):
                return
            first = False
            yield episode, row, reset

    def episode_rows(self, split, number, start, stop, cache_bytes=256*1024*1024):
        """Rows [start, stop) of one episode, in game order.

        Decoded chunks stay in a least-recently-used cache of about cache_bytes (DECODED_COST times their
        stored size each), so a lane reading its episode across updates decodes each chunk once."""
        (source, place), _ = self.episodes(split)[number]
        episode = self.entries[source]['episodes'][place]
        rows, offset = [], 0
        for chunk, count in enumerate(self._counts[split][number]):
            if offset >= stop:
                break
            if offset+count > start:
                key = source, place, chunk
                cached = self._chunks.get(key)
                if cached is None:
                    values, stored = self._read((source, episode['shared'], descriptor_of(episode, chunk)))
                    cached = self._chunks[key] = (values, stored*DECODED_COST)
                    while len(self._chunks) > 1 and sum(item[1] for item in self._chunks.values()) > cache_bytes:
                        self._chunks.popitem(last=False)
                self._chunks.move_to_end(key)
                rows.extend(cached[0][max(0, start-offset):stop-offset])
            offset += count
        return rows

    def lane_rows(self, split, schedule, lanes, cache_bytes=256*1024*1024):
        """One update's rows of the given lanes, each a shallow copy with its 'lane' and 'step'."""
        episode, row, _ = schedule
        result = []
        for lane in lanes:
            numbers = episode[lane]
            step = 0
            while step < len(numbers) and numbers[step] >= 0:
                end = step
                while end < len(numbers) and numbers[end] == numbers[step]:
                    end += 1
                values = self.episode_rows(split, int(numbers[step]), int(row[lane, step]), int(row[lane, end-1])+1,
                                           cache_bytes)
                if len(values) != end-step:
                    raise ValueError('Episode rows do not match the shard index')
                result.extend({**value, 'lane': lane, 'step': position} for position, value in enumerate(values, start=step))
                step = end
        return result
