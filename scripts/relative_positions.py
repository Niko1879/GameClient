"""Relative positions (TODO #4, user 20 Dec 2026): the model sees where things are relative to references and how far
apart they are by ground, never map coordinates.

Model-only, read time: config 'positions' = 'relative' (default_config) or 'absolute' (absent: checkpoints from
before 20 Dec). The shards are the same for both. They keep absolute positions for indexing, scattering and
executing clicks, plus each row's `references` (own start, enemy start, known; canonical, normalised by the map
bounds like the entity columns) and `ground_key` (the map's ground-distance table, ground_distance.py).

What changes for the model, as relative_view replaces them:
- entity x, y (numeric columns 0-1): the offset from the own start.
- the 16 position bits (derived inputs) become POSITION_FEATURES columns: offset and ground distance to the own start
  and to the enemy start (with a known flag), the distance to the map edge, and sines and cosines of the own-start
  offset at several wavelengths. Landmarks (supply, tech buildings)
  are not columns: units relate to every one they have seen through attention with the distance bias (user, 20 Dec:
  per-landmark columns excessive, "nearest" arbitrary), and the static map shows them all.
- rally points (extra columns 3-4): the offset from the entity that holds the rally.
- task destinations (task_numeric point x, y): the offset from the own start, at most GROUND_FAR. The offset from the unit to its
  destination, and to each linked unit (task_relation_features), stored in map fractions with a squared length, become
  world units with the plain distance (user, 21 Dec 2026: squaring shrank short distances to nothing).
- effect and cue positions (effect columns 0-1): the offset from the own start.
- map static channels 3-4 (x, y): each cell's offset from the own start. Appended (static): the enemy start's offset
  and known flag, and each cell's ground distance to the own and the enemy start. Then (dynamic) the ground distance
  to the nearest idle own builder (where a dozer could build soon, user 20 Dec).
- entity attention: each pair's ground and straight-line distance buckets, a learned per-head bias (pair_buckets).
Offsets and distances are world units / RELATIVE_SCALE, the same scale on every map; no ground path is GROUND_FAR. The map
planes' ground distances are divided by MAP_DISTANCE_SCALE as well.
"""
from __future__ import annotations

import functools

import numpy as np

import ground_distance

# 1000, not 4000 (user, 21 Dec 2026): 100 units reads .1, so near things separate; a map's far side reads ~4.
RELATIVE_SCALE = 1000.
GROUND_FAR = 8.  # 8,000 units: beyond any ordinary path
# The ground-distance map planes alone are divided by this too (user, 24 Dec 2026). The map encoder sums its planes in one
# layer without normalisation, the others hold about 1 or less, and at the entities' scale these three made 91% of that
# layer in a new model (38% now). v16's training moved its plane weights by only 0.4-3.6x: not enough to undo it.
MAP_DISTANCE_SCALE = 4.
# Own start x, y; enemy start x, y; enemy start known.
REFERENCES = 5
# Appended static map channels: enemy start dx, dy, known; ground distance to the own start, to the enemy start.
RELATIVE_STATIC_CHANNELS = 5
# Plus the dynamic nearest-idle-builder ground distance.
RELATIVE_MAP_CHANNELS = RELATIVE_STATIC_CHANNELS+1
# Attention bias buckets (world units): distance below each edge; ground also has 'no path' (the last bucket).
DISTANCE_EDGES = np.asarray([25, 50, 100, 150, 200, 300, 400, 550, 750, 1000, 1300, 1700, 2200, 2900, 3800], dtype=float)
LINE_BUCKETS = len(DISTANCE_EDGES)+1
GROUND_BUCKETS = LINE_BUCKETS+1
# Sine and cosine of the offset from the own start at these wavelengths (world units), per axis: the old bits' coarse
# to fine views, smooth and free of map coordinates (user, 21 Dec 2026). v16 used its fine bits, mostly to pick units
# (notes/feature-review.md).
WAVELENGTHS = 100.*2.**np.arange(7)
# Entity columns in place of the position bits: own start dx, dy, ground; enemy start dx, dy, ground; known; edge; then
# the waves: sin x, sin y, cos x, cos y, each over WAVELENGTHS.
POSITION_FEATURES = 8+4*len(WAVELENGTHS)
# Static map column x (generals_policy.Encoder._static_map: x 3, y 4).
_X = 3
# extra_numeric: container, occupancy, has rally, rally x, rally y, ...
_HAS_RALLY = 2


def relative(config):
    mode = config.get('positions', 'absolute')
    if mode not in ('absolute', 'relative'):
        raise ValueError("positions must be 'absolute' or 'relative'")
    return mode == 'relative'


def references(home, enemy, low, span, rotated):
    """A row's references from native own/enemy start positions (enemy None when unknown)."""
    def canonical(point):
        xy = (np.asarray(point[:2], dtype=float)-low)/span
        return 1-xy if rotated else xy
    own = canonical(home) if home is not None else np.zeros(2)
    if enemy is None:
        return np.asarray([*own, 0., 0., 0.])
    return np.asarray([*own, *canonical(enemy), 1.])


def enemy_start(terrain, home):
    """The other start on a two-start map (public: the lobby shows the starts); None otherwise or without starts."""
    starts = terrain.get('start_positions') or []
    if home is None or len(starts) != 2:
        return None
    home = np.asarray(home[:2], dtype=float)
    return max(starts, key=lambda s: float(((np.asarray(s[:2], dtype=float)-home)**2).sum()))


def _row_references(encoded):
    refs = encoded.get('references')
    if refs is None:
        raise ValueError("positions 'relative' needs rows exported with references (re-export)")
    return np.asarray(refs, dtype=np.float64)


@functools.lru_cache(maxsize=8)
def _per_step(step):
    """(distance, attention bucket) of every step count a table can hold, at step world units each."""
    steps = np.arange(ground_distance.UNREACHABLE+1)
    distance, bucket = steps*step/RELATIVE_SCALE, np.searchsorted(DISTANCE_EDGES, steps*step, side='right').astype(np.uint8)
    distance[ground_distance.UNREACHABLE], bucket[ground_distance.UNREACHABLE] = GROUND_FAR, GROUND_BUCKETS-1
    return distance, bucket


class _Ground:
    """A row's ground distances: canonical coarse cells in, world units / RELATIVE_SCALE out (GROUND_FAR: no path)."""
    def __init__(self, encoded):
        from generals_policy import MAP_POOL
        self.table, step, self.side = ground_distance.table(encoded.get('ground_key', np.zeros(ground_distance.KEY_BYTES)))
        self.distance, self.bucket = _per_step(step)
        self.rotated = bool(encoded['rotated'])
        # The table is on the network's map grid: the stored grid pooled MAP_POOL-fold.
        if self.side*MAP_POOL != int(round(len(encoded['map_static'])**.5)):
            raise ValueError('Ground-distance table grid differs from the policy map')

    def native(self, cells):
        return ground_distance.native_cells(cells, self.rotated, self.side)

    def cells(self, xy):
        return ground_distance.coarse_cells(xy, self.side)

    def between(self, cells, cell):
        """The distance from each canonical cell to one, read from the one's row (tables are symmetric): a column's
        entries lie 8 KB apart."""
        return self.distance[self.table[int(self.native(cell))][self.native(cells)]]

    def plane(self, sources):
        """Every canonical cell's distance to the nearest of some canonical cells, in canonical cell order."""
        steps = self.table[self.native(sources)].min(axis=0)
        return self.distance[steps[::-1] if self.rotated else steps]

    def buckets(self, cells):
        """The attention bucket of every pair of canonical cells."""
        native = self.native(cells)
        return self.bucket[self.table[native[:, None], native]]


def _entity_cells(encoded, count, side):
    from generals_policy import MAP_POOL, coarse_pixels
    return coarse_pixels(np.asarray(encoded['cells'])[:count], side*MAP_POOL)


def _offset(xy, point, span):
    return (np.asarray(point)[None]-xy)*span/RELATIVE_SCALE


def _delta(values, span):
    """(..., 3) stored dx, dy (map fractions) and squared length as dx, dy and distance in world units / RELATIVE_SCALE."""
    offset = np.asarray(values, dtype=np.float64)[..., :2]*span/RELATIVE_SCALE
    return np.concatenate([offset, np.hypot(offset[..., :1], offset[..., 1:])], axis=-1)


def waves(offset):
    """(n, 2) world-unit offsets as (n, 4*len(WAVELENGTHS)): sin x, sin y, cos x, cos y, each over WAVELENGTHS."""
    phase = (np.asarray(offset, dtype=np.float64)[..., None]*(2*np.pi/WAVELENGTHS)).reshape(len(offset), -1)
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1)


def position_features(xy, cells, refs, span, ground):
    """(n, POSITION_FEATURES): the relative block that replaces the position bits."""
    xy = np.asarray(xy, dtype=np.float64)
    known = refs[4]
    own_cell, enemy_cell = ground.cells(refs[:4].reshape(2, 2))
    own = np.concatenate([_offset(xy, refs[:2], span), ground.between(cells, own_cell)[:, None]], axis=1)
    enemy = np.concatenate([_offset(xy, refs[2:4], span), ground.between(cells, enemy_cell)[:, None]], axis=1)*known
    edge = (np.minimum(xy, 1-xy).clip(0)*span).min(axis=1, keepdims=True)/RELATIVE_SCALE
    return np.concatenate([own, enemy, np.full((len(xy), 1), known), edge, waves((xy-refs[:2])*span)], axis=1)


def _count(encoded):
    return encoded['entity_count'] if 'entity_count' in encoded else len(encoded['entities'])


def relative_view(config, encoded):
    """The model inputs that relative positions replace, as new arrays (the row itself is unchanged):
    numeric, extra_numeric, task_numeric, task_relation_features, effect_numeric and position (the derived position
    columns)."""
    from unit_tasks import STATUS, TASKS
    refs, span = _row_references(encoded), np.asarray(encoded['span'], dtype=np.float64)
    ground = _Ground(encoded)
    count = _count(encoded)
    numeric = np.array(encoded['numeric'], dtype=np.float64)
    xy = numeric[:count, :2].copy()
    position = np.zeros((len(numeric), POSITION_FEATURES))
    if count:
        numeric[:count, :2] = (xy-refs[:2])*span/RELATIVE_SCALE
        position[:count] = position_features(xy, _entity_cells(encoded, count, ground.side), refs, span, ground)
    extra = np.array(encoded['extra_numeric'], dtype=np.float64)
    if count:
        rally = extra[:count, _HAS_RALLY] > .5
        extra[:count, _HAS_RALLY+1:_HAS_RALLY+3] = np.where(
            rally[:, None], (extra[:count, _HAS_RALLY+1:_HAS_RALLY+3]-xy)*span/RELATIVE_SCALE, 0.)
    task = np.array(encoded['task_numeric'], dtype=np.float64)
    if task.size:
        # unit_tasks rows: task one-hot, 1, disabled, has destination, point x, point y, delta x, delta y, ...
        flag, point = len(TASKS)+2, len(TASKS)+3
        has = task[:, flag] > .5
        task[:, point:point+2] = np.where(has[:, None], (task[:, point:point+2]-refs[:2])*span/RELATIVE_SCALE, 0.)
        task[:, point+2:point+5] = _delta(task[:, point+2:point+5], span)
        # Bombers and cargo planes come from and leave for points up to 39 map widths outside it (24 Dec 2026).
        task[:, point:point+5] = task[:, point:point+5].clip(-GROUND_FAR, GROUND_FAR)
    # Per relation: the status one-hot, then delta x, delta y, squared length (all zero without a link).
    relations = np.array(encoded['task_relation_features'], dtype=np.float64)
    relations[..., len(STATUS):] = _delta(relations[..., len(STATUS):], span)
    effects = np.array(encoded['effect_numeric'], dtype=np.float64)
    if effects.size:
        placed = effects[:, 3] > 0
        effects[:, :2] = np.where(placed[:, None], (effects[:, :2]-refs[:2])*span/RELATIVE_SCALE, 0.)
    return {'numeric': numeric, 'extra_numeric': extra, 'task_numeric': task,
            'task_relation_features': relations, 'effect_numeric': effects, 'position': position}


def static_key(encoded):
    """The values relative_static reads besides the stored map: one key per game and player."""
    return (_row_references(encoded).tobytes(), np.asarray(encoded['span'], dtype=np.float64).tobytes(),
            np.asarray(encoded.get('ground_key', ()), dtype=np.uint8).tobytes(), bool(encoded['rotated']))


def relative_static(encoded):
    """map_static with x, y replaced by each cell's offset from the own start, and appended the enemy start's offset
    and known flag and the ground distances to both starts: (cells, STATIC_MAP_CHANNELS+RELATIVE_STATIC_CHANNELS).
    The same for every row of a player's game: training_preparation.static_planes keeps it."""
    refs, span = _row_references(encoded), np.asarray(encoded['span'], dtype=np.float64)
    ground = _Ground(encoded)
    base = np.asarray(encoded['map_static'], dtype=np.float64)
    side = int(round(len(base)**.5))
    centres = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)+.5)/side
    out = np.concatenate([base, np.zeros((len(base), RELATIVE_STATIC_CHANNELS))], axis=1)
    out[:, _X:_X+2] = (centres-refs[:2])*span/RELATIVE_SCALE
    out[:, -5:-3] = (centres-refs[2:4])*span/RELATIVE_SCALE*refs[4]
    out[:, -3] = refs[4]
    # The coarse table spread over the stored grid: each stored cell takes its coarse cell's distance.
    coarse = ground.cells(centres)
    out[:, -2] = ground.plane(ground.cells(refs[None, :2]))[coarse]/MAP_DISTANCE_SCALE
    out[:, -1] = ground.plane(ground.cells(refs[None, 2:4]))[coarse]/MAP_DISTANCE_SCALE*refs[4]
    return out


_BUILDERS = {}


def builder_types(config):
    """Bool per config type: its command menu places buildings (dozers and workers)."""
    menus = config['menus']
    hit = _BUILDERS.get(id(menus))
    if hit is None or hit[0] is not menus:
        if len(_BUILDERS) >= 64:
            _BUILDERS.clear()
        hit = _BUILDERS[id(menus)] = (menus, np.asarray([bool(menus.get(name+'|build')) for name in config['types']]))
    return hit[1]


def idle_builder_plane(config, encoded, side):
    """(side*side,): ground distance from each cell of the coarse grid to the nearest idle own builder, whether or not
    it can afford a building now (user, 21 Dec 2026: the plane went blank while saving up); no path's value
    everywhere without one."""
    from unit_tasks import TASKS
    count = _count(encoded)
    builders = np.asarray(encoded['own'], dtype=bool)[:count] & builder_types(config)[np.asarray(encoded['types'])[:count]]
    task = np.asarray(encoded['task_numeric'])
    idle = builders & (task[:count, TASKS.index('idle')] > .5)
    if not idle.any():
        return np.full(side*side, GROUND_FAR/MAP_DISTANCE_SCALE)
    ground = _Ground(encoded)
    if side != ground.side:
        raise ValueError('Idle-builder plane is on the ground-distance grid')
    return np.minimum(ground.plane(_entity_cells(encoded, count, side)[idle]), GROUND_FAR)/MAP_DISTANCE_SCALE


# The straight-line bucket of every whole distance up to the last edge. The edges are whole numbers, so a distance has
# the bucket of its whole part: a lookup, several times faster than searching the edges for every pair.
LINE_BUCKET = np.searchsorted(DISTANCE_EDGES, np.arange(int(DISTANCE_EDGES[-1])+1), side='right').astype(np.uint8)


def pair_buckets(encoded, width=None):
    """(ground, line): (width, width) uint8 distance buckets between every two entity rows, for the attention bias.
    Ground: DISTANCE_EDGES buckets, GROUND_BUCKETS-1 for no path; line: straight-line buckets. Rows past the real
    entities (padding) are 0; attention masks them."""
    count = _count(encoded)
    width = len(encoded['numeric']) if width is None else width
    ground_buckets = np.zeros((width, width), dtype=np.uint8)
    line_buckets = np.zeros((width, width), dtype=np.uint8)
    if not count:
        return ground_buckets, line_buckets
    ground = _Ground(encoded)
    ground_buckets[:count, :count] = ground.buckets(_entity_cells(encoded, count, ground.side))
    x, y = np.asarray(encoded['numeric'], dtype=np.float64)[:count, :2].T*np.asarray(encoded['span'], dtype=np.float64)[:, None]
    dx, dy = x[:, None]-x, y[:, None]-y
    line = np.sqrt(dx*dx+dy*dy)
    line_buckets[:count, :count] = LINE_BUCKET[np.minimum(line, DISTANCE_EDGES[-1]).astype(np.int64)]
    return ground_buckets, line_buckets
