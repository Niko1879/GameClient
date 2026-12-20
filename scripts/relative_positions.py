"""Relative positions (TODO #4, user 20 Dec 2026): the model sees where things are relative to references and how far
apart they are by ground, never map coordinates.

Model-only, read time: config 'positions' = 'relative' (default_config) or 'absolute' (absent: checkpoints from
before 20 Dec). The shards are the same for both. They keep absolute positions for indexing, scattering and
executing clicks, plus each row's `references` (own start, enemy start, known; canonical, normalised by the map
bounds like the entity columns) and `ground_key` (the map's ground-distance table, ground_distance.py).

What changes for the model, as relative_view replaces them:
- entity x, y (numeric columns 0-1): the offset from the own start.
- the 16 position bits (derived inputs): offset and ground distance to the own start, the enemy start (with a known
  flag), the nearest supply cluster and the nearest oil derrick (each with an exists flag), and the distance to the
  map edge.
- rally points (extra columns 3-4): the offset from the entity that holds the rally.
- task destinations (task_numeric point x, y): the offset from the own start (the per-unit deltas were relative
  already).
- effect and cue positions (effect columns 0-1): the offset from the own start.
- map static channels 3-4 (x, y): each cell's offset from the own start. Appended (static): the enemy start's offset
  and known flag, and each cell's ground distance to the own and the enemy start. Then (dynamic) the ground distance
  to the nearest idle own builder (where a dozer could build soon, user 20 Dec).
- entity attention: each pair's ground and straight-line distance buckets, a learned per-head bias (pair_buckets).
Offsets and distances are world units / RELATIVE_SCALE, the same scale on every map; no ground path is GROUND_FAR.
"""
from __future__ import annotations

import numpy as np

import ground_distance

RELATIVE_SCALE = 4000.
GROUND_FAR = 2.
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
# Supply objects within this many world units form one source (generals_policy.SUPPLY_SOURCE_RADIUS).
SUPPLY_RADIUS = 200.
# Static map columns (generals_policy.Encoder._static_map): supply 2, x 3, y 4, oil derricks 5.
_SUPPLY, _X, _DERRICK = 2, 3, 5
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


class _Ground:
    """A row's ground distances: canonical coarse cells in, world units / RELATIVE_SCALE out (GROUND_FAR: no path)."""
    def __init__(self, encoded):
        from generals_policy import MAP_POOL
        self.table, self.step, self.side = ground_distance.table(encoded.get('ground_key', np.zeros(ground_distance.KEY_BYTES)))
        self.rotated = bool(encoded['rotated'])
        # The table is on the network's map grid: the stored grid pooled MAP_POOL-fold.
        if self.side*MAP_POOL != int(round(len(encoded['map_static'])**.5)):
            raise ValueError('Ground-distance table grid differs from the policy map')

    def native(self, cells):
        return ground_distance.native_cells(cells, self.rotated, self.side)

    def cells(self, xy):
        return ground_distance.coarse_cells(xy, self.side)

    def scale(self, steps):
        steps = np.asarray(steps)
        return np.where(steps == ground_distance.UNREACHABLE, GROUND_FAR, steps*self.step/RELATIVE_SCALE)

    def between(self, a, b):
        """Elementwise distance between canonical cells a and b."""
        return self.scale(self.table[self.native(a), self.native(b)])

    def plane(self, source):
        """Every canonical cell's distance from one canonical cell, in canonical cell order."""
        row = np.asarray(self.table[int(self.native([source])[0])])
        return self.scale(row[::-1] if self.rotated else row)


def _entity_cells(encoded, count, side):
    from generals_policy import MAP_POOL, coarse_pixels
    return coarse_pixels(np.asarray(encoded['cells'])[:count], side*MAP_POOL)


_LANDMARKS = {}


def _landmarks(static, span):
    """(supply cluster centres, oil derricks) as normalised points, from a static map's channels; cached per array."""
    key = id(static)
    hit = _LANDMARKS.get(key)
    if hit is not None and hit[0] is static:
        return hit[1]
    if len(_LANDMARKS) >= 64:
        _LANDMARKS.clear()
    static = np.asarray(static)
    side = int(round(len(static)**.5))
    def cells(column):
        index = np.flatnonzero(static[:, column] > 0)
        return np.stack([index % side, index//side], axis=1).astype(float)/side+.5/side, index
    points, index = cells(_SUPPLY)
    centres = np.zeros((0, 2))
    if len(points):
        weights = np.expm1(static[index, _SUPPLY]*4)
        world = points*span
        labels = np.arange(len(points))
        def root(i):
            while labels[i] != i:
                labels[i] = labels[labels[i]]
                i = labels[i]
            return i
        for i in range(len(points)):
            near = np.flatnonzero(((world[i+1:]-world[i])**2).sum(axis=1) <= SUPPLY_RADIUS**2)+i+1
            for j in near:
                labels[root(j)] = root(i)
        roots = np.asarray([root(i) for i in range(len(points))])
        centres = np.asarray([(points[roots == r]*weights[roots == r, None]).sum(axis=0)/weights[roots == r].sum()
                              for r in np.unique(roots)])
    result = (centres, cells(_DERRICK)[0])
    _LANDMARKS[key] = (static, result)
    return result


def _offset(xy, point, span):
    return (np.asarray(point)[None]-xy)*span/RELATIVE_SCALE


def _nearest(xy, cells, points, span, ground):
    """(n, 4): offset and ground distance to the straight-line nearest point, then 1 (exists); zeros without one."""
    if not len(points):
        return np.zeros((len(xy), 4))
    pick = (((points[None]-xy[:, None])*span)**2).sum(axis=-1).argmin(axis=1)
    chosen = points[pick]
    return np.concatenate([(chosen-xy)*span/RELATIVE_SCALE,
                           ground.between(cells, ground.cells(chosen))[:, None],
                           np.ones((len(xy), 1))], axis=1)


def position_features(xy, cells, refs, span, static, ground):
    """(n, 16): the relative block that replaces the position bits."""
    xy = np.asarray(xy, dtype=np.float64)
    known = refs[4]
    own_cell, enemy_cell = ground.cells(refs[None, :2]), ground.cells(refs[None, 2:4])
    own = np.concatenate([_offset(xy, refs[:2], span), ground.between(cells, own_cell)[:, None]], axis=1)
    enemy = np.concatenate([_offset(xy, refs[2:4], span), ground.between(cells, enemy_cell)[:, None]], axis=1)*known
    supply, derricks = _landmarks(static, span)
    edge = (np.minimum(xy, 1-xy).clip(0)*span).min(axis=1, keepdims=True)/RELATIVE_SCALE
    return np.concatenate([own, enemy, np.full((len(xy), 1), known), _nearest(xy, cells, supply, span, ground),
                           _nearest(xy, cells, derricks, span, ground), edge], axis=1)


def _count(encoded):
    return encoded['entity_count'] if 'entity_count' in encoded else len(encoded['entities'])


def relative_view(config, encoded):
    """The model inputs that relative positions replace, as new arrays (the row itself is unchanged):
    numeric, extra_numeric, task_numeric, effect_numeric and position (the 16 derived position columns)."""
    from unit_tasks import TASKS
    refs, span = _row_references(encoded), np.asarray(encoded['span'], dtype=np.float64)
    ground = _Ground(encoded)
    count = _count(encoded)
    numeric = np.array(encoded['numeric'], dtype=np.float64)
    xy = numeric[:count, :2].copy()
    position = np.zeros((len(numeric), 16))
    if count:
        numeric[:count, :2] = (xy-refs[:2])*span/RELATIVE_SCALE
        position[:count] = position_features(xy, _entity_cells(encoded, count, ground.side), refs, span,
                                             encoded['map_static'], ground)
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
    effects = np.array(encoded['effect_numeric'], dtype=np.float64)
    if effects.size:
        placed = effects[:, 3] > 0
        effects[:, :2] = np.where(placed[:, None], (effects[:, :2]-refs[:2])*span/RELATIVE_SCALE, 0.)
    return {'numeric': numeric, 'extra_numeric': extra, 'task_numeric': task, 'effect_numeric': effects,
            'position': position}


_STATICS = {}


def relative_static(encoded):
    """map_static with x, y replaced by each cell's offset from the own start, and appended the enemy start's offset
    and known flag and the ground distances to both starts: (cells, STATIC_MAP_CHANNELS+RELATIVE_STATIC_CHANNELS).
    Cached per (array, references, table, orientation)."""
    static, refs = encoded['map_static'], _row_references(encoded)
    span = np.asarray(encoded['span'], dtype=np.float64)
    key = (id(static), tuple(refs.tolist()), tuple(span.tolist()),
           ground_distance.key_text(encoded.get('ground_key', np.zeros(ground_distance.KEY_BYTES))), bool(encoded['rotated']))
    hit = _STATICS.get(key)
    if hit is not None and hit[0] is static:
        return hit[1]
    if len(_STATICS) >= 64:
        _STATICS.clear()
    ground = _Ground(encoded)
    base = np.asarray(static, dtype=np.float64)
    side = int(round(len(base)**.5))
    centres = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)+.5)/side
    out = np.concatenate([base, np.zeros((len(base), RELATIVE_STATIC_CHANNELS))], axis=1)
    out[:, _X:_X+2] = (centres-refs[:2])*span/RELATIVE_SCALE
    out[:, -5:-3] = (centres-refs[2:4])*span/RELATIVE_SCALE*refs[4]
    out[:, -3] = refs[4]
    # The coarse table spread over the stored grid: each stored cell takes its coarse cell's distance.
    coarse = ground.cells(centres)
    out[:, -2] = ground.plane(int(ground.cells(refs[None, :2])[0]))[coarse]
    out[:, -1] = ground.plane(int(ground.cells(refs[None, 2:4])[0]))[coarse]*refs[4]
    _STATICS[key] = (static, out)
    return out


def idle_builder_plane(encoded, side):
    """(side*side,): ground distance from each cell of the coarse grid to the nearest idle own builder (a unit that
    can place a building now and whose task is idle); GROUND_FAR everywhere without one."""
    from unit_tasks import TASKS
    count = _count(encoded)
    plane = np.full(side*side, GROUND_FAR)
    if not count:
        return plane
    ready = np.asarray(encoded['production_ready'])[:count, 0]
    task = np.asarray(encoded['task_numeric'])
    idle = ready & (task[:count, TASKS.index('idle')] > .5)
    if not idle.any():
        return plane
    ground = _Ground(encoded)
    if side != ground.side:
        raise ValueError('Idle-builder plane is on the ground-distance grid')
    for cell in np.unique(_entity_cells(encoded, count, side)[idle]):
        plane = np.minimum(plane, ground.plane(int(cell)))
    return plane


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
    native = ground.native(_entity_cells(encoded, count, ground.side))
    steps = np.asarray(ground.table[np.ix_(native, native)])
    world = steps*ground.step
    bucket = np.searchsorted(DISTANCE_EDGES, world, side='right')
    bucket[steps == ground_distance.UNREACHABLE] = GROUND_BUCKETS-1
    ground_buckets[:count, :count] = bucket
    xy = np.asarray(encoded['numeric'], dtype=np.float64)[:count, :2]*np.asarray(encoded['span'], dtype=np.float64)
    line = np.sqrt(((xy[:, None]-xy[None])**2).sum(axis=-1))
    line_buckets[:count, :count] = np.searchsorted(DISTANCE_EDGES, line, side='right')
    return ground_buckets, line_buckets
