"""Relative positions (TODO #4, user 20 Dec 2026): the model sees where things are relative to references, never as
map coordinates.

Model-only, read time: config 'positions' = 'relative' (default_config) or 'absolute' (absent: checkpoints from
before 20 Dec). The shards are the same for both. They keep absolute positions for indexing, scattering and
executing clicks, plus each row's `references` (Encoder.encode): own start, enemy start and whether it is known, in
the canonical frame, normalised by the map bounds like the entity columns.

What changes for the model, as relative_view replaces them:
- entity x, y (numeric columns 0-1): the offset from the own start.
- the 16 position bits (derived inputs): offsets and distances to the own start, the enemy start (with a known flag),
  the nearest supply cluster and the nearest oil derrick (each with an exists flag), and the distance to the map edge.
- rally points (extra columns 3-4): the offset from the entity that holds the rally.
- task destinations (task_numeric point x, y): the offset from the own start (the per-unit deltas were relative
  already).
- effect and cue positions (effect columns 0-1): the offset from the own start.
- map static channels 3-4 (x, y): each cell's offset from the own start. Appended: the enemy start's offset and
  known flag (static), then the distance to the nearest idle own builder (dynamic: where a dozer could build soon,
  user 20 Dec).
Offsets are world units / RELATIVE_SCALE, the same scale on every map.
"""
from __future__ import annotations

import numpy as np

RELATIVE_SCALE = 4000.
# Own start x, y; enemy start x, y; enemy start known.
REFERENCES = 5
# Appended map channels: enemy start dx, dy, known (static); nearest idle builder (dynamic).
RELATIVE_STATIC_CHANNELS = 3
RELATIVE_MAP_CHANNELS = RELATIVE_STATIC_CHANNELS+1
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
    derricks = cells(_DERRICK)[0]
    result = (centres, derricks)
    _LANDMARKS[key] = (static, result)
    return result


def _offsets(xy, point, span):
    """(n, 3): offset to the point and its length, world units / RELATIVE_SCALE."""
    d = (np.asarray(point)[None]-xy)*span/RELATIVE_SCALE
    return np.concatenate([d, np.hypot(d[:, :1], d[:, 1:])], axis=1)


def _nearest(xy, points, span):
    """(n, 4): offset and distance to the nearest point, then 1 (exists); zeros when there is none."""
    if not len(points):
        return np.zeros((len(xy), 4))
    world = (points[None]-xy[:, None])*span
    pick = (world**2).sum(axis=-1).argmin(axis=1)
    d = (points[pick]-xy)*span/RELATIVE_SCALE
    return np.concatenate([d, np.hypot(d[:, :1], d[:, 1:]), np.ones((len(xy), 1))], axis=1)


def position_features(xy, refs, span, static):
    """(n, 16): the relative block that replaces the position bits."""
    xy = np.asarray(xy, dtype=np.float64)
    own = _offsets(xy, refs[:2], span)
    enemy = _offsets(xy, refs[2:4], span)*refs[4]
    supply, derricks = _landmarks(static, span)
    edge = (np.minimum(xy, 1-xy).clip(0)*span).min(axis=1, keepdims=True)/RELATIVE_SCALE
    return np.concatenate([own, enemy, np.full((len(xy), 1), refs[4]), _nearest(xy, supply, span),
                           _nearest(xy, derricks, span), edge], axis=1)


def relative_view(config, encoded):
    """The model inputs that relative positions replace, as new arrays (the row itself is unchanged):
    numeric, extra_numeric, task_numeric, effect_numeric and position (the 16 derived position columns)."""
    from unit_tasks import TASKS
    refs, span = _row_references(encoded), np.asarray(encoded['span'], dtype=np.float64)
    count = encoded['entity_count'] if 'entity_count' in encoded else len(encoded['entities'])
    numeric = np.array(encoded['numeric'], dtype=np.float64)
    xy = numeric[:count, :2].copy()
    position = np.zeros((len(numeric), 16))
    if count:
        numeric[:count, :2] = (xy-refs[:2])*span/RELATIVE_SCALE
        position[:count] = position_features(xy, refs, span, encoded['map_static'])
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
    """map_static with x, y replaced by each cell's offset from the own start and the enemy start's offset and known
    flag appended: (cells, STATIC_MAP_CHANNELS+RELATIVE_STATIC_CHANNELS). Cached per (array, references)."""
    static, refs = encoded['map_static'], _row_references(encoded)
    span = np.asarray(encoded['span'], dtype=np.float64)
    key = (id(static), tuple(refs.tolist()), tuple(span.tolist()))
    hit = _STATICS.get(key)
    if hit is not None and hit[0] is static:
        return hit[1]
    if len(_STATICS) >= 64:
        _STATICS.clear()
    base = np.asarray(static, dtype=np.float64)
    side = int(round(len(base)**.5))
    centres = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)+.5)/side
    out = np.concatenate([base, np.zeros((len(base), RELATIVE_STATIC_CHANNELS))], axis=1)
    out[:, _X:_X+2] = (centres-refs[:2])*span/RELATIVE_SCALE
    out[:, -3:-1] = (centres-refs[2:4])*span/RELATIVE_SCALE*refs[4]
    out[:, -1] = refs[4]
    _STATICS[key] = (static, out)
    return out


def idle_builder_plane(encoded, side):
    """(side*side,): distance from each cell of a side x side grid to the nearest idle own builder (a unit that can
    place a building now and whose task is idle), world units / RELATIVE_SCALE, capped at 1; 1 everywhere without one."""
    from unit_tasks import TASKS
    count = encoded['entity_count'] if 'entity_count' in encoded else len(encoded['entities'])
    plane = np.ones(side*side)
    if not count:
        return plane
    ready = np.asarray(encoded['production_ready'])[:count, 0]
    task = np.asarray(encoded['task_numeric'])
    idle = ready & (task[:count, TASKS.index('idle')] > .5) if len(task) >= count else np.zeros(count, bool)
    if not idle.any():
        return plane
    span = np.asarray(encoded['span'], dtype=np.float64)
    builders = np.asarray(encoded['numeric'])[:count, :2][idle]
    centres = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)+.5)/side
    distance = np.sqrt((((centres[:, None]-builders[None])*span)**2).sum(axis=-1)).min(axis=1)/RELATIVE_SCALE
    return np.minimum(distance, 1.)
