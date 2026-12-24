"""Ground distances between the cells of the model's map grid, static per map (user, 20 Dec 2026).

The engine computes each map's table once, from its pathfinding grid (clear ground and bridges; water and cliffs
block, structures do not), and caches it as <key>.gd in the -trainingGroundCache directory. The map record names
the key (TrainingExporter mapFeatures 'ground_distance'), each encoded row stores it (Encoder: 'ground_key'), and this
module memory-maps the table once per process. Tables are native orientation: cell y*SIDE+x, uint16 steps of
step_units world units, UNREACHABLE where no ground path (or no passable point in a cell) exists.

The cache directory: GENERALS_GROUND_CACHE, else replay-runtime/ground-distance (bundled with training data).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# The engine's tables are on the policy's 64 x 64 map grid (map_side 16); test tables may be smaller.
SIDE = 64
UNREACHABLE = 0xFFFF
KEY_BYTES = 8
MAGIC = b'GDIST001'
HEADER = len(MAGIC)+8
DEFAULT_CACHE = Path(__file__).resolve().parents[1]/'replay-runtime'/'ground-distance'


def cache_directory():
    return Path(os.environ.get('GENERALS_GROUND_CACHE') or DEFAULT_CACHE)


def engine_arguments():
    """The engine's command-line option that computes and caches the tables (every exporting launch passes it)."""
    directory = cache_directory()
    directory.mkdir(parents=True, exist_ok=True)
    return ['-trainingGroundCache', str(directory.resolve())]


def key_array(terrain):
    """The map record's table key as KEY_BYTES uint8 (all zero without a table)."""
    record = terrain.get('ground_distance')
    if not record:
        return np.zeros(KEY_BYTES, dtype=np.uint8)
    return np.frombuffer(bytes.fromhex(record['key']), dtype=np.uint8).copy()


def key_text(key):
    key = np.asarray(key, dtype=np.uint8)
    return None if not key.any() else key.tobytes().hex()


_TABLES = {}


def table(key):
    """(table (side*side, side*side) uint16, memory-mapped, world units per step, side) for a row's key; cached per
    process. Shortest paths over an undirected grid, so a table is symmetric: a cell's row is also its column."""
    text = key_text(key)
    if text is None:
        raise ValueError('Row has no ground-distance table (exported without -trainingGroundCache)')
    hit = _TABLES.get(text)
    if hit is None:
        path = cache_directory()/f'{text}.gd'
        if not path.exists():
            raise FileNotFoundError(f'Ground-distance table {path} is missing (bundle replay-runtime/ground-distance)')
        with open(path, 'rb') as stream:
            head = stream.read(HEADER)
        if head[:len(MAGIC)] != MAGIC:
            raise ValueError(f'{path} is not a ground-distance table')
        side, step = (int(v) for v in np.frombuffer(head[len(MAGIC):], dtype='<i4'))
        cells = side*side
        if path.stat().st_size != HEADER+cells*cells*2:
            raise ValueError(f'{path} is truncated')
        # A plain array over the mapping: indexing a memmap itself costs more than most reads of it.
        steps = np.asarray(np.memmap(path, dtype='<u2', mode='r', offset=HEADER, shape=(cells, cells)))
        hit = _TABLES[text] = (steps, float(step), side)
    return hit


def write_table(directory, key, distances, step_units=2):
    """Write a table (tests and tools; the engine writes the real ones). distances: (cells, cells) in steps."""
    path = Path(directory)/f'{key}.gd'
    path.parent.mkdir(parents=True, exist_ok=True)
    side = int(round(len(distances)**.5))
    with open(path, 'wb') as stream:
        stream.write(MAGIC+np.asarray([side, step_units], dtype='<i4').tobytes())
        stream.write(np.ascontiguousarray(distances, dtype='<u2').tobytes())
    _TABLES.pop(key, None)
    return path


def native_cells(cells, rotated, side=SIDE):
    """Native table cells of canonical coarse cells (the canonical frame mirrors both axes when rotated)."""
    cells = np.asarray(cells, dtype=np.int64)
    return side*side-1-cells if rotated else cells


def coarse_cells(xy, side=SIDE):
    """Canonical coarse cells of normalised canonical points (n, 2)."""
    xy = np.clip((np.asarray(xy, dtype=np.float64)*side).astype(np.int64), 0, side-1)
    return xy[..., 1]*side+xy[..., 0]
