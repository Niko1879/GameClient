"""Construction bearings (TODO #7, user 21 Dec 2026): the angle head sees, from the building's own site, the
direction and distance to the builder constructing it, our start, the enemy start (when known) and the nearest
supply. The site is drawn first (fast placement), so the angle can depend on it: a first Power Plant faces its
dozer, War Factories tend to face the enemy base, Supply Centers their supply; most buildings follow no rule, and the
head learns per template which reference matters (user: "just take all the inputs ... and let the model predict").

Everything is in the row's canonical frame (rotated rows flipped through the map centre), the frame of the angle
target, with distances in world units (canonical offsets times the row's span). Inputs come only from the row and
the order itself: the builder's position, the public start positions (references) and the static supply map.
Training uses the human site and selection, play the sampled ones."""
import numpy as np

from relative_positions import _row_references

REFERENCES = ('builder', 'own_start', 'enemy_start', 'supply')
# Per reference: cos and sin of the bearing, log distance, valid.
PER_REFERENCE = 4
BEARING_FEATURES = PER_REFERENCE*len(REFERENCES)
# log1p(distance / DISTANCE_SCALE) / DISTANCE_DIVISOR: ~0.5 at 300 units, ~1.4 across a large map.
DISTANCE_SCALE, DISTANCE_DIVISOR = 100., 3.
# Closer than this the bearing is undefined (the builder standing on the site).
COINCIDENT = 1.
SUPPLY_CHANNEL = 2  # generals_policy._static_map: public supply positions


def site_point(config, x, y):
    """Canonical normalised position of position-grid square (x, y)."""
    return (np.asarray([x, y], dtype=np.float64)+.5)/config['position_bins']


def grid_square(config, cell, offset):
    """(x, y) on the position grid from the location head's (cell, offset) draw."""
    n = config['map_side']
    fine = config['position_bins']//n
    return (cell % n)*fine+offset % fine, (cell//n)*fine+offset//fine


def _nearest_supply(encoded, site, span):
    static = np.asarray(encoded['map_static'])
    side = int(round(np.sqrt(len(static))))
    cells = np.flatnonzero(static[:, SUPPLY_CHANNEL] > 0)
    if not len(cells):
        return None
    centres = (np.stack([cells % side, cells//side], axis=1)+.5)/side
    return centres[int(np.argmin((((centres-site)*span)**2).sum(axis=1)))]


def bearings(encoded, site, builder):
    """(BEARING_FEATURES,) float32 for a building at canonical `site`, built by entity index `builder` (None when
    there is no selection). Missing, unknown or coincident references are all zeros, valid 0."""
    site = np.asarray(site, dtype=np.float64)
    span = np.asarray(encoded['span'], dtype=np.float64)
    refs = _row_references(encoded)
    points = [np.asarray(encoded['numeric'], dtype=np.float64)[builder, :2] if builder is not None else None,
              refs[:2], refs[2:4] if refs[4] > .5 else None, _nearest_supply(encoded, site, span)]
    out = np.zeros(BEARING_FEATURES, dtype=np.float32)
    for k, point in enumerate(points):
        if point is None:
            continue
        delta = (point-site)*span
        distance = float(np.hypot(*delta))
        if distance < COINCIDENT:
            continue
        out[k*PER_REFERENCE:(k+1)*PER_REFERENCE] = (
            delta[0]/distance, delta[1]/distance, np.log1p(distance/DISTANCE_SCALE)/DISTANCE_DIVISOR, 1.)
    return out
