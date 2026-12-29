"""Round the bark below the first fork of reviewed city trees."""

import numpy as np

from pbr import geometry_columns
from pbr import geometry_relief

_GARDEN = 0x565f61f5db846e6a
_TRIANGLE = 0xf3f51147c1821de9
_SQUARE = 0xb65fd1464b7787a6
_GROVE = ((_TRIANGLE, 0x65db1b36d222c505), (_SQUARE, 0x65db1b36d222c505))
PAIRS = {230: ((_GARDEN, 0x02e70ff0c92ffa1a),), 238: _GROVE, 239: _GROVE}
PADDING = {}
# Original triangle count, vertices around the stem, levels and arc divisions.
_STEMS = {_GARDEN: (162, 6, 3, 6), _TRIANGLE: (54, 3, 4, 6),
          _SQUARE: (61, 4, 3, 5)}


def _bend(rows, offset, rings, cuts, sides):
    """Keep the taper and lean of the trunk while curving each chord."""
    steps = cuts.max()
    weights = cuts / steps
    grid = geometry_relief.interpolate(rows, weights)
    # Divide after summing so shared diagonals round to the same height.
    grid[..., 1] = (rows[..., 1] @ cuts.T) / steps
    angle = np.arctan2(offset[..., 1], offset[..., 0])
    angle = np.unwrap(angle, axis=1)
    theta = angle @ weights.T
    ray = np.stack((np.cos(theta), np.sin(theta)), axis=2)
    radius = np.linalg.norm(offset, axis=2) @ weights.T
    # Match the original circumference to keep the painted bark scale.
    radius *= np.sinc(1 / sides)
    # Let the flared base follow the original root ridges.
    base = (rings == 0) @ weights.T
    ridge = .5 + .5 * np.cos(theta * sides + .6 * np.sin(theta * 2))
    spread = .17 if sides == 6 else .093
    radius *= 1 + spread * base * (ridge - .17)
    strength = ((rings < 1) @ weights.T)[..., None]
    delta = radius[..., None] * ray - weights @ offset
    grid[..., [0, 2]] += strength * delta
    normal = grid[..., [3, 5]]
    grid[..., [3, 5]] += .55 * strength * (ray - normal)
    # Keep both sides of the angle wrap at the same zero coordinate.
    coord = grid[..., [0, 2]]
    grid[..., [0, 2]] = np.where((strength > 0) & (abs(coord) < 1e-12),
                                 0, coord)
    return grid.reshape(-1, 3, 9)


def _stem(rows, sides, levels, steps):
    pts, indices = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                             return_inverse=True)
    order = np.argsort(-pts[:, 1])
    if len(order) < sides * levels:
        return None
    ring = np.argsort(order)[indices.reshape(-1, 3)] // sides
    body = ring.min(axis=1) < levels - 1
    rings = ring[body]
    if (len(rings) != 2 * sides * (levels - 1) or
            not np.all(np.ptp(rings, axis=1) == 1)):
        return None
    points = pts[order[:sides * levels], :].reshape(levels, sides, 3)
    center = points.mean(axis=1)[:, [0, 2]]
    offset = rows[body][..., [0, 2]] - center[rings]
    radius = np.linalg.norm(offset, axis=2, keepdims=True)
    if radius.min() < .01:
        return None
    direction = offset / radius
    cosine = (direction * np.roll(direction, -1, axis=1)).sum(axis=2)
    active = cosine < np.cos(np.pi / sides)
    if np.any(active.sum(axis=1) != 2):
        return None
    trunk = rings < levels - 1
    active &= trunk | np.roll(trunk, -1, axis=1)
    parts = [rows[~body]]
    for mask in np.unique(active, axis=0):
        selected = (active == mask).all(axis=1)
        cuts = geometry_columns.arc_weights(list(mask), steps)
        # Opposite edges must use the same fractions in reverse order.
        ticks = np.rint(cuts.reshape(-1, 3) * steps)
        parts.append(_bend(rows[body][selected], offset[selected],
                           rings[selected] / (levels - 1), ticks, sides))
    return np.concatenate(parts)


def generate(rows, mesh):
    """Generate a reviewed trunk, preserving the full crown and UV cuts."""
    if mesh not in _STEMS:
        return None
    count, sides, levels, steps = _STEMS[mesh]
    rows = np.asarray(rows, dtype=float)
    if rows.shape != (count, 3, 9) or not np.isfinite(rows).all():
        return None
    colors = rows[..., 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    return _stem(rows, sides, levels, steps)
