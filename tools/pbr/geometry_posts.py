"""Round the painted timber posts at the Windurst Woods boardwalk."""

import numpy as np

from pbr import geometry_columns

_SHORT = 0xa6e0bd94525d20ef
_GATE = 0xf324d53adeedd722
PAIRS = (
    (_SHORT, 0x81422894b70d373d),
    (_GATE, 0x81422894b70d373d),
)
_COUNTS = {_SHORT: 56, _GATE: 176}


def _post(rows, center):
    """Check both courses and the cap before bending their shared edges."""
    if len(rows) != 28:
        return None
    rows[..., 0] -= center
    depth = (rows[..., 2].min() + rows[..., 2].max()) / 2
    rows[..., 2] -= depth
    points = rows[..., :3]
    levels = np.unique(points[..., 1])
    if (len(levels) != 3 or levels[-1] != 0 or
            geometry_columns.rim_sides(rows) != 6):
        return None
    rings = [np.unique(points[points[..., 1] == y][:, [0, 2]], axis=0)
             for y in levels]
    if any(not np.array_equal(ring, rings[0]) for ring in rings[1:]):
        return None

    # Only the bottom ring is open where the post enters the deck.
    edges = {(tuple(a), tuple(b)) for tri in points
             for a, b in zip(tri, np.roll(tri, 1, axis=0))}
    boundary = [(a, b) for a, b in edges if (b, a) not in edges]
    if (len(edges) != 3 * len(rows) or len(boundary) != 6 or
            any(a[1] or b[1] for a, b in boundary)):
        return None

    result = geometry_columns.round_rim(rows, 6)
    if result is None:
        return None
    # Keep the circumference of the painted bands on the hexagon.
    result[..., [0, 2]] *= 3 / np.pi
    result[..., 0] += center
    result[..., 2] += depth
    return result


def generate(rows, mesh):
    """Fit a matched pair of posts and leave the arch and braces intact."""
    rows = np.asarray(rows, dtype=float)
    if (rows.shape[1:] != (3, 9) or len(rows) != _COUNTS.get(mesh) or
            not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None

    parts = []
    keep = np.ones(len(rows), dtype=bool)
    for center in (-2.5, 2.5):
        radius = np.hypot(rows[..., 0] - center, rows[..., 2])
        mask = (abs(radius - .225) < .001).all(axis=1)
        post = _post(rows[mask], center)
        if post is None:
            return None
        parts.append(post)
        keep &= ~mask
    return np.concatenate([rows[keep], *parts])
