"""Seat the backs of the two diagonal ribs in the San d'Oria tunnel."""

import numpy as np

from pbr import geometry_arcade

PAIRS = geometry_arcade.GROUPS[0]
_RIBS, _CEILING = (mesh for mesh, _ in PAIRS)
_LEVELS = (-3.754, -1.802, -1.201, .801, 1.001, 2.002)


def _backs(points):
    """Trace each exposed back from the crown down to the foot."""
    edges = {(tuple(a), tuple(b)) for tri in points
             for a, b in zip(tri, np.roll(tri, -1, axis=0))}
    if len(edges) != 3 * len(points):
        return None
    down = {}
    for a, b in edges:
        if (b, a) in edges or a[1] == b[1]:
            continue
        if a[1] > b[1]:
            a, b = b, a
        if a in down:
            return None
        down[a] = b

    # The outside wall runs along X + Z. Only its four rib edges
    # fall short. The ribs on the opposite wall already overlap.
    backs = set()
    for crown in down:
        if (abs(crown[1] - _LEVELS[0]) > .001 or
                abs(crown[0] - crown[2] - 18.017) > .002):
            continue
        path = [crown]
        for level in _LEVELS[1:]:
            point = down.get(path[-1])
            if point is None or abs(point[1] - level) > .001:
                return None
            path.append(point)
        offset = np.array(path)[:, [0, 2]] - np.array(crown)[[0, 2]]
        span = np.array([0., 1.053, 1.053, 1.053, .983, .983])
        if not np.allclose(offset, np.column_stack((span, -span)), atol=.002):
            return None
        backs.update(path)
    return backs if len(backs) == 4 * len(_LEVELS) else None


def generate(rows, mesh):
    """Fit the rib backs before splitting the shoulders across UV seams."""
    if mesh == _CEILING:
        return geometry_arcade.generate(rows, mesh)
    rows = np.array(rows, dtype=float, order='C', copy=True)
    if (mesh != _RIBS or rows.ndim != 3 or rows.shape[1:] != (3, 9) or
            not np.isfinite(rows).all()):
        return None
    backs = _backs(rows[..., :3])
    if not backs:
        return None
    # A 35 mm diagonal shift covers the 33 mm gap. Move every copy
    # of each joint so the stone bands still meet at the same point.
    for vertex in rows.reshape(-1, 9):
        if tuple(vertex[:3]) in backs:
            vertex[:3] += (.025, 0., -.025)
    return geometry_arcade.generate(rows, mesh)
