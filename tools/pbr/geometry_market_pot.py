"""Round the painted pot on four feet in Bastok Markets."""

import numpy as np

from pbr import geometry_columns
from pbr import geometry_relief

PAIR = (0x0b5eb44b81ebe597, 0xbed05762455b12cc)


def _closed(rows):
    points = rows[..., :3].astype(np.float32)
    edges = {(tuple(a), tuple(b)) for tri in points
             for a, b in zip(tri, np.roll(tri, 1, axis=0))}
    return (len(edges) == 3 * len(rows) and
            all((b, a) in edges for a, b in edges))


def _belly(rows):
    """Fit a cubic through the four rings between the neck and feet."""
    y = rows[..., 1]
    levels = np.unique(y)
    if (len(rows) != 48 or len(levels) != 4 or not np.allclose(
            levels, [-.951, -.747, -.549, -.301], atol=.001)):
        return None
    points = rows[..., [0, 2]]
    radii = np.linalg.norm(points, axis=-1)
    profile = []
    for height, radius in zip(levels, [.329, .387, .387, .326]):
        ring = radii[y == height]
        if not np.allclose(ring, radius, atol=.001):
            return None
        profile.append(ring.mean())

    weights, faces = geometry_relief.lattice(4)
    grid = geometry_relief.interpolate(rows, weights)
    ray = weights @ (points / radii[..., None])
    curve = np.polyval(np.polyfit(levels, profile, 3), grid[..., 1])
    length = np.linalg.norm(ray, axis=-1)
    if length.min() < .9:
        return None

    # Match round_rim's quadratic arcs where the neck and feet join.
    offset = (points + np.roll(points, -1, axis=1)) * .5
    bend = 4 * weights * np.roll(weights, -1, axis=1)
    arc = grid[..., [0, 2]] + (bend @ offset) * (1 / np.cos(np.pi / 8) - 1)
    end = (grid[..., 1] == levels[0]) | (grid[..., 1] == levels[-1])
    grid[..., [0, 2]] = np.where(end[..., None], arc,
                                  ray * (curve / length)[..., None])
    return grid[:, faces].reshape(-1, 3, 9)


def generate(rows, mesh):
    """Round the body and lid while retaining the original feet."""
    rows = np.asarray(rows, dtype=float)
    if (mesh != PAIR[0] or rows.shape != (272, 3, 9) or
            not np.isfinite(rows).all()):
        return None
    colors = rows[..., 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    y = rows[..., 1]
    middle = (y.max(axis=1) < -.3) & (y.min(axis=1) > -.97)
    # The feet meet a smaller octagon under the pot. Bend only that rim.
    radius = np.linalg.norm(rows[..., [0, 2]], axis=-1)
    feet = (y.min(axis=1) > -.3) & (radius.max(axis=1) > .25)
    body = _belly(rows[middle])
    rim = geometry_columns.round_rim(rows[~(middle | feet)], 8)
    if body is None or rim is None:
        return None
    result = np.concatenate((body, rim))
    # Keep the area of the octagonal rings above the feet.
    scale = np.sqrt(np.sinc(.25))
    result[..., [0, 2]] *= np.where(result[..., 1] < -.3, scale, 1)[..., None]
    result = np.concatenate((result, rows[feet]))
    return result if _closed(result) else None
