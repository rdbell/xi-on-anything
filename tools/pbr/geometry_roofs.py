"""Reconstruct round tiled roofs from concentric rings in the zone mesh."""

import numpy as np

from pbr import geometry_relief

PAIRS = (
    (0xc51d081555ecbaa6, 0x93af929fd59867fc),
    (0x7fda5b322f2a47d7, 0x93af929fd59867fc),
)


def profile(rows):
    """Return the levels, radii and side count of a regular open dome."""
    if (rows.shape[1:] != (3, 9) or not 24 <= len(rows) <= 64 or
            len(rows) % 4 or not np.isfinite(rows).all()):
        return None
    y = rows[..., 1]
    levels = np.unique(y)
    if len(levels) != 3 or np.min(np.diff(levels)) < .01:
        return None
    sides = len(rows) // 4
    radii = []
    angles = []
    for height in levels:
        ring = np.unique(rows[y == height][:, [0, 2]], axis=0)
        if len(ring) != sides:
            return None
        r = np.linalg.norm(ring, axis=1)
        if r.min() < .01 or np.ptp(r) > r.mean() * .001:
            return None
        radii.append(r.mean())
        angle = np.arctan2(ring[:, 1], ring[:, 0])
        angles.append(np.exp(1j * angle * sides))
    if np.min(np.diff(radii)) < .01:
        return None
    if np.max(abs(np.array(angles) - angles[0][0])) > .001:
        return None
    return levels, np.asarray(radii), sides


def roofs(rows, mesh):
    """Curve the original tiles, retaining the span and height of the roof."""
    if not any(mesh == key for key, _ in PAIRS):
        return None
    shape = profile(rows)
    if shape is None:
        return None
    levels, radii, sides = shape
    points = rows[..., [0, 2]]
    lengths = np.linalg.norm(points, axis=2)
    directions = points / lengths[..., None]
    jumps = np.linalg.norm(directions - np.roll(directions, 1, axis=1),
                           axis=2)
    if np.any(jumps > 2 * np.sin(np.pi / sides) + .001):
        return None

    weights, faces = geometry_relief.lattice(6)
    grid = geometry_relief.interpolate(rows, weights)
    radial = grid[..., [0, 2]]
    ray = radial / np.linalg.norm(radial, axis=2, keepdims=True)
    # A quadratic through the three rings removes the hard slope break.
    # Use a monotone radial parameter even on steep eaves.
    t = (grid[..., 1] - levels[0]) / (levels[-1] - levels[0])
    mid = (levels[1] - levels[0]) / (levels[-1] - levels[0])
    bend = radii[1] - radii[0] - mid * (radii[2] - radii[0])
    bend /= mid * (1 - mid)
    bend = np.clip(bend, -np.diff(radii).sum(), np.diff(radii).sum())
    radius = radii[0] + (radii[2] - radii[0]) * t + bend * t * (1 - t)

    # A nine-sided eave has no vertex at its north extreme. Fit the
    # round profile to its original footprint so it stays inside the wall.
    low = points.min(axis=(0, 1))
    high = points.max(axis=(0, 1))
    span = (high - low) * .5
    grid[..., [0, 2]] = ((low + high) * .5 +
                          ray * span * (radius / radii[2])[..., None])
    return grid[:, faces].reshape(-1, 3, 9)
