"""Curve the cloth roofs on the market stalls in Southern San d'Oria.

The roof has an outer shell, two painted strips and an underside in three
meshes. Bake them together so that their shared edges still meet.
"""

import numpy as np

from pbr import geometry_relief

_OUTSIDE = 0xcdb7cea015fbf66e
_STRIPS = 0x99847cd3e0f32f63
_UNDERSIDE = 0xb99dbe54d62973a4
PAIRS = (
    (_OUTSIDE, 0x6c0a173788fdc3f8),
    (_STRIPS, 0x688e1c8cfb66d4a3),
    (_UNDERSIDE, 0x6c0a173788fdc3f8),
)
# Source triangles, then those in the roof.
_COUNTS = {_OUTSIDE: (102, 90), _STRIPS: (24, 24), _UNDERSIDE: (314, 56)}

# Heights that separate the ridge, two folds, the eave and the hem.
_LEVELS = (-3.9, -2.9, -1.9, -1.2)
_RIDGE = -.6
_STEPS = 8

# Each bay spans the gap between two fixed seams. It ends at the rail below.
_BAYS = ((-2.486, -.852, -2.95, .13), (-.694, .765, -3.6, .12),
         (.923, 2.557, -2.95, .13))
_TOP = -1.13
_PULL = np.array([0., .8, .6])


def _roof(ids, points):
    """Select the connected parts that reach the ridge."""
    label = np.arange(len(points))
    while True:
        low = label[ids].min(axis=1)
        following = label.copy()
        np.minimum.at(following, ids, low[:, None])
        if np.array_equal(label, following):
            break
        label = following
    top = np.unique(label[points[:, 1] < _LEVELS[0]])
    return np.isin(label[ids[:, 0]], top)


def _parents(ids, points, level):
    """Link each point to the nearest one in the row above it."""
    parent = np.full(len(points), -1)
    best = np.full(len(points), .2)
    front = points[:, 2] < _RIDGE
    for a, b in np.concatenate((ids[:, :2], ids[:, 1:], ids[:, ::2])):
        if level[a] > level[b]:
            a, b = b, a
        gap = abs(points[a, 0] - points[b, 0])
        if (level[b] == level[a] + 1 and level[b] < 4
                and front[a] == front[b] and gap < best[b]):
            parent[b], best[b] = a, gap
    return parent


def _bends(points, parent):
    """Fit one curve per column and return its bend above each point.

    Each bend holds the change in the end tangents from the straight edge.
    """
    bends = np.zeros((len(points), 2, 3))
    for leaf in np.setdiff1d(np.flatnonzero(parent >= 0), parent):
        chain = [leaf]
        while parent[chain[-1]] >= 0:
            chain.append(parent[chain[-1]])
        chain = np.array(chain[::-1])
        if len(chain) < 3:
            continue
        step = np.diff(points[chain], axis=0)
        size = np.linalg.norm(step, axis=1)[:, None]
        rate = step / size
        inner = ((rate[:-1] * size[1:] + rate[1:] * size[:-1])
                 / (size[:-1] + size[1:]))
        rate = np.vstack((1.5 * rate[:1] - .5 * inner[:1], inner,
                          1.5 * rate[-1:] - .5 * inner[-1:]))
        bends[chain[1:], 0] = rate[:-1] * size - step
        bends[chain[1:], 1] = rate[1:] * size - step
    return bends


def _shares(tri, low, points, parent, weights):
    """Split each sample between the columns that cross a triangle."""
    shares = {b: weights[:, i].copy() for i, b in enumerate(tri) if low[i]}
    total = sum(shares.values())
    middle = points[tri, 0].mean()
    for i in np.flatnonzero(~low):
        below = np.flatnonzero(parent == tri[i])
        if not below.size:
            continue
        inside = [b for b in below if b in shares]
        if len(inside) > 1:
            # The front canopy and side cloth meet at one ridge corner.
            part = weights[:, i] / np.maximum(total, 1e-9)
            for b in inside:
                shares[b] += part * weights[:, list(tri).index(b)]
            continue
        b = (inside or [below[abs(points[below, 0] - middle).argmin()]])[0]
        shares[b] = shares.get(b, 0) + weights[:, i]
    return shares


def _curve(rows, ids, points, weights):
    """Bend the cloth between its rows and leave the rows in place."""
    level = np.digitize(points[:, 1], _LEVELS)
    parent = _parents(ids, points, level)
    bends = _bends(points, parent)
    grid = geometry_relief.interpolate(rows, weights)
    for tri, samples in zip(ids, grid):
        rank = level[tri]
        low = rank == rank.max()
        if low.all() or rank.max() == 4:
            continue
        t = (weights @ low)[:, None]
        for b, share in _shares(tri, low, points, parent, weights).items():
            bend = t * (1 - t) * ((1 - t) * bends[b, 0] - t * bends[b, 1])
            samples[:, :3] += share[:, None] * bend
    return grid


def _arch(value, start, end):
    """Rise smoothly from zero to one between two supports."""
    u = np.clip((value - start) / (end - start), 0, 1)
    arc = 4 * u * (1 - u)
    return arc**1.5, 6 * np.sqrt(arc) * (1 - 2 * u) / (end - start)


def _sag(points):
    """Return the depth of the sag and its gradient in space."""
    total = np.zeros(points.shape[:-1])
    gradient = np.zeros_like(points)
    for left, right, rail, depth in _BAYS:
        across, dx = _arch(points[..., 0], left, right)
        along, dz = _arch(points[..., 2], _TOP, rail)
        total += depth * across * along
        gradient[..., 0] += depth * dx * along
        gradient[..., 2] += depth * across * dz
    return total, gradient


def generate(rows, mesh):
    """Return the curved cloth, or None for an unexpected source."""
    rows = np.asarray(rows, dtype=float)
    count, cloth = _COUNTS.get(mesh, (0, 0))
    if not count or rows.shape != (count, 3, 9) or not np.isfinite(rows).all():
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    points, ids = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                            return_inverse=True)
    ids = ids.reshape(-1, 3)
    roof = _roof(ids, points)
    if roof.sum() != cloth:
        return None
    weights, faces = geometry_relief.lattice(_STEPS)
    grid = _curve(rows[roof], ids[roof], points, weights)
    depth, gradient = _sag(grid[..., :3])
    normal = grid[..., 3:6]
    pull = (normal @ _PULL)[..., None]
    normal *= 1 + (gradient @ _PULL)[..., None]
    normal -= gradient * pull
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    grid[..., :3] += depth[..., None] * _PULL
    return np.concatenate((rows[~roof], grid[:, faces].reshape(-1, 3, 9)))
