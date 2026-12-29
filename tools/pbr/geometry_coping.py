"""Round the shoulders of Bastok's stone bridge after fitting its arches."""

import collections

import numpy as np

from pbr import geometry_relief

_BRIDGE = 0xb9282d7f595f4d8a
PAIRS = ((_BRIDGE, 0xa78de73ab26b3b36),)

# Fractions of the top and side that span about eight centimetres.
_TOP = .4
_SIDE = .085


def _shoulders(points, ids):
    """Leave open ends and joints with other meshes in place."""
    edges = collections.Counter(zip(ids.flat, np.roll(ids, -1, 1).flat))
    y = points[:, 1] + 10.944
    lip = abs(y) < .002
    crown = abs(y + .04) < .002
    foot = abs(y - .94) < .002
    offsets = np.zeros_like(points)
    # The opposite parapet shares its top with two transparent meshes.
    for i in np.flatnonzero(lip & (points[:, 2] < -12)):
        fan = ids[(ids == i).any(1)]
        near = np.setdiff1d(fan, [i])
        if any(edges[i, j] != 1 or edges[j, i] != 1 for j in near):
            continue
        if (lip[near].sum() != 2 or not crown[near].any()
                or not foot[near].any()
                or not (lip | crown | foot)[near].all()
                or not (crown[fan].any(1) ^ foot[fan].any(1)).all()):
            continue

        # Follow the cross section, skipping diagonals along the wall.
        delta = points[near] - points[i]
        lengths = np.linalg.norm(delta, axis=1)
        up = delta[np.argmin(np.where(crown[near], lengths, np.inf))]
        down = delta[np.argmin(np.where(foot[near], lengths, np.inf))]
        if (.16 < np.linalg.norm(up) < .25 and np.linalg.norm(down) < .99
                and up[[0, 2]] @ down[[0, 2]] < -.01):
            offsets[i] = .25 * (_TOP * up + _SIDE * down)
    return offsets[ids], lip[ids], crown[ids]


def _curve(a, b, da, db, step):
    """Sample half a quadratic bend from the lip to its tangent point."""
    t = np.array([0, .5 * step, step, 1])
    weights = np.column_stack((1 - t, t))
    edge = np.stack((a, b), 1)
    reverse = da[:, 1] == 0
    edge[reverse] = edge[reverse, ::-1]
    strip = geometry_relief.interpolate(edge, weights)
    strip[..., :3] += (da + db)[:, None] * np.array([1, .25, 0, 0])[:, None]
    strip[reverse] = strip[reverse, ::-1]
    return strip


def _split(rows, offsets, lip, step):
    """Split both sides of every cut, keeping each face's own UVs."""
    active = offsets[..., 1] > 0
    cuts = ((active & ~np.roll(lip, -1, 1)) |
            (~lip & np.roll(active, -1, 1)))
    parts = []
    for count in (1, 2):
        use = cuts.sum(1) == count
        if not use.any():
            continue
        mask = cuts[use]
        apex = mask.argmax(1) if count == 1 else mask.argmin(1) + 2
        index = (apex[:, None] + np.arange(3)) % 3
        key = np.arange(len(index))[:, None], index
        a, b, c = np.moveaxis(rows[use][key], 1, 0)
        da, db, dc = np.moveaxis(offsets[use][key], 1, 0)
        left = _curve(a, b, da, db, step)
        if count == 1:
            right = np.broadcast_to(c[:, None], left.shape)
        else:
            right = _curve(a, c, da, dc, step)
            odd = np.stack((left[:, 1:-1], right[:, 2:], right[:, 1:-1]), 2)
            parts.append(odd.reshape(-1, 3, 9))
        even = np.stack((left[:, :-1], left[:, 1:], right[:, 1:]), 2)
        parts.append(even.reshape(-1, 3, 9))
    return parts


def generate(rows, mesh):
    """Apply to the bridge rows returned by geometry_arches.arches."""
    rows = np.asarray(rows, dtype=float)
    if (mesh != _BRIDGE or rows.ndim != 3 or rows.shape[1:] != (3, 9)
            or not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    points, ids = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                            return_inverse=True)
    offsets, lip, crown = _shoulders(points, ids.reshape(-1, 3))
    active = (offsets[..., 1] > 0).any(1)
    if not active.any():
        return None
    parts = [rows[~active]]
    for top, step in ((True, _TOP), (False, _SIDE)):
        use = active & (crown.any(1) == top)
        parts.extend(_split(rows[use], offsets[use], lip[use], step))
    return np.concatenate(parts)
