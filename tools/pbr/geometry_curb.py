"""Bevel the exposed stone curbs at Bastok's quay and market."""

import collections

import numpy as np

from pbr import geometry_relief

_QUAY = 0xc95c80e5a9e9c2ea
_MARKET = 0x3293765d54b10290
PAIRS = ((_QUAY, 0xa78de73ab26b3b36), (_MARKET, 0xa78de73ab26b3b36))

# Keep the transparent caps, the quay bend and the lamp contact fixed.
_JOINTS = {
    _QUAY: ((-12.22, 4), (-12.22, 8), (-12.62, 4), (-12.62, 8)),
    _MARKET: ((0, -3.38),),
}

# Both spans reach about six centimetres along the surface.
_TOP = .30
_SIDE = .063


def _offsets(points, faces, mesh):
    """Fit a quadratic bend where the sloping cap meets the side."""
    x, y, z = points.T
    lip = abs(y + 4.94) < .001
    crown = abs(y + 4.98) < .001
    foot = abs(y + 4) < .001
    edges = collections.Counter(zip(faces.flat, np.roll(faces, -1, 1).flat))
    delta = np.zeros_like(points)
    for u, v in _JOINTS[mesh]:
        match = np.flatnonzero(lip & (abs(x - u) < .001) & (abs(z - v) < .001))
        if len(match) != 1:
            return None
        i = match[0]
        fan = faces[(faces == i).any(1)]
        near = np.setdiff1d(fan, [i])
        if any(edges[i, j] != 1 or edges[j, i] != 1 for j in near):
            return None
        if (lip[near].sum() != 2 or not (lip | crown | foot)[near].all()
                or not (crown[fan].any(1) ^ foot[fan].any(1)).all()):
            return None
        # Skip the diagonals across the top and side.
        vectors = points[near] - points[i]
        lengths = np.linalg.norm(vectors, axis=1)
        up = vectors[crown[near] & (lengths > .19) & (lengths < .21)]
        down = vectors[foot[near] & (lengths < .98)]
        if len(up) != 1 or len(down) != 1 or up[0] @ down[0] >= -.05:
            return None
        delta[i] = .25 * (_TOP * up[0] + _SIDE * down[0])
    return delta[faces], lip[faces], crown[faces]


def _bevel(row, delta, lip, step):
    """Cut only edges from a moving lip to the cap or foot."""
    start, end = np.nonzero((delta[:, 1:2] > 0) & ~lip)
    basis = np.eye(3)
    cuts = (1 - step) * basis[start] + step * basis[end]
    weights = np.vstack((basis, cuts))
    vertices = geometry_relief.interpolate(row[None], weights)[0]
    vertices[:3, :3] += delta

    # The bevel tapers to a point at a pinned end.
    i, j = start[0], end[0]
    if len(start) == 1:
        other = 3 - i - j
        faces = [[i, 3, other], [3, j, other]]
    elif i == start[1]:
        faces = [[i, 3, 4], [3, j, end[1]], [3, end[1], 4]]
    else:
        faces = [[i, 3, 4], [3, j, 4], [i, 4, start[1]]]
    result = vertices[faces]
    return result if (i + 1) % 3 == j else result[:, ::-1]


def generate(rows, mesh):
    """Return the beveled curb or decline an incomplete assembly."""
    rows = np.asarray(rows, dtype=float)
    if (mesh not in _JOINTS or rows.ndim != 3
            or rows.shape[1:] != (3, 9) or not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    points, ids = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                            return_inverse=True)
    profile = _offsets(points, ids.reshape(-1, 3), mesh)
    if profile is None:
        return None
    delta, lip, crown = profile
    active = (delta[..., 1] > 0).any(1)
    parts = [rows[~active]]
    for i in np.flatnonzero(active):
        step = _TOP if crown[i].any() else _SIDE
        parts.append(_bevel(rows[i], delta[i], lip[i], step))
    return np.concatenate(parts)
