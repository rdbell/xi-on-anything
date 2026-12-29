"""Round stone bridge coping and the wooden spindles of garden fences."""

import numpy as np

_BRIDGE = (0x676df391d028af78, 0xfaab12f669a35482)
_FENCE = 0xb3290f45d2343826
PAIRS = tuple((mesh, 0xa78de73ab26b3b36) for mesh in _BRIDGE) + (
    (_FENCE, 0x8869f3dd365a4d6f),)


def _strip(grid, source):
    """Join a grid of rows in the same winding order as the source face."""
    a, b = grid[:-1], grid[1:]
    faces = np.stack([a[:, :-1], a[:, 1:], b[:, 1:], b[:, :-1]], axis=2)
    faces = faces[:, :, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 9)
    faces = faces[np.any(faces[:, 1, :3] != faces[:, 2, :3], axis=1)]
    x, y, z = source[:, :3]
    normal = np.cross(y - x, z - x)
    x, y, z = faces[0, :, :3]
    if np.dot(np.cross(y - x, z - x), normal) < 0:
        return faces[:, ::-1]
    return faces


def _quads(rows):
    """Pair the two triangles of a straight bay across the UV atlas."""
    groups = {}
    for tri in rows:
        key = (*tri[:, :3].min(0), *tri[:, :3].max(0))
        groups.setdefault(key, []).append(tri)
    for pair in groups.values():
        corners = np.unique(np.concatenate(pair), axis=0)
        if len(pair) != 2 or len(corners) != 4:
            return
        yield corners, pair[0]


def _coping(corners, source, crown, drop):
    """Sweep a half ellipse between the ridge and each shoulder."""
    corners = corners[np.lexsort((corners[:, 2], corners[:, 1]))]
    start, end = corners.reshape(2, 2, 9)
    if (np.any(start[:, 2] != end[:, 2]) or end[0, 1] <= start[0, 1]
            or start[1, 2] - start[0, 2] < .1):
        return None
    # A joint follows each original bay. Both halves of the bridge are
    # separate submeshes and must agree at the shared edge of each block.
    joint = .022 / (start[1, 2] - start[0, 2])
    distance = np.array([0., joint, 1 - joint, 1.])[:, None]
    lo = start[0] + distance * (start[1] - start[0])
    hi = end[0] + distance * (end[1] - end[0])
    recess = np.array([.012, 0., 0., .012])
    if abs(start[0, 1] - crown) < 1e-4:
        angle = np.linspace(0, np.pi / 2, 7)[:, None]
        u = np.sin(angle)
        grid = lo + u[..., None] * (hi - lo)
        grid[..., 1] = crown + drop * (1 - np.cos(angle)) + recess
        sign = np.sign(end[0, 0] - start[0, 0])
        grid[..., 0] -= sign * u * recess * .5
        grid[..., 3] = sign * drop * u
        grid[..., 4] = -abs(end[0, 0] - start[0, 0]) * np.cos(angle)
    else:
        u = np.array([0., .055, .13, 1.])[:, None]
        grid = lo + u[..., None] * (hi - lo)
        sign = np.sign(start[0, 3])
        grid[0, :, 0] -= sign * recess * .5
        grid[0, :, 1] += recess
        grid[1, :, 0] -= sign * recess * .35
        # Keep the original light gradient near the deck. Blend into the
        # rounded cap so the shoulder does not read as a hard crease.
        weight = np.array([1., .58, .38, 0.])[:, None]
        grid[..., 3] += weight * (sign - grid[..., 3])
        grid[..., 4] *= 1 - weight
        # Both bottom corners touch the deck. Leave the long shared edge
        # intact so it rasterizes identically in the adjoining mesh.
        grid[-1, 1] = grid[-1, 0]
        grid[-1, 2] = grid[-1, 3]
    grid[..., 5] = 0
    normals = grid[..., 3:6]
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    grid[..., 6] = start[0, 6]
    return _strip(grid, source)


def _bridge(rows):
    y = rows[..., 1]
    crown = y.min()
    top = y.min(axis=1) < crown + .2
    levels = np.unique(y[top])
    if len(levels) != 3 or len(np.unique(rows[top, :, 6])) != 1:
        return None
    drop = levels[1] - crown
    if not .01 < drop < .2 or levels[2] - crown < .5:
        return None
    pieces = []
    for corners, source in _quads(rows[top]):
        block = _coping(corners, source, crown, drop)
        if block is None:
            return None
        pieces.append(block)
    if 2 * len(pieces) != top.sum():
        return None
    return np.concatenate([rows[~top]] + pieces)


def _fence(rows):
    """Round each four-sided spindle without moving the surrounding rails."""
    span = np.ptp(rows[..., :3], axis=1)
    rods = ((span[:, 1] > .6) & (span[:, 0] < .055) &
            (span[:, 2] < .055))
    points = np.unique(rows[rods][:, :, [0, 2]].reshape(-1, 2), axis=0)
    if not points.size or len(points) % 4 or len(points) * 2 != rods.sum():
        return None
    rings = points.reshape(-1, 4, 2)
    centers = rings.mean(axis=1)
    radius = np.linalg.norm(rings - centers[:, None], axis=2)
    if not np.allclose(radius, radius.mean(axis=1, keepdims=True), rtol=.02):
        return None
    pieces = []
    for corners, source in _quads(rows[rods]):
        a, b = corners[np.lexsort((corners[:, 0], corners[:, 1]))].reshape(
            2, 2, 9)
        if (np.any(a[:, [0, 2]] != b[:, [0, 2]]) or
                np.any(corners[:, 6] != corners[0, 6])):
            return None
        index = np.argmin(np.linalg.norm(centers - a[0, [0, 2]], axis=1))
        u = np.linspace(0., 1., 4)[:, None]
        grid = np.stack((a[0] + u * (a[1] - a[0]),
                         b[0] + u * (b[1] - b[0])))
        delta = grid[..., [0, 2]] - centers[index]
        normal = delta / np.linalg.norm(delta, axis=2, keepdims=True)
        grid[..., [0, 2]] = centers[index] + normal * radius[index].mean()
        grid[..., [3, 5]] = normal
        grid[..., 4] = 0
        pieces.append(_strip(grid, source))
    if len(pieces) * 2 != rods.sum():
        return None
    return np.concatenate([rows[~rods]] + pieces)


def rails(rows, mesh):
    """Return the reviewed rail mesh or None when its profile is unknown."""
    if rows.shape[1:] != (3, 9) or not rows.size or not np.isfinite(rows).all():
        return None
    if mesh in _BRIDGE:
        return _bridge(rows)
    if mesh == _FENCE:
        return _fence(rows)
    return None
