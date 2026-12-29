"""Round the exposed stone edges on Bastok's shop steps and door surrounds."""

import numpy as np

_SHOP = 0x3753288e05b05276
_TRIM = (0xbd449d8085ba9c9c, 0x29f2aaeb6ba88d77)
_RADIUS = .036
_JOINT = .009
_BYTES = np.arange(4, dtype=np.uint32) * 8


def _slices(poly, axis, cuts):
    """Cut a convex polygon while carrying all attributes across each edge."""
    lo, hi = min(v[axis] for v in poly), max(v[axis] for v in poly)
    for cut in cuts:
        if cut <= lo + 1e-8 or cut >= hi - 1e-8:
            continue
        left, right = [], []
        prev = poly[-1]
        for point in poly:
            a, b = prev[axis] - cut, point[axis] - cut
            if min(a, b) < -1e-8 and max(a, b) > 1e-8:
                # Compute shared vertices in the same order on both faces.
                start, end = (prev, point) if a < b else (point, prev)
                mid = start + (end - start) * (min(a, b) / -abs(a - b))
                left.append(mid)
                right.append(mid)
            if b <= 1e-8:
                left.append(point)
            if b >= -1e-8:
                right.append(point)
            prev = point
        yield left
        poly = right
    yield poly


def _split(vertices, first, second, axis, cuts):
    colors = (vertices[..., 6:7].astype(np.uint32) >> _BYTES) & 255
    data = np.concatenate((vertices, colors, first[..., None],
                           second[..., None]), axis=-1)
    faces = []
    for tri in data:
        for lower in _slices(tri, -2, [_RADIUS]):
            for upper in _slices(lower, -1, [_RADIUS]):
                for slab in _slices(upper, axis, cuts):
                    for k in range(2, len(slab)):
                        faces.append((slab[0], slab[k - 1], slab[k]))
    return np.array(faces)


def _steps(vertices):
    x, y, z = np.moveaxis(vertices[..., :3], -1, 0)
    levels = np.unique(y)
    if len(levels) != 3:
        return None
    base = y == levels[-1]
    spans = np.unique(x[base])
    if len(spans) != 7:
        return None
    front = [z[base & (x == stop)].min() for stop in spans]
    run = z - np.interp(x, spans, front)
    depth = run[y == levels[0]].min()

    # Use position across atlas seams. At a side cap the two edges must
    # meet exactly the same cuts as the tread and riser.
    lower = abs(y - levels[1]) + abs(run)
    upper = abs(y - levels[0]) + abs(run - depth)

    # Each span holds four slabs. Slightly deepen the roundover where
    # their corners meet, leaving the threshold and step height intact.
    joints = np.interp(np.arange(1, 24) / 4, np.arange(7), spans)
    cuts = (joints[:, None] + [-_JOINT, 0, _JOINT]).ravel()
    faces = _split(vertices, lower, upper, 0, cuts)
    edge = np.minimum(faces[..., -2], faces[..., -1])
    joint = np.min(abs(faces[..., 0:1] - joints), axis=-1)
    radius = _RADIUS * (1 - np.sqrt(.5)) + .005 * np.maximum(
        0, 1 - joint / _JOINT)
    faces[..., 1:3] += (radius * np.maximum(0, 1 - edge / _RADIUS))[..., None]
    return faces


def _moulding(vertices, axis):
    """Round the two exposed edges of a sloped stone strip."""
    x, y, z = np.moveaxis(vertices[..., :3], -1, 0)
    width = abs(x) if axis == 0 else y
    front = [z[y == stop].min() for stop in (y.min(), y.max())]
    depth = abs(z - np.interp(y, [y.min(), y.max()], front))
    first = width - width.min() + depth
    second = width.max() - width + depth

    # Taper to zero at both ends. Adjacent meshes use separate materials
    # and must retain the original contact line.
    along = 1 - axis
    start = vertices[..., along].min()
    end = vertices[..., along].max()
    taper = 3 * _RADIUS
    faces = _split(vertices, first, second, along, [start + taper, end - taper])
    span = faces[..., along]
    weight = np.clip(np.minimum(span - start, end - span) / taper, 0, 1)
    inset = np.maximum(0, _RADIUS - faces[..., -2:]) * (1 - np.sqrt(.5))
    lateral = (inset[..., 0] - inset[..., 1]) * weight
    if axis == 0:
        lateral *= np.sign(faces[..., 0])
    recess = inset.sum(axis=-1) * weight
    faces[..., axis] += lateral
    faces[..., 2] += recess

    # The broad faces carry the shop's painted lighting gradient. Only
    # tilt normals towards the stone edge where the roundover moves it.
    faces[..., 3 + axis] -= .5 * lateral / _RADIUS
    faces[..., 5] -= .5 * recess / _RADIUS
    return faces


def _trim(vertices):
    # Only the lintel crosses the doorway. Both pilasters share a profile.
    lintel = np.ptp(vertices[..., 0], axis=1) > 1
    if len(vertices) != 22 or lintel.sum() != 6:
        return None
    return np.concatenate((_moulding(vertices[~lintel], 0),
                           _moulding(vertices[lintel], 1)))


def architecture(vertices, mesh):
    """Return beveled shop architecture or None for unrecognized meshes."""
    if mesh == _SHOP:
        faces = _steps(vertices)
    elif mesh in _TRIM:
        faces = _trim(vertices)
    else:
        return None
    if faces is None:
        return None
    faces[..., 6] = np.sum(
        np.rint(faces[..., 9:13]).astype(np.uint32) << _BYTES, axis=-1)

    # The client uses clockwise triangles with negative Y up.
    a, b, c = faces[:, :, :3].transpose(1, 0, 2)
    normals = np.cross(c - a, b - a)
    area = np.linalg.norm(normals, axis=1)
    if np.any(area < 1e-9):
        return None
    if mesh == _SHOP:
        faces[..., 3:6] = (normals / area[:, None])[:, None, :]
    return faces[..., :9].copy()
