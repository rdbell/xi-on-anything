"""Round closed box meshes without joining unrelated texture islands."""

import numpy as np


def _box(points):
    """Derive the three local axes from one right triangle."""
    if len(np.unique(points.reshape(-1, 3), axis=0)) != 8:
        return None
    first = points[0]
    diagonal = np.linalg.norm(np.roll(first, -1, axis=0) - first, axis=1)
    start, end, corner = np.roll(first, -diagonal.argmax(), axis=0)
    x = start - corner
    x /= np.linalg.norm(x)
    z = np.cross(x, end - corner)
    if np.linalg.norm(z) < 1.e-8:
        return None
    z /= np.linalg.norm(z)
    axes = np.array([x, np.cross(z, x), z])
    local = (points - corner) @ axes.T
    low = local.min(axis=(0, 1))
    size = local.max(axis=(0, 1)) - low
    if size.min() < .001:
        return None
    unit = (local - low) / size
    bits = np.rint(unit).astype(int)
    if np.max(np.abs(unit - bits)) > .00002:
        return None
    if len(np.unique(bits.reshape(-1, 3), axis=0)) != 8:
        return None
    return corner + low @ axes, axes, size, bits


def _faces(vertices, bits):
    """Require two nonoverlapping triangles and one UV chart per side."""
    faces = {}
    winding = None
    for tri, coords in zip(vertices, bits):
        fixed = np.flatnonzero(np.ptp(coords, axis=0) == 0)
        if len(fixed) != 1:
            return None
        axis = fixed[0]
        side = coords[0, axis]
        normal = np.cross(coords[1] - coords[0], coords[2] - coords[0])
        sign = normal[axis] * (2 * side - 1)
        if not sign or winding not in (None, sign):
            return None
        winding = sign
        face = faces.setdefault((axis, side), {})
        for point, record in zip(coords, tri):
            key = tuple(np.roll(point, -axis)[1:])
            if key in face and not np.array_equal(face[key], record[6:]):
                return None
            face[key] = record[6:]
    if len(faces) != 6 or any(len(face) != 4 for face in faces.values()):
        return None
    # Bilinear sampling must preserve the original triangle UVs.
    for face in faces.values():
        a, b, c, d = [face[key][1:] for key in sorted(face)]
        if not np.allclose(a + d, b + c, rtol=0, atol=1.e-6):
            return None
    # Each directed edge must have a unique reversed edge.
    ids = bits @ np.array([4, 2, 1])
    edges = list(zip(ids.flat, np.roll(ids, -1, axis=1).flat))
    if len(set(edges)) != 36 or set(edges) != {(b, a) for a, b in edges}:
        return None
    return faces, winding


def _surface(origin, axes, size, radius):
    """Share positions and normals across texture seams at the rounded edges."""
    grid = np.indices((4, 4, 4)).transpose(1, 2, 3, 0)
    center = np.where(grid < 2, radius, size - radius)
    direction = (grid == 3).astype(float) - (grid == 0)
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    normals = direction / np.maximum(length, 1)
    positions = origin + (center + radius * normals) @ axes
    return np.concatenate([positions, normals @ axes], axis=-1)


def _attributes(face, distances):
    """Interpolate the four packed color channels independently."""
    bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    corners = np.array([face[tuple(pair)] for pair in bits])
    shift = np.arange(4, dtype=np.uint32) * 8
    colors = (corners[:, :1].astype(np.uint32) >> shift) & 255
    weights = np.where(bits, distances[:, None], 1 - distances[:, None])
    weights = weights.prod(axis=-1)
    channels = np.rint(weights @ colors).astype(np.uint32)
    packed = (channels << shift).sum(axis=1)
    return np.column_stack((packed, weights @ corners[:, 1:]))


def bevel(vertices, radius=None):
    """Return rounded box triangles or None for unsupported topology.

    Each triangle contains three rows of position, normal, packed BGRA
    and UV. The mesh must be in local units, before instance transforms.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 3 or vertices.shape[1:] != (3, 9):
        return None
    if not np.isfinite(vertices).all():
        return None
    colors = vertices[:, :, 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    points = vertices[:, :, :3]
    repeated = np.all(points == np.roll(points, 1, axis=1), axis=2)
    vertices = vertices[~repeated.any(axis=1)]
    if len(vertices) != 12:
        return None
    box = _box(vertices[:, :, :3])
    if not box:
        return None
    origin, axes, size, bits = box
    faces = _faces(vertices, bits)
    if not faces:
        return None
    charts, winding = faces
    if radius is None:
        radius = min(.02, .035 * size.min())
    if not 1.e-6 < radius < .5 * size.min():
        return None
    surface = _surface(origin, axes, size, radius)
    inset = radius / size
    fractions = np.array([np.zeros(3), inset, 1 - inset, np.ones(3)])
    output = []
    u, v = np.indices((4, 4)).reshape(2, -1)
    starts = (4 * u + v)[(u < 3) & (v < 3)]
    indices = starts[:, None, None] + np.array([[0, 4, 5], [0, 5, 1]])
    for (axis, side), face in charts.items():
        grid = np.roll([np.full(16, 3 * side), u, v], axis, axis=0)
        uv = np.column_stack((fractions[u, (axis + 1) % 3],
                              fractions[v, (axis + 2) % 3]))
        attrs = _attributes(face, uv)
        rows = np.column_stack((surface[tuple(grid)], attrs))
        order = indices if winding == 2 * side - 1 else indices[:, :, ::-1]
        output.append(rows[order].reshape(-1, 3, 9))
    return np.concatenate(output)
