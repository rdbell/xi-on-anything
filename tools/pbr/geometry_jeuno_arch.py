"""Fit the tower walls and stone openings along Jeuno's three streets."""

import numpy as np

from pbr import geometry_columns
from pbr import geometry_relief

_BASE = 0xd43d96d18070318a

# Each entry records the texture, source triangles and directed edges to cut.
_TOWERS = {
    _BASE: (0x0946e0099124f665, 189, 144),
    0x947a1ecfbe7a3711: (0x0946e0099124f665, 205, 242),
    0x0ff861329d57a2c3: (0x0946e0099124f665, 28, 48),
}
_UPPER = 0x1886e741a79e69e5
_AVENUE = 0xfb3a11ed95de3283
_HARBOR = 0x58b48b5031e16758
_RINGS = {
    _UPPER: (0x1ff9a7bd5657e0d7, 118, 140),
    _AVENUE: (0x84ea370d771263b4, 118, 140),
    _HARBOR: (0x84ea370d771263b4, 118, 140),
}
_LOWER = {
    0x5cf7e8c2792dda28: (0xa30e6c88877e89f4, 166, 32),
    0x14b4d692b2f25112: (0xccda9b471e51feb5, 144, 192),
}
_ARCADE = {
    0x8be5d80c93df8400: (0xaa17bae1626c7dd7, 84, 40),
    0x95bfa354d1eed8c5: (0x2b85527f94c2dc58, 160, 120),
}
_PORT = {
    0x209cfcce8544cad5: (0x30a98c35d34cbef9, 113, 5),
    0xb9f5b98c4dc44aa7: (0xaa17bae1626c7dd7, 89, 5),
    0x9508b34be95cf785: (0xef05ed69d426d1c5, 186, 240),
    0x3e71e24b092a713b: (0x30a98c35d34cbef9, 55, 41),
    0x5ecc6b5c54a26c74: (0xaa17bae1626c7dd7, 179, 73),
}
# The recessed shop has a brick face and a stone base. The last
# value counts the corners on its two outside edges.
_JAMBS = {
    0x57e5822320d09646: (0xa30e6c88877e89f4, 18, 19),
    0x8b22bc1eddacd216: (0xc9d6555ae74bfee2, 24, 6),
}
_REVIEWED = {**_TOWERS, **_RINGS, **_LOWER, **_ARCADE, **_PORT, **_JAMBS}
_STEPS = 4


def _pairs(keys):
    return tuple((mesh, _REVIEWED[mesh][0]) for mesh in keys)


PAIRS = {
    244: _pairs((*_TOWERS, _UPPER)),
    245: _pairs((*_TOWERS, _AVENUE, *_LOWER, *_JAMBS)),
    246: _pairs((*_TOWERS, _HARBOR, *_ARCADE, *_PORT)),
}


def _next(values):
    return np.roll(values, -1, axis=1)


def _mid(values):
    return .5 * (values + _next(values))


def _inside(points, selected):
    """Pin edges where a separate model meets the tower or its stone ring."""
    ends = zip(points[selected], _next(points)[selected])
    edges = [(tuple(a), tuple(b)) for a, b in ends]
    shared = set(edges)
    selected[selected] = [(b, a) in shared for a, b in edges]
    return selected


def _chords(u, v, band, low, high):
    angle = np.degrees(np.arctan2(u, -v))
    sweep = abs(angle - _next(angle))
    return band & _next(band) & (sweep > low) & (sweep < high)


def _offsets(points, mesh):
    """Fit each chord midpoint to the mean radius of its two endpoints."""
    x, y, z = np.moveaxis(points, 2, 0)
    scale = 1.
    if mesh in _TOWERS:
        axes, u, v = (0, 2), x, z
        edges = _chords(u, v, (y >= -55.15) & (y < 5), 3, 12)
        edges = _inside(points, edges)
    elif mesh in _ARCADE:
        # The two elliptical openings have separate inner and outer bands.
        axes, u, v = (0, 1), x - 8 * np.sign(x), y + 8.08
        scale = .6
        radius = np.hypot(u * scale, v)
        arch = (y < -8.06) & (z > -.01)
        inner = arch & (radius > 1.95) & (radius < 2.45)
        outer = arch & (radius > 2.7) & (radius < 3.4)
        edges = _chords(u * scale, v, inner, 10, 25)
        edges |= _chords(u * scale, v, outer, 10, 25)
        edges &= np.sign(x) == _next(np.sign(x))
    elif mesh in _LOWER:
        axes, u, v = (2, 1), z, y + 6.2
        radius = np.hypot(u, v)
        arch = (radius > 3.2) & (radius < 4.02) & (y < -6.18)
        edges = _chords(u, v, arch & (abs(z) > .2), 9, 18)
    else:
        axis = 0 if mesh == _UPPER else 2
        axes, u, v = (axis, 1), points[..., axis], y + 8
        radius = np.hypot(u, v)
        arch = (radius > 3.2) & (radius < 6.35) & (v < .025)
        edges = _chords(u, v, arch & (abs(u) > .25), 9, 24)
        edges &= np.sign(u) == _next(np.sign(u))
        if mesh in _RINGS:
            edges = _inside(points, edges)
        else:
            edges &= (x < 7.99) | (_next(x) < 7.99)

    a, b = _mid(u), _mid(v)
    length = np.hypot(a * scale, b)
    bend = _mid(np.hypot(u * scale, v)) / np.maximum(length, 1e-6) - 1
    if mesh in _PORT:
        # The two mirrored halves meet on the original plane at X = 8.
        bend *= np.clip((8 - _mid(x)) / 4, 0, 1)
    delta = np.zeros_like(points)
    delta[..., axes[0]] = a * bend * edges
    delta[..., axes[1]] = b * bend * edges
    return edges, delta


def _tower_normals(rows):
    """Follow the cylinder on outward faces and retain the buttress slopes."""
    rows = rows.copy()
    ray = rows[..., [0, 2]]
    ray /= np.maximum(np.linalg.norm(ray, axis=2, keepdims=True), 1e-6)
    normal = rows[..., [3, 5]]
    length = np.linalg.norm(normal, axis=2, keepdims=True)
    facing = (ray * normal).sum(axis=2, keepdims=True)
    weight = .86 * np.clip((facing - .895) / .07, 0, 1)
    tilt = normal * (1 - weight) + weight * length * ray
    size = np.linalg.norm(tilt, axis=2, keepdims=True)
    rows[..., [3, 5]] = tilt * length / np.maximum(size, 1e-6)
    return rows


def _split(rows, edges, offsets):
    """Cut matching positions on both sides of a UV or material seam."""
    parts = []
    for pattern in np.unique(edges, axis=0):
        take = (edges == pattern).all(axis=1)
        if not pattern.any():
            parts.append(rows[take])
            continue
        if pattern.all():
            grid, faces = geometry_relief.lattice(_STEPS)
            weights = grid[faces].reshape(-1, 3)
        else:
            fans = geometry_columns.arc_weights(list(pattern), _STEPS)
            weights = fans.reshape(-1, 3)
        vertices = geometry_relief.interpolate(rows[take], weights)
        # Quadratic edge weights vanish at every original corner.
        vertices[..., :3] += (4 * weights * _next(weights)) @ offsets[take]
        normal = vertices[..., 3:6]
        size = np.linalg.norm(normal, axis=2, keepdims=True)
        if np.any(size < .1):
            return None
        normal /= size
        parts.append(vertices.reshape(-1, 3, 9))
    return np.concatenate(parts)


def _jambs(rows, count):
    """Overlap the adjoining wall where placement rounding lets sky through."""
    x = rows[..., 0]
    edge = abs(x) > 2.89
    ends = np.unique(rows[edge][:, [0, 2]], axis=0)
    if (edge.sum() != count or ends.shape != (2, 2) or
            not np.allclose(ends, [[-2.901, -.499], [2.899, -.499]])):
        return None
    result = rows.copy()
    result[..., 0][edge] += .003 * np.sign(x[edge])
    result[..., 2][edge] -= .002
    return result


def generate(rows, mesh):
    """Refine a reviewed local profile with its original charts and colors."""
    rows = np.asarray(rows, dtype=float)
    if mesh not in _REVIEWED:
        return None
    _, count, cuts = _REVIEWED[mesh]
    if rows.shape != (count, 3, 9) or not np.isfinite(rows).all():
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    if mesh in _JAMBS:
        return _jambs(rows, cuts)
    edges, offsets = _offsets(rows[..., :3], mesh)
    if edges.sum() != cuts:
        return None
    if mesh in _TOWERS:
        rows = _tower_normals(rows)
    if mesh == _BASE:
        # One strip collapses to a single UV at its inner corner. Carry
        # the width from the opposite end across the shared diagonal.
        first, second = rows[153:155]
        if (not np.array_equal(first[1:], second[[0, 2]]) or
                not np.array_equal(first[0, 7:], first[1, 7:])):
            return None
        width = second[1, 7:] - second[2, 7:]
        first[1, 7:] = second[0, 7:] = first[0, 7:] + width
    return _split(rows, edges, offsets)
