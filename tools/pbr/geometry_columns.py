"""Reconstruct round profiles from the chords of low-sided meshes."""

import numpy as np

from pbr import geometry_relief

_BASE = 0x8a5ecba0a44fd1ce
_POST = 0xfbef536e12703332
_FOOT = 0x3be36a70568e6f6f
_RIM = 0xffd85e1cd656a029
_BARREL = 0xc0e395f5c5c707d0
_POT = 0x30d996ac2e82057c

PAIRS = (
    (_BASE, 0x846a0d5e2242f2c2),
    (_POST, 0x2358ff05527ca187),
    (_FOOT, 0x02d13744ae384863),
    (_RIM, 0x846a0d5e2242f2c2),
    (_BARREL, 0x8e29d869093cf0f9),
    (_POT, 0xbed05762455b12cc),
)
PADDING = {_BASE: .053, _POST: .053}
_SIDES = {_BASE: 6, _POST: 6, _FOOT: 8, _RIM: 8, _BARREL: 8, _POT: 6}
_SEGMENTS = {6: 6, 8: 4, 10: 3, 12: 3}


def rim_sides(rows):
    """Count the sides of a regular rim around the local Y axis."""
    if not rows.size or rows.shape[1:] != (3, 9) or not np.isfinite(rows).all():
        return 0
    points = rows[..., [0, 2]]
    top = rows[..., 1] == rows[..., 1].min()
    radius = np.linalg.norm(points, axis=-1)
    outer = radius[top].max()
    if outer < .001:
        return 0
    rim = top & (abs(radius - outer) < .001 * outer)
    ring, indices = np.unique(points[rim], axis=0, return_inverse=True)
    count = len(ring)
    if count not in _SEGMENTS:
        return 0
    angles = np.arctan2(ring[:, 1], ring[:, 0])
    order = np.argsort(angles)
    gaps = np.diff(np.r_[angles[order], angles[order[0]] + 2 * np.pi])
    if np.max(abs(gaps - 2 * np.pi / count)) > .001:
        return 0
    labels = np.full(rim.shape, -1)
    labels[rim] = indices.ravel()
    edges = set(zip(labels.flat, np.roll(labels, -1, axis=1).flat))
    for a, b in zip(order, np.roll(order, 1)):
        if (a, b) not in edges and (b, a) not in edges:
            return 0
    return count


def _arcs(rows, sides, mesh):
    """Find adjacent radial spokes and the offset at each chord midpoint."""
    points = rows[..., [0, 2]]
    radius = np.linalg.norm(points, axis=-1, keepdims=True)
    direction = points / np.maximum(radius, .001)
    other = np.roll(direction, -1, axis=1)
    chord = np.abs((direction * other).sum(-1) - np.cos(2 * np.pi / sides))
    active = chord < .001
    if mesh == _FOOT:
        # Only the lip touches the vessel. Keep the four carved feet.
        lip = rows[..., 1] == rows[..., 1].min()
        active &= lip & np.roll(lip, -1, axis=1)
    midpoint = (points + np.roll(points, -1, axis=1)) * .5
    offset = midpoint * (1 / np.cos(np.pi / sides) - 1)
    return offset * active[..., None]


def arc_weights(active, steps):
    """Cut only the curved edges, leaving shared straight edges intact."""
    count = sum(active)
    if not count:
        return np.eye(3)[None]
    corners = np.eye(3)
    if count == 1:
        a, b, c = np.roll(corners, -active.index(True), axis=0)
        edge = np.linspace(a, b, steps + 1)
        return np.asarray([(p, q, c) for p, q in zip(edge, edge[1:])])

    # Both arcs begin at the corner opposite the straight edge.
    a, b, c = np.roll(corners, -active.index(False), axis=0)
    left = np.linspace(c, a, steps + 1)
    right = np.linspace(c, b, steps + 1)
    faces = [(c, left[1], right[1])]
    for i in range(1, steps):
        faces.append((left[i], left[i + 1], right[i]))
        faces.append((right[i], left[i + 1], right[i + 1]))
    return np.asarray(faces)


def _strip(rows, offsets, weights, mesh):
    """Interpolate the original charts and packed vertex colors separately."""
    grid = geometry_relief.interpolate(rows, weights)
    # Quadratic edge weights agree across UV charts and vanish at corners.
    bend = 4 * weights * np.roll(weights, -1, axis=1)
    delta = bend @ offsets
    if _SIDES.get(mesh) == 6:
        # Match the perimeter of the original hexagon.
        delta += (3 / np.pi - 1) * (grid[..., [0, 2]] + delta)
        if mesh == _POST:
            fade = np.clip((grid[..., 1] - rows[..., 1].min()) / .2, 0, 1)
            delta *= fade[..., None]
    grid[..., [0, 2]] += delta
    return grid.reshape(-1, 3, 9)


def columns(rows, mesh):
    """Return a radial refinement of a reviewed local triangle list."""
    rows = np.asarray(rows, dtype=float)
    if (mesh not in _SIDES or rows.shape[1:] != (3, 9) or
            not 0 < len(rows) <= 512):
        return None
    if rim_sides(rows) != _SIDES[mesh]:
        return None
    colors = rows[..., 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    if mesh == _BARREL and len(rows) == 88:
        return _barrel(rows)
    return round_rim(rows, _SIDES[mesh], mesh)


def round_rim(rows, sides, mesh=None):
    """Bend adjacent chords on a local axis, including partial UV charts."""
    rows = np.asarray(rows, dtype=float)
    if (sides not in _SEGMENTS or rows.shape[1:] != (3, 9) or
            not rows.size or not np.isfinite(rows).all()):
        return None
    offsets = _arcs(rows, sides, mesh)
    active = offsets.any(axis=2)
    if not active.any() or active.all(axis=1).any():
        return None

    steps = _SEGMENTS[sides]
    if mesh == _POST:
        # The shaft needs intermediate levels to taper into the metal cap.
        weights, faces = geometry_relief.lattice(steps)
        return _strip(rows, offsets, weights[faces].reshape(-1, 3), mesh)
    parts = []
    for pattern in np.unique(active, axis=0):
        selected = (active == pattern).all(axis=1)
        weights = arc_weights(list(pattern), steps).reshape(-1, 3)
        parts.append(_strip(rows[selected], offsets[selected], weights, mesh))
    return np.concatenate(parts)


def _hoop(index):
    """Sample the painted iron on each side of a band."""
    t = np.array([0, .095, .126, .21, .57, 1.])
    step = np.array([.009, .009, 0, 0, 0, 0])
    slope = np.array([0, -.45, -.35, 0, 0, 0])
    # The upper chart ends at texel 15, one texel before the next begins.
    if index == 0:
        t[1:3] = [.045, .068]
    if index % 2 == 0:
        return 1 - t[::-1], step[::-1], -slope[::-1]
    return t, step, slope


def _panel(panel, levels, coeff):
    corners = np.unique(panel, axis=0)
    if len(corners) != 4:
        return None
    index = np.searchsorted(levels, corners[:, 1].min())
    if index >= 4:
        return None
    t, step, slope = _hoop(index)
    u = np.linspace(0, 1, 5)[:, None]
    arcs = []
    for y in levels[index:index + 2]:
        pair = corners[corners[:, 1] == y]
        if len(pair) != 2:
            return None
        a, b = pair if np.linalg.det(pair[:, [0, 2]]) > 0 else pair[::-1]
        arc = (1 - u) * a + u * b
        # The upper edge shares the same quadratic arc as the lid.
        bend = 2 * u * (1 - u) * (1 / np.cos(np.pi / 8) - 1)
        arc[:, [0, 2]] += bend * (a + b)[[0, 2]]
        arcs.append(arc)

    v = t[:, None, None]
    grid = (1 - v) * arcs[0] + v * arcs[1]
    height = levels[-1] - levels[0]
    s = 2 * (grid[:, 0, 1] - levels[0]) / height - 1
    radius = np.polynomial.polynomial.polyval(s * s, coeff) + step
    points = grid[..., [0, 2]]
    lengths = np.linalg.norm(points, axis=-1, keepdims=True)
    if lengths.min() < .001:
        return None
    unit = points / lengths
    points[1:-1] = unit[1:-1] * radius[1:-1, None, None]
    points[[0, -1]] += unit[[0, -1]] * step[[0, -1], None, None]
    grid[..., [0, 2]] = points
    normal = grid[..., 3:6]
    normal[..., [0, 2]] = unit
    gradient = 4 * s * (coeff[1] + 2 * coeff[2] * s * s) / height
    normal[..., 1] = -(gradient + slope)[:, None]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    grid[..., 6] = panel[0, 6]
    idx = (np.arange(len(t) - 1)[:, None] * 5 + np.arange(4)).reshape(-1, 1, 1)
    faces = idx + np.array([[0, 1, 5], [5, 1, 6]])
    return grid.reshape(-1, 9)[faces].reshape(-1, 3, 9)


def _barrel(rows):
    """Fit a symmetric stave profile through the five authored radii."""
    sides = np.ptp(rows[..., 1], axis=1) > .1
    if sides.sum() != 64 or np.ptp(rows[sides, :, 6]):
        return None
    panels = rows[sides].reshape(-1, 6, 9)
    levels = np.unique(panels[..., 1])
    if len(levels) != 5:
        return None
    radius = np.linalg.norm(panels[..., [0, 2]], axis=-1)
    profile = [radius[panels[..., 1] == h].mean() for h in levels]
    coeff = np.polynomial.polynomial.polyfit(np.linspace(-1, 1, 5)**2,
                                            profile, 2)
    parts = [round_rim(rows[~sides], 8)]
    parts.extend(_panel(panel, levels, coeff) for panel in panels)
    if any(part is None for part in parts):
        return None
    return np.concatenate(parts)
