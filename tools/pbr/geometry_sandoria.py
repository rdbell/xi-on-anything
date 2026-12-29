"""Round the shared stone planters and wooden casks in Southern San d'Oria."""

import numpy as np

from pbr import geometry_columns
from pbr import geometry_relief

_SOIL = 0xfdf2b57a93037410
_STONE = 0xe426bf08c9a8540f
_LIDS = 0x1d3c02f15ba605ad
_STAVES = 0x00a8e935d6cfda2c

PAIRS = (
    (_SOIL, 0x900e96f3b0da628c),
    (_STONE, 0xc77eca3fdfd44976),
    (_LIDS, 0xf7a31d541b6847c4),
    (_STAVES, 0x49c59c9b9bc01674),
)
GROUPS = (PAIRS[:2], PAIRS[2:])
PADDING = {}
_INSET_SCALE = .955
_COUNTS = {_SOIL: 8, _STONE: 80, _LIDS: 12, _STAVES: 80}


def _edges(rows, height):
    """Match the angular order across the seams of a painted strip."""
    mask = rows[..., 1] == height
    pair = rows[mask.sum(axis=1) == 2]
    if len(pair) != 8:
        return None
    edges = pair[pair[..., 1] == height].reshape(8, 2, 9)
    points = edges[..., [0, 2]]
    turn = np.linalg.det(points)
    if np.any(abs(turn) < .01):
        return None
    edges[turn < 0] = edges[turn < 0, ::-1]
    center = points.mean(axis=1)
    angles = np.arctan2(center[:, 1], center[:, 0])
    sectors = np.rint(angles * 4 / np.pi).astype(int) % 8
    if len(np.unique(sectors)) != 8:
        return None
    return edges[np.argsort(sectors)]


def _profile(index):
    """Follow the two painted bands at rows 14 to 17 and 46 to 49."""
    t = np.array([0., .38, .68, .735, .84, .89, 1.])
    lift = np.array([0., 0., 0., .009, .009, 0., 0.])
    slope = np.array([0., 0., .25, .35, -.35, -.25, 0.])
    if index == 0:
        return t, lift, slope
    if index == 2:
        return 1 - t[::-1], lift[::-1], -slope[::-1]
    return np.linspace(0., 1., 5), np.zeros(5), np.zeros(5)


def _strip(rows, levels, index):
    top, bottom = levels[index:index + 2]
    band = rows[(rows[..., 1].min(axis=1) == top) &
                (rows[..., 1].max(axis=1) == bottom)]
    a = _edges(band, top)
    b = _edges(band, bottom)
    if a is None or b is None:
        return None
    t, lift, slope = _profile(index)
    u = np.linspace(0., 1., 5)
    v = t[:, None]
    weights = np.stack(((1 - v) * (1 - u), (1 - v) * u, v * (1 - u),
                        v * u), axis=2)
    grid = geometry_relief.interpolate(np.concatenate((a, b), axis=1),
                                      weights.reshape(-1, 4))
    grid = grid.reshape(8, len(t), 5, 9)
    points = grid[..., [0, 2]]
    lengths = np.linalg.norm(points, axis=-1, keepdims=True)
    if lengths.min() < .1:
        return None
    ray = points / lengths
    # The closest pair in the market has 95.3 cm between its axes.
    # Keep the stave curve inside that clearance and meet the lid bevel.
    span = levels[-1] - levels[0]
    s = 2 * (grid[..., 1] - levels[0]) / span - 1
    radius = .472 - .101 * s * s + lift[:, None]
    curve = ray * radius[..., None]
    if index != 1:
        edge = 0 if index == 0 else -1
        end = points[:, edge]
        bend = 2 * u * (1 - u) * (1 / np.cos(np.pi / 8) - 1)
        curve[:, edge] = end + bend[:, None] * (end[:, :1] + end[:, -1:])
    grid[..., [0, 2]] = curve
    normal = grid[..., 3:6]
    # Retain the broad highlight XI paints across the shoulder.
    normal *= .60
    normal[..., [0, 2]] += .40 * ray
    normal[..., 1] += .40 * .404 * s / span - slope[:, None]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    start = np.arange(len(t) - 1)[:, None] * 5 + np.arange(4)
    faces = start[..., None, None] + np.array([[0, 1, 5], [5, 1, 6]])
    return grid.reshape(8, -1, 9)[:, faces].reshape(-1, 3, 9)


def generate(rows, mesh):
    """Rebuild the reviewed pieces while preserving each material chart."""
    rows = np.asarray(rows, dtype=float)
    if (rows.shape != (_COUNTS.get(mesh), 3, 9) or
            geometry_columns.rim_sides(rows) != 8):
        return None
    colors = rows[..., 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    if mesh != _STAVES:
        result = geometry_columns.round_rim(rows, 8)
        if result is not None:
            # Preserve the area of each octagonal inset and its mating rim.
            result[..., [0, 2]] *= _INSET_SCALE
        return result
    sides = np.ptp(rows[..., 1], axis=1) > .1
    levels = np.unique(rows[sides, :, 1])
    all_levels = np.unique(rows[..., 1])
    if sides.sum() != 48 or len(levels) != 4 or len(all_levels) != 6:
        return None
    parts = [geometry_columns.round_rim(rows[~sides], 8)]
    parts.extend(_strip(rows[sides], levels, i) for i in range(3))
    if any(part is None for part in parts):
        return None
    result = np.concatenate(parts)
    lip = np.isin(result[..., 1], all_levels[[1, -2]])
    result[..., [0, 2]] *= np.where(lip, _INSET_SCALE, 1.)[..., None]
    return result
