"""Follow the original clay and wood profiles on Windurst pottery."""

import numpy as np

from pbr import geometry_columns
from pbr import geometry_relief

_FOOTED = 0x855632e274901008
_CUP = 0xa7330c915d16c35a
_JAR = 0x586fad7aaff0281a
_CROCK = 0xef2d2ed0a55f5cd1
_COVER = 0x4182bf8b2db31588
_LIDDED = 0xccacf99a2f9595ef

PAIRS = (
    (_FOOTED, 0x3a3536ef280f6a49),
    (_CUP, 0x3a3536ef280f6a49),
    (_JAR, 0x3a3536ef280f6a49),
    (_CROCK, 0x3a3536ef280f6a49),
    (_COVER, 0x3a66d91f8b0323e2),
    (_LIDDED, 0x3a3536ef280f6a49),
)
WATERS_PAIRS = (
    (0xfe9c7b088932d9b8, 0x8f7e5f07939f31cd),
    (0xebfd8ee59d696729, 0x8f7e5f07939f31cd),
    (0xb054713307f0c6b6, 0x8f7e5f07939f31cd),
    (0x1baaa3de001795a1, 0x8f7e5f07939f31cd),
    (0xfe45fb1a75b80181, 0x135eb1933532f806),
    (0xfc65813194d0bc05, 0x8f7e5f07939f31cd),
)
# The two districts share shapes but use different colors and UV layouts.
_SHAPES = {mesh: shape for pairs in (PAIRS, WATERS_PAIRS)
           for (mesh, _), (shape, _) in zip(pairs, PAIRS)}
GROUPS = (PAIRS[3:5],)
WATERS_GROUPS = (WATERS_PAIRS[3:5],)
PADDING = {}
_COUNT = {_FOOTED: 124, _CUP: 128, _JAR: 130, _CROCK: 120,
          _COVER: 34, _LIDDED: 102}


def _belly(rows, sides):
    """Fit each band to the slopes stored in its two rings of normals."""
    levels = rows[..., 1]
    height = np.ptp(levels, axis=1, keepdims=True)
    if len(rows) != 10 * sides or height.min() < .001:
        return None
    radius = np.linalg.norm(rows[..., [0, 2]], axis=-1)
    normal = np.linalg.norm(rows[..., [3, 5]], axis=-1)
    if radius.min() < .001 or normal.min() < .01:
        return None

    rings, index = np.unique(levels, return_inverse=True)
    index = index.reshape(levels.shape)
    high = index.min(axis=1, keepdims=True)
    low = index.max(axis=1, keepdims=True)
    if len(rings) != 6 or np.any(low - high != 1):
        return None
    slope = -rows[..., 4] / normal
    profile = []
    for y in rings:
        r = radius[levels == y]
        if np.ptp(r) > .001:
            return None
        profile.append((r.mean(), slope[levels == y].mean()))
    radii, slopes = np.asarray(profile).T
    r0, r1 = radii[high], radii[low]
    m0, m1 = slopes[high], slopes[low]

    weights, faces = geometry_relief.lattice(3)
    grid = geometry_relief.interpolate(rows, weights)
    t = (index == low) @ weights.T
    delta = r1 - r0
    bend = (1 - t) * (height * m0 - delta) - t * (height * m1 - delta)
    target = r0 + t * delta + t * (1 - t) * bend

    # Match the lip at the rim and follow the radius between rings.
    unit = rows[..., [0, 2]] / radius[..., None]
    step = (unit * np.roll(unit, 1, axis=1)).sum(axis=-1)
    chord = np.isclose(step, np.cos(2 * np.pi / sides), atol=.001)
    if np.any(chord.sum(axis=1) != 2) or not np.allclose(step[~chord], 1):
        return None
    ray = weights @ unit
    length = np.linalg.norm(ray, axis=-1)
    points = rows[..., [0, 2]]
    arc = 1 / np.cos(np.pi / sides) - 1
    offset = (points + np.roll(points, -1, axis=1)) * (.5 * arc)
    bend = 4 * weights * np.roll(weights, -1, axis=1)
    edge = grid[..., [0, 2]] + bend @ offset
    grid[..., [0, 2]] = np.where(
        ((t == 0) | (t == 1))[..., None], edge,
        ray * (target / length)[..., None])
    return grid[:, faces].reshape(-1, 3, 9)


def project_lid(board, rim):
    """Keep wood grain straight across the curved edge of a flat lid."""
    top = board[..., 1].min()
    cap = board[(board[..., 1] == top).all(axis=1)].reshape(-1, 9)
    mask = (rim[..., 1] == top).all(axis=1)
    if not cap.size or not mask.any():
        return False
    local = cap[:, [0, 2]]
    uv = cap[:, 7:9]
    axes, _, rank, _ = np.linalg.lstsq(
        local - local.mean(0), uv - uv.mean(0), rcond=None)
    projected = rim[mask][..., [0, 2]] @ axes
    low = projected.min(axis=(0, 1))
    extent = projected.max(axis=(0, 1)) - low
    if rank != 2 or np.any(extent < 1e-6):
        return False
    # Other surfaces share this atlas. Stay within the painted board.
    rim[mask, :, 7:9] = uv.min(0) + (projected - low) / extent * np.ptp(uv, 0)
    return True


def generate(rows, mesh):
    """Reconstruct curved clay sides while keeping the square lid handles."""
    mesh = _SHAPES.get(mesh)
    rows = np.asarray(rows, dtype=float)
    if (rows.shape[1:] != (3, 9) or len(rows) != _COUNT.get(mesh) or
            not np.isfinite(rows).all()):
        return None
    colors = rows[..., 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    if mesh == _COVER:
        # Fit a round lid within the footprint of the hexagonal board.
        board = np.linalg.norm(rows[..., [0, 2]], axis=-1).max(axis=1) > .1
        rim = geometry_columns.round_rim(rows[board], 6)
        if rim is None:
            return None
        rim[..., [0, 2]] *= .90
        if not project_lid(rows[board], rim):
            return None
        return np.concatenate((rim, rows[~board]))
    if mesh not in (_JAR, _CROCK):
        return geometry_columns.round_rim(rows, 10)
    sides = 10 if mesh == _JAR else 12
    outside = np.ptp(rows[..., 1], axis=1) > .001
    outside &= np.linalg.norm(rows[..., [0, 2]], axis=-1).min(axis=1) > .01
    body = _belly(rows[outside], sides)
    if body is None or outside.all():
        return body
    lip = geometry_columns.round_rim(rows[~outside], sides)
    if lip is None:
        return None
    return np.concatenate((body, lip))
