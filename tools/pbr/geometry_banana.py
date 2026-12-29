"""Curve the paired leaves on Yuhtunga's banana trees.

Run with --game GAME --base DIR --out NEW to add the leaves to a copy of a
geometry set. The stem, crown and source vertices stay fixed. Use the old
set to undo the trial.
"""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import geometry_relief  # pylint: disable=wrong-import-position
from studio import study  # pylint: disable=wrong-import-position

ZONE = 123
PAIR = (0x3f929a52fa381396, 0x9666e00531b5424b)
_COUNT = 444
_SHEETS = 12
_FACES = 16
_STEPS = 2
_ROUND = .5
# The leaf's corner of the shared sheet. The crown and stem lie outside it.
_LEAF_UV = (.3, .625)


def leaf_mask(rows):
    """Mark the triangles that lie on the leaf artwork."""
    return (rows[..., 7:] < _LEAF_UV).all(axis=(1, 2))


def _sheets(rows):
    """Group triangles that share a corner, keeping both sides apart."""
    _, names = np.unique(rows.reshape(-1, 9)[:, [0, 1, 2, 7, 8]], axis=0,
                         return_inverse=True)
    names = names.reshape(-1, 3)
    group = np.arange(len(rows))
    while True:
        low = np.full(names.max() + 1, len(rows))
        np.minimum.at(low, names, group[:, None])
        after = low[names].min(axis=1)
        if np.array_equal(after, group):
            return [group == i for i in np.unique(group)]
        group = after


def _grid(sheet):
    """Return five rows of left margin, rib and right margin, or None."""
    corners = sheet.reshape(-1, 9)
    u, column = np.unique(corners[:, 7], return_inverse=True)
    v, row = np.unique(corners[:, 8], return_inverse=True)
    if len(sheet) != _FACES or len(u) != 3 or len(v) != 5:
        return None
    grid = np.full((5, 3, 3), np.nan)
    grid[row, column] = corners[:, :3]
    if (np.isnan(grid).any() or
            not np.array_equal(grid[row, column], corners[:, :3])):
        return None
    return u, v, grid


def _spline(knots, values, at):
    """Evaluate a natural cubic through rows of points."""
    size = np.diff(knots)
    system = np.eye(len(knots))
    known = np.zeros_like(values)
    slope = np.diff(values, axis=0) / size[:, None, None]
    for i in range(1, len(knots) - 1):
        system[i, i - 1:i + 2] = (size[i - 1], 2 * (size[i - 1] + size[i]),
                                  size[i])
        known[i] = 6 * (slope[i] - slope[i - 1])
    bend = np.linalg.solve(system, known.reshape(len(knots), -1))
    bend = bend.reshape(values.shape)
    i = np.clip(np.searchsorted(knots, at) - 1, 0, len(knots) - 2)
    h = size[i]
    b = (at - knots[i]) / h
    a = 1 - b
    a, b, h = (x[:, None, None] for x in (a, b, h))
    return (a * values[i] + b * values[i + 1] +
            ((a**3 - a) * bend[i] + (b**3 - b) * bend[i + 1]) * h**2 / 6)


def _surface(leaf, uv):
    """Smooth along the leaf, then round part of the sharp rib fold."""
    u, v, grid = leaf
    left, rib, right = np.moveaxis(_spline(v, grid, uv[:, 1]), 1, 0)
    side = np.where(uv[:, 0] < u[1], u[1] - u[0], u[2] - u[1])
    x = ((uv[:, 0] - u[1]) / side)[:, None]
    w = abs(x)
    fold = (left + right) / 2 - rib
    return (rib + w * (np.where(x < 0, left, right) - rib) -
            _ROUND * (w - w**2) * fold)


def _curve(sheet, leaf, steps):
    weights, faces = geometry_relief.lattice(steps)
    fine = geometry_relief.interpolate(sheet, weights)
    flat = fine.reshape(-1, 9)
    # Place each shared point once, so no pixel gaps open between faces.
    _, first, back = np.unique(flat[:, 7:].round(9), axis=0,
                               return_index=True, return_inverse=True)
    uv = flat[first, 7:]
    move = np.eye(2) * 1e-4
    across, along = (_surface(leaf, uv + d) - _surface(leaf, uv - d)
                     for d in move)
    normal = np.cross(across, along)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    side = (normal * flat[first, 3:6]).sum(axis=1)
    if not ((side > .1).all() or (side < -.1).all()):
        return None
    back = back.reshape(-1)
    flat[:, :3] = _surface(leaf, uv)[back]
    flat[:, 3:6] = (normal * np.sign(side)[:, None])[back]
    return fine[:, faces].reshape(-1, 3, 9)


def generate(rows, mesh, steps=_STEPS):
    """Curve the reviewed leaves and decline any other mesh."""
    rows = np.asarray(rows, dtype=float)
    if (mesh != PAIR[0] or rows.shape != (_COUNT, 3, 9) or
            not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    leaves = leaf_mask(rows)
    groups = _sheets(rows[leaves]) if leaves.any() else []
    if len(groups) != _SHEETS:
        return None
    parts = [rows[~leaves]]
    for group in groups:
        sheet = rows[leaves][group]
        leaf = _grid(sheet)
        part = _curve(sheet, leaf, steps) if leaf else None
        if part is None:
            return None
        parts.append(part)
    return np.concatenate(parts)


def _source(game):
    dat = geometry.zone.resolve_zone_dat(game, ZONE)
    if not dat:
        raise ValueError(f'Cannot resolve zone {ZONE}')
    _, models, textures, _ = geometry.zone.load_zone_dat(dat)
    for model in models.values():
        for sub in model['subs']:
            texture = textures.get(sub['tex_key'])
            if (texture and not sub['flags'] and
                    (sub['mesh_hash'], texture[0]) == PAIR):
                return geometry.triangles(sub)
    raise ValueError(f'Missing leaves {PAIR[0]:016x}')


def merge(base, out, blob):
    """Copy a geometry set and add the leaves beside its other meshes."""
    path = base / f'{ZONE}.xigeo'
    entries = study.entries(path, ZONE, payload=True) if path.exists() else {}
    if PAIR in entries:
        raise ValueError(f'{path} already has the banana leaves')
    entries[PAIR] = blob
    shutil.copytree(base, out)
    geometry.write_pack(out, ZONE, entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=(2, 3, 4),
                        default=_STEPS)
    args = parser.parse_args()
    rows = _source(args.game)
    faces = generate(rows, PAIR[0], args.steps)
    blob = geometry.encode(rows, faces)
    merge(args.base, args.out, blob)
    print(f'{len(rows)} -> {len(faces)} triangles in {args.out}')


if __name__ == '__main__':
    main()
