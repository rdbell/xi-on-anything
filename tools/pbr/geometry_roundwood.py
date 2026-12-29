"""Round the giant Yuhtunga trunks from their smooth corner normals.

Run with --game GAME --base DIR --out NEW to add the trunk to a copy of a
geometry set. The base ring, open limb ends and source vertices stay fixed.
"""

import argparse
import collections
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import geometry_relief  # pylint: disable=wrong-import-position

ZONE = 123
PAIR = (0xfa2774e069a6bbf2, 0x862f2ed6893277d0)
_COUNT = 256
_STEPS = 3


def _open_edges(points):
    """Mark edges with a single face. Return None for a broken surface."""
    names = [[tuple(p) for p in tri] for tri in points]
    edges = [[(tri[i], tri[(i + 1) % 3]) for i in range(3)] for tri in names]
    uses = collections.Counter(edge for tri in edges for edge in tri)
    if max(uses.values()) > 1:
        return None
    return np.array([[(b, a) not in uses for a, b in tri] for tri in edges])


def _handles(start, end, normal, fixed):
    """Lift the cubic handle beside each start into its tangent plane."""
    chord = end - start
    lift = (chord * normal).sum(axis=-1, keepdims=True) * normal
    return start + (chord - np.where(fixed[..., None], 0, lift)) / 3


def _curve(rows, fixed, weights):
    """Evaluate a cubic patch per triangle at barycentric weights."""
    points, normals = rows[..., :3], rows[..., 3:6]
    after = np.roll(points, -1, axis=1)
    ahead = _handles(points, after, normals, fixed)
    back = _handles(after, points, np.roll(normals, -1, axis=1), fixed)
    edge = (ahead.sum(axis=1) + back.sum(axis=1)) / 6
    middle = 1.5 * edge - .5 * points.mean(axis=1)
    follow = np.roll(weights, -1, axis=1)
    return (weights**3 @ points + 3 * (weights**2 * follow) @ ahead +
            3 * (weights * follow**2) @ back +
            6 * weights.prod(axis=1)[:, None] * middle[:, None])


def _weld(grid, points, weights):
    """Give both sides of an edge the same bits, so no pixel gaps open."""
    shared = {}
    for tri, corners in zip(grid, points):
        names = [tuple(p) for p in corners]
        for point, weight in zip(tri, weights):
            if weight.all():
                continue
            key = frozenset((names[i], weight[i]) for i in range(3)
                            if weight[i])
            point[:] = shared.setdefault(key, point.copy())


def curve(rows, steps=_STEPS):
    """Subdivide a welded triangle list with one normal per position."""
    rows = np.asarray(rows, dtype=float)
    if (rows.ndim != 3 or rows.shape[1:] != (3, 9) or not rows.size or
            not np.isfinite(rows).all()):
        return None
    color = rows[..., 6]
    if np.any((color < 0) | (color > 0xffffffff) | (color % 1 != 0)):
        return None
    if np.any(abs(np.linalg.norm(rows[..., 3:6], axis=2) - 1) > .001):
        return None
    normals = {}
    for vertex in rows.reshape(-1, 9):
        normal = tuple(vertex[3:6])
        if normals.setdefault(tuple(vertex[:3]), normal) != normal:
            return None
    fixed = _open_edges(rows[..., :3])
    if fixed is None:
        return None
    weights, faces = geometry_relief.lattice(steps)
    grid = geometry_relief.interpolate(rows, weights)
    grid[..., :3] = _curve(rows, fixed, weights)
    _weld(grid[..., :3], rows[..., :3], weights)
    size = np.linalg.norm(grid[..., 3:6], axis=2, keepdims=True)
    grid[..., 3:6] /= np.maximum(size, 1e-12)
    return grid[:, faces].reshape(-1, 3, 9)


def generate(rows, mesh):
    """Round the reviewed trunk and decline any other mesh."""
    if mesh != PAIR[0] or len(rows) != _COUNT:
        return None
    return curve(rows)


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
    raise ValueError(f'Missing trunk {PAIR[0]:016x}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if (args.base / f'{ZONE}.xigeo').exists():
        parser.error(f'Merge with the existing zone {ZONE} file instead')
    rows = _source(args.game)
    faces = generate(rows, PAIR[0])
    blob = geometry.encode(rows, faces)
    shutil.copytree(args.base, args.out)
    geometry.write_pack(args.out, ZONE, {PAIR: blob})
    print(f'{len(rows)} -> {len(faces)} triangles in {args.out}')


if __name__ == '__main__':
    main()
