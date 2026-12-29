"""Round the fallen Jugner logs without touching their stubs or cut ends.

Run with --game GAME --base DIR --out NEW to add zone 104 to a copy of a
geometry set. The renderer never replaces two-sided parts. The curved bark
goes in each log's one-sided part and covers the flat bark of the other.
"""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import geometry_relief  # pylint: disable=wrong-import-position
from pbr import geometry_roundwood  # pylint: disable=wrong-import-position

ZONE = 104
TEXTURE = 0xc8c89b7359fb867d
# One-sided part, then the two-sided part whose bark it also covers.
LOGS = {
    0x496782c66f7e8edc: (103, None, 0),
    0xbabfc64dfd0f9241: (26, 0xa74a39b19ac64501, 74),
}
PAIRS = tuple((mesh, TEXTURE) for mesh in LOGS)
_STEPS = 3
_TRUNK = .7
# Players stand on the flat tops, so the bark may only rise this far.
_RISE = .02
_END = np.array([[128, 192], [192, 312]]) / 512


def _bend_normals(rows):
    """Average the faces around each point, so ends and stubs have no pull."""
    points = rows[..., :3]
    faces = np.cross(points[:, 2] - points[:, 0], points[:, 1] - points[:, 0])
    total = {}
    for corners, face in zip(points, faces):
        for i, point in enumerate(corners):
            a = corners[(i + 1) % 3] - point
            b = corners[(i + 2) % 3] - point
            angle = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
            unit = face / np.linalg.norm(face)
            key = tuple(point)
            total[key] = total.get(key, 0) + angle * unit
    result = rows.copy()
    for vertex in result.reshape(-1, 9):
        normal = total[tuple(vertex[:3])]
        vertex[3:6] = normal / np.linalg.norm(normal)
    return result


def _split(rows):
    """Divide flat faces like the curved ones, so their edges can meet."""
    weights, faces = geometry_relief.lattice(_STEPS)
    grid = geometry_relief.interpolate(rows, weights)
    size = np.linalg.norm(grid[..., 3:6], axis=2, keepdims=True)
    grid[..., 3:6] /= np.maximum(size, 1e-12)
    return grid[:, faces].reshape(-1, 3, 9)


def _weld(faces):
    shared = {}
    for vertex in faces.reshape(-1, 9):
        key = tuple(vertex[:3].round(6) + 0.)
        vertex[:3] = shared.setdefault(key, vertex[:3].copy())
    return faces


def _trunk(rows):
    """Pick the bark around the main axis, without stubs and cut ends."""
    uv = rows[..., 7:].mean(axis=1) % 1
    end = ((uv >= _END[0]) & (uv <= _END[1])).all(axis=1)
    return (abs(rows[..., 0]) < _TRUNK).all(axis=1) & ~end


def generate(own, other, mesh):
    """Build the one-sided part and its bark shell. Decline other meshes.

    Args:
        own: Triangles of the one-sided part.
        other: Triangles of the two-sided part, or None if it has no trunk.
        mesh: Hash of the one-sided part.

    Returns:
        The flat source faces and their replacement, or None.
    """
    if mesh not in LOGS:
        return None
    count, _, extra = LOGS[mesh]
    if len(own) != count or (0 if other is None else len(other)) != extra:
        return None
    if other is not None:
        own = np.concatenate([own, other[_trunk(other)]])
    trunk = _trunk(own)
    if not np.isfinite(own).all() or not trunk.any():
        return None
    curved = geometry_roundwood.curve(_bend_normals(own[trunk]), _STEPS)
    if curved is None:
        return None
    flat = _split(own[trunk])
    rise = np.maximum(flat[..., 1] - curved[..., 1], 0)
    curved[..., 1] += rise - _RISE * np.tanh(rise / _RISE)
    curved[..., 3:6] = flat[..., 3:6]
    source = np.concatenate([own[trunk], own[~trunk]])
    return source, _weld(np.concatenate([curved, _split(own[~trunk])]))


def _source(game):
    """Read both parts of every log, keyed by mesh hash."""
    dat = geometry.zone.resolve_zone_dat(game, ZONE)
    if not dat:
        raise ValueError(f'Cannot resolve zone {ZONE}')
    _, models, textures, _ = geometry.zone.load_zone_dat(dat)
    wanted = set(LOGS) | {log[1] for log in LOGS.values() if log[1]}
    parts = {}
    for model in models.values():
        for sub in model['subs']:
            texture = textures.get(sub['tex_key'])
            if (sub['mesh_hash'] in wanted and texture and
                    texture[0] == TEXTURE):
                if sub['mesh_hash'] in LOGS and sub['flags']:
                    raise ValueError('Expected a one-sided part')
                parts[sub['mesh_hash']] = geometry.triangles(sub)
    missing = wanted.difference(parts)
    if missing:
        raise ValueError(f'Missing log {min(missing):016x}')
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if (args.base / f'{ZONE}.xigeo').exists():
        parser.error(f'Merge with the existing zone {ZONE} file instead')
    parts = _source(args.game)
    entries = {}
    for mesh, (_, other, _) in LOGS.items():
        built = generate(parts[mesh], parts.get(other), mesh)
        if built is None:
            raise ValueError(f'Unexpected shape in {mesh:016x}')
        source, faces = built
        entries[mesh, TEXTURE] = geometry.encode(source, faces, .06)
        print(f'{mesh:016x}: {len(source)} -> {len(faces)} triangles')
    shutil.copytree(args.base, args.out)
    geometry.write_pack(args.out, ZONE, entries)


if __name__ == '__main__':
    main()
