"""Fit short turf and stone footings to Southern San d'Oria.

Run with --game GAME --out NEW_PACK. The stair edge extends beyond the
short grass pass, so these beds use fixed tufts in the zone mesh.
"""

import argparse
import json
import math
import pathlib
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_ZONE = 230
_LAWN = 0x900e96f3b0da628c
_STONE = 0xd0f66cf7ec7bde34
# The two terrace walls stop at the gate posts. The third run follows
# the buttresses by the crates. Each path has the paving on its left.
_WALLS = (
    ((-36.22, -39.83), (-32, -39.8), (-31.25, -39.8), (-31.25, -38.4),
     (-28.75, -38.4), (-28.75, -39.8), (-25, -39.8)),
    ((-52, -31.8), (-47.8, -31.8), (-47.8, -36), (-43.85, -39.87)),
    ((0, -64.2), (-4.75, -64.2), (-4.75, -65.6), (-7.25, -65.6),
     (-7.25, -64.2), (-16.75, -64.2), (-16.75, -65.6), (-19.25, -65.6),
     (-19.25, -64.2), (-23.9, -64.2), (-25.086, -65.33)),
)
# Depth from the wall, rise above the paving, normal tilt, tint and V.
_PROFILE = ((-.02, .075, .62, .90, .87), (.075, .05, 1.1, 1., .91),
            (.094, .028, .45, .90, .94), (.109, -.03, 0, .80, .99))


def _footing(mesh, path, tint_rgb):
    """Miter each turn so the bevel meets along one shared edge."""
    points = np.asarray(path)
    spans = np.diff(points, axis=0)
    lengths = np.linalg.norm(spans, axis=1)
    normals = spans[:, ::-1] * [-1, 1] / lengths[:, None]
    corners = normals[:-1] + normals[1:]
    corners /= (corners * normals[:-1]).sum(axis=1)[:, None]
    offsets = np.vstack([normals[0], corners, normals[-1]])
    u = np.cumsum(np.r_[0, lengths]) * .45
    verts, tris = mesh['verts'], mesh['tris']
    start = len(verts)
    for i, (nx, nz) in enumerate(normals):
        for depth, rise, tilt, tint, v in _PROFILE:
            normal = nx * math.cos(tilt), -math.sin(tilt), nz * math.cos(tilt)
            for j in (i, i + 1):
                x, z = points[j] + depth * offsets[j]
                color = tuple(tint * c for c in tint_rgb) + (1.,)
                verts.append(((x, 2 - rise, z), normal, color, (u[j], v)))
        end = len(verts)
        for k in range(end - 2 * len(_PROFILE), end - 2, 2):
            tris.extend(((k, k + 1, k + 2), (k + 2, k + 1, k + 3)))

    for first in (start, len(verts) - 2 * len(_PROFILE) + 1):
        (x, _, z), normal, color, (s, _) = verts[first]
        base = len(verts)
        verts.append(((x, 2.03, z), normal, color, (s - .05, .99)))
        for k in range(first, first + 2 * (len(_PROFILE) - 1), 2):
            tris.append((base, k, k + 2))


def lawn_clearance(x, z):
    """Distance inside the western lawn at the path, wall and steps."""
    path = (43.5 + x + z) / math.sqrt(2)
    wall = (40 + x - z) / math.sqrt(2)
    steps = max(-z, (36 + x - z) / math.sqrt(2))
    return min(path, wall, steps, z + 7.5)


def _roots(rng, beds):
    for _ in range(7600):
        x = rng.uniform(-41.75, -31)
        z = rng.uniform(-7.5, 3)
        distance = lawn_clearance(x, z)
        if .14 < distance < rng.uniform(.18, 1.12):
            yield x, 2.1, z, rng.uniform(.78, 1.18)

    for cx, y, cz in beds:
        for _ in range(245):
            x, z = rng.uniform(-1, 1), rng.uniform(-1, 1)
            if .44 < math.hypot(x, z) < .99:
                yield cx + x, y, cz + z, rng.uniform(.55, 1.05)


def _tuft(mesh, rng, x, y, z, scale):
    verts, tris = mesh['verts'], mesh['tris']
    start = rng.random() * math.tau
    for blade in range(4):
        angle = start + 2.4 * blade
        dx, dz = math.cos(angle), math.sin(angle)
        normal = (.34 * dx, -.94, .34 * dz)
        height = rng.uniform(.083, .18) * scale
        bend = min(.12, height * rng.uniform(.25, .82))
        width = rng.uniform(.005, .009)
        tint = rng.uniform(.84, 1.)
        u, v = rng.random(), rng.random()
        k = len(verts)
        for t, side, shade in ((0, -1, .63), (0, 1, .63), (.52, -.54, .91),
                               (.52, .54, .91), (1, 0, 1)):
            reach = .009 + t * t * bend
            pos = (x + dx * reach - dz * width * side, y + .012 - t * height,
                   z + dz * reach + dx * width * side)
            color = (tint * shade,) * 3 + (1.,)
            uv = u + side * .002, v - t * .01
            verts.append((pos, normal, color, uv))
        tris.extend(((k, k + 1, k + 2), (k + 2, k + 1, k + 3),
                     (k + 2, k + 3, k + 4)))


def _material(textures, tag, gain):
    for key, (texture, width, height, rgba) in textures.items():
        if texture == tag:
            pixels = np.frombuffer(rgba, np.uint8).reshape(-1, 4).copy()
            pixels[:, :3] = np.clip(pixels[:, :3] * gain, 0, 255)
            pixels[:, 3] = 255
            image = zone.mdl.encode_png_rgba(width, height, pixels.tobytes())
            return dict(mat_key=tag, mat_name=key[1], verts=[], tris=[],
                        double_sided=True, metallic=0, roughness=.96,
                        albedo_png=image)
    raise ValueError(f'Missing zone texture {tag:016x}')


def geometry(objects, models, textures):
    """Check the source meshes before using the surveyed planting lines."""
    expected = {0x4562375896e53155, 0xa723f19ad741b0bd, 0x27ec16d33045329,
                0xfdf2b57a93037410}
    found = {sub['mesh_hash'] for name in ('mid_04', 'mid_01', 'obj_kadan01')
             for sub in models.get(name, {}).get('subs', [])}
    beds = [zone.row_xform_pt(obj['world'], (0, -.602, 0))
            for obj in objects if obj['name'] == 'obj_kadan01'
            and -32 < obj['pos'][2] < -30 and 32 < abs(obj['pos'][0]) < 36]
    if not expected <= found or len(beds) != 2:
        raise ValueError('Unexpected terrace or lawn geometry')

    stone = _material(textures, _STONE, 2.73)
    for wall in _WALLS[:2]:
        _footing(stone, wall, (.74, .74, .74))
    _footing(stone, _WALLS[2], (.88, .86, .81))
    grass = _material(textures, _LAWN, 1.11)
    rng = random.Random(_ZONE)
    for root in _roots(rng, beds):
        _tuft(grass, rng, *root)
    return stone, grass


def build(game, out):
    """Write a separate zone pack without replacing any game files."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')
    dat = zone.resolve_zone_dat(str(game), _ZONE)
    if not dat:
        raise ValueError("Cannot resolve Southern San d'Oria")
    objects, models, textures, _ = zone.load_zone_dat(dat)
    meshes = geometry(objects, models, textures)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(_ZONE)
        folder.mkdir(parents=True)
        zone.write_zone_glb(folder / 'detail.glb', meshes, 'ffxi')
        cfg = dict(meshes=[dict(file='detail.glb', space='ffxi')])
        (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
        info = dict(name="Southern San d'Oria gardens", version=1, priority=99)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)
    for mesh in meshes:
        print(mesh['mat_name'], len(mesh['tris']), 'triangles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
