"""Grow broad leaves and hanging vines around Yuhtunga's waterfall.

Run with --game GAME --beds JUNGLE_BEDS_PACK --out NEW. Mount the result
first. The client reads only the first zone manifest, so it must include
the existing beds and grass map.
"""

import argparse
import json
import math
import pathlib
import shutil
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import forest_beds as beds  # pylint: disable=wrong-import-position
from pbr import jungle_beds as jungle  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

# Shelf centers and mature leaf lengths. Leave the flower stalks and
# the path through the middle of the clearing open.
_BANKS = {
    'palms': (
        (396, 249.4, 1.9), (399.6, 249, 2.5), (405, 245.3, 3.1),
        (404.2, 247.7, 1.9), (407.4, 247.7, 2.5), (411, 249.8, 2.2),
        (411.7, 240.4, 2.8), (412, 237, 3.4), (415, 234, 2.7),
        (415.3, 230.4, 3.7), (417, 222, 3.3), (415.4, 219, 2.8),
        (413.4, 213, 3.6), (410, 211, 2.6), (400.6, 215.4, 2.6),
        (399.8, 213.4, 3.2), (402.8, 202.9, 2.4), (397, 201, 2.7),
        (397.9, 199, 3.1), (401, 195, 2.7), (385, 198, 3.3),
        (381.2, 208.5, 3.1), (380.4, 211.2, 2.7), (374.6, 215, 2.2),
        (371.4, 219.2, 2.4), (379.8, 209.7, 2.9),
        (375, 214, 2.1), (387.5, 200, 3.1), (393.5, 196, 3.4),
        (391.2, 245, 2.8), (384.4, 246.7, 1.9),
        (411.4, 242.8, 3.6), (406.1, 216, 3.3),
        (409.5, 235.6, 4.2), (413.5, 232.2, 3.8), (415.5, 223.2, 3.6),
        (409, 229.8, 2.7), (406, 232.6, 2.2), (416, 198, 4.6)),
    'fernbank': (
        (21.7, 260, 2.5), (20.6, 259.1, 1.7), (25.4, 255.6, 2.2),
        (30.8, 247.3, 2.3), (30, 247, 1.9), (32.3, 246, 1.4),
        (13.2, 254.7, 2.2), (14, 248.6, 1.6), (17.3, 246, 1.2),
        (18.5, 247.5, 1.7), (27.5, 249.5, 2.3), (29.5, 246, 1.8),
        (28.5, 245, 1.3), (14.8, 261, 2.6), (24.2, 251, 1.7)),
    'rootbend': (
        (-507, 209, 1.8), (-508.4, 212, 2.4), (-509, 216, 2.1),
        (-506, 224.9, 2.5), (-498.5, 227, 2.6), (-495.6, 224.5, 2.3),
        (-490, 222, 2.7), (-490, 211, 2.2), (-493.1, 207, 1.7),
        (-496, 219, 2.3), (-490, 229, 3.1), (-486, 228, 2.8),
        (-511, 222, 2.5), (-494.5, 217, 2.4), (-486.5, 223, 2.1)),
    'jungle': (
        (-526, 175.5, 2.4), (-524, 181, 3.2), (-520.7, 183, 3.6),
        (-517, 192, 3.6), (-513, 185, 3.4), (-530.7, 167, 1.7),
        (-521.6, 169, 2.1), (-517.3, 166.9, 1.7),
        (-528, 169.5, 2.2), (-526, 171, 1.8), (-520, 168.5, 2.3)),
    'fronds': (
        (17.5, 130.8, 1.4), (19.4, 129.5, 1.6), (21, 128.6, 1.8),
        (14.6, 130, 1.7), (24.8, 127, 2.4),
        (17.5, 130.5, 1.4), (16.6, 122, 1.1), (18, 121.5, 1.35)),
}

# Each run follows a lip between two points. The last pair gives the
# outward reach and the longest drop. World Y increases downwards.
_LEDGES = (
    ((418, -9, 243), (418, -10, 238), 1.4, 7),
    ((421.5, -12, 233), (423, -13.5, 229), 2.6, 6),
    ((423, -13.5, 229), (420.8, -13, 225), 2.7, 10),
    ((420.8, -13, 225), (420.4, -14, 221), 2.6, 5),
    ((417, -14.5, 216.5), (416, -13, 210), 2.1, 11),
    ((419.5, -14, 204), (419.3, -13.5, 198), 2.4, 7),
    ((378, 5.8, 211.2), (376.3, 5.7, 212.6), 1.2, 3.4),
    ((375, 5.6, 213.3), (373, 6.4, 215.5), 1.4, 5),
    ((373, 6.4, 215.5), (370.9, 7.2, 217), 1.5, 4.2),
    ((-523, -20, 238), (-519, -19.4, 235), 1.5, 9),
    ((-491, -19.8, 239), (-489, -17.6, 235.6), 2, 7),
    ((-521.6, -23, 200.5), (-519, -23, 200), 2.3, 7),
    ((-517, -13, 164), (-517.6, -12.3, 162), 1.1, 3.7),
    ((-517.6, -12.3, 162), (-516.4, -11.8, 160.2), 1.2, 2.1),
)

# The stones sit in the sloping cut on the land side of the pool.
# Center, horizontal radius and height above the center.
_STONES = (
    (409.4, 22, 253.2, 1.5, 1.21), (407.8, 22, 253.3, .9, .74),
    (406.7, 22, 253.3, .55, .42), (411.2, 22, 254.1, .8, .56),
    (401.2, 22.3, 251.7, 1.2, .96), (400, 22.5, 251.7, .85, .6),
    (398.9, 22.6, 251.6, .54, .42), (395.8, 22.15, 250.7, 1.4, 1.24),
    (394.2, 22.3, 250.2, .75, .68), (394.7, 22.8, 250.9, .57, .58),
    (385.5, 22.2, 249.4, 1.2, .95), (384.3, 22.1, 249, .65, .68),
    (383.5, 22, 249, .45, .43),
)


def bed_cells(path):
    """Reserve half-unit cells covered by the original fern strips."""
    raw = path.read_bytes()
    size, = struct.unpack_from('<I', raw, 12)
    doc = json.loads(raw[20:20 + size])
    cells = set()
    for mesh in doc['meshes']:
        for part in mesh['primitives']:
            acc = doc['accessors'][part['attributes']['POSITION']]
            view = doc['bufferViews'][acc['bufferView']]
            # The zone exporter writes tightly packed float triples.
            start = 28 + size + view['byteOffset']
            xyz = np.frombuffer(raw, '<f4', 3 * acc['count'], start)
            xz = xyz.reshape(-1, 3)[:, ::2]
            cells.update(map(tuple, np.floor(xz * 2).astype(int)))
    return cells


def _shelf(source):
    """Fill gaps in the clearing's decoded floor with its walk mesh."""
    objects, models, textures, collision = source
    rows = np.asarray(collision).reshape(-1, 3, 3)
    inside = ((rows.min(1) >= [360, 19, 185]) &
              (rows.max(1) <= [430, 22, 260])).all(1)
    origin = (390, 0, 220)
    verts = [(p - origin,) for p in rows[inside].reshape(-1, 3)]
    part = dict(tex_key=('model', 'kusa'), flags=0, verts=verts,
                tris=np.arange(len(verts)).reshape(-1, 3).tolist())
    floor = dict(name='shelf', pos=origin,
                 rot=(0, 0, 0), scale=(1, 1, 1))
    local = dict(models, shelf={'subs': [part]})
    return objects + [floor], local, textures, None


def _crown(mesh, ground, root, size, rng, *, sparse):
    broad = rng.random() < .58
    start = rng.uniform(0, math.tau)
    for index in range(9):
        angle = start + 2.4 * index + rng.uniform(-.18, .18)
        spread = .67 - index * .07 + rng.uniform(-.06, .06)
        kind = 1 if broad else rng.choice([0, 0, 2])
        length = size * rng.uniform(.93, 1.32)
        leaf = jungle.blade(root, angle, length, spread, kind,
                            rng.uniform(-.42, .42), sparse=sparse)
        points = leaf[0]
        if broad:
            points += .46 * (points - points.mean(1, keepdims=True))
        if (ground.crosses_prop(points.reshape(-1, 3)) or
                any(not ground.clear(x, z, 0)
                    for x, _, z in points.reshape(-1, 3))):
            continue
        soil, _ = ground.height(points[..., 0], points[..., 2])
        first = len(mesh.verts)
        mesh.add(*leaf, soil)
        tint = rng.uniform(.43, .73) * (.78 + .035 * index)
        if root[1] < -4:
            tint *= 1.45
        for k in range(first, len(mesh.verts)):
            pos, normal, _, uv = mesh.verts[k]
            mesh.verts[k] = pos, normal, (tint, tint, tint, 1.), uv


def bank(source, name, occupied, rng):
    """Plant open cells along one trail or the clearing shelf."""
    groups = _BANKS[name]
    ground = jungle.terrain(source, groups)
    ground.blocked.update(occupied)
    mesh = beds._Mesh()  # pylint: disable=protected-access
    trail = jungle._ROUTES[name][0]  # pylint: disable=protected-access
    sparse = name == 'palms'
    spacing = .39 if sparse else .32
    planted = []
    for x, z, length in groups:
        for i in range(10 if sparse else 18):
            angle = i * 2.4
            radius = .26 * length * math.sqrt(i)
            point = (x + radius * math.cos(angle), z + radius * math.sin(angle))
            size = length * (1 - .031 * i) * rng.uniform(.83, 1.1)
            if any(math.dist(point, p) < spacing * (size + other)
                   for p, other in planted):
                continue
            if not ground.clear(*point, 0):
                continue
            soil, up = ground.height([point[0]], [point[1]])
            if up[0] < .82:
                continue
            root = np.array([point[0], soil[0] + .08 * size, point[1]])
            if sparse:
                if not 19.8 < soil[0] < 21.8 or point[1] > 249.5:
                    continue
                size *= .82
            if name == 'fernbank' and soil[0] > 3:
                continue
            if jungle.trail_distance(point, trail) < 1.25 + .76 * size:
                continue
            before = len(mesh.tris)
            _crown(mesh, ground, root, size, rng, sparse=sparse)
            if len(mesh.tris) > before:
                planted.append((point, size))
    return mesh


def _sprigs(leaves, points, length, rng):
    for i in range(3):
        root = points[i + 1, 1]
        for side in (0., math.pi):
            angle = rng.uniform(-.4, .4) + side + 2.4 * i
            size = rng.uniform(.09, .17) * length
            leaf = jungle.blade(root, angle, size, .69, 1, .36, sparse=True)
            leaf[0][..., 1] = 2 * root[1] - leaf[0][..., 1]
            leaves.add(*leaf)


def _loop(mesh, row, out, sag):
    """Hang a round stem between two points on a leafy lip."""
    t = np.linspace(0, 1, 13)[:, None]
    spine = row[1] + t * (row[-2] - row[1])
    arc = 4 * t * (1 - t)
    spine += sag * arc * (.16 * out + [0, 1, 0])
    tangent = np.gradient(spine, axis=0)
    side = np.cross(tangent, out)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    front = np.cross(side, tangent)
    front /= np.linalg.norm(front, axis=1, keepdims=True)
    angle = np.linspace(0, math.tau, 5)[:, None]
    normals = front[:, None] * np.cos(angle) + side[:, None] * np.sin(angle)
    points = spine[:, None] + (.018 * sag + .012) * normals
    # The short bare stem lies between the first two sprays of leaves.
    u = np.broadcast_to((23 + 8 * t) / 128, points.shape[:2])
    mesh.add(points, normals, u, np.full_like(u, 5.9 / 128))


def vines(ledges, rng):
    """Bend leafy strips over the lip, then let them fall under gravity."""
    mesh = beds._Mesh()  # pylint: disable=protected-access
    leaves = beds._Mesh()  # pylint: disable=protected-access
    for start, end, reach, drop in ledges:
        along = np.subtract(end, start)
        out = np.cross([0., 1., 0.], along)
        out /= np.linalg.norm(out)
        for index in range(7):
            if index:
                center = rng.uniform(.08, .92)
                width = rng.uniform(.14, .27)
                left, right = (.015, .21) if index % 2 else (.21, .015)
                height = drop * rng.uniform(.38, .92)
            else:
                center, width = .5, 1.
                left, right = .005, .995
                height = drop * .48
            reach_out = reach * rng.uniform(.86, 1.25)
            u, v = np.meshgrid(np.linspace(0, 1, 3 if index else 9),
                               [0., .13, .35, .65, 1.])
            bend = np.sin(v * 4 + index)
            offset = center + width * (u - .5 + .13 * v * bend)
            depth = np.minimum(1, v * 7) * (1 + .16 * bend) - .22
            depth[0] = -1
            depth += .18 * np.sin(7 * offset + index)
            points = start + offset[..., None] * along
            points += reach_out * depth[..., None] * out
            points[..., 1] += height * (v + .035 * np.sin(8 * offset))
            if index:
                _sprigs(leaves, points, height, rng)
            else:
                _loop(mesh, points[1], out, drop * (.24 + .12 * reach_out))
            normals = np.broadcast_to(out, points.shape).copy()
            normals[..., 1] = -.4 + .2 * bend
            normals /= np.linalg.norm(normals, axis=2, keepdims=True)
            # Only the center of the hanging spray reaches the last row.
            if index:
                taper = np.clip(1.4 - v, .32, 1.)
                u = .5 + (u - .5) * taper
                mid = points[:, 1:2]
                points = mid + (points - mid) * taper[..., None]
            mesh.add(points, normals, left + (right - left) * u,
                     (.6 + 41 * v) / 128)
    return mesh, leaves


def stone(mesh, center, radius, height, rng):
    """Stack uneven rings with a broken shoulder and flat face normals."""
    count = 8
    angle = np.arange(count) * math.tau / count + rng.uniform(0, math.tau)
    angle += rng.uniform(-.19, .19, count)
    shape = np.stack([np.cos(angle), np.zeros(count), .8 * np.sin(angle)], 1)
    shape *= rng.uniform(.77, 1.15, (count, 1)) * radius
    rings = []
    for scale, y in ((.8, .95), (1., -.14), (.74, -.72), (.43, -.94)):
        row = shape * scale + center
        row[:, 1] += height * (y + rng.uniform(-.09, .09, count))
        row[:, 0] += height * .16 * y
        rings.append(row)
    faces = []
    for low, high in zip(rings, rings[1:]):
        for i in range(count):
            faces.extend([(low[i - 1], low[i], high[i]),
                          (low[i - 1], high[i], high[i - 1])])
    for i in range(count):
        faces.append((rings[-1][i - 1], rings[-1][i], center - [0, height, 0]))
        faces.append((rings[0][i], rings[0][i - 1], center + [0, height, 0]))
    for a, b, c in faces:
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        first = len(mesh.verts)
        for p in (a, b, c):
            top = np.clip((center[1] - p[1]) / height, 0, 1)
            color = (.55 + .19 * top, .57 + .41 * top, .57 + .04 * top, 1.)
            uv = (p[0] + .46 * p[1]) / 3, (p[2] + .65 * p[1]) / 3
            mesh.verts.append((p, normal, color, uv))
        mesh.tris.append((first, first + 1, first + 2))


def _image(textures, key):
    _, width, height, raw = textures['model', key]
    return Image.frombytes('RGBA', (width, height), bytes(raw))


def _part(name, mesh, material, png):
    print(f'{name}  {len(mesh.tris)} triangles')
    return dict(node_name=name, verts=mesh.verts, tris=mesh.tris,
                mat_name=material, mat_key=material, albedo_png=png,
                alpha_test=material != 'stone', double_sided=True,
                metallic=0., roughness=1.)


def build(source, occupied):
    """Keep the canopy, banks and pool rocks in distinct draw groups."""
    # pylint: disable=protected-access
    textures = source[2]
    sheet = beds._png(jungle.leaf_sheet(textures))
    parts = []
    for i, name in enumerate(_BANKS):
        local = _shelf(source) if name == 'palms' else source
        mesh = bank(local, name, occupied, np.random.default_rng(321 + i))
        parts.append(_part(name, mesh, 'leaves', sheet))
    curtain, leaves = vines(_LEDGES, np.random.default_rng(37))
    parts.append(_part('sprigs', leaves, 'leaves', sheet))
    color, alpha = beds._cut(_image(textures, 'yu_w09c'),
                             (0, 0, 128, 128), (512, 512))
    art = np.dstack((color * [1.16, 1.28, .98], beds._alpha(alpha)))
    vine = Image.fromarray(np.clip(art, 0, 255).astype(np.uint8))
    parts.append(_part('rims', curtain, 'vines', beds._png(vine)))
    rocks = beds._Mesh()
    rng = np.random.default_rng(58)
    for x, y, z, radius, height in _STONES:
        stone(rocks, np.array([x, y, z]), radius, height, rng)
    rock = _image(textures, 'iwa').convert('RGB')
    parts.append(_part('shore', rocks, 'stone', beds._png(rock)))
    return parts


def write_pack(base, out, parts):
    """Carry the beds and grass map through the first matching manifest."""
    source = base / 'zones' / '123'
    config = json.loads((source / 'zone.json').read_text(encoding='utf-8'))
    if config.get('meshes') != [{'file': 'beds.glb', 'space': 'ffxi'}]:
        raise ValueError('Expected the Yuhtunga plant beds pack')
    folder = out / 'zones' / '123'
    folder.mkdir(parents=True)
    for name in ('beds.glb', 'marsh.png'):
        shutil.copyfile(source / name, folder / name)
    config['meshes'].append(dict(file='detail.glb', space='ffxi', wet=False))
    zone.write_zone_glb(folder / 'detail.glb', parts, 'ffxi')
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    pack = dict(name='Yuhtunga waterfall banks', version=1, priority=218)
    (out / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--beds', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    dat = zone.resolve_zone_dat(args.game, jungle.ZONE)
    if not dat:
        parser.error('Cannot find Yuhtunga Jungle')
    occupied = bed_cells(args.beds / 'zones' / '123' / 'beds.glb')
    write_pack(args.beds, args.out, build(zone.load_zone_dat(dat), occupied))


if __name__ == '__main__':
    main()
