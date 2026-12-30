"""Plant Windurst Woods and add trim to its walks and market.

Run with --game GAME --base WOODS_TIMBER --out NEW.
Prepend NEW to FFXI_PBR_PACKS.
"""

import argparse
import json
import math
import pathlib
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

ZONE = 241
_UP = np.array([0., -1., 0.])
_EAST = np.array([1., 0., 0.])


def _out(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _beam(mesh, a, b, radius, shade=.56, sides=6, taper=1.):
    axis = b - a
    length = np.linalg.norm(axis)
    axis /= length
    guide = _UP if abs(axis[1]) < .9 else _EAST
    side = np.cross(axis, guide)
    side /= np.linalg.norm(side)
    face = np.cross(side, axis)
    angles = (np.arange(sides)[:, None] + .5) * math.tau / sides
    section = radius * (side * np.cos(angles) + face * np.sin(angles))
    mesh.loft([a + section, b + section * taper], [0., length / 1.8],
              np.linspace(.01, .99, sides), shade)


def lantern(wood, cord, scale):
    """Follow the five ribs of the paper shade. The stall uses half scale."""
    center = np.array([0., 0., -.288])
    ribs = [_out(i * math.tau / 5 - math.pi / 2) for i in range(5)]
    # Keep the auction ribs on the crown. Taller ribs shade the notices.
    if scale == 1.:
        rim = [center + _UP * 6.8 + .109 * radial for radial in ribs]
        for i, radial in enumerate(ribs):
            start = center + _UP * 6.83 + radial * .05
            _beam(wood, start, rim[i], .011, .61, 4)
            _beam(cord, rim[i], rim[i - 1], .008, .94, 4)
        return
    for radial in ribs:
        middle = center + _UP * 6.51 + radial * .218
        for height in (6.316, 6.701):
            end = center + _UP * height + radial * .198
            _beam(wood, middle * scale, end * scale, .014 * scale, .58, 4)
    for height, radius in ((6.275, .179), (6.74, .186)):
        rim = [scale * (center + height * _UP + radius * radial)
               for radial in ribs]
        for i, end in enumerate(rim):
            _beam(cord, rim[i - 1], end, .014 * scale, .87, 4)


def shelves(wood, cord):
    """Keep the woven mats and bottles clear above the shelf lips."""
    for height, width, depth in ((.481, .51, .568), (.959, .474, .425),
                                 (1.438, .433, .279)):
        for sign in (-1, 1):
            mid = np.array([0., .012 - height, depth * sign])
            _beam(wood, mid - width * _EAST, mid + width * _EAST, .027)
            for offset in (-1, 1):
                knot = mid + _EAST * (width - .077) * offset
                _beam(cord, knot - .019 * _EAST, knot + .019 * _EAST,
                      .033, .92)


def _fixtures(objects, wood, cord):
    for obj in objects:
        name = obj['name']
        if name not in ('wi_r_tana', 'wi_k_ramp'):
            continue
        x, _, z = obj['pos']
        start, knot = len(wood.verts), len(cord.verts)
        if name == 'wi_r_tana':
            shelves(wood, cord)
        elif (63 < x < 64 and -129 < z < -103) or (52 < x < 53 and 53 < z < 54):
            scale = obj['scale'][0]
            if tuple(obj['scale']) != (scale,) * 3 or scale not in (.5, 1.):
                raise ValueError('Unknown lantern scale')
            lantern(wood, cord, scale)
            obj = dict(obj, scale=(1., 1., 1.))
        else:
            continue
        wood.place(obj, start)
        cord.place(obj, knot)


def _post(wood, cord, foot):
    _beam(wood, foot - .09 * _UP, foot + .51 * _UP, .136, .54, 8)
    top = foot + .53 * _UP
    _beam(wood, top - .065 * _UP, top, .166, .58, 8, .83)
    _beam(wood, top, top + .034 * _UP, .05, .61)
    angles = (np.arange(8)[:, None] + .5) * math.pi / 4
    circle = _EAST * np.cos(angles) - _out(math.pi / 2) * np.sin(angles)
    radii = (.134, .158, .142, .158, .134)
    rings = [foot + (.222 + .034 * i) * _UP + radius * circle
             for i, radius in enumerate(radii)]
    cord.loft(rings, np.linspace(0., 1., 5), np.linspace(0., 1., 8), .87)


def walks(wood, cord):
    """Raise a low rail over the round deck curbs and leave crossings open."""
    edges = [
        [(41, 95.24), (44, 98.24), (46.5, 100.74), (48.76, 103), (52.75, 103)],
        [(43.25, 89), (46.25, 92), (49, 94.76), (51.25, 97), (52.75, 97)],
        [(52.75, 103), (57, 107.25), (63, 107.25), (67.25, 103), (72, 103),
         (76, 103), (80, 103)],
        [(52.75, 97), (57, 92.75), (57, 88), (57, 84), (57, 80)],
        [(63, 80), (63, 84), (63, 88), (63, 92.75), (67.25, 97), (72, 97),
         (76, 97), (80, 97)],
    ]
    posts = set()
    for path in edges:
        posts.update((x, -4.25, z) for x, z in path)
        points = [np.array([x, -4.414, z]) for x, z in path]
        for a, b in zip(points, points[1:]):
            _beam(wood, a, b, .094, .59, 8)

    # The market platform sits half a unit below the boardwalk.
    for start, end, count, level in [
            ((48, 49), (60, 49), 3, 3.75),
            ((48, 49), (48, 60), 3, 3.75),
            ((-24, 55), (4.75, 55), 7, 4.25),
            ((-24, 49), (4.75, 49), 7, 4.25),
            ((25, 72), (25, 104), 8, 4.25)]:
        path = np.linspace(start, end, count + 1)
        for (x, z), (u, v) in zip(path, path[1:]):
            a, b = np.array([x, -level, z]), np.array([u, -level, v])
            # Seat the riverside curb low to keep the reflection in view.
            drop = .062 * _UP if z == 55 else 0.
            _beam(wood, a - drop, b - drop, .106, .59, 8)
            if not (-13 < x < -5 and z == 55):
                posts.add((x, -level, z))
    for point in sorted(posts):
        _post(wood, cord, np.array(point))


def _blade(mesh, root, tip, width, lift, shade):
    """Fold the two sides along a raised midrib."""
    axis = tip - root
    low = root + .34 * axis + .84 * lift
    high = root + .71 * axis + .86 * lift
    for sign in (-1, 1):
        near = low + width * sign - .14 * lift
        far = high + width * sign * .72 - .12 * lift
        u = .5 + .47 * sign
        for reverse in (False, True):
            mesh.face([root, near, low], [(.5, .98), (u, .66), (.5, .66)],
                      reverse, shade * .77)
            mesh.face([low, near, far, high],
                      [(.5, .66), (u, .66), (u, .29), (.5, .29)],
                      reverse, shade)
            mesh.face([high, far, tip], [(.5, .29), (u, .29), (.5, .02)],
                      reverse, shade * 1.08)


def _fern(leaves, base, radial, size):
    side = np.cross(radial, _UP)
    prev = base
    width = side * .012 * size
    for i in range(1, 6):
        t = i / 5
        node = base + size * t * (radial + _UP * (2.13 - 1.69 * t))
        for reverse in (False, True):
            leaves.face([prev - width, prev + width, node + width,
                         node - width], [(0, 0), (1, 0), (1, 1), (0, 1)],
                        reverse, .86)
        prev = node
        for sign in (-1, 1):
            tip = node + size * (.27 - .15 * t) * (
                side * sign + radial * .72 + _UP * (.8 - t))
            _leaflet(leaves, node, tip, radial, size, .96 + .23 * t)


def _leaflet(leaves, node, tip, radial, size, shade):
    mid = (node + tip) * .5 + size * .038 * _UP
    edge = radial * size * .065
    for reverse in (False, True):
        leaves.face([node, mid + edge, tip, mid - edge],
                    [(.5, 1), (1, .5), (.5, 0), (0, .5)], reverse, shade)


def _flower(petals, center, angle, size):
    side = _out(angle)
    across = np.cross(side, _UP)
    normal = .84 * _UP - .54 * across
    across = .84 * across + .54 * _UP
    for i in range(5):
        turn = i * math.tau / 5
        radial = side * math.cos(turn) + across * math.sin(turn)
        edge = size * .44 * np.cross(radial, normal)
        mid = center + size * (.68 * radial + .48 * normal)
        tip = center + size * (radial + .39 * normal)
        points = [center, mid - edge, tip, mid + edge]
        uv = [(.5, .03), (.04, .7), (.5, .97), (.96, .7)]
        for reverse in (True, False):
            petals.face(points, uv, reverse, .96)


def shrub(leaves, petals, rng, root, size, blooms):
    """Mix low fans and flowering shoots. Sink the crown below the bank."""
    turn = rng.uniform(0, math.tau)
    base = root - .08 * size * _UP
    for i in range(13):
        radial = _out(turn + i * 2.4)
        across = np.cross(radial, _UP)
        length = size * rng.uniform(.72, 1.09)
        reach = .88 - .037 * i
        rise = .17 + .046 * i
        tip = base + length * (reach * radial + rise * _UP)
        width = length * rng.uniform(.084, .148) * across
        lift = length * (.28 * _UP + .045 * radial)
        _blade(leaves, base, tip, width, lift, rng.uniform(.78, 1.19))
    if not blooms:
        for i in range(5):
            _fern(leaves, base, _out(turn + i * 2.4), size * (.79 + .06 * i))
    for i in range(blooms):
        radial = _out(turn + i * 2.4)
        across = np.cross(radial, _UP)
        head = base + size * (radial * rng.uniform(.16, .66) +
                              _UP * rng.uniform(.65, .99))
        _beam(leaves, base, head, .011 * size, .79, 4)
        for sign in (-1, 1):
            node = base + (.66 + .09 * sign) * (head - base)
            tip = node + size * (.27 * sign * across + .11 * _UP)
            _leaflet(leaves, node, tip, radial, size, 1.08)
        _flower(petals, head, turn + i, size * rng.uniform(.081, .128))


def planting(leaves, petals, bark):
    """Use ground heights at the pavilion, arch, banks and deck cuttings."""
    rng = np.random.default_rng(ZONE)
    beds = [
        (16.42, 2, -51.93, .98, 6), (15.64, 2, -52.59, .7, 0),
        (17.3, 2, -51.54, .67, 3), (13.47, 2, -58.73, .82, 5),
        (13.13, 2, -58.04, .47, 0), (14.28, 2, -59.56, .65, 3),
        (15.1, 2, -60.04, .8, 0), (25.3, 1.89, -45.91, 1.19, 4),
        (26.21, 1.85, -44.85, .91, 0),
        (119.32, -5, -35.23, 1.24, 5), (118.65, -5, -34.33, 1.1, 0),
        (117.14, -5, -34.38, .92, 4), (115.9, -5, -34.07, .65, 0),
        (119.49, -5, -44.68, 1.04, 0), (118.73, -5, -45.35, 1.27, 7),
        (117.79, -5, -45.58, .75, 0), (113.8, -5, -45.73, .78, 4),
        (-18.06, 3, -51.77, .72, 5), (-18.84, 3, -51.97, .51, 0),
        (-19.74, 3, -52.46, .62, 4), (-20.45, 3, -52.57, .74, 0),
        (-22.24, 0, 70.15, 1.67, 6), (-23.87, -.05, 68.72, 1.5, 0),
        (-21.69, .03, 71.88, 1.19, 3), (-16, .21, 62, 1.17, 4),
        (-16.13, .34, 64, 1.35, 0), (-1, .25, 62, 1.25, 5),
        (-.92, .13, 65, 1.66, 0),
        (50.5, -3.53, 93.7, 1.63, 5), (51, -2.96, 94, 1.91, 0),
        (49.5, -2.7, 104.6, 2.36, 5), (50, -2.475, 104.8, 2.34, 0),
    ]
    for x, y, z, size, blooms in beds:
        shrub(leaves, petals, rng, np.array([x, y, z]), size, blooms)
    # The central tree grows in a raised stone bowl.
    for i in range(6):
        root = np.array([-16., -1.34, -64.]) + _out(i * math.tau / 6) * 1.35
        shrub(leaves, petals, rng, root, rng.uniform(.87, 1.31), i % 3 * 2)
    trees = [(26.67, 1.83, -45.9, 1.2), (-24.96, -.17, 71.09, 3)]
    for x, y, z, scale in trees:
        center = np.array([x, y, z])
        for i in range(8):
            radial = _out(i * 2.4)
            start = center + scale * (.55 * _UP + .17 * radial)
            knee = center + scale * (.13 * _UP + .55 * radial)
            tip = center + scale * (1.17 * radial - .12 * _UP)
            _beam(bark, start, knee, scale * .17, .84, 6, .73)
            _beam(bark, knee, tip, scale * .13, .91, 6, .19)


def _crop(textures, name, key, box):
    actual, width, height, pixels = textures['model', name]
    if actual != key:
        raise ValueError(f'Unknown texture for {name}')
    return Image.frombytes('RGBA', (width, height), pixels).crop(box)


def build(source):
    """Use only the reviewed profiles and source textures."""
    objects, models, textures, _ = source
    profiles = {
        'wi_hand20': 0x55b964b845b46059,
        'wi_hand21': 0x6b7568e186fb8f1c,
        'wi_hand23': 0x970fc68d47623738,
        'wi_hand29': 0x61a2f6ad77d47cef,
        'wi_misr04': 0x2c24f5246ad4f84,
        'wi_misr09': 0x791c2da1979d346b,
        'wi_fountain01': 0xab7195eab0448e97,
        'wi_m_dai01': 0x711b38f922100730,
        'wi_bri04h': 0xf80ff932dfe8129e,
        'wi_bri07h': 0x98444c49775b4188,
        'wi_bri08h': 0xf0b5b87e66d2fd22,
        'wi_bri09h': 0x782f12ca8f26baae,
        'wi_r_tana': 0xb34d16315e8178c7,
        'wi_k_ramp': 0x56831ce4ef0d3e52,
    }
    for name, key in profiles.items():
        if not any(s['mesh_hash'] == key and not s['flags']
                   for s in models[name]['subs']):
            raise ValueError(f'Unknown mesh for {name}')
    wood, cord = bastok_arch.Mesh(), bastok_arch.Mesh()
    _fixtures(objects, wood, cord)
    walks(wood, cord)
    leaves, petals, bark = (bastok_arch.Mesh() for _ in range(3))
    planting(leaves, petals, bark)
    leaf = _crop(textures, 'win_m01c', 0x62870c89f628fa77, (71, 74, 89, 89))
    petal = _crop(textures, 'win_m01c', 0x62870c89f628fa77, (39, 23, 57, 95))
    moss = _crop(textures, 'win_w01c', 0xdd6ef08abaf7efbb, (132, 3, 242, 245))
    timber = _crop(textures, 't_win28d', 0x81422894b70d373d, (77, 32, 126, 246))
    rope = _crop(textures, 't_win14d', 0xc9d54b202b570c7b, (66, 40, 79, 46))
    along = Image.Transpose.TRANSPOSE
    return [leaves.primitive('fronds', leaf, divisor=1),
            petals.primitive('petals', petal, divisor=1),
            bark.primitive('roots', moss.transpose(along)),
            wood.primitive('cedar', timber.transpose(along), divisor=1),
            cord.primitive('wicker', rope.transpose(along), divisor=1)]


def write_pack(base, out, prims):
    """Extend the first zone manifest while retaining the earlier assets."""
    src = base / 'zones' / str(ZONE)
    cfg = json.loads((src / 'zone.json').read_text(encoding='utf-8'))
    expected = dict(terrain_y=20, short_grass=True,
                    marsh_grass=['d138df29b58c6e00'],
                    meshes=[dict(file='woods.glb', space='ffxi')])
    if cfg != expected:
        raise ValueError('Expected Windurst Woods timber and reeds')
    if not prims or any(not p['tris'] for p in prims):
        raise ValueError('Incomplete Windurst flora')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(ZONE)
        folder.mkdir(parents=True)
        for name in ('marsh.png', 'woods.glb'):
            shutil.copyfile(src / name, folder / name)
        zone.write_zone_glb(folder / 'flora.glb', prims, 'ffxi')
        cfg['meshes'].append(dict(file='flora.glb', space='ffxi'))
        (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
        info = dict(name='Windurst Woods flora and craft', version=1,
                    priority=219)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if (args.out.exists() or args.out.is_symlink() or
            args.out.resolve().is_relative_to(args.game.resolve()) or
            args.out.resolve().is_relative_to(args.base.resolve())):
        parser.error('Choose a new output outside the game and base pack')
    dat = zone.resolve_zone_dat(str(args.game), ZONE)
    if not dat:
        parser.error('Cannot resolve Windurst Woods')
    prims = build(zone.load_zone_dat(dat))
    write_pack(args.base, args.out, prims)
    for prim in prims:
        print(f"{prim['mat_name']} {len(prim['tris'])} triangles")


if __name__ == '__main__':
    main()
