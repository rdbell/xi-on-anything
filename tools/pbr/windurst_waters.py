"""Dress the canals and pavilions of Windurst Waters.

Run with --game GAME --verdure VERDURE --out NEW. The verdure directory
contains the grass3d, leaves and bark packs. Keep those packs mounted.
"""

import argparse
import hashlib
import json
import math
import pathlib
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import windurst_arch  # pylint: disable=wrong-import-position
from pbr import windurst_flora  # pylint: disable=wrong-import-position
from pbr import windurst_polish  # pylint: disable=wrong-import-position

ZONE = 238
_UP = np.array([0., -1., 0.])
_MARSH = '376071d4d85c4893f45dcdd883561a4168bb238563ed8da086ac9707395efc4a'
PACK = dict(name='Windurst Waters gardens and timber', version=1,
            priority=227, materials_dir='materials')
SHEETS = {
    'win_w01c': 0x65db1b36d222c505,
    'win_m02c': 0x508e4486de7ce29e,
    'win_m01c': 0x62870c89f628fa77,
    'win_w10c': 0x6d551f1a9df4462d,
    'win_k04c': 0x0ad3aac12b5dbb28,
    'win_k01c': 0xc107dc59c7ceab19,
    'win_w07c': 0x56a1053b90c678a4,
    'win_ku02': 0x151d490061142a15,
    'win_ku01': 0x0dc606b81f6ca0f7,
    'win_w08c': 0x3317ac5bdbbf0c8d,
    'win_k02c': 0x96059e3042827bb6,
}
RETAINED = (
    ('win_w01c', 'bark', (0xb65fd1464b7787a6, 0xf3f51147c1821de9)),
    ('win_k04c', 'leaves', (0x9562b29db0e0d7a3, 0x3e84f8d48dc9e978)),
    ('win_w10c', 'leaves', (0x825296e4691a7582, 0xf8d917ad32dfa228)),
)
HOSTS = {
    'wi_eye04': 0x287fd807390ec0d6,
    'wi_eye10': 0xc605b0f40487f898,
    'wi_myroom09': 0x122e843c0069b666,
    'wi_eye13': 0x33111cd3b9a4d4db,
    'wi_eye14': 0x373e71bd1c31308a,
    'wi_ear07': 0x64d617f53d5bc526,
    'wi_ear08': 0xb1ba371896a0bfaf,
    'wi_ear09': 0x49a7938947594bf5,
    'wi_ear11': 0xb2ce2c169571a851,
    'wi_h_bigi00_1': 0xd3147e82d7756253,
    'wi_s_yane': 0xfbc836da3198c82a,
    'wi_s_body00': 0x6ee6ca286e410342,
    'wi_k_tubo01': 0xebfd8ee59d696729,
    'wi_k_tubo03': 0x1baaa3de001795a1,
    'wi_k_ramp': 0xe3d404f70b46f332,
    'wi_a_bri00h': 0x144e2a7fa8a91152,
    'wi_a_bri02h': 0xc5ece69f42bbf35f,
    'wi_a_bri06h': 0xc44d972d7a1a317c,
    'wi_a_bri12h': 0x133ef5f265367c4b,
    'wi_a_bri17h': 0xcbbcf042331097c8,
}


def _image(textures, name, expected):
    key, width, height, pixels = textures['model', name]
    if key != expected:
        raise ValueError(f'Unknown texture for {name}')
    return Image.frombytes('RGBA', (width, height), pixels)


def relief(sheet):
    """Keep slopes flat at cut edges and outside the painted shapes."""
    light = np.asarray(sheet.convert('L'), dtype=float)
    interior = sheet.getchannel('A').filter(ImageFilter.MinFilter(3))
    dy, dx = np.gradient(light)
    slope = np.stack((-dx, dy), axis=2)
    slope = np.clip(slope / 112., -.38, .38)
    slope[np.asarray(interior) < 96] = 0.
    height = np.sqrt(1. - (slope ** 2).sum(axis=2))
    normal = np.dstack((slope, height))
    return Image.fromarray(np.uint8(128 + 127 * normal))


def materials(folder, verdure, models, textures):
    """Use the source sampler on fixed meshes. Morphs lack mesh keys."""
    folder.mkdir()
    pairs = {}
    for model in models.values():
        for sub in model['subs']:
            kind, name = sub['tex_key']
            if kind == 'model' and name in SHEETS and sub['mesh_hash']:
                pairs.setdefault(name, set()).add(sub['mesh_hash'])

    # Priority applies per slot. Retain the matching bark and canopy slots
    # on these shared sheets, including the other side of the city gates.
    retained = set()
    for name, pack, meshes in RETAINED:
        base = verdure / pack / 'pack' / 'materials'
        for mesh in meshes:
            pair = f'{SHEETS[name]:016x}-{mesh:016x}'
            retained.add(pair)
            for suffix in ('.mat', '_normal.dds'):
                file = pair + suffix
                shutil.copyfile(base / file, folder / file)

    for name, key in SHEETS.items():
        normal = relief(_image(textures, name, key))
        stem = f'{key:016x}'
        settings = ('normal_scale=0.45\nkeep_alpha=1\nspec_boost=0.12\n'
                    'metallic_scale=0\nroughness_scale=1\n')
        (folder / f'{stem}.mat').write_text(settings, encoding='utf-8')
        normal.save(folder / f'{stem}_normal.png')
        for mesh in sorted(pairs.get(name, ())):
            pair = f'{stem}-{mesh:016x}'
            if pair in retained:
                continue
            (folder / f'{pair}.mat').write_text(
                'source_cutout=1\nnormal_scale=0.58\n', encoding='utf-8')
            normal.save(folder / f'{pair}_normal.png')


# Keep the carved pieces and flowers on the same profiles as the Woods.
# pylint: disable=protected-access
_beam, _out = windurst_flora._beam, windurst_flora._out
_charm, _finial = windurst_polish._charm, windurst_polish._finial
_stone, _lotus = windurst_polish._stone, windurst_polish._lotus
_petal_colors = windurst_polish._petal_colors
# pylint: enable=protected-access


def _wrap(cord, center, axis, size):
    """Raise two turns of rope above the joint."""
    axis = axis / np.linalg.norm(axis)
    guide = _UP if abs(axis[1]) < .9 else _out(0)
    side = np.cross(axis, guide)
    side /= np.linalg.norm(side)
    theta = np.arange(6)[:, None] * math.pi / 3
    rim = side * np.cos(theta) + np.cross(side, axis) * np.sin(theta)
    rings = [center + size * (axis * (i - 2) * .32 + rim * radius)
             for i, radius in enumerate((1.03, 1.19, 1.09, 1.19, 1.03))]
    cord.loft(rings, np.linspace(0, 1, 5), np.linspace(0, 1, 6), .87)


def _bracket(wood, cord, foot, out, size):
    """Bevel the corners of the knee beneath the eave."""
    across = np.cross(out, _UP)
    section = np.array([(1, .7), (.7, 1), (-.7, 1), (-1, .7),
                        (-1, -.7), (-.7, -1), (.7, -1), (1, -.7)])
    axis = (out + _UP) / math.sqrt(2)
    rim = .095 * size * (section[:, :1] * across +
                         section[:, 1:] * np.cross(across, axis))
    end = foot + size * .94 * axis
    wood.loft([foot + rim, end + rim], [0., .68],
              np.linspace(.02, .98, 8), .54)
    _beam(wood, foot + .64 * size * _UP, end + .26 * size * out,
          .11 * size, .55, 6)
    _wrap(cord, end + .09 * size * out, out, .11 * size)


def pavilion(wood, cord):
    """The straight roof joins two half circles at the store towers."""
    for sign in (-1, 1):
        center = np.array([9.5 * sign, 0., 0.])
        _finial(wood, cord, center + 20.32 * _UP, 2.18)
        for i in range(-3, 4):
            radial = _out(i * math.pi / 6) * [sign, 1., 1.]
            rim = center + 7.5 * radial + 7.75 * _UP
            high = center + 6 * radial + 9.22 * _UP
            _beam(wood, high, rim + .12 * radial, .113, .54)
            _wrap(cord, rim, rim - high, .114)
            _bracket(wood, cord, high - 1.47 * _UP, radial, 1.22)
            if i == 1:
                _charm(wood, cord, rim, 1.56)
            crown = center + 4.96 * radial + 14.76 * _UP
            peak = center + 3.52 * radial + 15.7 * _UP
            _beam(wood, crown, peak, .11, .56)
        for x in (-6., 6.):
            high = np.array([x, -9.22, 6. * sign])
            rim = np.array([x, -7.75, 7.5 * sign])
            _beam(wood, high, rim, .11, .54)
            _wrap(cord, rim, rim - high, .11)


def porch(wood, cord):
    """Frame the shutter and suspend a gourd beside the lintel."""
    out = _out(5 * math.pi / 12)
    side = np.cross(out, _UP)
    center = np.array([11.01, -5.81, 5.62])
    for sign in (-1, 1):
        edge = center + .443 * sign * side
        _beam(wood, edge - .51 * _UP, edge + .58 * _UP, .066, .5)
        _wrap(cord, edge + .32 * _UP, _UP, .067)
        _bracket(wood, cord, edge + .49 * _UP, out, .72)
        bar = center + sign * .51 * _UP
        _beam(wood, bar - .59 * side, bar + .59 * side, .081, .55)
    lip = center + .95 * _UP + .64 * out
    _beam(wood, lip - .59 * side, lip + .59 * side, .069, .55)
    _charm(wood, cord, lip - .48 * side, 1.13)
    _wrap(cord, np.array([9.5, -5.79, 6.]), _UP, .146)
    _wrap(cord, np.array([9.5, -5.57, 6.]), _UP, .146)


def _pot(wood, cord, large):
    """Wind a cord around the jar neck or the foot of the tall cup."""
    if large:
        level, radius, sides = .86, .424, 12
        left = np.array([-.131, -1.06, 0.])
        right = left * [-1., 1., 1.]
        _beam(wood, left, right, .04, .56)
        for end in (left, right):
            _wrap(cord, end * [.72, 1., 1.], _out(0.), .04)
    else:
        level, radius, sides = .265, .226, 10
    rim = np.array([_out(-i * math.tau / sides) for i in range(sides)])
    rings = [(level + .021 * (i - 2)) * _UP + rim * (radius + delta)
             for i, delta in enumerate((0., .02, .007, .014, -.012))]
    for a, b in zip(rings, rings[1:]):
        for i in range(sides):
            cord.face([a[i - 1], b[i - 1], b[i], a[i]],
                      [(0., 0.), (1., 0.), (1., 1.), (0., 1.)], True, .93)


def _market(wood, cord):
    rim = np.array([(119.3, -7.07, 222.78), (121.53, -7.07, 221.63),
                    (124., -7.07, 221.25), (126.47, -7.07, 221.63),
                    (128.7, -7.07, 222.78)])
    for a, b in zip(rim, rim[1:]):
        _beam(wood, a, b, .13, .55)
    for end in rim[[0, -1]]:
        _bracket(wood, cord, end + [0., 1., .45], _out(-math.pi / 2), 1.52)
        _charm(wood, cord, end, 1.8)


def walks(wood, cord):
    """Keep the rails below the view over the canal and leave joins open."""
    edges = [
        (2.5, [(83.891, 32.473), (87.355, 34.473), (90.819, 36.473),
               (94.283, 38.473), (97.748, 40.473), (101.212, 42.473)]),
        (2.75, [(48.021, -183), (52.021, -183), (56.021, -183),
                (59.646, -183), (64.436, -183), (67.261, -180.177)]),
        (2., [(-11, -16), (-11, -12), (-11, -8), (-11, -4), (-11, 0)]),
        (2., [(-51.476, 1.252), (-47.781, -.278), (-44.09, -1.807),
              (-39.454, .115), (-35.759, 1.645), (-32.696, 2.913),
              (-29, 4.45), (-29, 8.45), (-29, 12), (-29, 16), (-29, 20)]),
        (2., [(-115.588, 33.16), (-111.893, 34.691), (-108.197, 36.222),
              (-104.501, 37.752), (-100.806, 39.283), (-97.11, 40.814)]),
    ]
    for height, path in edges:
        feet = [np.array([x, -height, z]) for x, z in path]
        for a, b in zip(feet, feet[1:]):
            _beam(wood, a + .083 * _UP, b + .083 * _UP, .067, .55)
        for foot in feet:
            cap = foot + .315 * _UP
            _beam(wood, foot - .11 * _UP, cap, .108, .53, 8)
            _beam(wood, cap, cap + .057 * _UP, .119, .56, 8, .81)
            _beam(wood, cap + .05 * _UP, cap + .097 * _UP, .048, .54)
            _wrap(cord, foot + .207 * _UP, _UP, .108)


def _tuft(grass, base, size, rng):
    for i in range(10):
        out = _out(i * 2.4)
        root = base + size * .18 * out
        tip = root + size * (out * rng.uniform(.17, .61) +
                             _UP * rng.uniform(.67, 1.1))
        width = np.cross(_UP, out) * size * .051
        mid = .5 * (root + tip) + size * .18 * _UP
        shade = rng.uniform(.63, 1.08)
        edge = [mid - width, mid + width]
        for reverse in (True, False):
            grass.face([root, *edge], [(.5, 1.), (0., .48), (1., .48)],
                       reverse, shade * .79)
            grass.face([tip, *edge], [(.5, 0.), (0., .48), (1., .48)],
                       not reverse, shade)


def gardens(leaves, petals, grass):
    """Plant the terrace corner, canal banks and the moss on the parapet."""
    rng = np.random.default_rng(ZONE)
    beds = [
        (-7.29, -1.5, 97.18, 1.53), (-5.62, -1.5, 96.54, 1.11),
        (-4.48, -1.5, 96.41, .67), (-7.54, -1.5, 98.83, 1.04),
        (-7.67, -1.5, 100.02, .75), (-7.63, -1.5, 104.4, 1.18),
        (-7.48, -1.5, 105.48, .78), (.94, -1.5, 96.45, 1.32),
        (2.04, -1.5, 96.37, .79),
        (79.4, -5, 36.3, .96), (79.04, -5, 39.66, 1.24),
        (77.56, -4.375, 44.46, .91), (94.39, -4.375, 57.63, 1.63),
        (98.32, -4.375, 51.43, 1.75),
        (175.04, 0, 178.33, 1.14), (174.84, 0, 177.39, .8),
        (175.11, 0, 174.52, .93), (175.03, 0, 171.84, 1.34),
        (181.77, -3.25, 175.74, .68), (181.8, -3.25, 174.97, .42),
        (103.68, -3.25, 194.92, .78), (103.71, -3.25, 195.66, .56),
        (108.29, -3.25, 198.28, .82), (109.13, -3.25, 198.32, .57),
        (115.79, -3.25, 198.34, .71), (126.61, -3.25, 198.26, .69),
        (116.74, -2.5, 211.27, 1.54), (114.97, -2.5, 211.35, 1.13),
    ]
    for x, y, z, size in beds:
        windurst_flora.shrub(leaves, petals, rng, np.array([x, y, z]),
                             size, rng.integers(3, 6))
    for a, b, count in [
            ((-7.86, -1.5, 97.6), (-7.86, -1.5, 106.5), 11),
            ((-6.83, -1.5, 96.28), (3., -1.5, 96.28), 12),
            ((181.87, -3.25, 171.), (181.87, -3.25, 182.8), 9),
            ((175.34, 0., 172.), (175.34, 0., 181.25), 8),
            ((103.84, -3.25, 191.), (103.84, -3.25, 195.81), 6),
            ((106.2, -3.25, 198.19), (116., -3.25, 198.19), 7),
            ((79.4, -5., 36.3), (79., -5., 40.), 10),
            ((79., -5., 40.), (77.5, -4.375, 44.5), 8),
            ((94.375, -4.375, 57.625), (98.325, -4.375, 51.425), 11)]:
        for t in sorted(rng.uniform(0, 1, count)):
            root = (1 - t) * np.array(a) + t * np.array(b)
            _tuft(grass, root - .04 * _UP, rng.uniform(.18, .48), rng)


def banks(leaves, petals, gold, stones, grass):
    """Leave the open water between the reeds and the bridge reflections."""
    rng = np.random.default_rng(1238)
    for x, y, z, radius in [
            (82.51, 0., 38.71, .43), (83.41, 0., 39.02, .25),
            (81.61, 0., 41.74, .32), (92.22, 0., 53.92, .49),
            (182.94, 0., 178.36, .56), (183.87, 0., 176.85, .37),
            (177.32, 2.5, 175.52, .49), (178.73, 2.5, 169.41, .52),
            (69.98, 0., -199.65, .77), (71.71, 0., -200.14, .47),
            (49.73, 0., -198.6, .54), (-18.37, 0., -16.38, .46),
            (115.43, 2.5, 196.58, .64), (117.03, 2.5, 196.32, .48)]:
        center = np.array([x, y - .021, z])
        turn = rng.uniform(0., math.tau)
        windurst_arch.pad(leaves, center, radius, turn)
        _lotus(petals, gold, center, radius * .76, turn)
        for angle, scale in ((.78, .58), (2.23, .45)):
            offset = _out(turn + angle) * radius * 1.66
            windurst_arch.pad(leaves, center + offset, radius * scale, angle)

    for x, y, z, size in [
            (81.51, 0., 36.65, .63), (81.48, 0., 37.38, .38),
            (81.28, 0., 38.91, .49), (80.94, 0., 40.62, .32),
            (80.18, 0., 44.35, .77), (79.74, 0., 45.13, .49),
            (96.48, 0., 50.74, .91), (95.93, 0., 51.37, .58),
            (94.79, 0., 53.93, .81), (94.35, 0., 54.79, .45),
            (182.24, 0., 177.19, .68), (182.19, 0., 176.4, .42),
            (182.32, 0., 169.34, .93), (182.23, 0., 168.39, .49),
            (176.13, 2.5, 174.17, .52), (176.21, 2.5, 174.84, .34),
            (112.62, 2.5, 197.85, .72), (113.39, 2.5, 197.74, .56)]:
        root = np.array([x, y, z])
        _stone(stones, rng, root - .164 * size * _UP, size)
    for x, y, z, size in [
            (81.32, 0., 37.98, 1.13), (81.37, 0., 38.23, .81),
            (80.18, 0., 43.67, .89), (79.78, 0., 44.02, 1.22),
            (96.14, 0., 51.99, 1.49), (95.76, 0., 52.36, 1.22),
            (94.41, 0., 54.39, 1.07), (182.21, 0., 175.82, 1.2),
            (182.28, 0., 168.93, 1.69), (176.21, 2.5, 175.32, .79),
            (112.96, 2.5, 197.73, 1.38), (72.22, 0., -216.63, 1.61),
            (72.62, 0., -216.84, 1.23), (73.38, 0., -217.13, 1.04)]:
        windurst_arch.reeds(grass, np.array([x, y + .22, z]), size, rng)


def craft(objects, models, wood, cord):
    """Check the host surfaces before fitting the local and world profiles."""
    for name, key in HOSTS.items():
        if not any(s['mesh_hash'] == key and not s['flags']
                   for s in models.get(name, {}).get('subs', ())):
            raise ValueError(f'Unknown mesh for {name}')
    walks(wood, cord)
    _market(wood, cord)
    for obj in objects:
        start, knot = len(wood.verts), len(cord.verts)
        x, _, z = obj['pos']
        if obj['name'] == 'wi_s_yane' and -80 < x < -60:
            pavilion(wood, cord)
            if z > 0:
                porch(wood, cord)
        elif (obj['name'] in ('wi_k_tubo01', 'wi_k_tubo03') and
              -74 < x < -71 and 22 < z < 23):
            _pot(wood, cord, obj['name'] == 'wi_k_tubo03')
        elif obj['name'] == 'wi_k_ramp' and -125 < x < -50 and 0 < z < 66:
            windurst_flora.lantern(wood, cord, 1.)
        else:
            continue
        wood.place(obj, start)
        cord.place(obj, knot)
    # The Woods profiles use lighter wood on the gourds and lanterns.
    for i, (point, normal, color, uv) in enumerate(wood.verts):
        if color[0] > .58:
            wood.verts[i] = (point, normal, (.58, .58, .58, 1.), uv)


def build(source):
    """Embed local crops for the wood grain, turnings and planting."""
    objects, models, textures, _ = source
    wood, cord, leaves, petals, gold, stones, grass = (
        bastok_arch.Mesh() for _ in range(7))
    craft(objects, models, wood, cord)
    gardens(leaves, petals, grass)
    banks(leaves, petals, gold, stones, grass)
    cedar = _image(textures, 't_win14a', 0x4d08799c846b0f04)
    moss = _image(textures, 't_win17a', 0xf4ff85e1436cd00b)
    leaf = _image(textures, 'win_m01c', SHEETS['win_m01c'])
    blade = _image(textures, 'win_ku02', SHEETS['win_ku02'])
    pollen = Image.new('RGB', (4, 4), (247, 169, 61))
    pads = leaf.crop((71, 74, 89, 89)).convert('RGB').point(
        lambda c: round(c * .86))
    return [
        wood.primitive('timber', cedar.crop((1, 81, 61, 97)), divisor=1),
        cord.primitive('cord', cedar.crop((64, 60, 80, 69)), divisor=1),
        leaves.primitive('leaves', pads, divisor=1),
        petals.primitive('flowers', _petal_colors(), divisor=1),
        gold.primitive('pollen', pollen),
        stones.primitive('moss', moss.crop((4, 44, 106, 145))),
        grass.primitive('grass', blade.crop((25, 97, 30, 120)), divisor=1),
    ]


def terrain(base, folder):
    """The renderer takes both grass and meshes from the first manifest."""
    cfg = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    expected = dict(terrain_y=20, short_grass=True,
                    marsh_grass=['4fa59474c8e28e3f'])
    if cfg != expected or any(base.glob('*.glb')):
        raise ValueError('Expected the Windurst Waters grass pack')
    data = (base / 'marsh.png').read_bytes()
    if hashlib.sha256(data).hexdigest() != _MARSH:
        raise ValueError('Unknown Windurst Waters grass map')
    (folder / 'marsh.png').write_bytes(data)
    cfg['meshes'] = [dict(file='waters.glb', space='ffxi')]
    (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')


def bake(game, verdure, out):
    """Write a new pack without changing the base assets."""
    if (out.exists() or out.is_symlink() or
            out.resolve().is_relative_to(game.resolve()) or
            out.resolve().is_relative_to(verdure.resolve())):
        raise ValueError('Choose a new output outside the game and verdure')
    dat = zone.resolve_zone_dat(str(game), ZONE)
    if not dat:
        raise ValueError('Cannot resolve Windurst Waters')
    source = zone.load_zone_dat(dat)
    prims = build(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(ZONE)
        folder.mkdir(parents=True)
        terrain(verdure / 'grass3d' / 'pack' / 'zones' / str(ZONE), folder)
        zone.write_zone_glb(folder / 'waters.glb', prims, 'ffxi')
        materials(pack / 'materials', verdure, source[1], source[2])
        (pack / 'pack.json').write_text(json.dumps(PACK) + '\n', 'utf-8')
        pack.rename(out)
    return sum(len(p['tris']) for p in prims)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--verdure', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        count = bake(args.game, args.verdure, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f'Windurst Waters, {count} triangles')


if __name__ == '__main__':
    main()
