"""Bake local Windurst Walls and Port Windurst fittings and materials.

Run with --game GAME --terrain GRASS_PACK --out NEW. Leave the water and
reeds packs mounted. Only the grass map shares the zone manifest.
"""

import argparse
import io
import json
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageEnhance
from PIL import ImageFilter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import bark  # pylint: disable=wrong-import-position
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import geometry_relief  # pylint: disable=wrong-import-position
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import windurst_arch as arch  # pylint: disable=wrong-import-position
from pbr import windurst_flora as flora  # pylint: disable=wrong-import-position
from pbr import windurst_polish as trim  # pylint: disable=wrong-import-position

# Share the Woods profiles without changing the earlier pack recipes.
# pylint: disable=protected-access
_stone = trim._stone
_lotus = trim._lotus
_turn = trim._turn
_finial = trim._finial
_charm = trim._charm
# pylint: enable=protected-access

_UP = np.array([0., -1., 0.])
_X = np.array([1., 0., 0.])
_Z = np.array([0., 0., 1.])
_GRASS = dict(terrain_y=20, short_grass=True, marsh_grass=['d6e60d9d5e08a6ba'])
_WALL = 0x435e6d9c9896d506
_FLOOR = 0xf59b3a3bdec704e9
_TRUNK = 0x9af3f8e76840c857
_MARKET = {'wi_kaco18': 0x91202a9a2cb89f2a, 'wi_kaco23': 0x5a7d46e13d22a7c7}
SHEETS = {'t_win00c': 0x1e8005b6ba132a83, 't_win15c': 0xd6f45c1b62f1c90f}
_SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.55
pom_scale=0.000
wet_zone=0.00
antitile=0
keep_alpha=0
fixed_albedo=1
"""


def _image(textures, name, key):
    actual, w, h, data = textures['model', name]
    if actual != key:
        raise ValueError(f'Unknown texture for {name}')
    return Image.frombytes('RGBA', (w, h), data)


def _pixels(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _relief(rgb, height, ao, rough):
    dy, dx = np.gradient(height)
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    orm = np.dstack((ao, rough, np.zeros_like(ao)))
    return dict(albedo=rgb, normal=_pixels(127.5 * (normal + 1)),
                orm=_pixels(orm))


def _noise(rng, size, pitch):
    w, h = size
    field = rng.standard_normal((h // pitch, w // pitch), dtype=np.float32)
    image = Image.fromarray(field).resize(size, Image.Resampling.BICUBIC)
    return np.asarray(image)


def _detail(rgb, radius):
    light = rgb.convert('L')
    soft = light.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(light, np.float32) - np.asarray(soft)


def loam(source):
    """Keep the soil and moss in RGB separate from the terrain blend mask."""
    size = tuple(v * 4 for v in source.size)
    rng = np.random.default_rng(240)
    base = source.convert('RGB').filter(ImageFilter.MedianFilter(3))
    base = base.resize(size, Image.Resampling.BICUBIC)
    color = np.asarray(base, np.float32)
    moss = np.clip((color[:, :, 1] - color[:, :, 0] + 7) / 19, 0, 1)
    clumps = _noise(rng, size, 9)
    grain = .66 * _noise(rng, size, 3) + .49 * _noise(rng, size, 1)
    tips = np.maximum(grain + .5 * clumps - .45, 0) * moss
    detail = 10 * grain + 6 * clumps + 22 * tips
    color = color * [.81, .88, .79]
    rgb = _pixels(color + detail[:, :, None] * [1., 1.04, .67])
    # The turf meets the darker bank at two edges of the texture atlas.
    u = np.arange(size[0]) / size[0]
    edge = np.clip(np.minimum(u, abs(u - .125)) / .052, 0, 1)
    gain = .49 + .27 * edge**2 * (3 - 2 * edge)
    rgb = _pixels(np.asarray(rgb) * gain[None, :, None])
    rgb.putalpha(source.getchannel('A').resize(size, Image.Resampling.BICUBIC))
    height = .21 * grain + .44 * clumps + .26 * tips
    return _relief(rgb, height, 239 + 11 * grain, 232 - 8 * grain)


def _surface(source, wood=False):
    size = tuple(v * (4 if wood else 8) for v in source.size)
    base = source.convert('RGB').resize(size, Image.Resampling.LANCZOS)
    rng = np.random.default_rng(239)
    grain = .55 * _noise(rng, size, 3) + .44 * _noise(rng, size, 1)
    detail = _detail(base, 9)
    cavity = np.clip(-detail / 35, 0, 1)
    if wood:
        color = np.asarray(base) * [1.22, 1.13, 1.04]
    else:
        color = np.asarray(base, np.float32) * [1.05, 1., 1.09]
    rgb = _pixels(color + (.18 * detail + 8 * grain)[:, :, None])
    height = .011 * detail - .18 * cavity + .066 * grain
    rough = 184 + 30 * cavity - 8 * grain
    return _relief(rgb, height, 252 - 34 * cavity, rough)


def _materials(folder, textures, cooker):
    for name, key in SHEETS.items():
        source = _image(textures, name, key)
        if name == 't_win00c':
            images = loam(source)
            mesh = _MARKET['wi_kaco18']
        else:
            images = _surface(source, wood=True)
            mesh = 0xf6cf50b787d54304
        prefix = f'{key:016x}-{mesh:016x}'
        for kind, image in images.items():
            path = folder / f'{prefix}_{kind}.dds'
            steps.encode(cooker, image, kind, path, int(kind == 'orm'))
        (folder / f'{prefix}.mat').write_text(_SETTINGS, 'utf-8')


def rounded(rows):
    """Curve each edge in the tangent planes shared by both UV islands."""
    weights, faces = geometry_relief.lattice(4)
    grid = geometry_relief.interpolate(rows, weights)
    positions = grid[:, :, :3].copy()
    normals = rows[:, :, 3:6]
    for i in range(3):
        n = normals[:, i:i + 1]
        distance = ((grid[:, :, :3] - rows[:, i:i + 1, :3]) * n).sum(2)
        positions -= .55 * (distance * weights[:, i])[:, :, None] * n
    grid[:, :, :3] = positions
    n = grid[:, :, 3:6]
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return grid[:, faces].reshape(-1, 3, 9)


def _png(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG', compress_level=1)
    return buf.getvalue()


def _replace(objects, models, textures, name, mesh, sheet, key):
    """Embed shared textures here so other cities keep their originals."""
    _require(models, name, mesh)
    sub = next(s for s in models[name]['subs'] if s['mesh_hash'] == mesh)
    if sub['flags'] or sub['tex_key'] != ('model', sheet):
        raise ValueError(f'Unexpected material for {name}')
    source = _image(textures, sheet, key)
    rows = geometry.triangles(sub)
    hide = dict(mesh_hash=f'{mesh:016x}', tex_hash=f'{key:016x}')
    if mesh == _TRUNK:
        rows = rounded(rows)
        images = bark.maps(source, source, key)
        hide.update(min=[9, -30, 161], max=[15, -10, 169])
    else:
        images = _surface(source)
    part = bastok_arch.Mesh()
    for obj in objects:
        if obj['name'] != name:
            continue
        x, _, z = obj['pos']
        if mesh == _TRUNK and not (11 < x < 13 and 163 < z < 165):
            continue
        start = len(part.verts)
        for row in rows.reshape(-1, 9):
            color = zone.unpack_bgra_norm(int(row[6]))
            color = tuple(.77 + .23 * v for v in color)
            part.verts.append((row[:3], row[3:6], color, row[7:]))
        part.place(obj, start)
        part.tris.extend((i, i + 1, i + 2)
                         for i in range(start, len(part.verts), 3))
    data = part.primitive(sheet, images['albedo'], divisor=1)
    data.update(normal_png=_png(images['normal']), orm_png=_png(images['orm']),
                hide=hide)
    return data


def _out(angle):
    return math.cos(angle) * _X + math.sin(angle) * _Z


def _tube(mesh, points, radius, shade=.54, sides=6, guide=_UP):
    """Cut both lengths at the same angle where a rib bends."""
    points = np.asarray(points)
    spans = np.diff(points, axis=0)
    lengths = np.linalg.norm(spans, axis=1)
    axis = spans / lengths[:, None]
    axis = np.vstack((axis[0], axis[1:] + axis[:-1], axis[-1]))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    side = np.cross(axis, guide)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    face = np.cross(side, axis)
    angles = (np.arange(sides) + .5) * math.tau / sides
    rings = points[:, None] + radius * (
        side[:, None] * np.cos(angles)[:, None] +
        face[:, None] * np.sin(angles)[:, None])
    mesh.loft(rings, np.r_[0., lengths.cumsum()] / 1.9,
              np.linspace(.01, .99, sides), shade)


def _band(mesh, center, axis, radius, width, shade=.9):
    axis = axis / np.linalg.norm(axis)
    guide = _UP if abs(axis[1]) < .9 else _Z
    _tube(mesh, [center - axis * width, center + axis * width],
          radius, shade, 8, guide)


def ground(objects, models, tiles):
    """Sample the original opaque lawn triangles across tile boundaries."""
    rows = []
    for obj in objects:
        if obj['name'] in tiles:
            sub = models[obj['name']]['subs'][0]
            if (sub['mesh_hash'] != tiles[obj['name']] or sub['flags'] or
                    any(obj['rot']) or tuple(obj['scale']) != (1., 1., 1.)):
                raise ValueError(f"Unknown ground at {obj['name']}")
            points = np.array([v[0] for v in sub['verts']]) + obj['pos']
            rows.extend(points[sub['tris']])
    a, b, c = np.array(rows).transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 2] - v[:, 0] * u[:, 2]
    valid = abs(det) > 1e-7
    a, u, v, det = (p[valid] for p in (a, u, v, det))

    def sample(x, z):
        dx, dz = x - a[:, 0], z - a[:, 2]
        s = (dx * v[:, 2] - dz * v[:, 0]) / det
        t = (dz * u[:, 0] - dx * u[:, 2]) / det
        inside = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
        y = (a[:, 1] + s * u[:, 1] + t * v[:, 1])[inside]
        if not y.size:
            raise ValueError(f'No ground at {x}, {z}')
        return np.array([x, y.min(), z])

    return sample


def _garden(mesh, objects, models, rng):
    floor = ground(objects, models, {'wi_ro_wo17': 0x225a22663b50954c,
                                     'wi_ro_wo18': 0x6e6bef939bd024da})
    flowers = ('gold', 'rose', 'iris', 'cream')
    native = {f'_wi_hana0{i}': color for i, color in enumerate(flowers)}
    # The sandy path opens onto a grassy crescent below the raised bank.
    beds = [
        (-8, -59, 1.7), (-6.9, -60, 1.3), (-6, -61, 1.8),
        (-5.2, -60.6, .95), (-4.6, -62, 1.6), (-3.4, -62.4, 1.18),
        (-3, -61, 1.34), (-1.6, -60.8, 1.), (-.9, -62.2, 1.42),
        (0, -63, 1.2), (1.1, -64.9, 1.7), (2.8, -65, 1.31),
        (4.1, -65.4, 1.88), (5.4, -64.2, 1.23), (6, -63.7, 1.73),
        (7.2, -64.5, 1.4), (8.4, -63.2, 1.35), (8, -61.6, 1.21),
        (-6.8, -64.9, 1.31), (-5.8, -65.6, 1.55), (-4.2, -67, 1.2),
        (-.6, -68.2, .92), (1.4, -68.4, .82),
        (3.4, -68.5, 1.2), (5.5, -69, 1.5), (7.1, -69.4, 1.18),
    ]
    for obj in objects:
        x, _, z = obj['pos']
        if obj['name'] in ('_wi_kusa01', '_wi_hana01') and (
                -10 < x < 10 and -68 < z < -60):
            beds.append((x, z, 1.45))
    for i, (x, z, size) in enumerate(beds):
        petal = mesh[flowers[(i // 2) % 4]]
        flora.shrub(mesh['leaf'], petal, rng, floor(x, z), size, 6)
        for _ in range(3):
            dx, dz = rng.uniform(-1, 1, 2)
            base = floor(x + dx, z + dz)
            arch.reeds(mesh['grass'], base - .046 * _UP,
                       size * rng.uniform(.24, .57), rng)
    for obj in objects:
        name = obj['name']
        if name in native:
            flora.shrub(mesh['leaf'], mesh[native.pop(name)], rng,
                        np.array(obj['pos']), .91, 4)


def _canal(mesh, rng):
    for x, z in [(-12, -66), (-10, -67), (-8, -68), (-7, -69), (-6, -70)]:
        for i in range(3):
            base = np.array([x + i * .37, 0., z - .32 * i])
            _stone(mesh['moss'], rng, base, rng.uniform(.28, .69))
        center = base - 1.2 * _Z + .018 * _UP
        arch.pad(mesh['leaf'], center, .43, x)
        _lotus(mesh['cream'], mesh['gold'], center, .32, z)
        arch.pad(mesh['leaf'], center + .65 * _X, .25, z)


def _auction(mesh):
    for x in (28, 32, 36, 40, 44, 48, 52, 56):
        crest = np.array([x, -7.27, -56.39])
        bow = [crest + a * _X + b * _UP for a, b in
               [(-2, 0), (-1, .83), (0, 1.19), (1, .83), (2, 0)]]
        _tube(mesh['wood'], bow, .12, guide=_Z)
        for i in (1, 3):
            _band(mesh['rope'], bow[i], bow[i + 1] - bow[i - 1], .16, .123)
        _finial(mesh['wood'], mesh['rope'], bow[2], 1.1)
        _charm(mesh['wood'], mesh['rope'], bow[0], 1.16)


def _trees(mesh, objects, models, rng):
    floor = ground(objects, models, _MARKET)
    for obj in objects:
        x, _, z = obj['pos']
        if obj['name'] != '_win_w04l' or not (11 < x < 21 and 163 < z < 181):
            continue
        for i in range(22 if z < 165 else 10):
            angle = i * 2.4 + rng.uniform(-.3, .3)
            offset = _out(angle) * rng.uniform(.88, 2.46)
            base = floor(x + offset[0], z + offset[2]) - .046 * _UP
            if i % 5 == 0:
                arch.fern(mesh['leaf'], base, rng.uniform(.52, .92))
            else:
                arch.reeds(mesh['grass'], base, rng.uniform(.23, .51), rng)


def _mooring(mesh, base):
    wood, brass = mesh['wood'], mesh['brass']
    _turn(wood, base, 1., [(-.05, .18), (.53, .155), (.61, .205),
                           (.7, .205), (.74, .153)], .54)
    for y in (.09, .61):
        _band(brass, base + y * _UP, _UP, .197, .032, .76)
    turns = np.linspace(0, 5.5 * math.pi, 45)
    rope = [base + .19 * _out(a) + (.18 + .022 * a) * _UP for a in turns]
    _tube(mesh['rope'], rope, .037, .92, 5)


def _cleat(mesh, base):
    _band(mesh['brass'], base + .04 * _UP, _UP, .16, .044, .65)
    _tube(mesh['iron'], [base, base + .21 * _UP], .09, .93, 6, _Z)
    line = [base + x * _X + h * _UP for x, h in
            [(-.32, .26), (-.16, .19), (.16, .19), (.32, .26)]]
    _tube(mesh['iron'], line, .061, 1., 6)


def harbor(mesh):
    """Follow the existing deck rails and leave the gangway open."""
    for x, z, width, side in [(8.56, 12.49, .79, _X), (12.43, 12.46, .79, _X),
                              (6.77, 10.89, .79, _Z), (6.69, 5.26, .79, _Z)]:
        mid = np.array([x, -3.74, z])
        _tube(mesh['wood'], [mid - width * side, mid + width * side], .083)
        for sign in (-1, 1):
            knot = mid + sign * width * side
            _tube(mesh['wood'], [knot - .94 * _UP, knot], .089, .54, 8, _Z)
            for h in (.04, .119, .198):
                _band(mesh['rope'], knot - h * _UP, _UP, .108, .034)
    for x, z in [(6.84, 12.3), (10.52, 12.34), (6.85, 7.06)]:
        base = np.array([x, -2.834, z])
        _mooring(mesh, base)
        _cleat(mesh, base + .58 * _X)
    turns = np.linspace(0, math.tau * 4, 68)
    coil = [np.array([7.62, -2.872, 9.16]) + (.14 + .012 * a) * _out(a)
            for a in turns]
    _tube(mesh['rope'], coil, .038, 1., 5)
    rim = []
    for x in range(6, 23, 2):
        path = [np.array([x + .5, y, z]) for y, z in
                [(-9.74, -.38), (-7.82, 1.99), (-6.21, 4.82)]]
        _tube(mesh['wood'], path, .094, .56, 6, _X)
        rim.append(path[-1])
        for j in range(3):
            center = path[-1] + (.025 + .031 * j) * (path[-2] - path[-1])
            _band(mesh['rope'], center, path[-2] - path[-1], .119, .039)
    _tube(mesh['wood'], [rim[0], rim[-1]], .096)
    for i in (0, 2, 6, 8):
        _charm(mesh['wood'], mesh['rope'], rim[i], 1.15)


def _shore(mesh, rng):
    for x, z in [(16.2, 123), (16.2, 127), (18.3, 130), (25, 135.8)]:
        base = np.array([x, 0., z])
        _stone(mesh['moss'], rng, base, .52)
        _stone(mesh['moss'], rng, base + .4 * _X - .34 * _Z, .34)
        arch.reeds(mesh['grass'], base - .12 * _UP, .97, rng)


def _require(models, name, key):
    subs = models.get(name, {}).get('subs', ())
    if not any(s['mesh_hash'] == key for s in subs):
        raise ValueError(f'Unknown mesh for {name}')


def _palette(number, textures):
    def crop(name, key, box):
        tile = _image(textures, name, key).crop(box)
        return tile.transpose(Image.Transpose.TRANSPOSE)

    if number == 239:
        wood = crop('t_win14', 0xa6926a8fca6c60d1, (1, 1, 61, 77))
        moss = crop('t_win07', 0xc885b4f25b76a57b, (1, 4, 125, 113))
    else:
        wood = crop('t_win15c', 0xd6f45c1b62f1c90f, (1, 1, 124, 79))
        moss = crop('t_win17c', 0x3173482aa1670e0c, (4, 24, 98, 121))
    colors = dict(brass=(241, 180, 96),
                  iron=(67, 63, 56), gold=(255, 185, 57), iris=(172, 140, 255),
                  rose=(252, 98, 126), cream=(255, 235, 199))
    images = {k: Image.new('RGB', (4, 4), c) for k, c in colors.items()}
    images.update(wood=wood, moss=moss,
                  grass=crop('win_ku02', 0x151d490061142a15, (25, 97, 30, 120)),
                  leaf=crop('win_m01c', 0x62870c89f628fa77, (71, 74, 89, 89)))
    if number == 239:
        images['rope'] = crop('t_win14', 0xa6926a8fca6c60d1, (2, 81, 60, 95))
    else:
        images['leaf'] = ImageEnhance.Brightness(images['leaf']).enhance(1.55)
        images['grass'] = ImageEnhance.Brightness(images['grass']).enhance(1.39)
        images['rope'] = crop('t_win14c', 0xc9d54b202b570c7b, (66, 40, 79, 46))
    images['rope'] = ImageEnhance.Brightness(images['rope']).enhance(1.63)
    return images


def district(number, objects, models, textures):
    """Keep the two sets of fittings in separate world meshes."""
    images = _palette(number, textures)
    mesh = {k: bastok_arch.Mesh() for k in images}
    rng = np.random.default_rng(number)
    if number == 239:
        _require(models, 'wi_h_auc00h', 0x844e6058fa5f371d)
        _garden(mesh, objects, models, rng)
        _canal(mesh, rng)
        _auction(mesh)
        parts = [_replace(objects, models, textures, 'wi_startree_in',
                          _WALL, 't_win07', 0xc885b4f25b76a57b),
                 _replace(objects, models, textures, 'wi_startree_in',
                          _FLOOR, 't_win02', 0x4fa92d653d3dd55e)]
    else:
        _require(models, 'wi_s_ship', 0x75e0220edf2b76b3)
        _require(models, 'wi_s_ship_1', 0x6f5f2990b335ab1)
        _require(models, 'wi_h_soko00', 0xf6cf50b787d54304)
        parts = [_replace(objects, models, textures, '_win_w04l',
                          _TRUNK, 'win_w01c', 0xdd6ef08abaf7efbb)]
        _trees(mesh, objects, models, rng)
        harbor(mesh)
        _shore(mesh, rng)
    for name, item in mesh.items():
        if item.tris:
            part = item.primitive(name, images[name], divisor=1)
            if name in ('brass', 'iron'):
                part.update(metallic=.7, roughness=.43)
            parts.append(part)
    return parts


def write_zone(pack, terrain, number, parts):
    """The first manifest owns both the grass mask and the new mesh."""
    folder = pack / 'zones' / str(number)
    folder.mkdir(parents=True)
    config = {}
    if number == 239:
        base = terrain / 'zones' / '239'
        config = json.loads((base / 'zone.json').read_text('utf-8'))
        if config != _GRASS or any(base.glob('*.glb')):
            raise ValueError('Expected Windurst Walls grass')
        shutil.copyfile(base / 'marsh.png', folder / 'marsh.png')
    else:
        # Soft reflected light under the canopy lifts the deepest shadows.
        config['lights'] = [dict(pos=[11, -22, 155], range=6,
                                 color=[1.65, 1.65, 1.2045])]
    if not parts or any(not part['tris'] for part in parts):
        raise ValueError(f'Empty mesh in zone {number}')
    zone.write_zone_glb(folder / 'trim.glb', parts, 'ffxi')
    config['meshes'] = [dict(file='trim.glb', space='ffxi')]
    config['hide'] = [p['hide'] for p in parts if 'hide' in p]
    (folder / 'zone.json').write_text(json.dumps(config) + '\n', 'utf-8')


def build(game, terrain, out, cooker):
    """Publish both zones together outside the source directories."""
    if out.exists() or out.is_symlink() or any(
            out.resolve().is_relative_to(p.resolve()) for p in (game, terrain)):
        raise ValueError('Choose a new output outside the game and grass pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for number in (239, 240):
            path = zone.resolve_zone_dat(str(game), number)
            if not path:
                raise ValueError(f'Cannot resolve zone {number}')
            objects, models, textures, _ = zone.load_zone_dat(path)
            parts = district(number, objects, models, textures)
            print(number, sum(len(p['tris']) for p in parts), 'triangles')
            write_zone(pack, terrain, number, parts)
            if number == 240:
                _materials(folder, textures, cooker)
        info = dict(name='Windurst Walls and Port Windurst', priority=236,
                    version=1, materials_dir='materials')
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--terrain', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.terrain, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
