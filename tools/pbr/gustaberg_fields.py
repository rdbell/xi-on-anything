"""Bake dry soil, canyon faces and scrub for North and South Gustaberg.

Run with --game GAME --catalog WORLD_DB --cooker PBR_COOK --out NEW.
Use the Studio catalog for the same game installation.
"""

import argparse
import json
import math
import os
import pathlib
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# pylint: disable=wrong-import-position
from pbr import bastok_arch
from pbr import cobbles
from pbr import forest_beds
from pbr import jugner_detail
from pbr import pbr_model_export
from pbr import pbr_zone_export as zone
from pbr import starter_fields_mats as starter
from pbr import steps
# pylint: enable=wrong-import-position

_SHEETS = {
    'gus_01': 'be3fc78da81dbc99',
    'gus_02': 'b5f51de882c4735c',
    'gus_03': '4153201bf229c40a',
    'gus_05': '69e79f85121518f4',
    'gus_06': 'a1820ce7fe80fae6',
    'gus_07': 'cc658876c9c0aee0',
}
_MATTE = """normal_scale=1
roughness_scale=1
metallic_scale=0
spec_boost=0.08
pom_scale=0
wet_zone=0
keep_alpha=1
painted_shade=1
"""
_BEDS = {
    106: (
        (84, 205), (84.5, 204), (85.7, 204.3), (87.4, 203), (83.7, 201.5),
        (84, 199), (81, 198), (78, 203), (80.2, 205), (79, 204),
        (76, 200), (77.8, 199), (75, 196), (73, 194), (80, 194),
        (156.9, 402.6), (155.8, 404.8), (156, 406.8), (154, 408.4),
        (155.5, 410), (154, 413), (152, 416), (154.6, 417), (153, 421),
        (163.2, 402.6), (165, 404.6), (167.2, 407), (167, 410),
        (169, 414), (171, 415), (168, 417), (166, 421), (164, 427)),
    107: (
        (175.6, -372.6), (176.8, -371.9), (177.3, -373.4), (178.5, -372.4),
        (179.7, -373.5), (181, -373.7), (182.3, -373), (181, -371.7),
        (182.7, -371), (184, -371.4), (186, -370), (185.3, -368.3),
        (183.3, -367.7), (182, -367.3), (181.2, -369), (178.1, -369.7),
        (176.3, -368), (175.2, -370.6), (179, -365.5), (182, -365),
        (186, -364.7), (188, -366), (190, -366.4), (188.3, -369.8),
        (176, -349), (183, -352), (191, -355), (198, -356),
        (379.6, -635.1), (380.8, -635.8), (380.2, -633.3), (378, -631),
        (381.1, -628.8), (384.4, -638.8), (386, -637.7), (387.7, -638.5),
        (389, -636.7), (391, -638.5), (395, -638), (406, -612),
        (410, -615), (414, -625), (422, -630), (426, -629)),
}
_TREES = {
    106: {2043: '_gu_w11_h', 2044: '_gu_w11_h', 2301: '_gu_w13_h',
          2302: '_gu_w13_h'},
    107: {1816: '_gu_w09_h'},
}
_X, _DOWN, _Z = np.eye(3)


def _ground(source, number):
    """Use opaque terrain triangles only. Decals and loose rocks overlap."""
    objects, models, _, _ = source
    sites = np.array(_BEDS[number])
    tiles = [o for o in objects if not o['name'].startswith(('gu', '_gu'))
             and np.any(np.all(abs(sites - o['pos'][::2]) < 48, axis=1))]
    sheets = {('model', name): (forest_beds.GROUND,) for name in _SHEETS}
    floor = {name: dict(subs=[p for p in models[name]['subs']
                              if not p['flags'] and p['tex_key'] in sheets])
             for name in {o['name'] for o in tiles}}
    return forest_beds.Terrain((tiles, floor, sheets, None), sites.mean(0),
                               np.ptp(sites, axis=0).max() + 20)


def _unit(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def _roots(mesh, ground, center, scale, rng):
    """Flare the narrow trunks into hooked ridges with buried margins."""
    for i in range(6):
        angle = i * math.tau / 6 + rng.uniform(-.27, .27)
        t = np.array([.025, .14, .34, .58, .83, 1.])
        turn = angle + t * rng.uniform(-.57, .57) + .09 * np.sin(11 * t)
        reach = scale * t * rng.uniform(.42, .72)
        spine = center + reach[:, None] * _unit(turn)
        side = _unit(turn + math.pi / 2)
        width = scale * np.array([.052, .106, .083, .067, .041, .012])
        across = np.array([1., .36, -.18, -1.])
        offset = width[:, None] * across
        flat = spine[:, None] + offset[..., None] * side[:, None]
        soil, level = ground.height(flat[..., 0], flat[..., 1])
        if level.min() < .78:
            continue
        rise = scale * np.array([.49, .29, .14, .082, .035, -.07])
        y = soil.reshape(flat.shape[:2]) - rise[:, None] * [0, .81, 1, 0]
        y[:, [0, -1]] += .05
        uv = np.stack(np.meshgrid(.57 + .17 * across, .05 + .87 * t), -1)
        mesh.strip(flat, y, uv, [.28, .63, .75, .31])


def _leaf_sheet():
    y, x = np.mgrid[0:1:96j, -1:1:32j]
    ribs = .82 + .2 * np.exp(-17 * abs(x)) + .08 * np.cos(13 * x)
    colors = [(163, 156, 75), (204, 167, 97), (99, 118, 65),
              (133, 146, 95), (251, 193, 79)]
    light = ribs * (.64 + .49 * y)
    pixels = np.hstack([light[..., None] * c for c in colors])
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _tuft(mesh, point, size, rng):
    """Fan out straw blades, sage leaves and occasional flower stalks."""
    kind = rng.choice(4, p=[.36, .26, .25, .13])
    count = rng.integers(10, 17)
    bloom = rng.random() < .09
    phase = rng.uniform(0, math.tau)
    for i in range(count + int(bloom)):
        stem = i == count
        angle = phase + i * 2.4 + rng.uniform(-.28, .28)
        out = math.cos(angle) * _X + math.sin(angle) * _Z
        side = np.cross(out, _DOWN)
        bend = .14 if stem else rng.uniform(.18, .87)
        length = size * (1.01 if stem else rng.uniform(.54, 1.07))
        reach = length * bend
        height = length * (1 - .63 * bend)
        base = point + .052 * reach * out
        mid = base + .36 * reach * out - .59 * height * _DOWN
        tip = base + reach * out - height * _DOWN
        width = size * (.018 if stem else (.031, .026, .042, .061)[kind])
        shade = rng.uniform(.43, .78)
        first = len(mesh.verts)
        for p, t, w in ((base, .03, .45), (mid, .57, 1.), (tip, .96, 0.)):
            for sign in ((-1, 1) if w else (0,)):
                normal = -.94 * _DOWN + (.9 * t - .3) * out + .28 * sign * side
                uv = ((kind + .5 + .44 * sign) / 5, t)
                value = shade * (.49 + .79 * t)
                mesh.verts.append((p + sign * w * width * side,
                                   normal / np.linalg.norm(normal),
                                   (value, value, value, 1.), uv))
        mesh.tris.extend((first + a, first + b, first + c)
                         for a, b, c in ((0, 1, 2), (2, 1, 3), (2, 3, 4)))
        if stem:
            edge = .012 * size * out
            mesh.face([base - edge, base + edge, tip + edge, tip - edge],
                      [(.1, .33)] * 4, True, .63)
            for j in range(5):
                petal = angle + math.tau * j / 5
                axis = math.cos(petal) * _X + math.sin(petal) * _Z
                rim = tip + size * (.076 * axis - .04 * _DOWN)
                edge = size * .039 * np.cross(axis, _DOWN)
                mesh.face([tip, rim - edge, rim + edge],
                          [(.9, .33), (.84, .94), (.96, .94)], True, .86)


def _patch(mesh, ground, center, size, rng, count):
    for i in range(count):
        angle = i * 2.4 + rng.uniform(-.6, .6)
        radius = size * math.sqrt(i) * rng.uniform(.32, .82)
        x, z = center + radius * _unit(angle)
        y, level = ground.height(x, z)
        if level[0] < .91:
            continue
        scale = size * rng.uniform(.58, 1.07) * (1 - .053 * i)
        _tuft(mesh, np.array([x, y[0] + .09 * scale, z]), scale, rng)


def _image(textures, name):
    _, width, height, pixels = textures['model', name]
    return Image.frombytes('RGBA', (width, height), bytes(pixels))


def _trunks(collision):
    """Keep upright collision faces tall enough to cross the root collar."""
    triangles = np.asarray(collision).reshape(-1, 3, 3)
    tall = np.ptp(triangles[:, :, 1], axis=1) > .4
    narrow = np.ptp(triangles[:, :, ::2], axis=1).max(axis=1) < .6
    return triangles[tall & narrow]


def _fields(source, number):
    ground = _ground(source, number)
    roots = jugner_detail.Mesh()
    plants = bastok_arch.Mesh()
    rng = np.random.default_rng(number)
    for site in _BEDS[number]:
        _patch(plants, ground, site, rng.uniform(.34, .67), rng,
               rng.integers(3, 8))
    trunks = _trunks(source[3])
    for obj in source[0]:
        tree = _TREES[number].get(obj['index'])
        if tree:
            if obj['name'] != tree:
                raise ValueError(f'Expected {tree} in {number}')
            delta = trunks - obj['pos']
            near = np.hypot(delta[..., 0], delta[..., 2]) < .42
            if np.any(near.all(axis=1) & (abs(delta[..., 1]).min(1) < .5)):
                _roots(roots, ground, np.array(obj['pos'][::2]),
                       obj['scale'][1], rng)
    bark = _image(source[2], 'gu_wo6c').crop((64, 33, 126, 126))
    bark.putalpha(255)
    png = pbr_model_export.encode_png_rgba(*bark.size, bark.tobytes())
    return [roots.primitive('roots', png),
            plants.primitive('scrub', _leaf_sheet(), 1)]


def _bindings(catalog):
    """Exclude terrain pieces reused outside Gustaberg, including zone 88."""
    db = sqlite3.connect(catalog.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        count = db.execute('SELECT count(DISTINCT zone) FROM submeshes')
        # The world catalog covers 298 zones, including past versions.
        if count.fetchone()[0] < 298:
            raise ValueError('Use a full world catalog')
        # Group across the world before filtering for local terrain.
        rows = db.execute("""
            SELECT texture, mesh, min(model) FROM submeshes
            GROUP BY texture, mesh
            HAVING min(zone) >= 106 AND max(zone) <= 107
               AND min(model) = max(model)
            """)
        terrain = ('flat', 'miti', 'yama', 'mawari', 'gake', 'tani')
        return {(key, mesh) for key, mesh, model in rows
                if key in _SHEETS.values() and int(mesh, 16)
                and model.startswith(terrain)}
    finally:
        db.close()


# Use the same wrap filter and green channel as the starter fields.
# pylint: disable=protected-access
def _maps(source, name):
    cliff = name in ('gus_01', 'gus_05', 'gus_06')
    w, h = size = tuple(v * 4 for v in source.size)
    light = np.asarray(source.convert('L'), np.float32)
    fine = light - cobbles.blur(light, 1.35)
    edge = starter._resize(np.tanh(fine / 23).astype(np.float32), size)
    rng = np.random.default_rng(int(_SHEETS[name], 16))

    def noise(x, y):
        cells = rng.standard_normal((h // y, w // x), dtype=np.float32)
        return starter._resize(cells, size)

    # Break up the grit along the painted fractures. Wind draws the finer
    # grains into short streaks on the open ground.
    grit = noise(2, 2)
    fleck = noise(5, 4) + .35 * grit
    chips = np.clip(fleck + .42 * edge - 1.05, 0, 1)
    pits = np.clip(-fleck - .52 * edge - 1.15, 0, 1)
    grain = .63 * grit + .37 * noise(3 if cliff else 7, 2)
    height = .39 * edge + .14 * grain + .24 * chips - .19 * pits
    base = .62 if name in ('gus_01', 'gus_02') else .95
    ao = np.clip(base + .14 * edge - .24 * pits + .05 * grain, .21, 1)
    rough = np.clip(.94 - .025 * edge + .025 * pits, .90, .98)
    orm = np.dstack((ao, rough, np.zeros_like(ao)))
    maps = dict(normal=starter._normal(height),
                orm=Image.fromarray(np.uint8(orm * 255 + .5)))
    # Keep the original fine cracks on the distant limestone faces.
    if name == 'gus_01':
        return maps
    sand = rng.standard_normal((h, w), dtype=np.float32)
    tone = .095 * edge + (.075 if cliff else .11) * grain
    tone += (.055 if cliff else .105) * sand
    tone += .09 * chips - .10 * pits + .013
    rgb = [starter._resize(np.asarray(c, np.float32), size) * (1 + tone)
           for c in source.convert('RGB').split()]
    color = Image.fromarray(np.uint8(np.clip(np.dstack(rgb) + .5, 0, 255)))
    alpha = source.getchannel('A').resize(size, Image.Resampling.NEAREST)
    color.putalpha(alpha)
    maps['albedo'] = color
    return maps


# pylint: enable=protected-access


def _materials(folder, cooker, images, bindings):
    folder.mkdir()
    for name, key in _SHEETS.items():
        meshes = sorted(mesh for tex, mesh in bindings if tex == key)
        if not meshes:
            raise ValueError(f'No local meshes for {name}')
        # Both passes need the same shading at the road seams.
        stems = [f'{key}-{mesh}' for mesh in meshes]
        for stem in stems:
            (folder / f'{stem}.mat').write_text(_MATTE, 'utf-8')
        for kind, image in _maps(images[name], name).items():
            first = folder / f'{stems[0]}_{kind}.dds'
            skip = 0 if kind == 'albedo' else 1
            steps.encode(cooker, image, kind, first, skip)
            for stem in stems[1:]:
                os.link(first, folder / f'{stem}_{kind}.dds')


def build(game, out, catalog, cooker):
    """Stage both zone manifests together without replacing an existing pack."""
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new output outside the game')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pack = pathlib.Path(tmp) / 'pack'
        images = {}
        for number in (106, 107):
            dat = zone.resolve_zone_dat(str(game), number)
            if not dat:
                raise ValueError(f'Cannot resolve zone {number}')
            source = zone.load_zone_dat(dat)
            for name, key in _SHEETS.items():
                data = source[2].get(('model', name))
                if not data or data[0] != int(key, 16):
                    raise ValueError(f'Unexpected {name} in zone {number}')
                images[name] = _image(source[2], name)
            parts = _fields(source, number)
            folder = pack / 'zones' / str(number)
            folder.mkdir(parents=True)
            for part in parts:
                name = part['mat_name']
                if not part['tris']:
                    raise ValueError(f'Empty {name} in {number}')
                print(number, name, len(part['tris']))
            zone.write_zone_glb(folder / 'fields.glb', parts, 'ffxi')
            mesh = dict(file='fields.glb', space='ffxi', double_sided=True)
            (folder / 'zone.json').write_text(
                json.dumps(dict(meshes=[mesh])) + '\n', 'utf-8')
        _materials(pack / 'materials', cooker, images, _bindings(catalog))
        info = dict(name='Gustaberg fields', version=1, priority=239,
                    materials_dir='materials')
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--catalog', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out, args.catalog, args.cooker)
    except (OSError, ValueError, sqlite3.Error,
            subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
