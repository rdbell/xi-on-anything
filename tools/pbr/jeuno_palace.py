"""Fit stone friezes and flowering borders to Ru'Lude Gardens.

Run with --game GAME --out NEW --base PRIOR. Mount NEW in place of PRIOR.
Keep the rose beds in the same zone config as the palace garden.
"""

import argparse
import json
import math
import pathlib
import random
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import san_arch  # pylint: disable=wrong-import-position

_ZONE = 243
_UP = np.array([0., -1., 0.])
_FILE = 'palace.glb'
# The east terrace spans four terrain tiles. Each half of the courtyard
# has its own mirrored pair of lawns.
_SURVEY = {
    'way09': (0x4cd1883ff32df8b0, 'kusa'),
    'way10': (0xa8b3a7ef468ac415, 'kusa'),
    'way12': (0x18c9c7838e97f84f, 'kusa'),
    'way13': (0x50e35ea81f561b62, 'kusa'),
    'kou01': (0xb9a03291282a483b, 'kusa'),
    'kou02': (0x9088ac9591f285c2, 'kusa'),
    'funsui': (0xa3f5a9edbf181c44, 'tuika_00'),
    '_ju_w031_h': (0x3c93478a087fdee9, 'ju_w07c'),
}
_TERRACE = [(37.5, -46), (42.5, -46), (42.5, -29.5), (40, -29.5),
            (39.19, -29.6), (38.22, -30.22), (37.6, -31.18), (37.5, -32)]
_COURT = [(4.5, 108), (11.5, 108), (11.5, 113.7), (9.7, 115.5),
          (4.5, 115.5)]
_LIMESTONE, _BRASS, _FRIEZE, _SLATE = range(4)


def _inlay():
    """Carve two overlapping waves around a run of brass diamonds."""
    y, x = np.mgrid[:128, :256]
    rng = np.random.default_rng(243)
    grain = rng.normal(0, .059, x.shape)
    for size in (8, 32, 64):
        noise = rng.normal(0, .063, (size, 2 * size)).astype('f')
        grain += np.asarray(Image.fromarray(noise).resize((256, 128)))
    # The lower edge gathers dust beneath the projecting lip.
    wear = .85 + .15 * np.sin(y * math.pi / 128)
    grain = (wear + grain)[:, :, None]
    stone = grain * [184, 178, 163]
    gold = grain * [167, 138, 97]
    slate = grain * [92, 101, 98]
    height = abs((y - 64) / 64)
    phase = x * math.pi / 128
    wave = abs(height - .62 * abs(np.sin(phase)))
    gem = height + 1.7 * abs(np.cos(phase))
    rim = np.minimum(wave, abs(height - .88))
    dark = (rim < .195) | (gem < .54)
    light = (rim < .087) | (gem < .32)
    lace = np.where(dark[..., None], slate * .76, slate)
    lace = np.where(light[..., None], gold, lace)
    sheet = np.vstack((stone, gold, lace, slate))
    return Image.fromarray(np.clip(sheet, 0, 255).astype('uint8'))


def _miter(path):
    sides = np.roll(path, -1, axis=0) - path
    normal = np.cross(sides, _UP)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    bisect = .5 * (normal + np.roll(normal, 1, axis=0))
    return bisect / np.sum(bisect**2, axis=1, keepdims=True)


def _course(mesh, lower, upper, material, shade):
    """Fit whole repeats per face. Put each join at a tile boundary."""
    top, bottom = (material + np.array([.02, .98])) / 4
    uv = [(.001, bottom), (.999, bottom), (.999, top), (.001, top)]
    for i, point in enumerate(lower):
        length = np.linalg.norm(point - lower[i - 1])
        count = max(1, round(length / .87))
        for j in range(count):
            a, b = j / count, (j + 1) / count
            left = (1 - a) * lower[i - 1] + a * point
            right = (1 - b) * lower[i - 1] + b * point
            right_top = (1 - b) * upper[i - 1] + b * upper[i]
            left_top = (1 - a) * upper[i - 1] + a * upper[i]
            mesh.face([left, right, right_top, left_top], uv, True, shade)


def _moulding(mesh, outline, profile):
    """Miter the section at each corner."""
    path = np.array([(x, 0., z) for x, z in outline])
    side = _miter(path)
    last = None
    for distance, rise, material, shade in profile:
        ring = path + side * distance + rise * _UP
        if last is not None:
            _course(mesh, last, ring, material, shade)
        last = ring


def _rim(mesh, outline, level):
    profile = [(-.14, -.06, None, 1.), (.135, -.06, _SLATE, .8),
               (.135, .034, _LIMESTONE, .78), (.097, .06, _LIMESTONE, 1.),
               (.097, .198, _FRIEZE, .9), (.148, .229, _SLATE, .8),
               (.148, .27, _LIMESTONE, .93), (.104, .31, _LIMESTONE, 1.),
               (-.112, .31, _LIMESTONE, .95), (-.14, .281, _LIMESTONE, .8),
               (-.14, -.06, _LIMESTONE, .73)]
    _moulding(mesh, outline, [(d, h - level, m, s) for d, h, m, s in profile])


def _lawn_points(objects, models):
    lawn = []
    for item in objects:
        name = item['name']
        if name not in _SURVEY or _SURVEY[name][1] != 'kusa':
            continue
        mat = zone.make_trs_row(*item['pos'], *item['rot'], *item['scale'])
        basis = np.array(mat).reshape(4, 4)[:3, :3]
        for sub in models[name]['subs']:
            if sub['mesh_hash'] == _SURVEY[name][0]:
                points = geometry.triangles(sub)[:, :, :3].reshape(-1, 3)
                lawn.extend(points @ basis + item['pos'])
    return np.array(lawn).reshape(-1, 3)


def borders(objects, models):
    """Trace the outer edge of the lawns, inside the pavement."""
    mesh = bastok_arch.Mesh()
    lawn = _lawn_points(objects, models)
    outlines = [(_TERRACE, -1.)]
    for sign in [-1, 1]:
        for side in [-1, 1]:
            points = [(sign * x, 118 + side * (z - 118)) for x, z in _COURT]
            if side * sign < 0:
                points.reverse()
            points = [(x, min(z, 127.75)) for x, z in points]
            outlines.append((points, 3.))
    for outline, height in outlines:
        for x, z in outline:
            distance = np.linalg.norm(lawn - [x, height, z], axis=1)
            if not np.any(distance < .09):
                raise ValueError('Unexpected palace lawn boundary')
        _rim(mesh, outline, height)
    return mesh


def _octagon(x, z, cut):
    return [(-x + cut, -z), (x - cut, -z), (x, -z + cut), (x, z - cut),
            (x - cut, z), (-x + cut, z), (-x, z - cut), (-x, -z + cut)]


def fountain():
    """Keep the stone slope and echo its clipped corners on both tiers."""
    mesh = bastok_arch.Mesh()
    _moulding(mesh, _octagon(4.5, 4.5, 1.), [
        (-.1, .018, None, 1.), (.046, .018, _SLATE, .72),
        (.046, .124, _LIMESTONE, .92), (.012, .176, _LIMESTONE, 1.),
        (.012, .221, _BRASS, .85), (-.018, .235, _SLATE, .9),
        (-.049, .586, _FRIEZE, 1.), (.015, .612, _SLATE, .76),
        (.015, .671, _BRASS, .94), (.066, .74, _LIMESTONE, .71),
        (.066, .81, _LIMESTONE, .9), (.008, .854, _LIMESTONE, 1.),
        (-.215, .854, _LIMESTONE, .95), (-.24, .783, _SLATE, .8)])
    _moulding(mesh, _octagon(1.6, 2.2, .2), [
        (-.127, .88, None, 1.), (.04, .88, _SLATE, .8),
        (.04, 1.06, _SLATE, 1.), (.018, 1.105, _BRASS, 1.),
        (-.07, 1.145, _BRASS, .8), (-.12, 1.18, _SLATE, .8)])
    _moulding(mesh, _octagon(1.49, 2.04, .17), [
        (-.053, 1.71, None, 1.), (.04, 1.73, _SLATE, .8),
        (.066, 1.79, _BRASS, .93), (.066, 1.9, _SLATE, 1.),
        (.023, 1.933, _BRASS, .96), (-.09, 1.933, _SLATE, 1.)])
    return mesh


def _garden_sheet():
    y, x = np.mgrid[:64, :64] / 63
    mid = abs(x - .5)
    blade = .45 + .5 * y + .18 * np.exp(-mid * 23)
    petal = .45 + .56 * y + .17 * np.cos(mid * 11)
    colors = [[104, 154, 77], [161, 154, 220], [216, 126, 149],
              [241, 202, 147]]
    sheet = np.hstack([(blade if i == 0 else petal)[..., None] * color
                       for i, color in enumerate(colors)])
    return Image.fromarray(np.clip(sheet, 0, 255).astype('uint8'))


def _blade(mesh, root, tip, width, shade):
    axis = tip - root
    cross = np.cross(axis, _UP)
    edge = width * cross / np.linalg.norm(cross)
    node = root + axis * .62 + _UP * width * 2
    for sign in (-1, 1):
        side = node + sign * edge - .58 * width * _UP
        u = .125 + sign * .112
        mesh.face([root, node, side], [(.125, .02), (.125, .55), (u, .55)],
                  sign < 0, shade)
        mesh.face([node, tip, side], [(.125, .55), (.125, .98), (u, .55)],
                  sign < 0, shade)


def _spire(mesh, rng, root, tip, color):
    """Taper the flower bells toward the tip of each stem."""
    for side in [np.array([.012, 0., 0.]), np.array([0., 0., .012])]:
        mesh.face([root - side, root + side, tip + side, tip - side],
                  [(.06, .05), (.18, .05), (.18, .95), (.06, .95)],
                  True, .85)
    start = rng.uniform(0., math.tau)
    for i in range(8):
        angle = start + 2.4 * i + rng.uniform(-.4, .4)
        axis = np.array([math.cos(angle), 0., math.sin(angle)])
        base = root + (tip - root) * (.63 + .05 * i)
        radius = .079 - .004 * i
        center = base + radius * (axis + .65 * _UP)
        edge = radius * np.cross(axis, _UP) * .87
        high = .85 * radius * _UP
        u = .125 + color * .25
        mesh.face([center - edge, center - high, center + edge, center + high],
                  [(u - .11, .68), (u, .21), (u + .11, .68), (u, .98)],
                  True)
        mesh.face([base, center + edge, center + high, center - edge],
                  [(u, .02), (u + .11, .75), (u, .98), (u - .11, .75)],
                  True)


def flowers(seed):
    """Plant sword leaves and tall spires in pockets around the topiary."""
    mesh = bastok_arch.Mesh()
    rng = random.Random(seed)
    start = rng.random() * math.tau
    for n in range(6):
        angle = start + n * math.tau / 6
        axis = np.array([math.cos(angle), 0., math.sin(angle)])
        root = .54 * axis + .105 * _UP
        for _ in range(13):
            a = angle + rng.uniform(-1.35, 1.35)
            reach = rng.uniform(.21, .56)
            rise = rng.uniform(.66, 1.16) - reach * .57
            tip = root + [reach * math.cos(a), -rise, reach * math.sin(a)]
            _blade(mesh, root, tip, rng.uniform(.04, .082),
                   rng.uniform(.66, 1.))
        for i in range(3):
            a = angle + i - 1
            tip = root + [.32 * math.cos(a), rng.uniform(-1.46, -1.03),
                          .32 * math.sin(a)]
            _spire(mesh, rng, root, tip, 1 + seed % 3)
    return mesh


def palace(objects, models):
    """Only decorate placements with the surveyed stone and plant meshes."""
    for name, (key, texture) in _SURVEY.items():
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and s['tex_key'] == ('model', texture)
                   for s in subs):
            raise ValueError(f'Unexpected garden mesh {name}')
    if not any(s['mesh_hash'] == 0x59709cfc03f354e9 and
               s['tex_key'] == ('model', 'map17')
               for s in models['funsui']['subs']):
        raise ValueError('Unexpected pedestal mesh')
    stone = borders(objects, models)
    beds = bastok_arch.Mesh()
    for item in objects:
        if item['name'] == 'funsui':
            san_arch.place(stone, fountain(), item)
        elif item['name'] == '_ju_w031_h':
            san_arch.place(beds, flowers(item['index']), item)
    if not beds.tris or not any(o['name'] == 'funsui' for o in objects):
        raise ValueError('Missing garden placements')
    plants = beds.primitive('spires', _garden_sheet(), divisor=1)
    plants['double_sided'] = True
    return [stone.primitive('frieze', _inlay(), divisor=1), plants]


def write_pack(game, out, base):
    """Stage the complete zone pack without changing the prior release."""
    if (out.exists() or out.is_symlink() or
            out.resolve().is_relative_to(game.resolve()) or
            out.resolve().is_relative_to(base.resolve())):
        raise ValueError('Choose a new output outside the game and base')
    dat = zone.resolve_zone_dat(str(game), _ZONE)
    if not dat:
        raise ValueError('Cannot resolve Ru\'Lude Gardens')
    objects, models, _, _ = zone.load_zone_dat(dat)
    parts = palace(objects, models)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = shutil.copytree(base, pathlib.Path(temp) / 'pack')
        folder = pack / 'zones' / str(_ZONE)
        config = folder / 'zone.json'
        info = json.loads(config.read_text('utf-8'))
        if not isinstance(info.get('meshes'), list):
            raise ValueError('Missing base zone meshes')
        if (folder / _FILE).exists() or any(
                item['file'] == _FILE for item in info['meshes']):
            raise ValueError('Palace mesh already installed')
        zone.write_zone_glb(folder / _FILE, parts, 'ffxi')
        info['meshes'].append(dict(file=_FILE, space='ffxi'))
        config.write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)
    for part in parts:
        print(part['mat_name'], len(part['tris']), 'triangles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        write_pack(args.game, args.out, args.base)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
