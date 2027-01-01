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
    'gete02': (0x6cffd880fcc771ab, 'map06'),
    '_ju_w031_h': (0x3c93478a087fdee9, 'ju_w07c'),
}
# The plaza walls cross tile boundaries. Check a corner on each tile in
# world space before fitting a continuous course across them.
_STONE = {
    'way04': (0xb4c8984893305ae6, 'tuika_00', (-4, -1, -98)),
    'way08': (0xaa823caf8be1bd40, 'tuika_00', (4, -1, -98)),
    'way05a': (0x41b2e379fc5a75f2, 'tuika_00', (-11, 8, -47)),
    'way05b': (0x477d960349bd1769, 'tuika_00', (-16, 8, -47)),
    'way06a': (0x45bc1196571a28e5, 'tuika_00', (-11, 8, -32)),
    'way09a': (0xa91c4fabb4384884, 'tuika_00', (11, 8, -47)),
    'way09b': (0x2f61f9ed007e0d14, 'tuika_00', (1, 8, -60)),
    'way10a': (0x2667dd9a7b2d35b4, 'tuika_00', (11, 8, -32)),
    'way10b': (0x8683dd38d3c7e117, 'tuika_00', (16, 8, -33)),
    'way12a': (0xff2e4187ec2127bc, 'tuika_00', (42, 9, -76)),
    'way12': (0x4fc2e2f6a9c2cc91, 'tuika_00', (54, 8, -60)),
    'way06': (0x6ce8ef26a28d6160, 'tuika_00', (-4, 7.7, -28)),
    'way10': (0x3095ea12600d9a6, 'tuika_00', (4, 7.7, -28)),
    'way09': (0x16ce9d4a1eadca40, 'tuika_00', (37, -1, -46.5)),
    'way13': (0x542722aeddaa0b3f, 'tuika_00', (43, -1, -29)),
    'kou01': (0xdf9189f3f3515017, 'tuika_00', (4, 2, 108)),
    'kou01a': (0x3120528b129441aa, 'kaka', (4, -3.75, 88)),
    'dai_02': (0x45b1eca2428771ba, 'map06', (5.25, 2, 96.63)),
}
_TERRACE = [(37.5, -46), (42.5, -46), (42.5, -29.5), (40, -29.5),
            (39.19, -29.6), (38.22, -30.22), (37.6, -31.18), (37.5, -32)]
_COURT = [(4.5, 108), (11.5, 108), (11.5, 113.7), (9.7, 115.5),
          (4.5, 115.5)]
_ROWS = 6
_LIMESTONE, _BRASS, _FRIEZE, _SLATE, _BLOCK, _CARVING = range(_ROWS)
_PITCH = {_FRIEZE: .87, _BLOCK: 1.38, _CARVING: .91}


def _carving(grain, field, x, y):
    """Cut the palace's interlocked diamonds into a stone course."""
    side = .5 - abs(x / 256 - .5)
    row = abs(y / 128 - .5)
    edge = np.minimum(side * 2., .5 - row)
    bed = np.clip(edge * 36., 0., 1.)
    # Keep the mineral flecks visible in the low evening sun.
    soft = np.asarray(field.resize((84, 42)).resize(field.size))
    broad = np.asarray(field.resize((32, 16)).resize(field.size))
    veins = np.asarray(field.resize((128, 64)).resize(field.size))
    mineral = grain[:, :, 0] + .85 * (broad - .91) + .86 * (veins - soft)
    mortar = (.53 + .47 * bed) * (1. - .17 * np.exp(-13. * edge))
    block = (mineral * mortar)[..., None] * [156, 151, 148]
    knot = abs(2. * side + row - .7)
    braid = np.minimum(knot, abs(row - .37))
    cut = np.clip((.092 - braid) * 18., 0., 1.)
    cut = np.maximum(cut, np.clip((.165 - 2. * side - row) * 12., 0., 1.))
    slope = np.gradient(cut, axis=0)
    relief = (.815 + .215 * cut + 1.1 * slope)[..., None]
    return block, relief * soft[..., None] * [176, 170, 156]


def _inlay():
    """Carve two overlapping waves around a run of brass diamonds."""
    y, x = np.mgrid[:128, :256]
    rng = np.random.default_rng(243)
    grain = rng.normal(0, .038, x.shape)
    for size in (8, 32, 64):
        noise = rng.normal(0, .063, (size, 2 * size)).astype('f')
        field = Image.fromarray(np.pad(noise, ((0, 0), (2, 2)), mode='wrap'))
        box = (2, 0, 2 + 2 * size, size)
        grain += np.asarray(field.resize((256, 128), box=box))
    # The lower edge gathers dust beneath the projecting lip.
    wear = .85 + .15 * np.sin(y * math.pi / 128)
    grain = (wear + grain)[:, :, None]
    # The narrow lips compress the grain vertically as the camera moves.
    field = Image.fromarray(grain[:, :, 0].astype('f'))
    fine = np.asarray(field.resize((160, 24)).resize(field.size))
    stone = fine[..., None] * [184, 178, 163]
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
    carving = _carving(grain, field, x, y)
    sheet = np.vstack((stone, gold, lace, slate, *carving))
    return Image.fromarray(np.clip(sheet, 0, 255).astype('uint8'))


def _sweep(mesh, path, profile, up=_UP, closed=True):
    """Miter adjacent edges. Keep the ends square on a run of coping."""
    path = np.array(path, dtype=float)
    sides = np.roll(path, -1, axis=0) - path
    normal = np.cross(sides, up)
    if not closed:
        normal[-1] = normal[-2]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    bisect = .5 * (normal + np.roll(normal, 1, axis=0))
    if not closed:
        bisect[0] = normal[0]
    side = bisect / np.sum(bisect**2, axis=1, keepdims=True)
    last = None
    for distance, rise, material, shade in profile:
        ring = path + side * distance + rise * up
        if last is not None:
            _course(mesh, last, ring, material, shade, closed)
        last = ring


def _course(mesh, lower, upper, material, shade, closed):
    """Fit whole repeats per face. Put each join at a tile boundary."""
    top, bottom = (material + np.array([.02, .98])) / _ROWS
    uv = [(.001, bottom), (.999, bottom), (.999, top), (.001, top)]
    pitch = _PITCH.get(material, 2.8)
    for i in range(0 if closed else 1, len(lower)):
        point = lower[i]
        length = np.linalg.norm(point - lower[i - 1])
        count = max(1, round(length / pitch))
        for j in range(count):
            a, b = j / count, (j + 1) / count
            left = (1 - a) * lower[i - 1] + a * point
            right = (1 - b) * lower[i - 1] + b * point
            right_top = (1 - b) * upper[i - 1] + b * upper[i]
            left_top = (1 - a) * upper[i - 1] + a * upper[i]
            mesh.face([left, right, right_top, left_top], uv, True, shade)


def _moulding(mesh, outline, profile):
    _sweep(mesh, [(x, 0., z) for x, z in outline], profile)


def _bend(mesh, radius, profile, flare=0.):
    """Keep four inlays around the terrace bend, with shared radial normals."""
    center = np.array([40., -1., -32.])
    for lower, upper in zip(profile, profile[1:]):
        width, height = lower[:2]
        distance, rise, material, shade = upper
        top, bottom = (material + np.array([.02, .98])) / _ROWS
        color = (shade, shade, shade, 1.)
        for tile in range(4):
            for step in range(5):
                angle = (tile + step / 4) * math.pi / 8
                axis = np.array([-math.sin(angle), 0., math.cos(angle)])
                reach = 1 + flare * math.sin(2 * angle)**4
                normal = ((rise - height) * axis -
                          (distance - width) * reach * _UP)
                normal /= np.linalg.norm(normal)
                u = .001 + .998 * step / 4
                index = len(mesh.verts)
                for offset, level, v in ((width, height, bottom),
                                         (distance, rise, top)):
                    point = center + axis * (radius + offset * reach)
                    point += level * _UP
                    mesh.verts.append((point, normal, color, (u, v)))
                if step:
                    mesh.tris.extend([(index - 2, index + 1, index),
                                      (index - 2, index - 1, index + 1)])


def _rim(mesh, outline, level):
    profile = [(-.14, -.06, None, 1.), (.135, -.06, _SLATE, .8),
               (.135, .034, _LIMESTONE, .78), (.097, .06, _LIMESTONE, 1.),
               (.097, .198, _FRIEZE, .9), (.148, .229, _SLATE, .8),
               (.148, .27, _LIMESTONE, .93), (.104, .31, _LIMESTONE, 1.),
               (-.112, .31, _LIMESTONE, .95), (-.14, .281, _LIMESTONE, .8),
               (-.14, -.06, _LIMESTONE, .73)]
    if outline == _TERRACE:
        path = [(x, level, z) for x, z in [outline[-1], *outline[:4]]]
        _sweep(mesh, path, profile, closed=False)
        _bend(mesh, 2.5, profile)
    else:
        _sweep(mesh, [(x, level, z) for x, z in outline], profile)


def _world_points(item, sub):
    mat = zone.make_trs_row(*item['pos'], *item['rot'], *item['scale'])
    basis = np.array(mat).reshape(4, 4)[:3, :3]
    points = geometry.triangles(sub)[:, :, :3].reshape(-1, 3)
    return points @ basis + item['pos']


def _check_stone(objects, models):
    for name, (key, texture, corner) in _STONE.items():
        subs = models.get(name, {}).get('subs', ())
        part = next((s for s in subs if s['mesh_hash'] == key and
                     s['tex_key'] == ('model', texture)), None)
        if part is None:
            raise ValueError(f'Unexpected stone mesh {name}')
        missing = [corner]
        if name in ('kou01', 'kou01a', 'dai_02'):
            missing.append(np.array(corner) * [-1, 1, 1])
        for item in objects:
            if item['name'] != name:
                continue
            world = _world_points(item, part)
            missing = [p for p in missing if not np.any(
                np.linalg.norm(world - p, axis=1) < .04)]
        if missing:
            raise ValueError(f'Unexpected stone placement {name}')


def _lawn_points(objects, models):
    lawn = []
    for item in objects:
        name = item['name']
        if name not in _SURVEY or _SURVEY[name][1] != 'kusa':
            continue
        for sub in models[name]['subs']:
            if sub['mesh_hash'] == _SURVEY[name][0]:
                lawn.extend(_world_points(item, sub))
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


def _diamond(mesh, x, z, height, width, half_height, sign):
    """Echo the diamonds in the garden inlay."""
    path = np.array([(x, -height, z + sign * width),
                     (x, -height - half_height, z),
                     (x, -height, z - sign * width),
                     (x, -height + half_height, z)])
    _sweep(mesh, path, [
        (0., -.04, None, 1.), (0., .04, _SLATE, .75),
        (-.048, .095, _SLATE, .9), (-.08, .095, _BRASS, .84),
        (-.125, .029, _SLATE, .86), (-.125, -.055, _SLATE, .75)],
           np.array([sign, 0., 0.]))


def _gate():
    """Frame the two square caps above the striped shafts."""
    mesh = bastok_arch.Mesh()
    for z in (-.01, 13.99):
        corners = [(-1.5, z - 1.49), (1.5, z - 1.49),
                   (1.5, z + 1.49), (-1.5, z + 1.49)]
        _moulding(mesh, corners, [
            (-.22, 13.62, None, 1.), (.03, 13.78, _SLATE, .8),
            (.14, 13.91, _LIMESTONE, .78), (.14, 14.09, _LIMESTONE, .76),
            (.03, 14.19, _LIMESTONE, .9), (-.08, 14.19, _SLATE, .74)])
        _moulding(mesh, corners, [
            (-.08, 16.50, None, 1.), (.055, 16.50, _SLATE, .76),
            (.17, 16.66, _LIMESTONE, .74), (.17, 16.82, _LIMESTONE, .83),
            (-.02, 16.98, _LIMESTONE, .92), (-.22, 16.98, _LIMESTONE, .81)])
        for sign in (-1, 1):
            _diamond(mesh, sign * 1.5, z, 15.35, .89, .89, sign)
    for sign in (-1, 1):
        for h in (14.65, 16.58):
            path = [(sign * 1.3, -h + drop, 7. - sign * u)
                    for u, drop in [(-5.51, .3), (-4, 0), (4, 0), (5.51, .3)]]
            _sweep(mesh, path, [
                (.10, -.14, None, 1.), (.10, .024, _SLATE, .74),
                (.04, .112, _LIMESTONE, .75), (-.045, .112, _LIMESTONE, .79),
                (-.11, .03, _LIMESTONE, .81), (-.11, -.15, _SLATE, .7)],
                   np.array([sign, 0., 0.]), False)
    return mesh


def _obelisk():
    """Pick out the flame recess and the bevel on each flared shoulder."""
    mesh = bastok_arch.Mesh()
    _diamond(mesh, -1.113, 0., 2.68, .379, .396, -1)
    for sign in (-1, 1):
        path = [(-1.106, -3.217, sign),
                (-.663, -6.217, sign * .9),
                (-.556, -9.222, sign * .9)]
        if sign < 0:
            path.reverse()
        _sweep(mesh, path, [
            (.1, -.14, None, 1.), (.055, .015, _SLATE, .64),
            (-.006, .052, _SLATE, .84), (-.064, .036, _SLATE, .73),
            (-.105, -.05, _SLATE, .58)], np.array([-1., 0., 0.]), False)
    path = [(-.66, -6.22, -.305), (-.783, -5.407, -.564),
            (-.977, -4.242, -.597), (-.977, -4.242, .602),
            (-.783, -5.407, .566), (-.66, -6.22, .306)]
    _sweep(mesh, path, [
        (.014, -.12, None, 1.), (.014, .033, _SLATE, .72),
        (-.023, .06, _BRASS, .77), (-.066, .055, _BRASS, .83),
        (-.104, .025, _SLATE, .84), (-.104, -.11, _SLATE, .63)],
           np.array([-1., 0., 0.]), False)
    _moulding(mesh, _octagon(1.54, 2.14, .2), [
        (-.062, 1.15, None, 1.), (.045, 1.15, _SLATE, .88),
        (.027, 1.218, _SLATE, .89), (-.007, 1.631, _CARVING, .49),
        (.025, 1.708, _SLATE, .91), (-.075, 1.708, _SLATE, .83)])
    return mesh


def _coping_ends(mesh, path, cap):
    """Close the projecting lip where it extends behind a narrow post."""
    uv = [(.75 + width, (.5 - rise) / _ROWS) for width, rise, _, _ in cap]
    for index, a, b in [(0, 0, 1), (-1, -2, -1)]:
        side = np.cross(np.subtract(path[b], path[a]), _UP)
        side /= np.linalg.norm(side)
        points = [path[index] + width * side + rise * _UP
                  for width, rise, _, _ in cap]
        mesh.face(points, uv, index == 0, .83)


def _coping(mesh):
    """Follow the plaza and bridge walls up to their stone posts."""
    cap = [(.028, -.04, _SLATE, .88), (.077, .026, _LIMESTONE, .74),
           (.077, .109, _LIMESTONE, .86), (.026, .179, _LIMESTONE, .9),
           (-.52, .179, _BLOCK, .92), (-.57, .12, _LIMESTONE, .85),
           (-.57, 0., _LIMESTONE, .73), (-.38, -.07, _SLATE, .81)]
    profile = [(-.09, -.22, None, 1.), (.035, -.22, _SLATE, .84),
               (.065, -.145, _LIMESTONE, .81),
               (.065, -.08, _LIMESTONE, .88), *cap]
    apron = [(-.07, -.975, None, 1.), (.06, -.975, _SLATE, .75),
             (.06, -.82, _LIMESTONE, .65), (.018, -.77, _LIMESTONE, .83),
             (.018, -.27, _CARVING, .96), (.075, -.225, _LIMESTONE, .84),
             (-.085, -.16, _SLATE, .69)]
    for level, outline in [
            (8., [(-16, -47), (-11, -47), (-11, -32), (-4.05, -30.01)]),
            (8., [(4.05, -30.01), (11, -32), (11, -33), (16, -33)]),
            (8., [(16, -39), (11, -39), (11, -47), (23, -47), (23, -49),
                  (45, -49)]),
            (8., [(54, -48.32), (54, -59.68)]),
            (8., [(44, -59.72), (44, -56), (17, -56), (17, -54), (7, -54),
                  (7, -60)]),
            (8., [(1, -60), (1, -55), (-3, -55), (-3, -54), (-11, -54),
                  (-11, -53), (-16, -53)]),
            (9., [(44, -76), (42, -76), (42, -65), (44, -65)]),
            (9., [(54, -65), (56, -65), (56, -76), (54, -76)]),
            (-1., [(-4, -98), (-4, -84)]),
            (-1., [(4, -88), (4, -98)])]:
        path = [(x, level, z) for x, z in outline]
        _sweep(mesh, path, profile, closed=False)
        _sweep(mesh, path, apron, closed=False)
        _coping_ends(mesh, path, cap)
    for sign in (-1, 1):
        path = [(3.5 * sign, 7.7, -29.56), (3.5 * sign, 7.7, -28.),
                (3.5 * sign, 1.7, -12.), (3.5 * sign, 1.7, -10.71)]
        if sign > 0:
            path.reverse()
        _sweep(mesh, path, profile, closed=False)


def _garden_stone(mesh):
    """Dress the sloping parapets, square columns and garden entrance."""
    for sign in (-1, 1):
        path = [(4., .98, 88.), (4., .98, 96.), (4., 2., 100.),
                (4., 2., 108.69), (5., 2., 108.69), (5., 2., 100.),
                (5., .98, 96.), (5., .98, 88.)]
        path = [(sign * x, y, z) for x, y, z in path]
        if sign > 0:
            path.reverse()
        _sweep(mesh, path, [
            (-.12, -.80, None, 1.), (.07, -.80, _LIMESTONE, .7),
            (.07, -.68, _LIMESTONE, .8), (.026, -.61, _LIMESTONE, .89),
            (.026, -.19, _CARVING, .84), (.09, -.145, _SLATE, .88),
            (.09, .015, _LIMESTONE, .78), (-.063, .25, _LIMESTONE, .82),
            (-.28, .25, _BLOCK, .97), (-.37, .14, _LIMESTONE, .82)],
               closed=False)
        corners = [(sign * 6.5 + x, 97.76 + z)
                   for x, z in _octagon(1.15, 1.17, .127)]
        _moulding(mesh, corners, [
            (-.05, -1.91, None, 1.), (.134, -1.814, _LIMESTONE, .72),
            (.134, -1.69, _LIMESTONE, .86), (.035, -1.59, _LIMESTONE, .94),
            (.035, -1.18, _CARVING, .88), (.08, -1.121, _SLATE, .89),
            (.08, -1.02, _LIMESTONE, .87), (-.06, -.92, _LIMESTONE, .99)])
        _moulding(mesh, corners, [
            (-.08, 3.3, None, 1.), (.06, 3.34, _LIMESTONE, .73),
            (.093, 3.47, _LIMESTONE, .89), (.146, 3.71, _SLATE, .85),
            (.146, 3.81, _LIMESTONE, .79), (.02, 3.865, _LIMESTONE, .88)])
    path = [(-4., 1., 88.), (-4., -3.75, 88.),
            (4., -3.75, 88.), (4., 1., 88.)]
    _sweep(mesh, path, [
        (.71, -.06, None, 1.), (.71, .105, _SLATE, .76),
        (.615, .23, _LIMESTONE, .84), (.53, .23, _LIMESTONE, .87),
        (.42, .14, _LIMESTONE, .78), (.3, .14, _LIMESTONE, .81),
        (.24, .24, _SLATE, .82), (.11, .24, _LIMESTONE, .82),
        (0., .12, _LIMESTONE, .89), (0., -.08, _SLATE, .87)],
           np.array([0., 0., 1.]), False)


def _terrace_stone(mesh):
    """Fit the two steps below the terrace inlay."""
    profile = [
        (.79, -.98, None, 1.), (1.08, -.98, _SLATE, .72),
        (1.08, -.9, _LIMESTONE, .53), (.93, -.51, _BLOCK, .65),
        (.96, -.475, _SLATE, .71), (.96, -.407, _LIMESTONE, .58),
        (.88, -.367, _LIMESTONE, .76), (.25, -.367, _BLOCK, .94),
        (.25, -.33, _LIMESTONE, .57), (.149, -.12, _BLOCK, .68),
        (.173, -.055, _SLATE, .87), (.173, .03, _LIMESTONE, .61),
        (.096, .06, _LIMESTONE, .74), (-.25, .06, _BLOCK, .82),
        (-.325, -.02, _LIMESTONE, .76)]
    _sweep(mesh, [(43., -1., -29), (40., -1., -29)], profile, closed=False)
    _sweep(mesh, [(37., -1., -32), (37., -1., -46.5)], profile, closed=False)
    # The toe of the stonework reaches 4.17 m at the diagonal joint.
    _bend(mesh, 3., profile, flare=.17)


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
    _check_stone(objects, models)
    _coping(stone)
    _garden_stone(stone)
    _terrace_stone(stone)
    beds = bastok_arch.Mesh()
    for item in objects:
        if item['name'] == 'funsui':
            san_arch.place(stone, fountain(), item)
            san_arch.place(stone, _obelisk(), item)
        elif item['name'] == 'gete02':
            san_arch.place(stone, _gate(), item)
        elif item['name'] == '_ju_w031_h':
            san_arch.place(beds, flowers(item['index']), item)
    names = {item['name'] for item in objects}
    if not beds.tris or not {'funsui', 'gete02'} <= names:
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
