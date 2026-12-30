"""Dress the planters, ironwork and shop fronts in Bastok Markets.

Pass the accepted Bastok trim pack as --base. Prepend the output pack
to FFXI_PBR_PACKS to load both sets of details.
"""

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_X, _DOWN, _Z = np.eye(3)
_UV = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
_PLANTERS = {797, 798, 799, 800, 801, 842, 843, 887, 888, 889, 890, 891}
_LAMPS = {*range(662, 674), 806, 807}
_BARRELS = {839, 840, 841, 844, 845, 802, 872, 873, 884, 885, 892, 893}


_HANGING = {
    'bord_magic2': 0x6abfaebdeed8b8c4,
    'bord_chasing2': 0x77d45044ad327a75,
    'bord_musical2': 0xc03a93a8df91962d,
    'bord_jewel2': 0xaa54c0d68f1fcf17,
}
_EMBLEMS = {
    'bord_zakka': 0x25a18ba815d33795,
    'bord_wepon': 0x840436a36807d2d3,
    'bord_armor': 0x6977f1cd43ece2c1,
    'bord_musical': 0x21c478228ea5c715,
    'bord_magic': 0xcea91bf76ef1962f,
    'bord_chasing': 0x8b2fedc61bd1aeb3,
    'bord_jewel': 0x52b6e582c795dc2b,
}
_PLAQUES = {
    'zakka_bord_p': 0xf0edcf283ea42775,
    'armor_bord_p': 0x22386d8811539a6b,
    'wepon_bord_p': 0x22386d8811539a6b,
}


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _radial(angle):
    return math.cos(angle) * _X + math.sin(angle) * _Z


def _foliage_sheet():
    """Put a veined blade and three petal colors on one sheet."""
    y, x = np.mgrid[0:128, -64:64] / 64.
    vein = np.exp(-abs(x) * 28) + .45 * np.cos(26 * y - 10 * abs(x)) ** 8
    value = .72 + .22 * y - .17 * abs(x) + .35 * vein
    leaf = value[..., None] * (95, 149, 56)
    petals = [(.65 + .23 * y[..., None]) * color for color in
              [(230, 64, 38), (243, 106, 49), (245, 182, 66)]]
    sheet = np.clip(np.hstack([leaf, *petals]), 0, 255)
    return Image.fromarray(sheet.astype(np.uint8))


def _leaf(mesh, root, length, side, shade):
    ridge = root + length * .48 - .054 * _DOWN
    tip = root + length
    for sign in (-1, 1):
        edge = ridge + sign * side + .022 * _DOWN
        shoulder = ridge + .26 * length + .73 * sign * side + .029 * _DOWN
        u = .125 + sign * .116
        mesh.face([root, ridge, edge], [(.125, .02), (.125, .48), (u, .48)],
                  sign > 0, shade)
        mesh.face([ridge, shoulder, edge],
                  [(.125, .48), (u, .74), (u, .48)], sign > 0, shade)
        mesh.face([ridge, tip, shoulder],
                  [(.125, .48), (.125, .98), (u, .74)], sign > 0, shade)


def _flower(mesh, center, outward, size, color):
    normal = _unit(outward - _DOWN)
    side = np.cross(outward, _DOWN)
    across = np.cross(normal, side)
    u = .125 + color * .25
    rim = []
    for i in range(5):
        angle = math.tau * i / 5
        axis = side * math.cos(angle) + across * math.sin(angle)
        edge = center + size * (axis + normal * .24)
        spread = np.cross(normal, axis) * size * .44
        tip = edge + size * (.23 * axis - .1 * normal)
        mesh.face([center, edge - spread, tip, edge + spread],
                  [(u, .06), (u - .1, .8), (u, .98), (u + .1, .8)], True)
        rim.append(center + size * (.31 * axis + .11 * normal))
    mesh.face(rim, [(.875, .89)] * 5, True)
    root = center - .17 * normal
    for axis in (side, across):
        stem = .006 * axis
        mesh.face([root - stem, center - stem, center + stem, root + stem],
                  [(.1, .23)] * 4, True)


def planter(mesh, seed):
    """Overlap three tiers of folded leaves, with longer shoots at the rim."""
    rng = random.Random(seed)
    for radius, height, count in ((.47, .618, 40), (.3, .738, 30),
                                  (.102, .814, 21)):
        for i in range(count):
            angle = math.tau * (i + rng.random()) / count
            out = _radial(angle)
            side = _radial(angle + math.pi / 2)
            root = out * radius - _DOWN * (height + rng.uniform(-.03, .03))
            drop = rng.uniform(-.02, .13)
            if radius > .4:
                drop += .21 * max(0., math.sin(angle * 5 + seed))
            length = (out * rng.uniform(.19, .32) + _DOWN * drop +
                      side * rng.uniform(-.12, .12))
            _leaf(mesh, root, length, side * rng.uniform(.055, .105),
                  rng.uniform(.67, 1.))
    for i in range(8):
        out = _radial(math.tau * (i + rng.random() * .5) / 8)
        radius = rng.uniform(.21, .53)
        center = out * radius - _DOWN * (.917 - .74 * radius ** 2)
        tangent = np.cross(out, _DOWN)
        for j in (-1, 0, 1):
            offset = .068 * j * tangent + .04 * abs(j) * (out + _DOWN)
            _flower(mesh, center + offset, out, rng.uniform(.04, .062),
                    rng.choices([1, 2, 3], [6, 3, 1])[0])


def _wrap(mesh, sections, shade=1.):
    """Sweep a closed profile around a loop."""
    for i, end in enumerate(sections):
        start = sections[i - 1]
        for j in range(len(end)):
            mesh.face([start[j - 1], end[j - 1], end[j], start[j]],
                      _UV, True, shade)


def _rivet(mesh, center, normal, radius):
    side = np.cross(_DOWN, normal)
    tip = center + normal * radius * .77
    rim = [center + radius * v for v in (side, _DOWN, -side, -_DOWN)]
    for i, point in enumerate(rim):
        mesh.face([rim[i - 1], point, tip], _UV[:3], True, 1.24)


def _band(mesh, center, radius, height, slope=0., depth=.023, shade=1.):
    profile = [(-depth, -1), (-depth, 1), (.63 * depth, .94),
               (depth, .69), (depth, -.69), (.63 * depth, -.94)]
    # Match the rounded stave profile in geometry_columns.
    sides = 16 if radius > .4 else 8
    if sides == 16:
        profile = [(-depth, -1), (-depth, 1), (depth, .8), (depth, -.8)]
    sections = []
    for i in range(sides):
        axis = _radial(i * math.tau / sides)
        sections.append([center + axis * (radius + dr + y * height * slope)
                         + _DOWN * height * y for dr, y in profile])
    _wrap(mesh, sections, shade)


def barrel(iron, wood):
    """Seat the hoops on the changing stave slope and raise the wood rim."""
    for y, slope in ((.3765, -.15), (1.12, .15)):
        _band(iron, -y * _DOWN, .613, .049, slope, depth=.029)
    _band(wood, -1.499 * _DOWN, .466, .031, depth=.062, shade=.53)


def _scroll(mesh, path, width, depth):
    centers = np.array(path)
    rings = []
    for point, tangent in zip(centers, np.gradient(centers, axis=0)):
        side = _unit(np.cross(tangent, depth)) * width
        rings.append([point + v for v in (side + depth, -side + depth,
                                          -side - depth, side - depth)])
    mesh.loft(rings, np.linspace(0, 1, len(rings)), [0., .25, .5, .75])


def lamp(mesh):
    """Keep the scroll inside the gap between the arm and its lower brace."""
    for y, radius, height in ((1.04, .124, .096), (1.2, .084, .046),
                              (3.48, .108, .054), (4.51, .106, .052)):
        center = -.225 * _Z - y * _DOWN
        _band(mesh, center, radius, height)
        if y in (1.04, 3.48):
            for axis in (_X, -_X, _Z, -_Z):
                _rivet(mesh, center + (radius + .017) * axis, axis, .03)
    points = [(.225, 4.02), (.34, 4.016), (.46, 4.03), (.59, 4.07),
              (.71, 4.15), (.773, 4.244), (.78, 4.34), (.741, 4.426),
              (.67, 4.476), (.584, 4.483), (.51, 4.45), (.471, 4.39),
              (.47, 4.33), (.50, 4.29), (.55, 4.28), (.58, 4.31)]
    _scroll(mesh, [-z * _Z - y * _DOWN for z, y in points], .018, .025 * _X)


def arch(mesh):
    """Fit bands to the tapered piers flanking the canal stairs."""
    for y, width in ((1.26, .133), (1.58, .052), (5.68, .092), (6.7, .088)):
        outer = 5.805 - .091 * (y - 1.03)
        middle = (outer + 4.821) / 2
        half = (outer - 4.821) / 2
        depth = .226 - .025 * (y - 1.03)
        center = -middle * _X - y * _DOWN
        sections = []
        for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            sections.append([center + a * (half + dr) * _X +
                             b * (depth + dr) * _Z + t * width * _DOWN
                             for dr, t in ((-.05, -1), (-.05, 1),
                                           (.046, .74), (.046, -.74))])
        _wrap(mesh, sections)
        for side in (_Z, -_Z):
            for t in (-.58, .58):
                _rivet(mesh, center + side * (depth + .04) + t * half * _X,
                       side, min(.056, width * .78))
    path = [(4.84, 4.72), (4.64, 5.18), (4.32, 5.62), (3.92, 5.98),
            (3.52, 6.22), (3.24, 6.29), (2.98, 6.25), (2.8, 6.12),
            (2.74, 5.94), (2.78, 5.75), (2.93, 5.62), (3.1, 5.6),
            (3.24, 5.68), (3.28, 5.81), (3.22, 5.91), (3.11, 5.93)]
    _scroll(mesh, [-x * _X - y * _DOWN for x, y in path], .048, .058 * _Z)


def _frame(wood, center, across, down, width):
    normal = _unit(np.cross(across, down))
    for axis, edge in ((across, down), (down, across)):
        side = _unit(edge)
        for sign in (-1, 1):
            origin = center + sign * edge
            rings = []
            for end in (-1, 1):
                corner = origin + end * axis
                cut = side + sign * end * _unit(axis)
                rings.append([corner + x * width * cut + y * normal
                              for x, y in ((-1, -.015), (-1, .015),
                                           (-.68, .027), (.68, .027),
                                           (1, .015), (1, -.015))])
            if np.cross(axis, side) @ normal < 0:
                rings.reverse()
            wood.loft(rings, [.02, .98], [.02, .04, .07, .19, .22, .24], .53)


def hanging(wood, iron):
    """Frame both faces. Two eyes join the board to the projecting rail."""
    center = 2.3 * _X - 3.2495 * _DOWN - 8.1585 * _Z
    for side in (-1, 1):
        _frame(wood, center + side * .037 * _X, side * .445 * _Z,
               .445 * _DOWN, .034)
        top = center - .497 * _DOWN + side * .306 * _Z
        sections = []
        for i in range(10):
            angle = -math.tau * i / 10
            radial = math.cos(angle) * _X + math.sin(angle) * _DOWN
            sections.append([top + r * radial + z * _Z
                             for r, z in ((.052, -.016), (.052, .016),
                                          (.086, .016), (.086, -.016))])
        _wrap(iron, sections)


def sandwich_board(wood):
    """Follow the two sloped faces without crossing their painted panels."""
    for sign in (-1, 1):
        center = (.002 + .268 * sign) * _X - .9865 * _DOWN + .018 * _Z
        _frame(wood, center, -sign * .474 * _Z,
               .458 * _DOWN + sign * .14 * _X, .024)


def _iron():
    """Give the worn edges a lighter finish than the recessed flats."""
    rng = np.random.default_rng(235)
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    grain = rng.normal(0, .09, x.shape)
    light = .87 + .39 * y ** 6 + grain + .08 * np.sin(9 * x + 6 * y)
    return Image.fromarray((light[..., None] * (57, 55, 52)).astype(np.uint8))


def _boards(packs):
    for pack in packs:
        path = pack / 'materials/bed05762455b12cc-c28daed1740a112a_albedo.dds'
        if path.is_file():
            with Image.open(path) as image:
                w, h = image.size
                return image.crop((w // 2, 7 * h // 16, 3 * w // 4, 3 * h // 4))
    raise ValueError('Missing market timber albedo')


def _place(mesh, obj, start, first):
    # The opposite pier and one shop front use mirrored placements.
    if tuple(obj['scale']) == (-1., 1., 1.):
        for i in range(start, len(mesh.verts)):
            p, n, color, uv = mesh.verts[i]
            mesh.verts[i] = (p * obj['scale'], n * obj['scale'], color, uv)
        for i in range(first, len(mesh.tris)):
            mesh.tris[i] = mesh.tris[i][::-1]
        obj = dict(obj, scale=(1., 1., 1.))
    mesh.place(obj, start)


def build(source, packs):
    """Limit additions to the surveyed street and shop models."""
    objects, models, _, _ = source
    plants, iron, wood = meshes = [bastok_arch.Mesh() for _ in range(3)]
    for obj in objects:
        name, index = obj['name'], obj['index']
        starts = [(len(m.verts), len(m.tris)) for m in meshes]
        if name == '_hachi_h' and index in _PLANTERS:
            key = 0xe723f9a7108e14b9
            planter(plants, index)
        elif name == 'barrel' and index in _BARRELS:
            key = 0xc0e395f5c5c707d0
            barrel(iron, wood)
        elif name == 'bas_light_m' and index in _LAMPS:
            key = 0x36d6a2664b08ddc7
            lamp(iron)
        elif name == 'arch_c' and index in (694, 944):
            key = 0x05c518a5512333cc
            arch(iron)
        elif name == 'ko_kanban02':
            key = 0x4bec90812a17fc60
            sandwich_board(wood)
        elif name in _HANGING:
            key = _HANGING[name]
            hanging(wood, iron)
        elif name in _EMBLEMS or name in _PLAQUES:
            key = _EMBLEMS.get(name) or _PLAQUES[name]
            face = next((s for s in models[name]['subs']
                         if s['mesh_hash'] == key), None)
            if face is None:
                raise ValueError(f'Unexpected sign for {name}')
            points = geometry.triangles(face).reshape(-1, 9)[:, :3]
            center = (points.min(0) + points.max(0)) / 2
            half = np.ptp(points, axis=0) / 2 + .063
            _frame(wood, center, -half[0] * _X, half[1] * _DOWN, .044)
        else:
            continue
        if not any(s['mesh_hash'] == key for s in models[name]['subs']):
            raise ValueError(f'Unexpected mesh for {name}')
        for mesh, (start, first) in zip(meshes, starts):
            if start < len(mesh.verts):
                _place(mesh, obj, start, first)
    forged = iron.primitive('forged', _iron())
    forged.update(roughness=.67, metallic=.46)
    return [plants.primitive('planters', _foliage_sheet(), divisor=1),
            forged, wood.primitive('frames', _boards(packs))]


def write_pack(base, out, prims):
    """Keep the accepted zone intact and mount a combined mesh list."""
    original = base / 'zones/235'
    config = json.loads((original / 'zone.json').read_text(encoding='utf-8'))
    if config != {'meshes': [{'file': 'market.glb', 'space': 'ffxi'}]}:
        raise ValueError('Expected the Bastok Markets trim pack')
    if len(prims) != 3 or any(not p['tris'] for p in prims):
        raise ValueError('Incomplete street details')
    out.mkdir(parents=True)
    shutil.copytree(original, out / 'zones/235')
    # The loader uses only the first manifest and skips unlisted GLBs.
    active = out / 'combined/235'
    active.mkdir(parents=True)
    shutil.copyfile(original / 'market.glb', active / 'market.glb')
    zone.write_zone_glb(active / 'street.glb', prims, 'ffxi')
    config['meshes'].append(dict(file='street.glb', space='ffxi',
                                 double_sided=True))
    pack = dict(name='Bastok Markets street details', version=1,
                priority=219, zones_dir='combined')
    files = [(active / 'zone.json', config), (out / 'pack.json', pack)]
    for path, data in files:
        path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output directory')
    dat = zone.resolve_zone_dat(args.game, 235)
    if not dat:
        parser.error('Cannot resolve zone 235')
    packs = [pathlib.Path(p) for p in os.environ['FFXI_PBR_PACKS'].split(
        os.pathsep) if p]
    prims = build(zone.load_zone_dat(dat), packs)
    write_pack(args.base, args.out, prims)
    for prim in prims:
        print(f"{prim['mat_name']} {len(prim['tris'])} triangles")


if __name__ == '__main__':
    main()
