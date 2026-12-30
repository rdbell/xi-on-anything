"""Bake flue bands, shop fittings and canal weeds for Bastok Markets.

Pass the street details pack as --base and put the output first in
FFXI_PBR_PACKS. The game still draws the original moving doors.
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
from pbr import bastok_life as life  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

# Share the street pack's profiles, material crops and mirrored transforms.
# pylint: disable=protected-access
_wrap, _rivet, _radial = life._wrap, life._rivet, life._radial
_frame, _place = life._frame, life._place
_iron, _boards = life._iron, life._boards
# pylint: enable=protected-access

_X, _DOWN, _Z = np.eye(3)
_FRONT = -_Z

# Each shaft runs from the narrow lip to the wider shoulder. The foundry
# uses a hexagon with a point along Z. The shop flues point along X.
_SHAFTS = {
    'shp_prt1_m': ((15.8656, -12.5302, 0.), .564, .656, 4.184, 8),
    'shop_b': ((7.4511, -17.1878, -.0041), .404, .544, 2.392, 8),
    'big_pipe': ((.0148, -54.1667, .0526), 1.542, 1.84, 11.261, 6),
}
_FIXTURES = {
    'shp_prt1_m': (0x83209530e1ec45b9, (291, 299, 421, 473)),
    'shp_prt1_win_m': (0xe39fa2d1206c0ae1, (292, 300, 422, 474)),
    'shop_b': (0x796824b36bee6651, (533, 534)),
    'big_pipe': (0x75751f2fc664e151, (624, 625)),
    'door_shp_m': (0x98220ddeafd851aa, (733, 734, 737, 738, 739, 740,
                                        741, 742)),
    'door_shop_1': (0x56812bfe200a96b6, (545, 546, 549, 550, 553, 554)),
}


def _beam(mesh, center, along, side, out, shade=1.):
    """Chamfer the two exposed edges of a timber or metal rail."""
    rings = []
    for end in (-1, 1):
        rings.append([center + end * along + x * side + y * out
                      for x, y in ((-1, -1), (-1, .58), (-.76, 1),
                                   (.76, 1), (1, .58), (1, -1))])
    if np.cross(along, side) @ out < 0:
        rings.reverse()
    mesh.loft(rings, [.02, .98], [.02, .06, .08, .23, .25, .29], shade)


def _band(mesh, center, axes, radius, half, slope):
    depth = .115 * radius
    profile = [(-.8, -1), (-.8, 1), (.62, 1), (1, .76), (1, -.76),
               (.62, -1)]
    rings = []
    for axis in axes:
        rings.append([center + axis * (radius + dr * depth + y * half * slope)
                      + _DOWN * y * half for dr, y in profile])
    _wrap(mesh, rings)
    for i, axis in enumerate(axes):
        middle = .5 * (axes[i - 1] + axis)
        normal = middle / np.linalg.norm(middle)
        for offset in (-.24, .24):
            point = middle + offset * (axis - axes[i - 1])
            _rivet(mesh, center + (radius + depth * .95) * point,
                        normal, half * .48)


def chimney(mesh, name):
    """Fit three bands to the taper and leave a vent below the rain cap."""
    origin, top, bottom, height, sides = _SHAFTS[name]
    lip = np.array(origin)
    phase = math.pi / 2 if sides == 6 else 0.
    axes = [_radial(phase + math.tau * i / sides) for i in range(sides)]
    slope = (bottom - top) / height
    middle = .245 if name == 'shp_prt1_m' else .32
    for t, width in ((.023, .22), (middle, .132), (.958, .197)):
        y = t * height
        _band(mesh, lip + _DOWN * y, axes, top + slope * y, top * width, slope)
    for axis in axes[::2]:
        center = lip + top * (.88 * axis - .4 * _DOWN)
        _beam(mesh, center, .42 * top * _DOWN, .073 * top * axis,
              .068 * top * np.cross(axis, _DOWN))
    profile = [(.19, -1.11), (.19, -1.), (1.29, -.62), (1.29, -.744)]
    _wrap(mesh, [[lip + top * (r * axis + y * _DOWN)
                       for r, y in profile] for axis in axes])
    mesh.face([lip + top * (.19 * axis - 1.11 * _DOWN) for axis in axes],
              [(.5, .5)] * sides, True)


def _strap(mesh, center, along, side):
    """Forge a tapered strap with a diamond tip and two raised studs."""
    rings = []
    for length, half in ((0., .066), (.105, .063), (.248, .022),
                         (.306, .049), (.37, .004)):
        point = center + length * along
        rings.append([point + x * half * side + z * _FRONT
                      for x, z in ((-1, -.008), (-1, .015), (-.78, .028),
                                   (.78, .028), (1, .015), (1, -.008))])
    if np.cross(along, side) @ _FRONT < 0:
        rings.reverse()
    mesh.loft(rings, np.linspace(0, 1, len(rings)),
              [0, .12, .2, .8, .88, 1], 1.23)
    for t, size in ((.072, .032), (.304, .023)):
        _rivet(mesh, center + t * along + .026 * _FRONT, _FRONT, size)


def _knocker(brass, iron, center):
    _beam(iron, center, .149 * _DOWN, .088 * _X, .018 * _FRONT)
    for sign in (-1, 1):
        point = center + .125 * sign * _DOWN + .018 * _FRONT
        _rivet(iron, point, _FRONT, .018)
    _beam(brass, center - .086 * _DOWN + .044 * _FRONT,
          .069 * _X, .039 * _DOWN, .034 * _FRONT)
    _rivet(brass, center + .085 * _DOWN + .017 * _FRONT, _FRONT, .046)
    rings = []
    for i in range(16):
        angle = math.tau * i / 16
        axis = math.cos(angle) * _X + math.sin(angle) * _DOWN
        rings.append([center + (.084 + .018 * math.cos(t)) * axis +
                      (.058 - .018 * math.sin(t)) * _FRONT
                      for t in np.arange(6) * math.tau / 6])
    # Rubbed brass catches the light on the outer edge of the ring.
    for i, end in enumerate(rings):
        start = rings[i - 1]
        for j, shade in enumerate((1.43, .93, .74, .74, .9, 1.18)):
            brass.face([start[j - 1], end[j - 1], end[j], start[j]],
                       [(0, 0), (1, 0), (1, 1), (0, 1)], True, shade)


def jamb(iron, brass, wood, louvred):
    """Keep static fittings on the hinge post, outside the moving leaf."""
    # The louvred doorway has a bevel that projects 16.6 cm past the leaf.
    height, width, depth = ((1.6, 1.6, .126) if louvred else
                            (1.399, 1.4118, .054))
    post = .128 * _X + (depth + .04) * _FRONT
    _beam(wood, post, height * _DOWN, .126 * _X, depth * _FRONT, .53)
    header = post - (height + .11) * _DOWN - width * .5 * _X
    _beam(wood, header, (.5 * width + .127) * _X, .11 * _DOWN,
          depth * _FRONT, .53)
    face = post + depth * _FRONT
    for sign in (-1, 1):
        center = face + sign * height * .59 * _DOWN
        _strap(iron, center - .052 * _X, -sign * _DOWN, _X)
        _beam(iron, center - .089 * _X, .127 * _DOWN, .032 * _X,
              .042 * _FRONT)
        for offset in (-.105, .105):
            _beam(iron, center - .089 * _X + offset * _DOWN,
                  .018 * _DOWN, .036 * _X, .047 * _FRONT, 1.28)
    corner = face - (height + .11) * _DOWN
    _strap(iron, corner, -_X, _DOWN)
    _strap(iron, corner + .006 * _FRONT, _DOWN, _X)
    _knocker(brass, iron, face - .139 * _DOWN)


def shutters(wood):
    """Follow the outward tilt of both pairs of shop shutters."""
    for sign in (-1, 1):
        for x, z, dx, dz, lean, drop in (
                (8.004, 6.3495, .5193, -.027, .0146, .3654),
                (12.2162, 4.914, .3627, -.3727, .241, .235)):
            edge = sign * dx * _X + dz * _Z
            slope = lean * _X + .647 * _DOWN + sign * drop * _Z
            top = x * _X - 4.213 * _DOWN + sign * z * _Z
            _frame(wood, top + slope * .5, edge, .5 * slope, .046)
            normal = np.cross(edge, slope)
            normal /= np.linalg.norm(normal)
            _beam(wood, top + slope + .025 * normal, edge * 1.16,
                  .055 * _DOWN, .094 * normal, .53)


def tuft(mesh, point, seed, size):
    """Root bent blades below the joint, with dry tips above the rosette."""
    rng = random.Random(seed)
    for i in range(23):
        axis = _radial(i * 2.4 + rng.uniform(-.3, .3))
        side = np.cross(axis, _DOWN)
        spread = rng.uniform(.26, 1.)
        root = np.array(point) + size * rng.random() * .19 * axis
        lift = rng.uniform(.72, 1.18) * (1.24 - .62 * spread)
        middle = root + size * (.42 * spread * axis - .64 * lift * _DOWN)
        tip = root + size * (spread * axis - lift * _DOWN)
        width = size * rng.uniform(.035, .086) * side
        shade = rng.uniform(.61, 1.)
        mesh.face([root - .5 * width, root + .5 * width, middle + width,
                   middle - width], [(0, 0), (1, 0), (1, .6), (0, .6)],
                  True, shade)
        mesh.face([middle - width, middle + width, tip],
                  [(0, .6), (1, .6), (.5, 1)], True, shade)


def _weeds(mesh):
    # The lowest tread starts at Z -140. Each rise is 32 cm.
    patches = [(-203.56, 2., -140.25, .29), (-203.13, 2., -140.06, .16),
               (-196.52, 2., -140.22, .25), (-196.93, 2., -140.07, .18),
               (-203.16, 1.68, -139.32, .20), (-196.83, 1.04, -137.75, .17),
               (-203.17, .4, -136.13, .14), (-115.91, -4., -123.99, .163),
               (-115.67, -4., -124.22, .092), (-113.49, -4., -126.41, .14),
               (-102.83, -4., -103.22, .183), (-102.57, -4., -103.22, .11),
               (-100.34, -4., -103.23, .135)]
    for i, (x, y, z, size) in enumerate(patches):
        tuft(mesh, (x, y + .012, z), 235 + i, size)


def build(source, packs):
    """Bake only reviewed placements from the local market DAT."""
    objects, models, _, _ = source
    iron, brass, wood, plants = [bastok_arch.Mesh() for _ in range(4)]
    by_index = {o['index']: o for o in objects}
    for name, fixture in _FIXTURES.items():
        key, placements = fixture
        if not any(s['mesh_hash'] == key for s in models[name]['subs']):
            raise ValueError(f'Unexpected mesh for {name}')
        for index in placements:
            obj = by_index[index]
            if obj['name'] != name:
                raise ValueError(f'Unexpected placement for {name}')
            starts = [(m, len(m.verts), len(m.tris)) for m in
                      (iron, brass, wood)]
            if name in _SHAFTS:
                chimney(iron, name)
            elif name == 'shp_prt1_win_m':
                shutters(wood)
            else:
                jamb(iron, brass, wood, name == 'door_shop_1')
            for mesh, start, first in starts:
                if len(mesh.verts) > start:
                    _place(mesh, obj, start, first)
    _weeds(plants)
    metal = _iron()
    forged = iron.primitive('straps', metal.point(lambda v: v * 1.21))
    forged.update(roughness=.65, metallic=.46)
    grain = np.array(metal.convert('L')) / 54.
    gold = grain[..., None] * (164, 117, 62)
    patina = Image.fromarray(np.clip(gold, 0, 255).astype(np.uint8))
    rings = brass.primitive('brass', patina)
    rings.update(roughness=.55, metallic=.46)
    blade = Image.fromarray(np.array([[(51, 56, 25)], [(100, 112, 51)],
                                      [(135, 141, 68)], [(181, 161, 89)]],
                                     dtype=np.uint8))
    return [forged, rings, wood.primitive('sills', _boards(packs)),
            plants.primitive('crevices', blade, divisor=1)]


def write_pack(base, out, prims):
    """Archive both original zone trees and extend the active mesh list."""
    source = base / 'combined/235'
    config = json.loads((source / 'zone.json').read_bytes())
    expected = [dict(file='market.glb', space='ffxi'),
                dict(file='street.glb', space='ffxi', double_sided=True)]
    if config != dict(meshes=expected):
        raise ValueError('Expected the Bastok Markets street details pack')
    if len(prims) != 4 or any(not p['tris'] for p in prims):
        raise ValueError('Incomplete market fittings')
    out.mkdir(parents=True)
    for folder in ('zones', 'combined'):
        shutil.copytree(base / folder / '235', out / folder / '235')
    active = out / 'polished/235'
    active.mkdir(parents=True)
    for entry in expected:
        shutil.copyfile(source / entry['file'], active / entry['file'])
    zone.write_zone_glb(active / 'fittings.glb', prims, 'ffxi')
    config['meshes'].append(dict(file='fittings.glb', space='ffxi',
                                 double_sided=True))
    pack = dict(name='Bastok Markets fittings', version=1, priority=220,
                zones_dir='polished')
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
