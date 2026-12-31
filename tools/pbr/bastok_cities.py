"""Bake a local fittings pack for Bastok Mines, Port and Metalworks.

Run with --game GAME --out NEW and the HD packs in FFXI_PBR_PACKS.
Prepend NEW to the same list. All material crops stay inside the zone.
"""

import argparse
import json
import math
import os
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch as arch  # pylint: disable=wrong-import-position
from pbr import bastok_life as life  # pylint: disable=wrong-import-position
from pbr import bastok_polish as trim  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

# Share the Markets profiles and texture crops without changing its bake.
# pylint: disable=protected-access
_beam, _rivet, _band = trim._beam, life._rivet, life._band
_scroll, _place, _wrap = life._scroll, life._place, life._wrap
_iron, _boards, _albedo = life._iron, life._boards, arch._albedo
_foliage, _miters = life._foliage_sheet, arch._miters
# pylint: enable=protected-access

_X, _Y, _Z = np.eye(3)
_PACK = dict(name='Bastok city fittings', version=1, priority=225)


class Fittings:
    """Collect one primitive per finish across all reviewed placements."""

    def __init__(self):
        self.iron = arch.Mesh()
        self.brass = arch.Mesh()
        self.wood = arch.Mesh()
        self.stone = arch.Mesh()
        self.cloth = arch.Mesh()
        self.plants = arch.Mesh()

    def primitives(self, packs, number):
        """Use the original tent weave and the Markets metal finishes."""
        metal = _iron()
        iron = self.iron.primitive('iron', metal.point(lambda v: 1.2 * v))
        iron.update(roughness=.68, metallic=.46)
        grain = np.array(metal.convert('L'))[..., None] / 54.
        gold = np.clip(grain * (164, 117, 62), 0, 255).astype(np.uint8)
        brass = self.brass.primitive('brass', Image.fromarray(gold))
        brass.update(roughness=.59, metallic=.46)
        stone = _albedo(packs, 'a78de73ab26b3b36-3293765d54b10290',
                        (0, 1 / 32, 1, 5 / 32))
        parts = [iron, brass, self.wood.primitive('oak', _boards(packs)),
                 self.stone.primitive('stone', stone)]
        if number == 236:
            fabric = _albedo(packs, 'a2b96c26528da9c2', (0, 0, 1, .37))
            parts.append(self.cloth.primitive('canvas', fabric, divisor=5))
            parts.append(self.plants.primitive('flowers', _foliage(), 1))
        if number == 234:
            blade = np.array([[(46, 52, 25)], [(86, 101, 48)],
                              [(127, 134, 68)], [(170, 153, 85)]], np.uint8)
            parts.append(self.plants.primitive('sedge', Image.fromarray(blade),
                                               1))
        return parts

    def timber(self, center, along, side, out):
        _beam(self.wood, center, along, side, out, .54)

    def plate(self, center, along, side, normal):
        """Fasten the four corners of a chamfered iron plate."""
        _beam(self.iron, center, along, side, normal * .037)
        for i in (-.68, .68):
            for j in (-.65, .65):
                p = center + i * along + j * side + normal * .035
                _rivet(self.brass, p, normal, .029)


def _truss(f, _):
    for sign in (-1, 1):
        path = [(1.79, 3.61), (1.6, 3.45), (1.36, 3.31), (1.12, 3.25),
                (.9, 3.26), (.74, 3.35), (.67, 3.48), (.7, 3.6),
                (.8, 3.67), (.91, 3.66), (.98, 3.57), (.94, 3.49)]
        _scroll(f.iron, [sign * x * _X - y * _Y + .48 * _Z for x, y in path],
                .053, .06 * _Z)
        for x in (.9, 2.67):
            center = sign * x * _X - 4.18 * _Y + .565 * _Z
            f.plate(center, .17 * _X, .135 * _Y, _Z)
    for y in (-2.31, -.34):
        _band(f.iron, np.array([-3.976, y, .493]), .12, .083)
    f.plate(np.array([0., -3.64, .526]), .146 * _X, .14 * _Y, _Z)


def _lantern(f, _):
    center = .006 * _X - .006 * _Z
    for h, radius in ((3.41, .252), (3.075, .203)):
        _band(f.brass, center - h * _Y, radius, .024, depth=.019)
    for sign in (-1, 1):
        path = [(0, 3.57), (.19, 3.66), (.27, 3.79), (.25, 3.92),
                (.17, 3.98), (.09, 3.96), (.065, 3.89), (.11, 3.85)]
        _scroll(f.iron, [center + sign * x * _Z - y * _Y for x, y in path],
                .018, .019 * _X)
    _beam(f.iron, center - 3.87 * _Y, .328 * _Y, .023 * _X, .023 * _Z)


def _rail(f, _):
    f.timber(-.91 * _Y, .998 * _Z, .079 * _X, -.056 * _Y)
    f.timber(-.04 * _Y, .998 * _Z, .096 * _X, -.083 * _Y)
    _beam(f.iron, -_Z - .97 * _Y, .064 * _Z, .062 * _Y, .071 * _X)


def _strut(f, _):
    axis = .86 * _X + .887 * _Y
    center = np.array([.308, .978, -.041])
    f.timber(center, axis, .093 * _Z, .091 * (_X - _Y))
    for end in (-.84, .84):
        p = center + end * axis + .092 * _Z
        f.plate(p, .13 * (_X + _Y), .092 * (_X - _Y), _Z)


def _flue(f, obj):
    large = obj['name'] == 'entotu'
    lip = np.array([-.496, -6.064, 1.256] if large else [-.025, -2.152, .004])
    size = 2 if large else 1
    for y, r in ((.061, .351), (.79, .412)):
        _band(f.iron, lip + y * size * _Y, r * size, .067 * size,
              .08, depth=.048 * size)
    rings = []
    for i in range(8):
        direction = math.cos(i * math.pi / 4) * _X
        direction += math.sin(i * math.pi / 4) * _Z
        axis = direction * size
        if i % 2 == 0:
            _beam(f.iron, lip + .29 * axis - .103 * size * _Y,
                  .15 * size * _Y, .023 * axis, .023 * np.cross(axis, _Y))
        rings.append([lip + r * axis - y * size * _Y for r, y in
                      ((.04, .41), (.04, .37), (.49, .19), (.49, .24))])
    _wrap(f.iron, rings)
    f.iron.face([ring[0] for ring in rings], [(.5, .5)] * 8, True)


def _pipe(f, _):
    for y in (-4.49, -3.17, -1.83):
        center = np.array([4.264, y, .077])
        _band(f.iron, center, .526, .102, depth=.051)
        for side in (-1, 1):
            f.plate(center + .552 * _X + side * .068 * _Z,
                    .136 * _Y, .062 * _Z, _X)


def _mine_jamb(f, obj):
    # The masonry steps forward by a metre below the spring of the arch.
    out = _Z if obj['name'] == 'door2-r' else -_Z
    profile = [(1.155, 3.97, .87), (.65, 4.016, .878), (.338, 4.183, .89),
               (.169, 4.395, .93), (.055, 4.654, .97), (0., 5.01, 1.02),
               (0., 5.446, 1.52), (0., 6., 1.83), (0., 6.496, 1.99),
               (0., 7., 2.)]
    rings = []
    for (x, y, z), (dx, dy, _) in zip(profile, np.gradient(profile, axis=0)):
        p = x * _X + y * _Y + z * out
        side = (dy * _X - dx * _Y) / math.hypot(dx, dy)
        if not rings:
            side = _Y
        rings.append([p - width * side + depth * out for width, depth in
                      ((.26, -.131), (.26, .081), (.232, .112),
                       (.052, .112), (.024, .081), (.024, -.131))])
    if out[2] > 0:
        rings.reverse()
    f.wood.loft(rings, np.linspace(.02, .98, len(rings)),
                [.02, .05, .08, .22, .25, .29], .54)
    p = -.142 * _X + 6.73 * _Y + 2.113 * out
    f.plate(p, .166 * _Y, .119 * _X, out)
    p = -.142 * _X + 5.713 * _Y + 1.785 * out
    f.plate(p, .14 * (_Y + .56 * out), .119 * _X, out)


def _jamb(f, obj):
    name = obj['name']
    if name == 'door_shop':
        base, up, out, high = .119 * _X, _X, -_Z, 1.32
    else:
        up = -_Z if name.endswith('l') else _Z
        base = .119 * up - 1.58 * _Y + .216 * _X
        out, high = _X, 1.6
    center = base + .069 * out
    f.timber(center, high * _Y, .11 * up, .113 * out)
    for sign in (-1, 1):
        face = center + sign * .68 * high * _Y + .186 * out
        f.plate(face, .153 * _Y, .104 * up, out)


def _canal(f):
    # Follow the lip above the outfalls and both turns of the bastion.
    arch.coping(f.stone, np.array([[-52.526, -.595, -40.79],
                                   [-52.526, -.595, -20.],
                                   [-52.852, -.595, -18.441],
                                   [-53.405, -.595, -17.271]]))
    arch.coping(f.stone, np.array([[-52., -10.043, -43.34],
                                   [-48., -10.043, -43.36],
                                   [-47.35, -10.043, -44.],
                                   [-47.35, -10.043, -60.]]))
    clumps = [(-38.21, -17.65), (-38.17, -19.9), (-37.6, -20.96),
              (-36.06, -22.11), (-51.92, -26.4), (-51.91, -29.46),
              (-51.93, -31.05), (-51.93, -37.63), (-47.81, -40.68),
              (-46.54, -41.01), (-44.66, -44.12), (-44.7, -48.2)]
    for i, (x, z) in enumerate(clumps):
        for j, size in enumerate((.38, .24, .16)):
            trim.tuft(f.plants, (x, .014, z + .23 * j), 3 * i + j, size)


def _crate(f, _):
    arch.cleats(f.wood, np.array([[-.5, -1., -.5], [.5, 0., .5]]))


def _port_crate(f, obj):
    _crate(f, obj)
    for axis in (_X, -_X, _Z, -_Z):
        for sign in (-1, 1):
            center = .529 * axis + sign * .415 * np.cross(axis, _Y)
            for y in (-.08, -.92):
                _rivet(f.iron, center + y * _Y, axis, .024)


def _barrel(f, _):
    life.barrel(f.iron, f.wood)


_MINES = (
    ('piller001', 0xbbae68d036712c3f, None, _truss),
    ('piller002', 0x523abd84939256a6, (*range(196, 209), *range(241, 251),
                                       *range(278, 288)), _rail),
    ('piller003', 0xa26bf158f6c0b152, (*range(258, 269), 271, 272, 273,
                                       *range(390, 394), *range(395, 400)),
     _strut),
    ('light', 0x83efe9deb70a1932, (88, 89, 90, 91, 131), _lantern),
    ('door2', 0x312fa27fe2cafb54, (785, 793, 795, 797, 933, 934, 937),
     _mine_jamb),
    ('door2-r', 0x312fa27fe2cafb54, (784, 792, 794, 796, 932, 935, 936),
     _mine_jamb),
    ('barrel', 0x9a6dd6d77932214c, (645, 646, 670, 671, 672, 673),
     _barrel),
    ('cube', 0x597f4916a440547f, (*range(667, 670), 674, 675, 676, 719, 720,
                                  721, 1256), _crate),
    ('pipe01', 0xa9943a510ed4d667, None, _pipe),
    ('entotu', 0x5ea19bb464117848, None, _flue),
    ('entotu2', 0x5ce4675e2e9a28c6, None, _flue),
)


def _tent(f, _):
    # The free edge flares away from the sloping wall. Stop at the entrance.
    rim = np.array([[3.33, -2.82, -1.76], [3.69, -2.86, -.42],
                    [3.44, -2.84, .04], [3.38, -2.85, 1.67],
                    [2.95, -2.85, 1.99], [1.565, -2.845, 2.185],
                    [0., -2.845, 2.237]])
    rim = np.vstack((rim, rim[-2::-1] * [-1, 1, 1]))
    sides = -_miters(rim)
    for i, (a, b) in enumerate(zip(rim, rim[1:])):
        out = np.cross(_Y, b - a)
        out /= np.linalg.norm(out)
        path = []
        steps = max(3, round(np.linalg.norm(b - a) * 5))
        for t in np.linspace(0., 1., steps + 1):
            p = a + t * (b - a)
            sag = math.sin(math.pi * t)
            wave = math.sin(4 * math.pi * t)
            drop = .13 + .16 * sag + .014 * wave
            edge = .104 + .047 * sag + .033 * wave
            side = (1 - t) * sides[i] + t * sides[i + 1]
            path.append([p + dr * side + y * _Y for dr, y in
                         ((-.028, -.047), (.035, -.028), (edge, drop - .03),
                          (edge - .01, drop), (edge - .046, drop - .006))])
        u = np.linspace(.04, .96, len(path))
        f.cloth.loft(path, u, [.45, .46, .93, .987, .93], .84)
        if i in (2, 4, 7, 9):
            tie = b if i < 6 else a
            for sign in (-1, 1):
                direction = sides[i + 1 if i < 6 else i]
                cord = [tie + x * sign * (b - a) + y * _Y + z * direction
                        for x, y, z in ((0, -.025, 0), (0, .13, .124),
                                        (.06, .22, .143), (.07, .31, .11),
                                        (.04, .35, .108), (0, .31, .13),
                                        (.007, .24, .155), (.06, .18, .145))]
                _scroll(f.cloth, cord, .016, .018 * out)


def _streetlamp(f, _):
    base = -.225 * _Z
    for h, radius in ((1.76, .14), (4.36, .079), (4.83, .109)):
        _band(f.iron, base - h * _Y, radius, .062)
    for sign in (-1, 1):
        path = [(.055, 4.34), (.15, 4.52), (.301, 4.68), (.33, 4.8),
                (.286, 4.89), (.19, 4.91), (.137, 4.84), (.18, 4.785)]
        _scroll(f.iron, [base + sign * x * _X - y * _Y for x, y in path],
                .023, .03 * _Z)


def _chain(mesh, start, end):
    """Alternate the planes of the links along a shallow hanging arc."""
    count = round(np.linalg.norm(end - start) / .17)
    for i in range(count):
        t = (i + .5) / count
        center = start + t * (end - start) + 1.32 * t * (1 - t) * _Y
        axis = end - start + 1.32 * (1 - 2 * t) * _Y
        axis /= np.linalg.norm(axis)
        side = np.cross(_Z, axis) if i % 2 else _Z
        normal = np.cross(axis, side)
        rings = []
        for angle in np.arange(8) * math.pi / 4:
            x, y = math.cos(angle), math.sin(angle)
            rings.append([center + (.115 + r) * x * axis +
                          (.064 + r) * y * side + z * normal
                          for r, z in ((-.014, -.014), (-.014, .014),
                                       (.014, .014), (.014, -.014))])
        _wrap(mesh, rings, 1.22)


def _pier(f, _):
    posts = [np.array([x, 6.55, 3.871]) for x in (1.64, 5.64, 9.64, 13.64,
                                                  17.507)]
    for p in posts:
        f.timber(p + .137 * _Y, .704 * _Y, .147 * _X, -.149 * _Z)
        for h in (-.47, -.235, .655):
            _band(f.iron, p + h * _Y, .188, .059, depth=.032)
        f.plate(p - .14 * _Z, .174 * _Y, .127 * _X, -_Z)
        for sign in (-1, 1):
            _beam(f.iron, p + .09 * sign * _X - .218 * _Z,
                  .052 * _X, .042 * _Y, .067 * _Z)
        _beam(f.iron, p - .275 * _Z, .293 * _X, .043 * _Y, .049 * _Z)
    for a, b in zip(posts, posts[1:]):
        _chain(f.iron, a + .12 * _X, b - .12 * _X)


def _harbor(f, _):
    # Both concentric crowns have 24 straight facets.
    for radius in (17.478, 24.855):
        points = np.array([radius * (math.cos(t) * _X + math.sin(t) * _Z)
                           for t in np.linspace(0., math.tau, 25)])
        for mesh, width, height, shade in ((f.stone, .19, .074, .87),
                                           (f.brass, .036, .08, .73)):
            rings = []
            for p in points[:-1]:
                rings.append([p + x * width * p / radius - y * _Y
                              for x, y in ((-1, .025), (-1, height - .009),
                                           (-.85, height), (.85, height),
                                           (1, height - .009), (1, .025))])
            _wrap(mesh, rings[::-1], shade)


def _planter(f, obj):
    life.planter(f.plants, obj['index'])


def _sign(f, _):
    life.sandwich_board(f.wood)


_PORT = (
    ('tent_b_m', 0x0b41d23f321bfcab, None, _tent),
    ('cube', 0xab5ef91e1de223b0, (457, 458, 463, 464, 471, 472, 473),
     _port_crate),
    ('barrel', 0xc0e395f5c5c707d0, (451, 452, 459, 460, 461, 462), _barrel),
    ('bas_light_m', 0xd97675abc0db0879, (353, 354, 355, 356, 360, 366),
     _streetlamp),
    ('_hachi_h', 0xe723f9a7108e14b9, (407, 408, 409, 410, 411, 418,
                                      474, 476, 478), _planter),
    ('door_shop', 0xcf06c26f25884464, None, _jamb),
    ('ko_kanban02', 0x46be2a6c0e50ec62, None, _sign),
    ('sip_port_fen', 0xe25395724aa34074, (302,), _pier),
    ('cercle_h', 0x0f7ecb07b8eddb49, (131,), _harbor),
)


def _sconce(f, _):
    center = .156 * _X
    for y in (-3.364, -2.708, -2.59):
        p = center + y * _Y - .55 * _Z
        _beam(f.brass, p, .196 * _X, .029 * _Y, -.123 * _Z)
        for sign in (-1, 1):
            _rivet(f.iron, p + .121 * sign * _X - .12 * _Z, -_Z, .023)
    for sign in (-1, 1):
        p = center + sign * .184 * _X
        _beam(f.iron, p - 3.02 * _Y - .52 * _Z, .36 * _Y,
              .023 * _X, -.034 * _Z)
        path = [(.03, 2.17), (.13, 2.21), (.26, 2.33), (.38, 2.51),
                (.51, 2.58), (.601, 2.54), (.627, 2.46), (.57, 2.398),
                (.493, 2.419), (.495, 2.479)]
        _scroll(f.iron, [p - z * _Z - y * _Y for z, y in path],
                .026, .028 * _X)
    _beam(f.iron, center - 3.44 * _Y - .411 * _Z, .225 * _X,
          .052 * _Y, -.29 * _Z)


def _girder(f, _):
    a = np.array([-.11, -1.226, .066])
    b = np.array([-5.534, -9.556, .066])
    along = (b - a) / np.linalg.norm(b - a)
    side = np.cross(_Z, along)
    for sign in (-1, 1):
        normal = sign * _Z
        mid = .5 * (a + b) + .079 * normal
        _beam(f.iron, mid, .5 * (b - a), .09 * side, .038 * normal)
        for t in (.03, .32, .61, .97):
            p = a + t * (b - a) + .134 * normal
            f.plate(p, .208 * along, .134 * side, normal)


def _board(f, _):
    for sign in (-1, 1):
        f.timber(-.403 * _X + sign * .334 * _Y, 1.41 * _Z, .045 * _Y,
                 -.037 * _X)
        p = -.403 * _X + sign * 1.375 * _Z
        f.timber(p, .288 * _Y, .048 * _Z, -.037 * _X)
        f.plate(p - .051 * _X, .131 * _Y, .072 * _Z, -_X)


def _edging(f, path):
    """Set a narrow brass line into a dark metal border."""
    for mesh, width, height in ((f.iron, .066, .009), (f.brass, .023, .016)):
        bands = [[p + x * width * axis - y * height * _Y for x, y in
                  ((-1, -.5), (-1, 1), (1, 1), (1, -.5))]
                 for p, axis in zip(path, _miters(path))]
        mesh.loft(bands, np.linspace(0, 1, len(path)), [0, .12, .88, 1], .8)


def _hall(f):
    for sign in (-1, 1):
        side = sign * _Z
        # The pillars narrow just above the waist and flare at the lintel.
        for y, x in ((-.165, -30.), (-.91, -30.), (-5.12, -29.5),
                     (-6., -29.5)):
            p = x * _X + y * _Y + 3.5 * side
            outline = [(-.88, -.5), (-.5, -.5), (0, -.152),
                       (0, .152), (-.5, .5), (-.88, .5)]
            path = np.array([p + dx * _X + dz * side for dx, dz in outline])
            if sign < 0:
                path = path[::-1]
            offsets = -_miters(path)
            for mesh, width, depth in ((f.iron, .102, .092),
                                       (f.brass, .024, .109)):
                bands = [[point + d * axis + h * width * _Y for d, h in
                          ((-.06, -1), (-.06, 1), (depth, .8), (depth, -.8))]
                         for point, axis in zip(path, offsets)]
                mesh.loft(bands, np.linspace(0, 1, 6), [0, .1, .9, 1])
            _rivet(f.brass, p + .106 * _X, _X, .057)
        _edging(f, [-17. * _X + 2.78 * side, -28.35 * _X + 2.78 * side,
                    -29.28 * _X + 1.85 * side, -29.28 * _X])
    for y in (-1.735, -1.393):
        center = -31.675 * _X + y * _Y
        _beam(f.brass, center, 2.015 * _Z, .033 * _Y, .036 * _X)
    for z in (-1.83, -1.31, -.74, .74, 1.31, 1.83):
        f.plate(np.array([-31.666, -1.56, z]), .124 * _Y, .128 * _Z, _X)
    shelf = np.array([[-31.5, -1., -3.], [-31.5, -1., -2.25],
                      [-31.195, -1., -1.5], [-31., -1., -.75]])
    arch.coping(f.stone, np.vstack((shelf, shelf[::-1] * [1, 1, -1])))


def _balcony(f):
    # The two halves of the lift overlook have slightly different bends.
    wall = np.array([[-50.617, -5.], [-51.226, -4.579], [-51.663, -4.],
                     [-52.016, -3.], [-52.182, -2.], [-52.182, 0.],
                     [-52.182, 2.], [-52.016, 3.], [-51.663, 4.],
                     [-51.234, 4.634], [-50.635, 5.032]])
    face = np.insert(wall, 1, -11.148, axis=1)
    crown = face - .182 * _X
    arch.coping(f.stone, crown)
    _edging(f, face + 1.148 * _Y + .266 * _X)
    for a, b in zip(face, face[1:]):
        axis = (b - a) / 2
        out = np.cross(_Y, axis) / np.linalg.norm(axis)
        for height in (.148, 1.047):
            center = (a + b) / 2 + height * _Y
            _beam(f.iron, center, axis, .085 * _Y, .066 * out)
            _beam(f.brass, center + .066 * out, axis, .018 * _Y,
                  .013 * out, .8)
        for t in (.15, .5, .85):
            _rivet(f.brass, a + t * (b - a) + .064 * out + .148 * _Y,
                   out, .034)
    for p in face[1:-1]:
        _beam(f.iron, p + .59 * _Y, .365 * _Y, .061 * _Z, .075 * _X)
        for h in (.342, .83):
            f.plate(p + h * _Y + .081 * _X, .119 * _Y, .094 * _Z, _X)


_WORKS = (
    ('ryoujikan-light2', 0xc7090971b585c1b1, None, _sconce),
    ('ryoujikan-light', 0x5338668f4388822a,
     (*range(546, 560), *range(562, 566)), _sconce),
    ('lift11', 0xa714f3c3c97126b0, None, _girder),
    ('lift11b', 0xa714f3c3c97126b0, None, _girder),
    ('kanbandodai', 0xf7d292283196bc2a, None, _board),
    ('kouboudoorl', 0x897c0138d773be1c, (352,), _jamb),
    ('kouboudoorr', 0xaa5bafd7dc7ba219, (357,), _jamb),
)
_DISTRICTS = {234: _MINES, 236: _PORT, 237: _WORKS}


# These surfaces span tile boundaries. Their profiles use world coordinates.
_SURFACES = {
    234: (('3', 0x75bb2e69a752dc7a), ('21_h', 0x0eedc1153f082164),
          ('22_h', 0x6a4b45c8fbb96eca)),
    236: (('d_x12z17', 0x9145396f4b5c2da8),
          ('tent_b_h', 0x895e15708d8a3676)),
    237: (('tozonel', 0xbec5805241e11b1c), ('tozoner', 0xfa446e2dabc6966e),
          ('to-guild03', 0xddb02280b4819283),
          ('to-guild04', 0x12010c64a1de1d7d),
          ('daiza01', 0x403d8920d0268f95)),
}


def _check_mesh(models, name, key):
    subs = models.get(name, {}).get('subs', [])
    if not any(s['mesh_hash'] == key for s in subs):
        raise ValueError(f'Unexpected mesh for {name}')


def _fit(f, objects, models, fixtures):
    by_index = {obj['index']: obj for obj in objects}
    for name, key, indices, recipe in fixtures:
        _check_mesh(models, name, key)
        if indices is None:
            indices = [o['index'] for o in objects if o['name'] == name]
        if not indices:
            raise ValueError(f'Missing placement for {name}')
        for index in indices:
            obj = by_index.get(index)
            if not obj or obj['name'] != name:
                raise ValueError(f'Unexpected placement {index} for {name}')
            starts = [(m, len(m.verts), len(m.tris)) for m in vars(f).values()]
            recipe(f, obj)
            for mesh, start, first in starts:
                if len(mesh.verts) > start:
                    _place(mesh, obj, start, first)


def district(number, source, packs):
    """Bake the reviewed props and fixed architecture in one zone."""
    objects, models, _, _ = source
    for name, key in _SURFACES[number]:
        _check_mesh(models, name, key)
    f = Fittings()
    _fit(f, objects, models, _DISTRICTS[number])
    if number == 234:
        _canal(f)
    elif number == 236:
        arch.coping(f.stone, np.array([[79.656, 4.896, -24.],
                                       [83.629, 3.306, -20.027],
                                       [87.63, 1.706, -16.027],
                                       [91.828, 1.627, -11.828],
                                       [92.528, 1.627, -9.961],
                                       [92.847, 1.627, -8.],
                                       [92.528, 1.627, -6.039],
                                       [91.828, 1.627, -4.172]]))
    else:
        _hall(f)
        _balcony(f)
    return f.primitives(packs, number)


def build(game, packs, out):
    """Publish all three local manifests together in a fresh directory."""
    if (out.exists() or out.is_symlink() or
            any(out.resolve().is_relative_to(p.resolve())
                for p in (game, *packs))):
        raise ValueError('Choose a new output outside the game and packs')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pack = pathlib.Path(tmp) / 'pack'
        for number in _DISTRICTS:
            dat = zone.resolve_zone_dat(str(game), number)
            if not dat:
                raise ValueError(f'Cannot resolve zone {number}')
            parts = district(number, zone.load_zone_dat(dat), packs)
            if not parts or not all(p['tris'] for p in parts):
                raise ValueError(f'Incomplete zone {number}')
            folder = pack / 'zones' / str(number)
            folder.mkdir(parents=True)
            zone.write_zone_glb(folder / 'fittings.glb', parts, 'ffxi')
            entry = dict(file='fittings.glb', space='ffxi', double_sided=True)
            (folder / 'zone.json').write_text(
                json.dumps(dict(meshes=[entry])) + '\n', 'utf-8')
            total = sum(len(p['tris']) for p in parts)
            print(f'{number} {total} triangles')
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=pathlib.Path)
    parser.add_argument('--out', required=True, type=pathlib.Path)
    args = parser.parse_args()
    packs = [pathlib.Path(p) for p in os.getenv('FFXI_PBR_PACKS', '').split(
        os.pathsep) if p]
    try:
        build(args.game, packs, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
