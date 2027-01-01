"""Build the East Ronfaure meadow, slope and gate for ronfaure.py."""

import math
import pathlib
import sys

import numpy as np
from PIL import Image
from PIL import ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import forest_beds as beds  # pylint: disable=wrong-import-position
from pbr import jugner_detail as detail  # pylint: disable=wrong-import-position
from pbr import jugner_polish  # pylint: disable=wrong-import-position
from pbr import ronfaure_west as west  # pylint: disable=wrong-import-position
from pbr import san_arch  # pylint: disable=wrong-import-position
from pbr import san_polish  # pylint: disable=wrong-import-position

# pylint: disable=protected-access

_UP = np.array([0., -1., 0.])
_OUT = np.array([1., 0., -1.]) / math.sqrt(2)
_ALONG = np.array([1., 0., 1.]) / math.sqrt(2)
_PETALS = ((250, 235, 192), (245, 166, 39), (175, 139, 225))
_MEADOW = ((116.4, 237.2, 2.1), (114.3, 235.2, 2.3), (112, 238, 2.),
           (116, 243.6, 2.3), (113.5, 245.3, 2.4), (110, 243, 1.7),
           (108, 231, 3.4), (104, 235, 3.), (103, 243, 3.5), (99, 246, 2.),
           (97, 238, 2.6), (98, 225, 4.), (89, 228, 3.), (82, 234, 3.),
           (85, 241, 2.2), (91, 244, 2.), (108, 248, 2.7), (80, 227, 4.))
_SLOPE = ((318, -59, .9), (322, -58.7, .85), (316.7, -57.2, 1.25),
          (322.7, -56.8, 1.5), (319, -56, .95), (315, -55, 1.8),
          (326, -54, 1.8), (320, -52, 2.), (313, -51, 2.), (327, -49, 2.6),
          (314, -47, 2.8), (322, -46, 2.6), (309, -49, 2.1))


def _terrain(source, center, radius):
    objects, models, textures, _ = source
    sheets = {k: (beds.GROUND, *v[1:]) if k[1] in ('ron_wf', 'ron_riv')
              else v for k, v in textures.items()}
    return beds.Terrain((objects, models, sheets, None), center, radius)


def _image(sheet):
    return Image.frombytes('RGBA', sheet[1:3], bytes(sheet[3]))


def _foliage(textures):
    """Keep a broad blade silhouette even at the far edge of a bed."""
    leaves = next(v for v in textures.values() if v and v[0] == beds.LEAVES)
    atlas = beds.leaf_sheet(_image(leaves))
    rng = np.random.default_rng(101)
    for i in range(4):
        tile = Image.new('RGBA', (256, 256), (104, 128, 56, 0))
        brush = ImageDraw.Draw(tile)
        for _ in range(30):
            x = rng.uniform(40, 216)
            lean = rng.uniform(-37, 37) + (x - 128) * .26
            rise = (235 - abs(lean) * 1.34) * rng.uniform(.59, 1.)
            t = np.linspace(0, 1, 6)
            spine = x + lean * (.35 * t + .65 * t**2)
            width = rng.uniform(2.8, 5.4) * (1 - t**2)
            y = 255 - rise * t
            color = np.array([121 + i * 6, 151, 62]) * rng.uniform(.74, 1.2)
            edge = list(zip(spine - width, y))
            edge.extend(zip(spine[::-1] + width[::-1], y[::-1]))
            brush.polygon(edge, tuple(color.astype(int)) + (185,))
        atlas.paste(tile, (512 + i % 2 * 256, 512 + i // 2 * 256))
    return beds._png(atlas)


def _grass(mesh, ground, patches, rng, count, scale, *, solid=False):
    """Spread bent fans over the contour, with shorter blades at the edge."""
    for x, z, spread in patches:
        for _ in range(count):
            t = math.sqrt(rng.random())
            site = (x, z) + spread * t * detail._unit(rng.uniform(0, math.tau))
            soil, level = ground.height(*site)
            if level[0] < .76 or not ground.clear(*site, 0):
                continue
            size = scale * rng.uniform(.58, 1.28) * (1.19 - .43 * t)
            if solid:
                detail._tuft(mesh, ground, site, size, rng)
            else:
                _fans(mesh, ground, site, soil, size, rng)


def _fans(mesh, ground, site, soil, size, rng):
    """Two curved strips share one crown and face different directions."""
    phase = rng.uniform(0, math.tau)
    for i in range(2):
        angle = phase + i * 1.65
        axis = detail._unit(angle)
        side = detail._unit(angle + math.pi / 2)
        line = site + size * np.array([[.06], [.23], [.63]]) * axis
        width = size * np.array([.89, 1., 1.11])[:, None] * side
        flat = np.stack((line + width, line - width), 1)
        base, _ = ground.height(*flat[0].T)
        if not np.isfinite(base).all() or abs(base - soil).max() > size:
            continue
        y = base + .04 - size * np.array([[0.], [.51], [.92]])
        tile = rng.integers(4)
        u = .5 + .25 * (tile % 2) + np.array([.002, .248])
        v = .5 + .25 * (tile // 2) + np.array([.248, .123, .002])
        uv = np.stack(np.meshgrid(u, v), -1)
        shade = rng.uniform(.9, 1.13) * np.array([[.34], [.56], [.66]])
        start = len(mesh.verts)
        mesh.strip(flat, y, uv, shade)
        # Bias light toward the sky across each fan.
        for j in range(start, len(mesh.verts)):
            pt, normal, color, tex = mesh.verts[j]
            normal = 2.2 * _UP + normal
            mesh.verts[j] = (pt, normal / np.linalg.norm(normal),
                             color, tex)


def _rosette(mesh, root, size, rng, clover=False):
    count = 2 if clover else 5
    phase = rng.uniform(0, math.tau)
    for i in range(count):
        angle = phase + (i + rng.uniform(-.16, .16)) * math.tau / count
        length = size * rng.uniform(.76, 1.18)
        if clover:
            box = (.5, 0, 1., .5)
            width, rise, curl = .78, 1., .24
        else:
            box = (0, 0, .5, 1.)
            width, rise, curl = .37, rng.uniform(.9, 1.28), .48
        mesh.add(*beds._leaf(root, angle, length, width * length,
                             rise, curl, box))


def _ferns(mesh, ground, sites, rng):
    for x, z, size in sites:
        for i in range(2):
            site = (x, z) + .47 * size * math.sqrt(i) * detail._unit(i * 2.4)
            y, level = ground.height(*site)
            if level[0] >= .79 and ground.clear(*site, 0):
                root = np.array([site[0], y[0] + .06, site[1]])
                _rosette(mesh, root, size * (1.07 - .09 * i), rng)


def _flowers(parts, ground, sites, rng, *, spread=.26):
    leaves, stems, *flowers = parts
    for x, z, color in sites:
        for i in range(6):
            angle = rng.uniform(0, math.tau)
            site = (x, z) + rng.uniform(.1, .82) * detail._unit(angle)
            y, level = ground.height(*site)
            if level[0] < .79 or not ground.clear(*site, 0):
                continue
            root = np.array([site[0], y[0] + .029, site[1]])
            _rosette(leaves, root, rng.uniform(.14, spread), rng, True)
            if i >= 4:
                continue
            tip = root + rng.uniform(.29, .54) * _UP
            tip += .11 * san_polish._radial(angle)
            _rosette(leaves, root + .32 * (tip - root), .117, rng, True)
            for side in (_OUT, _ALONG):
                edge = side * .009
                stems.face([root - edge, root + edge, tip + edge, tip - edge],
                           [(0, 0), (1, 0), (1, 1), (0, 1)], True, .52)
            san_polish._bloom(flowers[color], flowers[1], tip, angle,
                              rng.uniform(.048, .088))


def _mushrooms(wood, ground, rng):
    for x, z in ((318.1, -56.7), (322, -55.8), (315.3, -53.4),
                 (324.6, -52.2)):
        for i in range(4):
            site = (x, z) + .23 * math.sqrt(i) * detail._unit(i * 2.4)
            detail._mushroom(wood, ground, site, rng.uniform(.12, .24), rng)


def _meadow(parts, source, rng):
    grass, leaves, _, garden = parts
    ground = _terrain(source, (99, 236), 31)
    _grass(grass, ground, _MEADOW, rng, 23, .35)
    fringe = [(115.6, 237, 1.4), (112, 244, 1.8), (108, 237, 1.6),
              (106, 243, 2.1), (102, 232, 2.), (94, 236, 2.6),
              (83, 228, 3.1), (78, 237, 3.), (96, 244, 2.9),
              (109, 248, 2.1), (104, 227, 2.7), (99, 222, 3.7)]
    _grass(grass, ground, fringe, np.random.default_rng(201), 14, .37)
    _ferns(leaves, ground, [(79, 230, 1.4), (77, 227, 1.3), (82, 228, 1.),
                            (84, 241, 1.), (92, 245, 1.1), (97, 247, .9),
                            (105, 231, 1.), (112, 235, .72),
                            (109, 245, .76)], rng)
    _flowers(garden, ground, [(116, 237.3, 0), (114, 235.6, 1), (113, 238, 2),
                               (115.6, 243, 2), (113, 245, 0), (110, 243, 1),
                               (109, 232, 0), (104, 236, 1), (100, 244, 2),
                               (94, 242, 0), (84, 232, 1)], rng)


def _slope(parts, source, rng):
    _, leaves, wood, garden = parts
    ground = _terrain(source, (320, -52), 19)
    # Solid sedge avoids overlapping cutouts close to the uphill path.
    _grass(wood, ground, _SLOPE, rng, 8, .43, solid=True)
    rng = np.random.default_rng(202)
    _ferns(leaves, ground, [(317.6, -57.7, .56), (322.7, -57.1, .62),
                            (316.5, -56, .94), (319, -54.9, .77),
                            (324, -55, 1.13), (313, -53, 1.26),
                            (321, -51, 1.14), (328, -51, 1.32),
                            (312, -49, 1.38), (316, -48, 1.25),
                            (325, -47, 1.24), (319, -45, 1.34)], rng)
    _flowers(garden, ground, [(318.7, -57.7, 2), (321.8, -56.8, 0),
                               (316, -54, 1), (326, -53, 2),
                               (319, -49, 0)], rng, spread=.21)
    _ferns(leaves, ground, [(309, -50, 1.4), (312, -51, 1.1),
                            (320, -47, 1.), (324, -49, 1.2),
                            (326, -52, .97), (315, -53, 1.01)], rng)
    rng = np.random.default_rng(302)
    west.collar(wood, ground, source, '_ron_w04_m', (310.03, -50.07), rng)
    _mushrooms(wood, ground, rng)
    for site in ((318.2, -57.1), (321, -58.5), (323.5, -55.8),
                 (316.5, -54.6), (319.5, -51.4), (327, -50.3)):
        detail._tuft(wood, ground, site, rng.uniform(.38, .69), rng)
    _grass(wood, ground, [(317, -56, 1.1), (323, -55, 1.4),
                          (314, -52, 1.7), (324, -50, 1.6),
                          (318, -47, 1.4), (328, -49, 1.6)],
           rng, 6, .54, solid=True)


def _banks(parts, source, rng):
    """Follow the shallow margins of the three small stone bridges."""
    _, leaves, wood, _ = parts
    for obj in source[0]:
        if obj['name'] != 'kaws_a3_m':
            continue
        x, z = obj['world'][12:15:2]
        ground = _terrain(source, (x, z), 16)
        if (x, z) == (260, 60):
            _ferns(leaves, ground, [(254, 55, .81), (266, 66, 1.),
                                    (254, 67, 1.)], rng)
            west.collar(wood, ground, source, '_ron_w06_m', (253.65, 53.99),
                        rng)
        for dx, dz in ((-4.5, -7), (-4, 5), (4.3, -5), (4.6, 8)):
            site = np.array([x + dx, z + dz])
            for i in range(3):
                pad = site + [-np.sign(dx) * (1.81 + .25 * (i % 2)), .58 * i]
                level = obj['world'][13] + 1.85
                center = np.array([pad[0], level, pad[1]])
                jugner_polish._pad(wood, center, .24, rng)
                if i == 1:
                    jugner_polish._petals(wood, center, .31, rng)
            for i in (-1, 1):
                reed = site + [-.26 * np.sign(dx), i * .86]
                detail._tuft(wood, ground, reed, rng.uniform(.84, 1.26), rng)


def _fence(mesh, world):
    """Fit the post caps and the top rail in fence space."""
    def point(x, y, z=0.):
        return np.array([x, y, z]) @ world[:3, :3] + world[3, :3]

    san_arch._beam(mesh, point(-4.08, -2.02), point(4.08, -2.02),
                   .086, .068, .53)
    for x in range(-4, 5, 2):
        profile = ((.107, -2.33), (.143, -2.39), (.143, -2.46),
                   (.105, -2.51), (.105, -2.6), (.024, -2.74))
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        rings = [[point(x + a * r, y, b * r) for a, b in corners]
                 for r, y in profile]
        mesh.loft(rings, np.linspace(.01, .99, len(rings)), [.1, .9] * 2, .56)


def _bracket(mesh, world):
    side = world[0, :3] / np.linalg.norm(world[0, :3])
    for path in (((0, .82), (.09, .89), (.63, .89), (.63, .73), (.46, .7)),
                 ((0, .16), (.14, .31), (.14, .54), (.23, .72), (.42, .89)),
                 ((0, -.72), (.13, -.55), (.31, -.46), (.32, -.33))):
        points = [world[3, :3] - y * world[1, :3] - z * world[2, :3]
                  for z, y in path]
        san_polish._bar(mesh, points, side, .042, .036, .65)


def _banner(cloth, gold):
    """Bind both sides below the crest on the projecting flagstaff."""
    anchor = np.array([89., -82., 255.])
    for side in (-1, 1):
        for mesh, drop, width in ((cloth, 12.08, .28), (gold, 11.91, .046),
                                  (gold, 12.33, .065)):
            rings = []
            for t in np.linspace(0., 1., 12):
                sag = .12 * math.sin(t * math.pi)
                p = anchor + (.6 + 3.3 * t) * _OUT - (drop + sag) * _UP
                depth = .15 + .026 * math.sin(6 * math.pi * t)
                rings.append([p + side * (depth + d) * _ALONG + h * _UP
                              for d, h in ((-.1, -width), (.02, -width),
                                           (.02, width), (-.1, width))])
            mesh.loft(rings, np.linspace(0, 1, len(rings)), [.1, .9] * 2, .74)
    for x in (.63, 3.87):
        p = anchor + x * _OUT - 12.28 * _UP
        san_arch._beam(gold, p - .21 * _ALONG, p + .21 * _ALONG, .1, .11, .7)
        san_polish._bar(cloth, [p, p - .48 * _UP, p - .75 * _UP],
                        _OUT, .084, .075, .72)


def _plinth(mesh, path, y):
    points = np.array([[x, y, z] for x, z in path])
    sides = bastok_arch._miters(points)
    section = ((-.1, -.09), (.09, -.09), (.14, -.04),
               (.14, .11), (.09, .18), (-.1, .18))
    for i, (a, b) in enumerate(zip(points, points[1:])):
        length = math.dist(a, b)
        first, last = sides[i:i + 2]
        for t in np.arange(0., length, 2.):
            u = min(t + 2., length)
            rings = []
            for d in (t, u):
                side = first if d == 0 else last if d == length else (
                    np.cross(b - a, -_UP) / length)
                center = a + (b - a) * d / length
                rings.append([center + s * side - h * _UP for s, h in section])
            mesh.loft(rings, [t / 6, u / 6], [.03, .06, .07, .1, .11, .14],
                      .61)


def _gate(source):
    objects, _, textures, _ = source
    wood, iron, stone, cloth, gold = [bastok_arch.Mesh() for _ in range(5)]
    for obj in objects:
        if obj['name'] not in ('guard_wall_s', 'san_light01'):
            continue
        world = np.array(obj['world']).reshape(4, 4)
        if obj['name'] == 'guard_wall_s' and math.dist(
                world[3, [0, 2]], (80, 240)) < 6:
            _fence(wood, world)
        if obj['name'] == 'san_light01' and math.dist(
                world[3, [0, 2]], (91, 269)) < 9:
            _bracket(iron, world)
    _banner(cloth, gold)
    # The front face sits behind the two projecting corner blocks.
    _plinth(stone, [(81.9, 257.9), (83.9, 255.9), (86, 254), (94.5, 245.5),
                    (95, 246), (94.5, 246.5), (97.5, 249.5), (98, 249),
                    (98.5, 249.5), (94, 254)], -62.)
    _plinth(stone, [(86, 254), (93, 247), (97, 251), (92, 256)], -64.)
    timber = _image(textures['model', 'guard_p'])
    paving = _image(textures['model', 'ron_jim0'])
    return [wood.primitive('oak', timber),
            stone.primitive('plinth', paving),
            iron.primitive('iron', Image.new('RGB', (8, 8), (61, 57, 53))),
            cloth.primitive('crimson', Image.new('RGB', (8, 8), (153, 23, 34))),
            gold.primitive('braid', Image.new('RGB', (8, 8), (218, 148, 46)))]


def build(source, textures):
    """Bake the three habitats and gate fittings in zone coordinates."""
    grass, wood = detail.Mesh(), detail.Mesh()
    leaves = beds._Mesh()
    garden = [leaves] + [bastok_arch.Mesh() for _ in range(4)]
    parts = grass, leaves, wood, garden
    _meadow(parts, source, np.random.default_rng(101))
    _slope(parts, source, np.random.default_rng(102))
    _banks(parts, source, np.random.default_rng(103))
    for i, (point, normal, _, uv) in enumerate(leaves.verts):
        leaves.verts[i] = (point, normal, (.68, .73, .60, 1.), uv)
    grass.tris.extend((np.array(leaves.tris) + len(grass.verts)).tolist())
    grass.verts.extend(leaves.verts)
    plants = grass.primitive('understory', _foliage(textures))
    plants['alpha_test'] = True
    result = [plants,
              wood.primitive('woodland', detail._sheet(textures, beds.LEAVES))]
    names = ('stems', 'cream', 'buttercup', 'violet')
    for name, mesh, color in zip(names, garden[1:], ((81, 118, 48), *_PETALS)):
        part = mesh.primitive(name, Image.new('RGB', (8, 8), color))
        part['double_sided'] = True
        result.append(part)
    return result + _gate(source)
