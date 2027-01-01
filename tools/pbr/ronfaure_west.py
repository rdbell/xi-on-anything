"""Build the West Ronfaure verges and gate fittings for ronfaure.py."""

import math
import pathlib
import sys

import numpy as np
from PIL import Image
from PIL import ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import forest_beds as beds  # pylint: disable=wrong-import-position
from pbr import jugner_detail as detail  # pylint: disable=wrong-import-position
from pbr import jugner_wilds as wilds  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

# Reuse Jugner's strips, cutout filter and bark profiles.
# pylint: disable=protected-access

_UP = np.array([0., -1., 0.])
_ACROSS = np.array([-1., 0., 1.]) / math.sqrt(2)
_OUT = np.array([-1., 0., -1.]) / math.sqrt(2)
_PORTAL = np.array([-120., -62., 280.])
_BEND = np.array([-200., 120.])
_OAKS = ((-246, 150), (-238, 110), (-166, 226), (-141, 215),
         (-370, 175), (-254, -314), (-455, 375), (164, 74))
_FLOWERS = ((234, 230, 214), (223, 170, 62), (158, 163, 222))


def _gate(side, height, run):
    return _PORTAL + side * _ACROSS + height * _UP + run * _OUT


def _site(gate, side, run):
    """Distance along and across the two diagonal approaches."""
    if gate:
        return _gate(side, 0, run)[[0, 2]]
    return _BEND + (run * _ACROSS - side * _OUT)[[0, 2]]


def _terrain(source, center, radius):
    objects, models, _, _ = source
    nearby = [o for o in objects if math.dist(o['pos'][::2], center)
              < radius + 32 and not o['name'].startswith('_ron_')]
    sheets = {('model', 'ron_wf'): (beds.GROUND,)}
    tiles = {o['name'] for o in nearby if o['name'] in models}
    ground = {n: {'subs': [s for s in models[n]['subs'] if not s['flags']]}
              for n in tiles}
    return beds.Terrain((nearby, ground, sheets, None), center, radius)


def _image(textures, name):
    _, w, h, rgba = textures['model', name]
    return Image.frombytes('RGBA', (w, h), bytes(rgba))


def _cut(image, box, color):
    rgb, mask = beds._cut(image, box, (240, 240))
    mean = rgb[mask > .5].mean(0)
    rgb = color * np.clip(rgb / mean, .54, 1.46)
    alpha = beds._alpha(beds._ease(mask, .25, .72))
    data = np.dstack((rgb, alpha))
    return Image.fromarray(np.clip(data, 0, 255).astype(np.uint8))


def _atlas(jugner, plateau):
    """Leave a gutter around each plant for the lower mip levels."""
    atlas = Image.new('RGBA', (1024, 512))
    leaves = _image(jugner, 'jag_w01c')
    grass = _image(plateau, 'rat_w08c')
    petals = _image(plateau, 'rat_w07c')
    tuft = _cut(grass, (1, 12, 127, 127), (139, 156, 73))
    under = tuft.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((208, 184))
    tuft.alpha_composite(under, (16, 56))
    atlas.paste(tuft, (8, 8))
    atlas.paste(_cut(leaves, (85, 257, 124, 384), (116, 144, 63)), (264, 8))
    atlas.paste(_cut(leaves, (65, 192, 128, 256), (85, 114, 48)), (520, 8))
    for i, color in enumerate(_FLOWERS):
        x = 64 if i == 2 else 0
        bloom = _cut(petals, (x, 0, x + 64, 64), color)
        bloom.alpha_composite(bloom.rotate(14))
        ImageDraw.Draw(bloom).ellipse((96, 96, 144, 144), (180, 126, 39, 220))
        atlas.paste(bloom, (8 + i * 256, 264))
    # A stem uses the same lighting as the leaves around it.
    atlas.paste((103, 122, 56, 255), (768, 0, 1024, 256))
    return beds._png(atlas)


def _blade(mesh, points, tile, shades, inset=None):
    """Keep the light on a leaf steady as the view crosses its edge."""
    base = len(mesh.verts)
    v = (8 + tile // 4 * 256 + np.linspace(240, 0, len(points))) / 512
    for i, (left, right) in enumerate(points):
        shade = shades[i]
        # Clip empty corners in both the mesh and the sheet.
        edge = inset[i] if inset else 0
        for x in (edge, 240 - edge):
            p = left + (right - left) * (x / 240)
            u = (8 + tile % 4 * 256 + x) / 1024
            mesh.verts.append((p, _UP, (shade, shade, shade, 1.), (u, v[i])))
        if i:
            k = base + 2 * i
            mesh.tris.extend(((k - 2, k - 1, k), (k, k - 1, k + 1)))


def _fern(mesh, root, size, rng):
    phase = rng.uniform(0, math.tau)
    for i in range(6):
        angle = phase + i * 2.4
        along = wilds._unit(angle)
        side = np.cross(along, _UP)
        length = size * rng.uniform(.68, 1.16)
        reach = .55 if i % 2 else .86
        rise = 1.12 - reach
        mid = root + length * (.52 * reach * along + (.31 + .6 * rise) * _UP)
        tip = root + length * (reach * along + rise * _UP)
        w = .18 * length * side
        _blade(mesh, [[root - .4 * w, root + .4 * w], [mid - w, mid + w],
                      [tip - .8 * w, tip + .8 * w]], 1, [.32, .56, .62],
               inset=(18, 0, 54))


def _spray(mesh, root, size, angle, tile):
    along = wilds._unit(angle)
    side = np.cross(along, _UP)
    head = root + size * (_UP + .28 * along)
    stem = .014 * size * side
    _blade(mesh, [[root - stem, root + stem], [head - stem, head + stem]],
           3, [.36, .52])
    mid = root + .33 * (head - root)
    leaf = mid + .38 * size * (along + .8 * _UP)
    w = .13 * size * side
    _blade(mesh, [[mid - w, mid + w], [leaf - w, leaf + w]], 2, [.4, .55],
           inset=(4, 18))
    depth = .09 * size * (along + _UP)
    _blade(mesh, [[head - depth - w, head - depth + w],
                  [head + depth - w, head + depth + w]], tile, [.68, .74])


def _tufts(mesh, ground, sites, rng):
    """Fit each bottom edge to both sides of the slope."""
    xz = np.asarray(sites)
    angle = rng.uniform(0, math.tau, len(xz))
    scale = rng.uniform(.21, .44, len(xz))
    axis = detail._unit(angle)
    side = scale[:, None] * axis * .50
    flat = np.stack((xz - side, xz + side), 1)
    soil, slope = ground.height(flat[..., 0], flat[..., 1])
    soil = soil.reshape(-1, 2)
    keep = slope.reshape(-1, 2).min(1) > .72
    for i in np.flatnonzero(keep):
        if abs(soil[i, 0] - soil[i, 1]) >= scale[i]:
            continue
        foot = np.column_stack((flat[i, :, 0], soil[i] + .055, flat[i, :, 1]))
        lean = wilds._unit(angle[i] + math.pi / 2)
        tip = foot + scale[i] * (.83 * _UP + .25 * lean)
        _blade(mesh, [foot, tip], 0, [.39, rng.uniform(.54, .66)])


def _meadow(mesh, ground, gate, rng):
    """Follow the inside of the bend, keeping a winding open lane."""
    if gate:
        area = (-13, 13, 35, 56)
    else:
        area = (-15, 10, 3, 24)
    lo, hi, start, end = area
    grass = []
    for _ in range(342 if gate else 368):
        u, v = rng.uniform([lo, start], [hi, end])
        trail = .19 * (v - start) if gate else -min(.67 * v, 12.)
        if abs(u - trail) < (2.3 if gate else 2.1):
            continue
        center = _site(gate, u, v)
        if beds.noise(*center / 4, 100) < .27:
            continue
        grass.extend(center + rng.normal(0, .64, (7, 2)))
        kind = rng.integers(0, 10)
        if kind > 4:
            continue
        for i in range(3 if kind < 2 else 5):
            point = center + rng.normal(0, .48, 2)
            height, slope = ground.height(*point)
            if slope[0] < .79:
                continue
            root = np.array([point[0], height[0] + .05, point[1]])
            size = rng.uniform(.54, 1.) * (1.21 if gate else .81)
            if kind < 2:
                _fern(mesh, root, size, rng)
            else:
                _spray(mesh, root, .72 * size, 2.4 * i, kind + 2)
    _tufts(mesh, ground, grass if gate else grass[::2], rng)


def _verge(plants, ground, rng):
    """Tuck short flower drifts along the open trail."""
    for u, v, tile in ((.95, 4.3, 6), (2.7, 5.8, 5), (-.5, 6.2, 4),
                       (-2.4, 8.3, 5), (-7.4, 7.5, 6), (1.6, 10., 4),
                       (4.7, 6.6, 4), (6.6, 9., 6), (-5.7, 14., 5)):
        center = _site(False, u, v)
        for i in range(17):
            angle = i * 2.4
            point = center + .28 * math.sqrt(i) * detail._unit(angle)
            root = wilds._root(ground, *point)
            if root is None:
                continue
            size = rng.uniform(.39, .67)
            root -= .04 * _UP
            if i % 5:
                _spray(plants, root, size, angle, tile)
            else:
                _fern(plants, root, size * 1.34, rng)


def collar(wood, ground, source, name, site, rng):
    """Taper short roots from the bottom edges of a colliding trunk."""
    tree = next((o for o in source[0] if o['name'] == name and
                 math.dist(o['pos'][::2], site) < 1.), None)
    if tree is None:
        return
    center = np.array(tree['pos'][::2])
    faces = np.asarray(source[3]).reshape(-1, 3, 3)
    y = faces[:, :, 1] - tree['pos'][1]
    base = (np.abs(y) < .015).sum(1) == 2
    walls = faces[base & (y.min(1) < -.4)]
    for tri in walls:
        offsets = tri[:, ::2] - center
        if np.linalg.norm(offsets, axis=1).max() > 1.2:
            continue
        foot = offsets[np.abs(tri[:, 1] - tree['pos'][1]) < .015]
        ray = foot.mean(0)
        length = np.linalg.norm(ray)
        if length < .2:
            continue
        direction = ray / length
        t = np.array([length * .6, length, length + .15, length + .39])
        spine = center + t[:, None] * direction
        width = np.array([.12, .16, .11, .025])
        rise = np.array([.74, .33, .11, -.05])
        detail._wood(wood, ground, spine, width, rise, rng)


def _woodland(source, jugner, plateau):
    wood, plants = detail.Mesh(), detail.Mesh()
    for gate in (False, True):
        rng = np.random.default_rng(107 + gate)
        ground = _terrain(source, _site(gate, 0, 45 if gate else 9), 24)
        _meadow(plants, ground, gate, rng)
        if gate:
            for u, v in ((-5, 38), (8, 41), (-8, 48), (-1.5, 51)):
                center = _site(True, u, v)
                _tufts(plants, ground, center + rng.normal(0, .86, (60, 2)),
                       rng)
                for i in range(9):
                    point = center + .4 * math.sqrt(i) * detail._unit(i * 2.4)
                    root = wilds._root(ground, *point)
                    if root is not None:
                        _fern(plants, root - .05 * _UP, rng.uniform(.8, 1.4),
                              rng)
        else:
            _verge(plants, ground, np.random.default_rng(55))
    for i, site in enumerate(_OAKS):
        ground = _terrain(source, site, 6)
        collar(wood, ground, source, '_ron_w10_m', site,
               np.random.default_rng(183 + i))
    foliage = plants.primitive('groundcover', _atlas(jugner, plateau))
    foliage['alpha_test'] = True
    result = [foliage]
    if wood.tris:
        result.append(wood.primitive('roots', wilds._sheet(jugner)))
    return result


def _beam(mesh, start, end, width, depth, shade, *, bevel=0., taper=1.):
    """Extrude a closed section, with grain running along the beam."""
    axis = end - start
    axis /= np.linalg.norm(axis)
    across = np.cross(axis, _UP)
    if np.linalg.norm(across) < .01:
        across = _ACROSS
    across = across / np.linalg.norm(across)
    high = np.cross(axis, across)
    a, b = width / 2, depth / 2
    if bevel:
        ring = [(a, b - bevel), (a - bevel, b), (-a + bevel, b),
                (-a, b - bevel), (-a, bevel - b), (bevel - a, -b),
                (a - bevel, -b), (a, bevel - b)]
    else:
        ring = [(a, b), (-a, b), (-a, -b), (a, -b)]
    rim = np.array([x * across + y * high for x, y in ring + ring[:1]])
    points = np.stack([start + 0 * rim, start + rim, end + taper * rim,
                       end + 0 * rim])
    uv = np.stack(np.meshgrid(np.linspace(.02, .98, len(rim)),
                              [.01, .1, .9, .99]), -1)
    mesh.strip(points[..., [0, 2]], points[..., 1], uv, shade, faceted=True)


def _parapet(stone, wood, iron, side):
    # The wall steps down beyond the last full stone in the gate jamb.
    for i in range(7):
        run = 22.94 + 1.42 * i
        start = _gate(side * 8.96, 2.61, run)
        _beam(stone, start, start + 1.414 * _OUT, 1.26, .32,
              .61 + .018 * (i % 3), bevel=.069)
    for run in (16.4, 19.2, 22., 24.8):
        foot = _gate(side * 6.01, 0, run)
        drop = max(0., run - 16 * math.sqrt(2)) / math.sqrt(32)
        base = foot - drop * _UP
        _beam(wood, base - .09 * _UP, foot + 1.12 * _UP, .24, .24,
              .54, bevel=.024)
        for band in (base + .14 * _UP, foot + 1.06 * _UP):
            _beam(iron, band - .095 * _UP, band + .018 * _UP, .28, .28, .56)
        _beam(stone, base - .085 * _UP, base + .06 * _UP, .39, .39, .58,
              bevel=.04)
    for height in (.41, .88):
        start = _gate(side * 6.01, height, 16.22)
        _beam(wood, start, start + 8.76 * _OUT, .155, .19, .56, bevel=.022)


def _banner(red, brass, side):
    # The poles stand at (-145, 271) and (-129, 255). Each cloth has
    # two folds on either side of its centre plane.
    start = _gate(side * 8 * math.sqrt(2), 7.88, 17 * math.sqrt(2) + .6)
    _beam(red, start, start + 3.3 * _OUT, .26, .29, .53, bevel=.04)
    for lift in (-.115, .094):
        edge = start + lift * _UP
        _beam(brass, edge, edge + 3.3 * _OUT, .28, .049, .67)
    for offset in (.02, 3.28):
        end = start + offset * _OUT
        _beam(brass, end + .155 * _UP, end - .19 * _UP, .307, .12, .65)
        _beam(brass, end - .18 * _UP, end - .49 * _UP, .16, .16, .67,
              taper=.19)


def _lantern(iron, brass, glass, side):
    mount = _gate(side * 5.69, 3.55, 15.24)
    inward = -side * _ACROSS
    hook = mount + 1.61 * inward
    _beam(iron, mount - .98 * _UP, mount + .17 * _UP, .16, .26, .55,
          bevel=.032)
    _beam(iron, mount, hook + .15 * inward, .108, .104, .55)
    _beam(iron, mount - .83 * _UP, hook - .26 * inward, .09, .09, .57)
    for i in range(3):
        center = hook - (.087 + i * .142) * _UP
        axis = inward if i % 2 == 0 else _OUT
        loop = [center + .108 * _UP, center + .07 * axis,
                center - .108 * _UP, center - .07 * axis]
        for a, b in zip(loop, loop[1:] + loop[:1]):
            _beam(iron, a, b, .036, .036, .65)
    roof = hook - .46 * _UP
    rim = roof - .21 * _UP
    foot = rim - .54 * _UP
    _beam(iron, rim, roof, .62, .62, .68, bevel=.07, taper=.23)
    _beam(glass, foot, rim, .36, .36, .91, taper=1.32)
    for i in (-1, 1):
        for j in (-1, 1):
            corner = i * inward + j * _OUT
            _beam(iron, foot + .18 * corner, rim + .24 * corner,
                  .043, .043, .51)
    for axis in (inward, _OUT):
        for sign in (-1, 1):
            edge = sign * axis
            cross = np.cross(edge, _UP)
            low, high = foot + .187 * edge, rim + .248 * edge
            mid = .5 * (low + high)
            for turn in (-1, 1):
                tip = mid + turn * .21 * cross
                _beam(iron, low, tip, .017, .017, .58)
                _beam(iron, tip, high, .017, .017, .58)
    for center, width in ((rim, .54), (foot, .43)):
        _beam(brass, center - .041 * _UP, center + .025 * _UP,
              width, width, .59, bevel=.04)
    _beam(iron, foot, foot - .19 * _UP, .42, .42, .58, taper=.29)


def _craft(source):
    _, _, textures, _ = source
    stone, wood, iron, brass, red, glass = [detail.Mesh() for _ in range(6)]
    for side in (-1, 1):
        _parapet(stone, wood, iron, side)
        _banner(red, brass, side)
        _lantern(iron, brass, glass, side)
    for obj in source[0]:
        if obj['name'] != 'ron_douhyou':
            continue
        for x, y in ((-1.45, -2.57), (.19, -3.07)):
            point = np.array(zone.row_xform_pt(obj['world'], (x, y, 0)))
            direction = np.array(obj['world'][:3])
            _beam(wood, point, point + 1.26 * direction, .231, .095, .53,
                  bevel=.022)
    block = _image(textures, 'ron_kab0').crop((1, 385, 120, 413))
    grain = _image(textures, 'guard_p')
    metal = _image(textures, 'ron_gate').crop((84, 11, 96, 172))
    result = []
    for mesh, name, sheet, tint in (
            (stone, 'coping', block, (1.32, 1.3, 1.26)),
            (wood, 'oak', grain, (1.29, 1.07, .89)),
            (iron, 'iron', metal, (1.2, 1.2, 1.28)),
            (brass, 'brass', grain, (2.7, 2.04, .81)),
            (red, 'hem', grain, (1.86, .34, .27)),
            (glass, 'glass', block, (3.4, 2.4, 1.15))):
        pixels = np.asarray(sheet.convert('RGB')) * tint
        rgb = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
        result.append(mesh.primitive(name, beds._png(rgb)))
    return result


def build(source, jugner, plateau):
    """Fit the gate in its original frame and plant the two approaches."""
    return _woodland(source, jugner, plateau) + _craft(source)
