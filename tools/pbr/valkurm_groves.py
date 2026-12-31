"""Fit exposed roots, fallen fronds and young plants to Valkurm's groves."""

import math
import random

import numpy as np
from PIL import Image

from pbr import pbr_model_export
from pbr import pbr_zone_export as zone
from pbr import valkurm_beds


_ROOT, _DRY, _PALM, _BROAD, _GRASS = range(5)


def _sheet(textures):
    """Carry the palm's bark grain down the roots and into the dry leaves."""
    _, width, height, data = textures['model', 'kin_w02c']
    src = Image.frombytes('RGBA', (width, height), bytes(data))
    bark = src.crop((65, 1, 127, 127)).convert('RGB').resize((128, 384))
    grain = np.asarray(bark, dtype=float)
    grain /= np.maximum(1., grain.mean((0, 1)))
    r = np.random.default_rng(111)
    t, u = np.mgrid[0:1:384j, -1:1:128j]
    noise = r.normal(0, .044, t.shape)
    marks = r.normal(0, .08, (12, 128))
    fibre = np.asarray(Image.fromarray(marks.astype('f')).resize((128, 384)))
    fold = .94 + .16 * np.tanh(7 * u) + .32 * np.exp(-(u * 14)**2)
    vein = (.5 + .5 * np.cos(149 * t - 21 * abs(u) + fibre))**7
    colors = ((162, 143, 122), (179, 127, 67), (86, 137, 57),
              (83, 135, 59), (164, 159, 81))
    tiles = []
    for kind, color in enumerate(colors):
        if kind == _ROOT:
            light = .93 + .16 * np.cos(u * 2.7) + .13 * np.cos(22 * u + t)
            light += (.42 + .75 * t) * fibre
            # The bands on the lower trunk break into fibres above the sand.
            band = np.cos(37 * t + .68 * np.cos(4 * u) + 3 * fibre)
            blend = np.clip((t - .24) * 2.1, 0., 1.)
            light = light * blend + (1 - blend) * (1.08 + .28 * band)
        elif kind == _BROAD:
            rib = np.exp(-(u * (12 + 14 * t))**2)
            arc = 115 * t - 13 * abs(u) - 4 * u**2 + 1.7 * np.sin(15 * t)
            veins = (.5 + .5 * np.cos(arc + fibre))**9
            light = .94 + .12 * u + .47 * rib + .23 * veins
            light += .49 * fibre + .05 * np.cos(37 * t + 7 * u)
        elif kind == _DRY:
            light = .99 + .12 * u + 1.3 * fibre + .07 * vein
            light += .24 * np.exp(-(u * 16)**2) - .16 * t**3
        else:
            light = fold + .09 * vein + 1.1 * fibre
        amount = .8 if kind == _ROOT else .13
        rgb = color * grain**amount * (light + noise)[..., None]
        if kind != _ROOT:
            rgb += (abs(u)**6 + t**4)[..., None] * [35, 17, 1]
        if kind in (_DRY, _BROAD):
            weather = np.maximum(0., fibre + .08 * np.sin(14 * t + 5 * u))
            rgb += weather[..., None] * [93, 32, -19]
        tiles.append(rgb)
    image = Image.fromarray(np.uint8(np.clip(np.hstack(tiles), 0, 255)))
    return pbr_model_export.encode_png_rgba(*image.size,
                                            image.convert('RGBA').tobytes())


class _Mesh:
    """Use a single opaque atlas. Each outline follows the geometry."""

    def __init__(self):
        self.vertices = []
        self.triangles = []

    def add(self, point, normal, shade, kind, side, t):
        inv = 1. / math.hypot(*normal)
        norm = tuple(c * inv for c in normal)
        uv = ((kind + .5 + .45 * side) / 5, .04 + .92 * t)
        shade = min(1., shade)
        color = (shade, shade, shade, 1.)
        self.vertices.append((point, norm, color, uv))

    def strip(self, rows, angle, kind, shade, joint=None):
        dx, dz = math.cos(angle), math.sin(angle)
        roll = .62 * math.sin(9 * angle + shade * 5 + rows[-1][0][0])
        start = int(joint is not None)
        for i, (point, width, light) in enumerate(rows):
            x, y, z = point
            t = (i + start) / (len(rows) - 1 + start)
            for side in ((-1, 1) if width else (0,)):
                off = side * width
                pos = (x - dz * off, y + off * roll * t, z + dx * off)
                tilt = .55 - .98 * t
                normal = (dx * tilt - dz * side * .38, -1,
                          dz * tilt + dx * side * .38)
                self.add(pos, normal, shade * light, kind, side, t)
            if not width:
                end = len(self.vertices) - 1
                self.triangles.append((end - 2, end - 1, end))
            elif i:
                k = len(self.vertices) - 4
                self.triangles.extend(((k, k + 1, k + 2),
                                       (k + 2, k + 1, k + 3)))
            elif joint is not None:
                end = len(self.vertices) - 1
                self.triangles.append((joint, end, end - 1))

    def rib(self, point, angle, width, slope, fold, roll, kind, shade, t):
        """Join both sides along a raised midrib, with one shared tip."""
        x, y, z = point
        dx, dz = math.cos(angle), math.sin(angle)
        up = 1 / math.hypot(1, slope)
        out = slope * up
        k = len(self.vertices)
        for side in ((-1, 0, 1) if width else (0,)):
            across = side * width
            down = width * (abs(side) * fold + side * roll)
            tilt = roll + 1.6 * side * fold
            pos = (x - dz * across - dx * out * down, y + up * down,
                   z + dx * across - dz * out * down)
            normal = (dx * out - dz * tilt, -up, dz * out + dx * tilt)
            self.add(pos, normal, shade, kind, side, t)
        if not t:
            return k + 1
        for a in (k - 3, k - 2):
            if width:
                self.triangles.extend(((a, a + 1, a + 3),
                                       (a + 3, a + 1, a + 4)))
            else:
                self.triangles.append((a, a + 1, k))
        return k + 1 if width else k


def _roots(mesh, beach, obj, floor, rng):
    """Fan fibrous ridges out of the lower trunk and bury each end."""
    x, y, z = obj['pos']
    size = obj['scale'][0]
    transform = zone.make_trs_row(*obj['pos'], *obj['rot'], *obj['scale'])
    # The two bent palms lean by 0.14 at the first ring above the foot.
    lean = .114 if obj['name'].startswith(('_kin_w01b', '_kin_w01d')) else 0
    axis = [lean * transform[i] - transform[4 + i] for i in range(3)]
    if axis[1] > -.5 * size:
        return
    count = 2 * rng.randint(9, 13)
    start = rng.uniform(0, math.tau)
    flare = rng.uniform(.61, 1.11)
    base = len(mesh.vertices)
    for i in range(count):
        angle = start + (i + rng.uniform(-.31, .31)) * math.tau / count
        dx, dz = math.cos(angle), math.sin(angle)
        ridge = rng.uniform(.12, .57) * flare if i % 2 else 0.
        ridge += .12 * math.sin(3 * angle) + rng.uniform(-.07, .08)
        reach = (.59 + ridge) * size
        tip = beach.height(x + reach * dx, z + reach * dz)
        if tip is None or abs(tip - floor) > .4 * size:
            del mesh.vertices[base:]
            return
        shade = rng.uniform(.70, .82) + .13 * ridge
        rise = rng.uniform(.43, .75) * size
        profile = ((0., .19 * size, rise, .96),
                   (.37, (.432 + .086 * ridge) * size, .51 * rise, 1.15),
                   (.68, (.465 + .415 * ridge) * size, .16 * rise, .78),
                   (1., reach, -.12 * size, .88))
        for t, radius, h, light in profile:
            py = floor + (tip - floor) * t - h
            lift = (y - py) * (1 - t) / -axis[1]
            point = (x + dx * radius + axis[0] * lift, py,
                     z + dz * radius + axis[2] * lift)
            normal = (dx, -.15 - t * t - .38 * ridge, dz)
            mesh.add(point, normal, shade * light, _ROOT, (i % 2) * 2 - 1, t)
    for i in range(count):
        a = base + i * 4
        b = base + (i + 1) % count * 4
        for j in range(3):
            p, q = a + j, b + j
            mesh.triangles.extend(((p, q, p + 1), (q, q + 1, p + 1)))


def _fallen(mesh, beach, root, angle, length, rng):
    """Drape a broken palm frond over the sand. Bury its stem and tips."""
    x, y, z = root
    dx, dz = math.cos(angle), math.sin(angle)
    curve = rng.uniform(-.46, .46)
    roll = rng.uniform(.11, .21)
    count = rng.randint(14, 20)
    stem, blades = [], []
    for i in range(count + 1):
        t = i / count
        arch = math.sin(math.pi * t)
        bend = curve * t * t
        px = x + length * (dx * t - dz * bend)
        pz = z + length * (dz * t + dx * bend)
        pos = beach.root(px, pz, .42)
        if pos is None or abs(pos[1] - y) > .65:
            return
        # Choose the landing spots along the smooth arc before curling it.
        rise = roll * arch
        level = pos[1] - rise
        py = level + rise * (.14 - .43 * math.sin(angle + 13 * t))
        width = length * .013 * (1 - .79 * t)
        # Keep the leaf joints visible even where the rib rides low.
        if 0 < i < count:
            py = min(py, beach.height(px, pz) - width * .62 - .012)
        stem.append(((px, py, pz), width, t))
        if not 1 < i < count:
            continue
        for side in (-1, 1):
            if rng.random() < .13:
                continue
            a = angle + 2 * curve * t + side * rng.uniform(.69, 1.29)
            span = length * (.2 + .16 * arch - .15 * t)
            span *= rng.uniform(.69, 1.23)
            ex, ez = span * math.cos(a), span * math.sin(a)
            tip = beach.root(px + ex, pz + ez, .31)
            if tip is None or abs(tip[1] - level) > .45:
                continue
            h = rng.uniform(-.019, .067)
            size = length * rng.uniform(.009, .022)
            blade = []
            steps = 3 + round(span * 1.9)
            for j in range(1, steps + 1):
                u = j / steps
                bow = math.sin(math.pi * u)
                width = 1.61 * bow**.52 * (1 - u)**.77
                turn = (.12 + .075 * math.cos(a * 5)) * bow * span
                dip = (tip[1] - py) * u - h * bow
                pt = (px + u * ex - turn * dx, py + dip,
                      pz + u * ez - turn * dz)
                blade.append((pt, size * width, .73 + .32 * bow))
            blades.append((blade, a, i))
    if len(blades) < count:
        return
    shade = rng.uniform(.38, .66)
    joints = []
    for point, width, t in stem:
        joints.append(mesh.rib(point, angle + 2 * curve * t, width, 0.,
                               .62, 0., _DRY, shade, t))
    for blade, a, i in blades:
        mesh.strip(blade, a, _DRY, shade * rng.uniform(.74, 1.33), joints[i])


def _sapling(mesh, root, size, rng):
    """Pleat the young leaves into fans before their blades divide."""
    x, y, z = root
    turn = rng.uniform(0, math.tau)
    count = rng.randint(5, 8)
    for i in range(count):
        angle = turn + i * 2.4 + rng.uniform(-.27, .26)
        dx, dz = math.cos(angle), math.sin(angle)
        lean = .92 - .69 * i / count
        length = size * rng.uniform(.78, 1.13)
        shade = rng.uniform(.44, .81)
        reach = length * lean * .43
        rise = length * (.56 - .19 * lean)
        joint = (x + dx * reach, y - rise, z + dz * reach)
        mid = (x + dx * reach * .4, y - rise * .58, z + dz * reach * .4)
        stem = ((root, .022 * size, .43), (mid, .014 * size, .73),
                (joint, .024 * size, .88))
        mesh.strip(stem, angle, _GRASS, shade)
        for j in range(-4, 5):
            sweep = j * .228 + rng.uniform(-.044, .044)
            span = length * (.64 - .23 * abs(sweep)) * rng.uniform(.84, 1.06)
            across = span * math.sin(sweep)
            reach = span * math.cos(sweep)
            curl = .28 + .11 * math.sin(1.63 * j + turn)
            rows = []
            for t, width, light in ((0., .008, .57), (.42, .068, .82),
                                    (.72, .052, 1.06), (1., 0., 1.11)):
                r = reach * t * (lean + t * .33)
                h = reach * t * (1.38 - lean * (.83 + .56 * t))
                h -= span * t**3 * curl
                pt = (joint[0] + dx * r - dz * across * t, joint[1] - h,
                      joint[2] + dz * r + dx * across * t)
                rows.append((pt, width * span, light))
            mesh.strip(rows, angle, _PALM, shade * rng.uniform(.72, 1.17))


def _leaf(mesh, root, angle, extent, bend, width, shade):
    """Grow a narrow stalk into a twisted blade with a drooping tip."""
    x, y, z = root
    dx, dz = math.cos(angle), math.sin(angle)
    curl = .15 + .1 * math.cos(angle * 5)
    twist = math.sin(angle * 3 + extent)
    phase = angle * 7 + x
    neck = .27 + .047 * math.sin(phase)
    steps = 6 + round(1.15 * extent**2)
    for i in range(steps + 1):
        t = i / steps
        blade = max(0., (t - neck) / (1 - neck))
        taper = math.sin(math.pi * blade)**.72 * (1.15 - .36 * blade)
        taper += (.21 - .22 * min(t, .5)) * (1 - blade)**3
        taper *= 1 + .057 * math.sin(phase + 19 * t)
        reach = extent * t * (.026 + (.124 + .87 * bend) * t)
        rise = extent * t * (1.34 - t * (bend + .15) - t**4 * curl)
        sway = width * twist * t * t * (2 - 2.55 * t)
        sway += width * taper * .12 * t * math.sin(phase * .5 + 17 * t)
        point = (x + dx * reach - dz * sway, y - rise,
                 z + dz * reach + dx * sway)
        slope = 2 * t * (bend + .15) + 5 * t**4 * curl - 1.34
        slope /= .35 + 2 * (.124 + .87 * bend) * t
        roll = .55 * twist * t + .21 * math.sin(phase + 9 * t)
        mesh.rib(point, angle, width * taper if i < steps else 0.,
                 slope, .19, roll, _BROAD, shade * (.48 + .65 * t), t)


def _clump(mesh, root, size, kind, rng):
    """Grow cupped leaves in shelter and wiry seed grass in the open."""
    x, y, z = root
    turn = rng.uniform(0, math.tau)
    wide = kind == _BROAD
    count = rng.randint(6, 10) if wide else rng.randint(9, 13)
    for i in range(count):
        angle = turn + i * 2.4 + rng.uniform(-.36, .36)
        dx, dz = math.cos(angle), math.sin(angle)
        extent = size * rng.uniform(.66, 1.31)
        bend = .88 - .68 * i / count
        if wide:
            width = extent * rng.uniform(.09, .167)
            _leaf(mesh, root, angle, extent, bend, width, rng.uniform(.51, .83))
            continue
        rows = []
        for t, taper in ((0., .39), (.47, 1.), (1., 0.)):
            r = extent * t * (.15 + .87 * t * bend)
            h = extent * t * (1.34 - t * (bend + .15))
            point = (x + r * dx, y - h, z + r * dz)
            rows.append((point, extent * .037 * taper, .46 + .68 * t))
        mesh.strip(rows, angle, kind, rng.uniform(.51, .83))
    if wide:
        return
    for i in range(rng.randrange(4)):
        angle = turn + rng.uniform(-.61, .61)
        height = size * rng.uniform(.84, 1.49)
        dx, dz = .41 * math.cos(angle), .41 * math.sin(angle)
        rows = []
        for t, w in ((0., .014), (.72, .011), (.84, .049), (1., 0.)):
            reach = t * t * height
            tip = (x + dx * reach, y - height * t, z + dz * reach)
            rows.append((tip, w * size, .42 + .87 * t))
        mesh.strip(rows, angle, _DRY, rng.uniform(.52, .72))


def _groups(mesh, beach, objects):
    """Leave open sand between colonies near native trunks and flowers."""
    for obj in objects:
        name = obj['name']
        tree = name.startswith('_kin_w01')
        if not tree and not name.startswith(('_kin_w04', '_kin_w10',
                                             '_kin_w12', '_kin_w15')):
            continue
        x, y, z = obj['pos']
        oasis = 139 < x < 204 and 132 < z < 181
        coast = x < 315 and z < 35 or x < -700
        rng = random.Random(137 + obj['index'])
        flower = name.startswith('_kin_w10')
        chance = .84 if oasis else .67 if coast else .36
        if not tree:
            chance = .82 if flower else chance * .63
        if rng.random() > chance:
            continue
        angle = rng.uniform(0, math.tau)
        reach = rng.uniform(1.13, 2.22) if tree else rng.uniform(.51, 1.24)
        u, v = x + reach * math.cos(angle), z + reach * math.sin(angle)
        for i in range(rng.randint(3, 5)):
            a = angle + i * 2.4 + rng.uniform(-.4, .4)
            away = math.sqrt(i) * rng.uniform(.52, 1.17)
            px, pz = u + away * math.cos(a), v + away * math.sin(a)
            if oasis:
                fan = tree and not i and rng.random() < .29
                kind = _PALM if fan else _BROAD
            elif tree and coast and i == 0:
                kind = _PALM if rng.random() < .78 else _BROAD
            else:
                kind = _GRASS
            if kind == _GRASS:
                size = rng.uniform(.76, 1.39)
            elif oasis:
                size = rng.uniform(1.38, 2.51)
            else:
                size = rng.uniform(1.15, 2.24)
            size *= 1 / (1 + .36 * i)
            if flower:
                size *= .64
            root = beach.root(px, pz, size)
            if root is None or abs(root[1] - y) > 1.2:
                continue
            # Sand covers the road at the foot of the dunes by Selbina.
            slabs = beach.props.get((px // 8, pz // 8))
            if slabs is not None:
                delta = slabs - root
                near = ((delta.min(1) < (.49, .85, .49)).all(1) &
                        (delta.max(1) > (-.49, 0., -.49)).all(1))
                if near.any():
                    continue
            if kind == _PALM:
                _sapling(mesh, root, size, rng)
            else:
                _clump(mesh, root, size, kind, rng)


def build(source):
    """Anchor grove details to existing palms without changing collision."""
    beach = valkurm_beds.Beach(source)
    mesh = _Mesh()
    for obj in source[0]:
        if not obj['name'].startswith('_kin_w01'):
            continue
        x, y, z = obj['pos']
        floor = beach.height(x, z)
        if floor is None or not -.1 < y - floor < .85:
            continue
        if floor > (-4.8 if x < -700 else 3.2):
            continue
        rng = random.Random(obj['index'] + 526)
        _roots(mesh, beach, obj, floor, rng)
        rng = random.Random(obj['index'] + 782)
        if rng.random() < .33:
            angle = rng.uniform(0, math.tau)
            px = x + 1.1 * math.cos(angle)
            pz = z + 1.1 * math.sin(angle)
            origin = beach.root(px, pz, .32)
            if origin:
                _fallen(mesh, beach, origin, angle + rng.uniform(-1.2, 1.2),
                        rng.uniform(2., 3.9), rng)
    _groups(mesh, beach, source[0])
    if not mesh.triangles:
        raise ValueError('No dry ground for Valkurm groves')
    return [dict(verts=mesh.vertices, tris=mesh.triangles,
                 mat_key='palm_grove', mat_name='palm_grove',
                 node_name='palm_grove', albedo_png=_sheet(source[2]),
                 metallic=0., roughness=.93, double_sided=True)]
