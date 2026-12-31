"""Grow low plants in the shelter of Valkurm's palms and stockades."""

import collections
import math
import random

import numpy as np
from PIL import Image

from pbr import pbr_model_export
from pbr import pbr_zone_export as zone

# Buffers at fence returns, dry ledges and the ends of the stockade.
_SHELTERS = (
    (45.8, -87.4), (48.4, -83.7), (53.7, -81.5), (56, -81.2),
    (59.1, -80.6), (70.1, -77.5), (72.9, -76.4), (74., -76.1),
    (80.4, -78.1), (84.8, -76.2), (87.5, -75.7), (88.8, -61.6),
    (88.2, -62.2), (92.4, -58), (84.7, -47.3), (90.7, -49.7),
    (39.3, -83.5), (36.5, -80.9),
    (109.4, 107.5), (112.3, 104.6), (118.5, 96.7), (119.6, 95.9),
    (125.3, 90.4), (126.2, 89.5), (129.7, 91.7), (131.3, 85.1),
    (132., 83.5), (123.1, 92.8), (127.2, 88.2),
    (121.2, 105.), (124., 115.), (127.7, 115.6), (136.6, 117.3),
    (218.7, -138.9), (220.1, -139.3), (226.1, -142.1),
    (222.7, -140.1), (216.7, -139.2), (215.1, -138.7),
    (208.4, -132.9), (209.6, -132.4), (205.8, -128.6),
    (-738.4, 139.2), (-736.7, 139.8), (-730.8, 142.6),
    (-722., 139.3), (-718.2, 143.1))
_FLOOR = ('ken_sn1', 'ken_sg1', 'kin_fg01', 'kin_ws01')
_TREES = ('_kin_w01', '_kin_w02', '_kin_w05')


def _parts(objects, models):
    """Sample the visible sand and grassy shelves, excluding blended decals."""
    for obj in objects:
        name = obj['name']
        if name.startswith(('_kin', 'hit')):
            continue
        # The cached world matrix omits the outpost building's rotation.
        matrix = zone.make_trs_row(*obj['pos'], *obj['rot'], *obj['scale'])
        world = np.asarray(matrix).reshape(4, 4)
        for sub in models[name]['subs']:
            if not sub['tris'] or sub['flags']:
                continue
            points = np.array([v[0] for v in sub['verts']])
            points = points @ world[:3, :3] + world[3, :3]
            rows = points[np.asarray(sub['tris']).reshape(-1, 3)]
            yield sub['tex_key'][1], rows


def _cells(rows, padding=0.):
    """Group triangles by eight-unit cells for local height queries."""
    if not rows:
        return {}
    rows = np.concatenate(rows)
    lo = np.floor((rows[..., ::2].min(1) - padding) / 8).astype(int)
    hi = np.floor((rows[..., ::2].max(1) + padding) / 8).astype(int)
    info = collections.defaultdict(list)
    for idx, ((x, z), (tx, tz)) in enumerate(zip(lo, hi)):
        for i in range(x, tx + 1):
            for j in range(z, tz + 1):
                info[i, j].append(idx)
    return {k: rows[v] for k, v in info.items()}


class Beach:
    """Find the closest dry ground and keep clearance around structures."""

    def __init__(self, source):
        objects, models, _, _ = source
        ground, props = [], []
        for name, rows in _parts(objects, models):
            (ground if name in _FLOOR else props).append(rows)
        self.floor = _cells(ground)
        self.props = _cells(props, padding=.7)
        trunks = [o['pos'][::2] for o in objects
                  if o['name'].startswith(_TREES)]
        self.trunks = np.asarray(trunks).reshape(-1, 2)

    def height(self, x, z, min_normal=.83):
        """Intersect the highest floor under a point. World Y faces down."""
        rows = self.floor.get((x // 8, z // 8))
        if rows is None:
            return None
        a, b, c = rows.transpose(1, 0, 2)
        b, c = b - a, c - a
        d = b[:, 0] * c[:, 2] - b[:, 2] * c[:, 0]
        dx, dz = x - a[:, 0], z - a[:, 2]
        u = dx * c[:, 2] - dz * c[:, 0]
        v = dz * b[:, 0] - dx * b[:, 2]
        inside = (u * d >= 0) & (v * d >= 0) & ((d - u - v) * d >= 0)
        i = np.flatnonzero(inside & (abs(d) > 1e-6))
        if not i.size:
            return None
        y = a[i, 1] + (u[i] * b[i, 1] + v[i] * c[i, 1]) / d[i]
        pick = np.argmin(y)
        i = i[pick]
        cross = np.cross(b[i], c[i])
        if abs(d[i]) < min_normal * np.linalg.norm(cross):
            return None
        return float(y[pick])

    def root(self, x, z, size):
        """Keep the crown clear of ledges, wet sand, trunks and fences."""
        if np.any(np.sum((self.trunks - (x, z))**2, axis=1) < .5**2):
            return None
        y = self.height(x, z)
        # Hidden Beach has a separate sea level eight units higher.
        if y is None or y > (-4.8 if x < -700 else 3.2):
            return None
        width = .4 * size
        for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            near = self.height(x + i * width, z + j * width)
            if near is None or abs(near - y) > .24 * size:
                return None
        rows = self.props.get((x // 8, z // 8))
        if rows is not None:
            delta = rows - [x, y, z]
            near = ((delta.min(1) < [width, .08, width]).all(1) &
                    (delta.max(1) > [-width, -size, -width]).all(1))
            if near.any():
                return None
        return x, y + .085 * size, z


def _groups(objects):
    """Add sparse offshoots under palms and beside native rosettes."""
    for i, (x, z) in enumerate(_SHELTERS):
        yield i, x, z, 7, 1.17
    for obj in objects:
        name = obj['name']
        tree = name.startswith(_TREES)
        bush = name.startswith(('_kin_w03', '_kin_w04', '_kin_w12'))
        if not tree and not bush:
            continue
        seed = 2000 + obj['index']
        rng = random.Random(seed)
        if rng.random() > (.48 if tree else .23):
            continue
        x, _, z = obj['pos']
        r = rng.uniform(.78, 2.05) if tree else rng.uniform(.5, .92)
        a = rng.uniform(0, math.tau)
        yield (seed, x + r * math.cos(a), z + r * math.sin(a),
               rng.randint(2, 4) if tree else 2, .97 if tree else .66)


def _leaf_image(textures, name, box, target):
    _, width, height, raw = textures['model', name]
    orig = Image.frombytes('RGBA', (width, height), bytes(raw))
    crop = orig.crop(box).resize((128, 384), Image.Resampling.BICUBIC)
    # Stretch the visible pixels across the tapered leaf geometry.
    source = np.asarray(crop, dtype=float)
    rows = []
    for line in source:
        indices = np.flatnonzero(line[:, 3] > 60)
        if len(indices):
            row = np.linspace(indices[0], indices[-1], 128).round().astype(int)
            rows.append(line[row, :3])
    if not rows:
        raise ValueError(f'Missing leaf on {name}')
    rgb = np.stack(rows)
    rgb = np.asarray(target) * (rgb / np.maximum(rgb.mean((0, 1)), 1.))**.72
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((128, 384), Image.Resampling.LANCZOS)


def _sheet(textures):
    atlas = Image.new('RGB', (512, 384))
    parts = (('kin_w03c', (1, 128, 62, 255), (109, 135, 62)),
             ('kin_w03c', (65, 192, 96, 255), (121, 149, 84)),
             ('kin_w07c', (65, 1, 87, 128), (203, 163, 88)),
             ('kin_w03c', (99, 137, 118, 175), (203, 85, 59)))
    for i, part in enumerate(parts):
        atlas.paste(_leaf_image(textures, *part), (i * 128, 0))
    t, u = np.mgrid[0:1:384j, -1:1:128j]
    rgb = np.array(atlas).astype(float)
    midrib = np.exp(-(u / .055)**2)
    vein = (.5 + .5 * np.sin(143 * t + 9 * abs(u)))**8
    edge = np.abs(u)**7
    for k in (0, 1):
        lens = rgb[:, 128*k:128*(k+1)]
        lens *= (1. - .14 * t + .18 * midrib + .1 * vein)[..., None]
        lens += edge[..., None] * [34, 21, 8]
    data = Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).convert('RGBA')
    return pbr_model_export.encode_png_rgba(*data.size, data.tobytes())


def _blade(vertices, indices, root, angle, size, bend, width, tone, kind):
    """Arch one folded leaf or flowering stem toward the sand."""
    x, y, z = root
    dx, dz = math.cos(angle), math.sin(angle)
    base = len(vertices)
    profile = (.19, .95, .68, 0.) if kind < 2 else (.17, .22, .88, 0.)
    for t, taper in zip((0., .37, .72, 1.), profile):
        r = size * (.16 * t + bend * t * t)
        h = size * (t - (.07 + bend) * t * t)
        light = tone * (.53 + .68 * t)
        for side in ((-1, 1) if taper else (0,)):
            off = size * width * taper * side
            point = (x + r * dx - off * dz, y - h, z + r * dz + off * dx)
            roll = side * (.25 + .36 * bend)
            nx = (1.5 * t - .69) * dx + roll * dz
            nz = (1.5 * t - .69) * dz - roll * dx
            inv = 1 / math.sqrt(nx * nx + nz * nz + 1)
            normal = (nx * inv, -inv, nz * inv)
            color = (light, light, light, 1.)
            uv = ((kind + .5 + side * .44) / 4, .965 - .93 * t)
            vertices.append((point, normal, color, uv))
    for a, b, c in ((0, 1, 2), (2, 1, 3), (2, 3, 4), (4, 3, 5), (4, 5, 6)):
        indices.append((base + a, base + b, base + c))


def _rosette(vertices, indices, root, size, rng):
    shade = rng.uniform(.43, .66)
    angle = rng.uniform(0, math.tau)
    kind = rng.randrange(2)
    slender = kind == 1
    count = rng.randint(10, 15) if slender else rng.randint(7, 11)
    for i in range(count):
        turn = angle + i * 2.4 + rng.uniform(-.38, .38)
        bend = .78 - .6 * i / count + rng.uniform(-.075, .075)
        length = size * rng.uniform(.71, 1.18)
        width = rng.uniform(.024, .059) if slender else rng.uniform(.065, .11)
        _blade(vertices, indices, root, turn, length, bend,
               width, shade * rng.uniform(.8, 1.15), kind)
    if rng.random() < .17:
        _blade(vertices, indices, root, angle, size * 1.18, .037,
               .057, .59, 2 if rng.random() < .78 else 3)


def build(source):
    """Return one primitive of rooted leaves without collision data."""
    beach = Beach(source)
    vertices, indices = [], []
    seen = collections.defaultdict(list)
    for index, x, z, count, size in _groups(source[0]):
        rng = random.Random(614 + index)
        for i in range(count):
            angle = 2.4 * i + rng.random()
            away = .38 * math.sqrt(i) * rng.uniform(.84, 1.38)
            px, pz = x + away * math.cos(angle), z + away * math.sin(angle)
            scale = size * rng.uniform(.78, 1.09) * (1 - .49 * away)
            root = beach.root(px, pz, scale)
            if root is None:
                continue
            a, b = math.floor(px), math.floor(pz)
            if any(math.dist((px, pz), p) < .18 * (scale + prev)
                   for dx in (-1, 0, 1) for dz in (-1, 0, 1)
                   for p, prev in seen[a + dx, b + dz]):
                continue
            seen[a, b].append(((px, pz), scale))
            _rosette(vertices, indices, root, scale, rng)
    if not indices:
        raise ValueError('No dry ground for Valkurm plants')
    return [dict(verts=vertices, tris=indices, mat_key='dune_plants',
                 mat_name='dune_plants', node_name='dune_plants',
                 albedo_png=_sheet(source[2]), metallic=0., roughness=.92,
                 double_sided=True)]
