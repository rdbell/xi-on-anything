"""Grow plant beds on Jugner's own ground.

Run with --game GAME --terrain PACK --out NEW. The terrain pack holds
zone 104's grass map.

All patterns live in world space, so they cross the zone's repeated tiles.
Plants use leaves from the game's own sheet. The floor keeps its material.
Thinner grass hints at the trails.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import pbr_model_export  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

ZONE = 104
GROUND = 0xec6b58f0691e21c8
LEAVES = 0xc8c89b7359fb867d
# Broad beds also thin the grass along their trails.
AREAS = {'grove': (348., 193.), 'mosslog': (497., -109.),
         'lakeline': (-350., -244.)}
RADIUS = 30.
# Smaller groups follow grassy shelves and gaps between the logs.
CLUMPS = {
    'jugner': [(-74.3, -284.9), (-74, -280), (-71, -280), (-70, -284),
               (-69, -292), (-66, -281), (-64, -274), (-61, -292),
               (-60, -275), (-55, -279), (-77, -270), (-84, -287)],
    'caps': [(309, -157.5), (307, -157), (304, -158), (301, -159),
             (297, -162), (293, -162), (313, -149), (320, -162)],
    'fernbed': [(-500.5, 278.9), (-500, 277.6), (-498.5, 278), (-491, 280),
                (-490, 282), (-484, 281.5), (-507, 269)],
    'pinepath': [(36.5, -52), (36, -55), (31.5, -49.5), (29, -51),
                 (30, -52.5), (36, -57), (37, -65), (32, -65),
                 (27, -59), (22.5, -54), (20, -52), (31, -40), (42, -54)],
    'mosspine': [(280, -546), (277, -544), (285, -543),
                 (281, -536), (276, -533), (287, -555)],
    'lowpass': [(-413, -311), (-407, -307), (-407, -305),
                (-421, -309), (-411, -301), (-409, -299),
                (-404, -296), (-400, -312)]}
# Keep the broad beds first so their random layouts stay stable.
_SEED = 570
_BEDS = 434
# Pixel boxes on the game's 512 pixel leaf sheet.
_FROND = (82, 258, 128, 384)
_HEART = (66, 128, 127, 192)


def _hash(x, z, seed):
    value = np.sin(x * 127.1 + z * 311.7 + seed * 74.7) * 43758.5453
    return value - np.floor(value)


def noise(x, z, seed):
    """Smooth value noise with one lattice cell per unit."""
    i, j = np.floor(x), np.floor(z)
    f, g = x - i, z - j
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)
    top = _hash(i, j, seed) * (1 - f) + _hash(i + 1, j, seed) * f
    low = _hash(i, j + 1, seed) * (1 - f) + _hash(i + 1, j + 1, seed) * f
    return top * (1 - g) + low * g


def _ease(value, low, high):
    value = np.clip((value - low) / (high - low), 0, 1)
    return value * value * (3 - 2 * value)


def trail(x, z):
    """Return 1 on a trail's center line and 0 off it."""
    bend = noise(x / 7, z / 7, 5) - .5
    value = noise(x / 23 + .22 * bend, z / 23, _SEED) - .5
    step = .05
    dx = noise((x + step) / 23 + .22 * bend, z / 23, _SEED) - .5 - value
    dz = noise(x / 23 + .22 * bend, (z + step) / 23, _SEED) - .5 - value
    # Dividing by the slope keeps the width even along the line.
    away = abs(value) / np.maximum(np.hypot(dx, dz) / step, .012)
    return 1 - _ease(away, .5, 2.3)


def bed(x, z):
    """Return how far a point lies inside a broad plant bed."""
    broad = .72 * noise(x / 8.5, z / 8.5, _BEDS) + .28 * noise(x / 3, z / 3, 47)
    return _ease(broad, .47, .62) * (1 - trail(x, z))


def _parts(model, textures):
    """List the sheet, flags and triangle corners of each submesh."""
    result = []
    for sub in model['subs'] if model else ():
        sheet = textures.get(sub['tex_key'])
        if sheet and sub['tris']:
            points = np.array([v[0] for v in sub['verts']], dtype=float)
            corners = np.asarray(sub['tris']).reshape(-1, 3)
            result.append((sheet[0], sub['flags'], points[corners]))
    return result


class Terrain:
    """The ground near one area, with a map of what stands on it."""

    def __init__(self, source, center, radius, *, mix_ferns=False):
        objects, models, textures, _ = source
        self.center = np.array(center)
        ground, props = [], []
        crowns = set()
        parts = {}
        for item in objects:
            world = np.array(item['world'], dtype=float).reshape(4, 4)
            name = item['name']
            # Short native fronds can overlap. Keep their crowns clear.
            if mix_ferns and name == '_jag_w14_h':
                crowns.add(tuple(np.floor(world[3, [0, 2]] * 2).astype(int)))
                continue
            if name not in parts:
                parts[name] = _parts(models.get(name), textures)
            for sheet, flags, rows in parts[name]:
                rows = rows @ world[:3, :3] + world[3, :3]
                flat = rows[..., [0, 2]]
                near = ((flat.min(1) < self.center + radius).all(1) &
                        (flat.max(1) > self.center - radius).all(1))
                is_ground = sheet == GROUND and not flags
                (ground if is_ground else props).append(rows[near])
        self.rows = np.concatenate(ground)
        a, b, c = np.moveaxis(self.rows, 1, 0)
        cross = np.cross(b - a, c - a)
        size = np.linalg.norm(cross, axis=1)
        self.rows = self.rows[size > 1e-6]
        self.up = abs(cross[:, 1])[size > 1e-6] / size[size > 1e-6]
        self.low = self.rows[..., [0, 2]].min(1)
        self.high = self.rows[..., [0, 2]].max(1)
        self.blocked = crowns
        if props:
            self.blocked.update(self._occupy(np.concatenate(props)))

    def height(self, x, z):
        """Return the highest ground and its steepness. Y points down."""
        x, z = np.ravel(x), np.ravel(z)
        best = np.full(len(x), np.inf)
        level = np.zeros(len(x))
        use = ((self.low <= [x.max(), z.max()]).all(1) &
               (self.high >= [x.min(), z.min()]).all(1))
        for (a, b, c), up, low, high in zip(
                self.rows[use], self.up[use], self.low[use], self.high[use]):
            near = np.flatnonzero((x >= low[0]) & (x <= high[0]) &
                                  (z >= low[1]) & (z <= high[1]))
            b, c = b - a, c - a
            det = b[0] * c[2] - b[2] * c[0]
            if not near.size or abs(det) < 1e-6:
                continue
            dx, dz = x[near] - a[0], z[near] - a[2]
            u = (dx * c[2] - dz * c[0]) / det
            v = (dz * b[0] - dx * b[2]) / det
            inside = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5)
            y = a[1] + u * b[1] + v * c[1]
            top = inside & (y < best[near])
            best[near[top]] = y[top]
            level[near[top]] = up
        return best, level

    def _occupy(self, rows):
        """Mark half-unit cells where a trunk, rock or log meets the soil."""
        steps = np.linspace(0, 1, 7)
        weights = np.array([(1 - u - v, u, v) for u in steps for v in steps
                            if u + v <= 1 + 1e-9])
        points = np.einsum('wk,tkc->twc', weights, rows).reshape(-1, 3)
        y, _ = self.height(points[:, 0], points[:, 2])
        points = points[(y - points[:, 1] > .08) & (y - points[:, 1] < 1.1)]
        return {tuple(cell) for cell in
                np.floor(points[:, [0, 2]] * 2).astype(int)}

    def clear(self, x, z, reach=1):
        """Check that nothing stands within reach half-unit cells."""
        i, j = math.floor(x * 2), math.floor(z * 2)
        return not any((i + a, j + b) in self.blocked
                       for a in range(-reach, reach + 1)
                       for b in range(-reach, reach + 1))


def _grid_faces(rows, cols):
    i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    return np.concatenate([np.stack([i, i + 1, i + cols], 1),
                           np.stack([i + 1, i + cols + 1, i + cols], 1)])


class _Mesh:
    """Collect leaves that share one sheet."""

    def __init__(self):
        self.verts, self.tris = [], []

    def add(self, points, normals, u, v, soil=None):
        """Add a grid. Leave out triangles wholly under the soil heights."""
        faces = _grid_faces(*points.shape[:2])
        if soil is not None:
            above = points[..., 1].ravel() < np.ravel(soil)
            faces = faces[above[faces].any(1)]
        used, faces = np.unique(faces, return_inverse=True)
        base = len(self.verts)
        for p, n, a, b in zip(points.reshape(-1, 3)[used],
                              normals.reshape(-1, 3)[used],
                              np.ravel(u)[used], np.ravel(v)[used]):
            self.verts.append((p.tolist(), n.tolist(), (.5, .5, .5, 1.),
                               (float(a), float(b))))
        self.tris.extend((faces.reshape(-1, 3) + base).tolist())


def _leaf(root, angle, length, width, rise, droop, box):
    """Curve one leaf out of its root. The sheet's stem end is at the root."""
    t = np.linspace(0, 1, 4)
    out = length * (t * math.cos(rise) + .12 * t * t)
    up = length * (t * math.sin(rise) - droop * t * t)
    side = np.array([-math.sin(angle), 0, math.cos(angle)])
    ahead = np.array([math.cos(angle), 0, math.sin(angle)])
    spine = root + out[:, None] * ahead - up[:, None] * np.array([0, 1, 0])
    # One curved strip follows the average height of a folded frond.
    across = np.array([-.5, .5])
    spine[:, 1] += .05 * width
    points = spine[:, None] + across[None, :, None] * width * side
    normal = -np.array([0, 1, 0]) + .25 * ahead * t[:, None]
    normals = normal[:, None] + .3 * across[None, :, None] * side
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    left, top, right, bottom = box
    u = np.broadcast_to(left + (right - left) * (across + .5), (4, 2))
    v = np.broadcast_to((bottom + (top - bottom) * t)[:, None], (4, 2))
    return points, normals, u, v


def _plant(mesh, ground, root, scale, rng, sparse=False):
    count = rng.integers(5, 7) if sparse else rng.integers(6, 9)
    start = rng.uniform(0, math.tau)
    for i in range(count):
        angle = start + math.tau * (i + rng.uniform(-.3, .3)) / count
        size = scale * rng.uniform(.75, 1.15)
        if sparse:
            # Alternate spreading leaves with upright ones in the tall grass.
            rise = rng.uniform(.75, .95) + .31 * (i % 2)
            size *= 1.1
            width = .32 * size
        else:
            rise = rng.uniform(.75, 1.15)
            width = .37 * size
        droop = rng.uniform(.45, .7)
        leaf = _leaf(root, angle, size, width, rise, droop, (0, 0, .5, 1))
        soil, _ = ground.height(leaf[0][..., 0], leaf[0][..., 2])
        mesh.add(*leaf, soil)


def _groups(ground, rng, radius, clumps):
    """Use the chosen gaps on narrow shelves and scatter in broad beds."""
    if clumps:
        for x, z in clumps:
            yield x, z, rng.integers(4, 8)
        return
    pitch = 3.1
    count = int(radius / pitch)
    for i in range(-count, count + 1):
        for j in range(-count, count + 1):
            x, z = ground.center + (np.array([i, j]) +
                                    rng.uniform(-.5, .5, 2)) * pitch
            members = rng.integers(3, 7)
            # Ferns also gather in the shelter of trunks and logs.
            shelter = 0 if ground.clear(x, z, 4) else .4
            if (math.dist((x, z), ground.center) > radius or
                    bed(x, z) + shelter < .5):
                continue
            yield x, z, members


def _grow(mesh, ground, rng, radius, clumps=()):
    """Plant fern groups, tallest in the middle of each bed."""
    total = 0
    for x, z, members in _groups(ground, rng, radius, clumps):
        for k in range(members):
            away = .5 * math.sqrt(k) * rng.uniform(.8, 1.3)
            angle = 2.4 * k + rng.uniform(-.5, .5)
            px, pz = x + away * math.cos(angle), z + away * math.sin(angle)
            y, level = ground.height([px], [pz])
            if (not np.isfinite(y[0]) or level[0] < .8 or
                    trail(px, pz) > .15 or not ground.clear(px, pz)):
                continue
            scale = rng.uniform(.75, 1.1) * (1.05 - .17 * away)
            # Bury the crown so no leaf base shows on a slope.
            _plant(mesh, ground, np.array([px, y[0] + .05, pz]),
                   scale, rng, bool(clumps))
            total += 1
    return total


def _alpha(cover):
    """The world pass multiplies alpha by four before its cutoff."""
    return np.clip((cover - .5) * 1.4 + .11, 0, 1) * 255


def _cut(leaves, box, size):
    """Enlarge one leaf and give it a clean outline."""
    item = leaves.crop(box)
    alpha = item.getchannel('A').point(lambda n: 255 if n > 60 else 0)
    solid = Image.new('RGB', item.size)
    solid.paste(item.convert('RGB'), mask=alpha)
    # Bleed leaf color outward so the cut edge has no dark rim.
    weight = np.asarray(alpha.filter(ImageFilter.GaussianBlur(4)), float)
    blur = np.asarray(solid.filter(ImageFilter.GaussianBlur(4)), float)
    fill = blur / np.maximum(weight[..., None] / 255, .02)
    inside = np.asarray(alpha, float)[..., None] / 255
    color = np.asarray(solid, float) * inside + fill * (1 - inside)
    color = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8))
    color = color.resize(size, Image.Resampling.LANCZOS)
    shape = alpha.resize(size, Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(size[0] / item.size[0] * .45))
    return np.asarray(color, float), np.asarray(shape, float) / 255


def leaf_sheet(leaves):
    """Put the frond on the left and the heart leaf at the top right."""
    result = np.zeros((1024, 1024, 4))
    for box, (x, y, w, h), goal in (
            (_FROND, (0, 0, 512, 1024), (114, 142, 62)),
            (_HEART, (512, 0, 512, 512), (116, 146, 66))):
        color, shape = _cut(leaves, box, (w, h))
        mean = color[shape > .5].mean(0)
        color = np.array(goal) * (color / mean)**1.25
        # Light tips over a softer crown give depth without dark gaps.
        color *= np.linspace(1.10, .82, h)[:, None, None]
        result[y:y + h, x:x + w, :3] = color
        result[y:y + h, x:x + w, 3] = _alpha(_ease(shape, .3, .7))
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def grass(image):
    """Thin the trails and vary the grass in the broad beds."""
    data = np.array(image)
    half = data.shape[0] / 2
    for x, z in AREAS.values():
        left, top = (int(half + 2 * (n - RADIUS)) for n in (x, z))
        size = int(4 * RADIUS)
        part = data[top:top + size, left:left + size, 3]
        rows, cols = np.mgrid[top:top + size, left:left + size]
        px, pz = (cols + .5 - half) / 2, (rows + .5 - half) / 2
        inside = 1 - _ease(np.hypot(px - x, pz - z), RADIUS - 8, RADIUS)
        clump = .9 + .3 * noise(px / 5, pz / 5, 61)
        goal = part * clump * (1 - .35 * trail(px, pz))
        part[:] = np.clip(part + (goal - part) * inside, 0, 255)
    return Image.fromarray(data)


def _png(image):
    return pbr_model_export.encode_png_rgba(*image.size,
                                            image.convert('RGBA').tobytes())


def build(source):
    """Return one plant mesh for each area."""
    _, _, textures, _ = source
    leaves = next(v for v in textures.values() if v and v[0] == LEAVES)
    leaves = Image.frombytes('RGBA', leaves[1:3], bytes(leaves[3]))
    sheet = _png(leaf_sheet(leaves))
    result = []
    for index, name in enumerate([*AREAS, *CLUMPS]):
        clumps = CLUMPS.get(name, ())
        center = np.mean(clumps, axis=0) if clumps else AREAS[name]
        rng = np.random.default_rng(_SEED + index)
        ground = Terrain(source, center, RADIUS + 4, mix_ferns=bool(clumps))
        mesh = _Mesh()
        total = _grow(mesh, ground, rng, RADIUS - 3, clumps)
        result.append({'verts': mesh.verts, 'tris': mesh.tris,
                       'mat_key': 'plants', 'mat_name': 'plants',
                       'node_name': name, 'albedo_png': sheet,
                       'metallic': 0., 'roughness': .95,
                       'alpha_test': True, 'double_sided': True})
        print(f'{name}: {len(mesh.tris)} triangles, {total} plants')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--terrain', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dat = geometry.zone.resolve_zone_dat(args.game, ZONE)
    if not dat:
        parser.error(f'Cannot resolve zone {ZONE}')
    base = args.terrain / f'zones/{ZONE}'
    config = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    with Image.open(base / 'marsh.png') as image:
        cover = grass(image.convert('RGBA'))
    prims = build(zone.load_zone_dat(dat))
    folder = args.out / f'zones/{ZONE}'
    folder.mkdir(parents=True)
    # One file lets the areas share their leaf sheet.
    zone.write_zone_glb(folder / 'beds.glb', prims, 'ffxi')
    config['meshes'] = [{'file': 'beds.glb', 'space': 'ffxi'}]
    cover.save(folder / 'marsh.png')
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    (args.out / 'pack.json').write_text(json.dumps(
        {'name': 'Jugner plant beds', 'version': 1, 'priority': 216},
        indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
