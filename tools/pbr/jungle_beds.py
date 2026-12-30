"""Grow low ferns on Yuhtunga's banks without changing the ground.

Run with --game GAME --terrain PACK --out NEW. The terrain pack supplies
zone 123's grass map and settings.
"""

import argparse
import json
import math
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import forest_beds as beds  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

ZONE = 123
_SOIL = ('yuka', 'kusa')
# Each route has a trail center line and groups of crowns (x, z, radius).
_ROUTES = {
    'jungle': (
        [(-528, 156), (-525.3, 161), (-524, 165), (-520, 172)],
        [(-522.8, 158.4, 1.6), (-521, 159.8, 1.4), (-518, 164, 1.9),
         (-527.5, 162.8, 1.8), (-529.4, 165.8, 1.4), (-526, 169, 1.6),
         (-525, 174, 1.8), (-517, 172, 1.8), (-521.5, 163.3, 1.7),
         (-523.5, 158.5, 1.1), (-529.5, 171, 1.6)]),
    'fernbank': (
        [(24, 239), (23.6, 244), (21.5, 250), (19, 256), (18, 264)],
        [(26.7, 243.6, 1.6), (27.8, 247, 2.1), (30.1, 250, 2.3),
         (33, 252.8, 2.3), (29.8, 253.4, 1.6),
         (24.6, 252.9, 1.8), (22.4, 254, 1.6), (20.1, 246, 1.3),
         (18.5, 245, 1.8), (14.2, 251, 1.9), (24, 261, 2.5),
         (16.3, 248.7, 1.7), (27.9, 244.4, 1.6), (26.7, 251, 1.3),
         (32.2, 249.6, 1.6), (28, 249, 1.1)]),
    'rootbend': (
        [(-500, 199), (-500.4, 205), (-501, 211), (-501, 224)],
        [(-497, 203, 1.6), (-496.5, 206, 1.4), (-493.3, 209.5, 1.9),
         (-503.5, 206.3, 1.7), (-507, 207, 2.5), (-505, 215, 2.3),
         (-497, 217, 2.3), (-491, 219, 2.7), (-505, 223, 2.1),
         (-497.1, 202.4, 1.2), (-503.6, 209.2, 1.2),
         (-506.6, 205.4, 1.2), (-490, 215, 1.8)]),
    'fronds': (
        [(9, 122), (13, 121), (20, 119), (26, 119)],
        [(12.8, 127.9, 1.05), (15.1, 127.5, 1.7), (17.7, 129, 1.8),
         (15.6, 124.7, 1.4), (18.6, 123.2, 1.3), (21.2, 123.5, 1.9),
         (13.4, 125.0, 1.1), (15, 123.4, .9)]),
}

# The fern, split leaf and palm use separate strips of one atlas.
_STRIPS = (0, 512, 768, 1024)
_LEAVES = (
    ('yu_w17c', (0, 128, 96, 256), (113, 144, 64), .55),
    ('yu_w17c', (0, 0, 48, 128), (93, 126, 58), .34),
    ('yu_w02c', (0, 64, 43, 256), (106, 126, 61), .29),
)


def leaf_sheet(textures):
    """Keep the veins and silhouettes from the local leaf sheets."""
    result = np.zeros((512, _STRIPS[-1], 4))
    for index, (name, box, target, _) in enumerate(_LEAVES):
        _, width, height, raw = textures['model', name]
        source = Image.frombytes('RGBA', (width, height), bytes(raw))
        left, right = _STRIPS[index:index + 2]
        width = right - left
        # pylint: disable-next=protected-access
        color, shape = beds._cut(source, box, (width, 512))
        color = target * (color / color[shape > .5].mean(0))**.96
        color *= np.linspace(1.12, .60, 512)[:, None, None]
        result[:, left:left + width, :3] = color
        # pylint: disable-next=protected-access
        result[:, left:left + width, 3] = beds._alpha(shape)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


class Bank(beds.Terrain):
    """Check entire blades against roots that lean over the ground."""

    def _occupy(self, rows):
        self.bounds = rows.min(1), rows.max(1)
        self.corners = rows[:, 0]
        self.normals = np.cross(rows[:, 1] - self.corners,
                                rows[:, 2] - self.corners)
        return super()._occupy(rows)

    def crosses_prop(self, points):
        """Reject a blade if it spans a nearby triangle's plane."""
        low, high = self.bounds
        near = ((low <= points.max(0)).all(1) &
                (high >= points.min(0)).all(1))
        if not near.any():
            return False
        offsets = points - self.corners[near, None]
        sides = np.einsum('ijk,ik->ij', offsets, self.normals[near])
        return ((sides.min(1) < 0) & (sides.max(1) > 0)).any()


def terrain(source, groups):
    """Use the visible floor for height and reserve space around props."""
    objects, models, textures, _ = source
    centers = np.array(groups)[:, :2]
    center = (centers.min(0) + centers.max(0)) / 2
    radius = np.max(abs(centers - center)) + 5
    # Jugner's sampler uses a single ground tag. Only its local lookup
    # needs the alias. The two game materials never enter the output pack.
    tags = {key: (beds.GROUND,) if key[1] in _SOIL else value
            for key, value in textures.items()}
    # Some precomputed trunk matrices omit the rotation used by the client.
    nearby = []
    for obj in objects:
        if math.dist(obj['pos'][::2], center) < radius + 40:
            world = zone.make_trs_row(*obj['pos'], *obj['rot'], *obj['scale'])
            nearby.append(dict(obj, world=world))
    # The terrain's blended overlays share the opaque floor's triangles.
    solid = {name: {'subs': [sub for sub in model['subs']
                             if not sub['flags'] & 0x8000]}
             for name, model in models.items()}
    ground = Bank((nearby, solid, tags, None), center, radius)
    # Some cutouts have placements but no decoded triangles.
    for obj in nearby:
        if obj['name'] not in models:
            x, y, z = obj['world'][12:15]
            soil, _ = ground.height([x], [z])
            if abs(y - soil[0]) < 1:
                # The wide buttress extends beyond its placement cell.
                reach = 2 if obj['name'] == 'yu_w19_h' else 0
                cells = range(-reach, reach + 1)
                ground.blocked.update(
                    (math.floor(2 * x) + i, math.floor(2 * z) + j)
                    for i in cells for j in cells)
    return ground


def trail_distance(point, trail):
    """Measure distance to the nearest segment, including its ends."""
    starts = np.asarray(trail[:-1])
    delta = np.diff(trail, axis=0)
    offset = point - starts
    along = (offset * delta).sum(1) / (delta * delta).sum(1)
    away = offset - delta * np.clip(along[:, None], 0, 1)
    return np.linalg.norm(away, axis=1).min()


def root_at(ground, point, size):
    """Reject ledges and bury the stem below the entire crown."""
    x, z = point
    if not ground.clear(x, z):
        return None
    ring = size * np.array([0, .33, -.33, 0, 0])
    soil, level = ground.height(x + ring, z + np.roll(ring, 2))
    if level.min() < .83 or max(abs(soil - soil[0])) > .22 * size:
        return None
    return np.array([x, soil[0] + .07 * size, z])


def blade(root, angle, length, spread, kind, twist):
    """Curve a folded blade from a narrow stem to a hanging tip."""
    t = np.linspace(0., 1., 4)[:, None]
    side = np.array([-.5, 0., .5])
    ahead = np.array([math.cos(angle), 0., math.sin(angle)])
    across = np.array([-math.sin(angle), 0., math.cos(angle)])
    up = np.array([0., -1., 0.])
    reach = length * (.24 * t + spread * t**2)
    rise = length * (t - (.08 + spread) * t**2)
    spine = root + reach * ahead + rise * up
    width = length * _LEAVES[kind][3] * np.minimum(.13 + 3 * t, 1.)
    # Crop the transparent corners above the last pair of leaflets.
    taper = np.minimum(1., 2.46 - 2 * t)
    width *= taper
    fold = width * (.21 * abs(side) + twist * side * t)
    points = (spine[:, None] + (width * side)[..., None] * across +
              fold[..., None] * up)
    normals = (up + (1.32 * t - .71)[..., None] * ahead -
               (.72 * side + twist * t)[..., None] * across)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    left, right = _STRIPS[kind:kind + 2]
    u = (left + (right - left) * (side * taper + .5)) / _STRIPS[-1]
    return points, normals, u, np.broadcast_to(1 - t, u.shape)


def _plant(mesh, ground, root, size, kind, rng):
    count = rng.integers(7, 10)
    # The upper ridges sit under dense canopy. Give their leaves a
    # paler green than the exposed banks below.
    shade = np.clip(-root[1] / 5., 0., 1.)
    tone = rng.uniform(.37, .54) * (1 + .78 * shade)
    start = rng.uniform(0, math.tau)
    for i in range(count):
        angle = start + i * 2.4 + rng.uniform(-.22, .22)
        length = size * rng.uniform(.78, 1.13)
        spread = .61 - .4 * i / count + rng.uniform(-.055, .055)
        leaf = blade(root, angle, length, spread, kind, rng.uniform(-.3, .3))
        points = leaf[0]
        tint = min(1., tone * rng.uniform(.77, 1.18) * (.82 + .29 * i / count))
        if (ground.crosses_prop(points.reshape(-1, 3)) or
                any(not ground.clear(x, z, 0)
                    for x, _, z in points[1:].reshape(-1, 3))):
            continue
        soil, _ = ground.height(points[..., 0], points[..., 2])
        start_index = len(mesh.verts)
        mesh.add(*leaf, soil)
        for j in range(start_index, len(mesh.verts)):
            p, n, _, uv = mesh.verts[j]
            mesh.verts[j] = p, n, (tint, tint, tint, 1.), uv


def grow(ground, trail, groups, rng):
    """Scatter smaller crowns around each group and leave the trail open."""
    mesh = beds._Mesh()  # pylint: disable=protected-access
    planted = []
    for x, z, radius in groups:
        start = rng.uniform(0, math.tau)
        for i in range(int((radius / .42)**2)):
            away = .42 * math.sqrt(i)
            angle = start + i * 2.4 + rng.uniform(-.13, .13)
            point = np.array([x, z]) + away * np.array(
                [math.cos(angle), math.sin(angle)])
            size = rng.uniform(.9, 1.4) * (1 - .46 * away / radius)
            if (trail_distance(point, trail) < 1.06 + .96 * size or
                    any(math.dist(point, p) < .42 for p in planted)):
                continue
            root = root_at(ground, point, size)
            if root is None:
                continue
            kind = rng.choice(3, p=[.38, .36, .26])
            before = len(mesh.tris)
            _plant(mesh, ground, root, size, kind, rng)
            if len(mesh.tris) > before:
                planted.append(point)
    return mesh, len(planted)


def build(source):
    """Share one cutout atlas across the four banks."""
    # pylint: disable-next=protected-access
    sheet = beds._png(leaf_sheet(source[2]))
    prims = []
    for index, (name, (trail, groups)) in enumerate(_ROUTES.items()):
        ground = terrain(source, groups)
        rng = np.random.default_rng(ZONE + index)
        mesh, count = grow(ground, trail, groups, rng)
        if not count:
            raise ValueError(f'No usable ground at {name}')
        print(f'{name}  {count} plants  {len(mesh.tris)} triangles')
        prims.append({'verts': mesh.verts, 'tris': mesh.tris,
                      'node_name': name, 'mat_name': 'ferns',
                      'mat_key': 'ferns', 'albedo_png': sheet,
                      'metallic': 0., 'roughness': .95,
                      'alpha_test': True, 'double_sided': True})
    return prims


def write_pack(terrain_pack, out, prims):
    """Carry over the zone settings and the original grass map."""
    base = terrain_pack / 'zones' / str(ZONE)
    config = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    if config.get('meshes') or any(base.glob('*.glb')):
        raise ValueError('The terrain pack already contains zone meshes')
    config['meshes'] = [{'file': 'beds.glb', 'space': 'ffxi'}]
    folder = out / 'zones' / str(ZONE)
    folder.mkdir(parents=True)
    zone.write_zone_glb(folder / 'beds.glb', prims, 'ffxi')
    shutil.copyfile(base / 'marsh.png', folder / 'marsh.png')
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    pack = {'name': 'Yuhtunga plant beds', 'version': 1, 'priority': 215}
    (out / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--terrain', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    dat = zone.resolve_zone_dat(args.game, ZONE)
    if not dat:
        parser.error(f'Cannot resolve zone {ZONE}')
    write_pack(args.terrain, args.out, build(zone.load_zone_dat(dat)))


if __name__ == '__main__':
    main()
