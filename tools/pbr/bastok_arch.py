"""Add folded hems, timber cleats and capstones to Bastok Markets.

Run with --game GAME --out NEW and the HD packs in FFXI_PBR_PACKS.
Prepend NEW to that list. The zone mesh leaves the source draws in place.
"""

import argparse
import json
import math
import os
import pathlib
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import pbr_model_export  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

ZONE = 235
_DOWN = np.array([0., 1., 0.])
_STONE = 0xa78de73ab26b3b36
_CLOTH = 0xe9659e1f3361489d
_WOOD = 0xbed05762455b12cc

# The stair walls meet at the boundary of two terrain tiles.
_WALLS = {
    'cntd_x08z08_p1': (0x3293765d54b10290, -4.98),
    'cntd_x08z08': (0x5153f32e7c157868, -4.98),
    'cntd_x08z07': (0xc95c80e5a9e9c2ea, -4.98),
    'cntd_x05z07': (0x850b5e10fcf13905, 1.02),
    'cntd_x06z07': (0xcf091f08d8818988, 1.02),
    'ad_brig': (0xb9282d7f595f4d8a, -10.984),
}
# The market placement names the middle level of detail. Its close mesh
# carries the seams along both sides and the free edge.
_ROOFS = {
    'shp_cen_sun2_m': ('shp_cen_sun2_h', 0xc4ea977e2dc3f7a2, -15.8),
    'shop_sun1': ('shop_sun1', 0x1db7f3c028282801, -19.8),
}
_CRATES = {
    'ko_box2': (0xc28daed1740a112a, _WOOD, (868, 869)),
    'cube': (0x7786d6bf81be0706, 0x8e29d869093cf0f9, range(859, 866)),
}


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Mesh:
    """Build solids in local coordinates and place them in one zone mesh."""

    def __init__(self):
        self.verts = []
        self.tris = []

    def face(self, points, uv, reverse, shade=1.):
        """The game takes clockwise faces with outward normals."""
        a, b, c = points[:3]
        normal = _unit(np.cross(b - a, c - a))
        if not reverse:
            normal = -normal
        base = len(self.verts)
        color = (shade, shade, shade, 1.)
        self.verts.extend((p, normal, color, tex) for p, tex in zip(points, uv))
        for i in range(2, len(points)):
            pair = (base + i, base + i - 1)
            self.tris.append((base, *(pair if reverse else pair[::-1])))

    def loft(self, rings, u, v, shade=1., *, cap_uv=None):
        """Close both ends with a texture patch or the last edge color."""
        for i, (left, right) in enumerate(zip(rings, rings[1:])):
            for j in range(len(left)):
                quad = [left[j - 1], right[j - 1], right[j], left[j]]
                uv = [(u[i], v[j - 1]), (u[i + 1], v[j - 1]),
                      (u[i + 1], v[j]), (u[i], v[j])]
                self.face(quad, uv, True, shade)
        for end in (0, -1):
            uv = cap_uv if cap_uv is not None else [(u[end], t) for t in v]
            self.face(rings[end], uv, end == 0, shade)

    def place(self, item, start):
        """Use the client rotation. The cached bridge matrix omits it."""
        if tuple(item['scale']) != (1., 1., 1.):
            raise ValueError('Unexpected placement scale')
        matrix = zone.make_trs_row(*item['pos'], *item['rot'], *item['scale'])
        rotation = np.array(matrix).reshape(4, 4)[:3, :3]
        for i in range(start, len(self.verts)):
            p, n, color, uv = self.verts[i]
            self.verts[i] = (p @ rotation + item['pos'], n @ rotation,
                             color, uv)

    def primitive(self, name, image, divisor=2):
        """Embed a local crop without publishing a material override."""
        # Zone props sample a single mip level. Filter the fine weave
        # before packing. The wall sheet stores unrelated data in alpha.
        size = tuple(max(1, dim // divisor) for dim in image.size)
        image = image.convert('RGB').resize(size, Image.Resampling.LANCZOS)
        png = pbr_model_export.encode_png_rgba(
            *size, image.convert('RGBA').tobytes())
        return dict(verts=self.verts, tris=self.tris, mat_name=name,
                    mat_key=name, node_name=name, metallic=0., roughness=.96,
                    albedo_png=png)


def _miters(points):
    """Give adjacent lengths one shared cut at the corner."""
    side = _unit(np.cross(np.diff(points, axis=0), _DOWN))
    mid = .5 * (side[1:] + side[:-1])
    return np.vstack((side[0], mid / (mid * mid).sum(1)[:, None], side[-1]))


def coping(mesh, points):
    """Bed the capstones below the ridge and bevel the exposed joints."""
    sides = _miters(points)
    profile = np.array([(-.193, -.092), (.193, -.092), (.228, -.067),
                        (.233, .034), (.195, .07), (-.195, .07),
                        (-.233, .034), (-.228, -.067)])
    v = np.array([.07, .116, .12, .137, .14, .049, .052, .066]) * 8 - .25
    start = 0.
    for i, (a, b) in enumerate(zip(points, points[1:])):
        length = np.linalg.norm(b - a)
        count = max(1, round(length / 1.25))
        axis = _unit(b - a)
        across = _unit(np.cross(axis, _DOWN))
        for j in range(count):
            ends = np.array([j, j + 1]) / count
            cut = np.array([sides[i] if j == 0 else across,
                            sides[i + 1] if j + 1 == count else across])
            centers = a + ends[:, None] * (b - a)
            sign = np.array([1., -1.])[:, None]
            edge = centers + sign * .003 * axis
            shoulder = centers + sign * .021 * axis
            section = cut[:, None] * profile[:, :1] + _DOWN * profile[:, 1:]
            rings = [edge[0] + section[0] * .93, shoulder[0] + section[0],
                     shoulder[1] + section[1], edge[1] + section[1] * .93]
            u, w = start + length * ends
            mesh.loft(rings, np.array([u, u + .018, w - .018, w]) / 16, v)
        start += length


def ridges(rows, name, level):
    """Trace connected crown edges. Gaps in the stone stay open."""
    points, ids = np.unique(rows[..., :3].reshape(-1, 3), axis=0,
                            return_inverse=True)
    crown = abs(points[:, 1] - level) < .002
    if name == 'cntd_x08z08':
        # Four small bridges rise above the level walls.
        crown |= (np.isin(abs(points[:, 0]).round(2), (8.42, 15.58)) &
                  np.isin(points[:, 1].round(3), (-5.306, -5.216)))
    graph = {}
    for tri in ids.reshape(-1, 3):
        edge = tri[crown[tri]]
        if len(edge) == 2:
            a, b = edge
            graph.setdefault(a, set()).add(b)
            graph.setdefault(b, set()).add(a)
    while graph:
        i = min(k for k, links in graph.items() if len(links) == 1)
        path = [i]
        while graph[i]:
            j, = graph.pop(i)
            graph[j].remove(i)
            path.append(j)
            i = j
        del graph[i]
        # Keep the fountain end and the transparent parapet clear.
        if name == 'ad_brig' and (points[path, 2].max() > -12 or
                                  points[path, 0].max() < 0):
            continue
        yield points[path]
    if name in ('cntd_x05z07', 'cntd_x06z07'):
        top = rows[abs(rows[..., 8] - .09375) < .0002, :3]
        ramp = np.unique(top[abs(abs(top[:, 0]) - 16.42) < .002], axis=0)
        yield ramp[ramp[:, 2].argsort()]


def hem(mesh, points):
    """Hang the border from each original edge and turn the bottom under."""
    sides = _miters(points)
    path = []
    u = []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        steps = max(6, round(np.linalg.norm(b - a) * 6))
        for j in range(1 if i else 0, steps + 1):
            t = j / steps
            p = a + t * (b - a)
            side = sides[i] * (1 - t) + sides[i + 1] * t
            arc = math.sin(math.pi * t)
            wave = math.sin(math.pi * t * 4)
            drop = .145 + .13 * arc + .012 * wave
            curl = .037 * wave - .025 * arc
            section = [(-.029, -.017), (.029, -.017),
                       (curl + .021, drop - .021), (curl + .01, drop),
                       (curl - .011, drop), (curl - .021, drop - .021)]
            path.append([p + side * x + _DOWN * y for x, y in section])
            u.append(.52 + .39 * (t if i % 2 == 0 else 1 - t))
    mesh.loft(path, u, [.725, .725, .891, .923, .923, .891], .755)


def _border(points, limit):
    front = points[points[:, 2] < limit]
    side = points[(points[:, 2] >= limit) &
                  (abs(points[:, 0]) > abs(points[:, 0]).max() - .01)]
    left = side[side[:, 0] < 0]
    right = side[side[:, 0] > 0]
    return np.vstack((left[left[:, 2].argsort()[::-1]], front,
                      right[right[:, 2].argsort()]))


def _plank(mesh, center, along, width, normal):
    rect = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    edge = rect[:, :1] * along + rect[:, 1:] * width
    inset = edge - .008 * (rect[:, :1] * _unit(along) +
                           rect[:, 1:] * _unit(width))
    back = center + edge - normal * .009
    mid = center + edge + normal * .023
    top = center + inset + normal * .031
    uv = np.array([[.016, .012], [.984, .012], [.984, .15], [.016, .15]])
    flip = np.cross(along, width) @ normal > 0
    shade = .52
    mesh.face(top, uv, flip, shade)
    mesh.face(back, uv, not flip, shade)
    for a, b in ((back, mid), (mid, top)):
        for i in range(4):
            mesh.face([a[i - 1], a[i], b[i], b[i - 1]],
                      uv[[i - 1, i, i, i - 1]], flip, shade)


def cleats(mesh, points):
    """Seat the battens in the crate faces, clear of the lid and base."""
    low, high = points.min(0), points.max(0)
    size = (high - low) / 2
    for n in (0, 2):
        for sign in (-1, 1):
            normal = np.eye(3)[n] * sign
            tangent = np.cross(normal, _DOWN)
            center = (low + high) / 2 + normal * size[n]
            span = size[2 - n]
            for side in (-1, 1):
                _plank(mesh, center + tangent * (span - .085) * side,
                       _DOWN * (size[1] - .014), tangent * .047, normal)
                _plank(mesh, center + _DOWN * (size[1] - .056) * side,
                       tangent * (span - .134), _DOWN * .039, normal)


def _source(models, textures, name, key, sheet):
    for sub in models[name]['subs']:
        if (sub['mesh_hash'] == key and not sub['flags'] and
                textures[sub['tex_key']][0] == sheet):
            return geometry.triangles(sub)
    raise ValueError(f'Missing reviewed mesh for {name}')


def _albedo(packs, key, box):
    for pack in packs:
        path = pack / 'materials' / f'{key}_albedo.dds'
        if path.is_file():
            with Image.open(path) as image:
                pixels = tuple(round(f * dim) for f, dim in
                               zip(box, image.size * 2))
                return image.crop(pixels).convert('RGBA')
    raise ValueError(f'Missing HD albedo for {key}')


def build(source, packs):
    """Use only reviewed placements and the matching HD texture sheets."""
    objects, models, textures, _ = source
    stone, cloth, wood = Mesh(), Mesh(), Mesh()
    for obj in objects:
        name = obj['name']
        if name in _WALLS:
            key, level = _WALLS[name]
            rows = _source(models, textures, name, key, _STONE)
            start = len(stone.verts)
            for path in ridges(rows, name, level):
                coping(stone, path)
            stone.place(obj, start)
        elif name in _ROOFS:
            model, key, limit = _ROOFS[name]
            rows = _source(models, textures, model, key, _CLOTH)
            points = np.unique(rows[..., :3].reshape(-1, 3), axis=0)
            start = len(cloth.verts)
            hem(cloth, _border(points, limit))
            cloth.place(obj, start)
        elif name in _CRATES:
            key, sheet, placements = _CRATES[name]
            if obj['index'] in placements:
                rows = _source(models, textures, name, key, sheet)
                start = len(wood.verts)
                cleats(wood, rows[..., :3].reshape(-1, 3))
                wood.place(obj, start)
    limestone = _albedo(packs, 'a78de73ab26b3b36-3293765d54b10290',
                        (0, 1 / 32, 1, 5 / 32))
    boards = _albedo(packs, 'bed05762455b12cc-c28daed1740a112a',
                     (.5, 7 / 16, .75, .75))
    fabric = _albedo(packs, 'e9659e1f3361489d', (0, 0, 1, 1))
    fabric = fabric.transpose(Image.Transpose.TRANSPOSE)
    return [stone.primitive('coping', limestone),
            wood.primitive('cleats', boards),
            cloth.primitive('cloth', fabric, divisor=4)]


def write_pack(out, prims):
    """Write a mesh-only pack. Fountain water loads independently."""
    if not prims or any(not p['tris'] for p in prims):
        raise ValueError('Incomplete Bastok trim')
    out.mkdir(parents=True)
    folder = out / 'zones' / str(ZONE)
    folder.mkdir(parents=True)
    zone.write_zone_glb(folder / 'market.glb', prims, 'ffxi')
    config = {'meshes': [{'file': 'market.glb', 'space': 'ffxi'}]}
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    (out / 'pack.json').write_text(json.dumps(
        {'name': 'Bastok Markets trim', 'version': 1, 'priority': 217},
        indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output directory')
    dat = zone.resolve_zone_dat(args.game, ZONE)
    if not dat:
        parser.error(f'Cannot resolve zone {ZONE}')
    packs = [pathlib.Path(p) for p in os.getenv('FFXI_PBR_PACKS', '').split(
        os.pathsep) if p]
    prims = build(zone.load_zone_dat(dat), packs)
    write_pack(args.out, prims)
    for prim in prims:
        print(f"{prim['mat_name']} {len(prim['tris'])} triangles")


if __name__ == '__main__':
    main()
