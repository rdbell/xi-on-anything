"""Add roots, stones and pond plants to Jugner's fern pack.

Run with --game GAME --beds PACK --out NEW. The zone loader stops at
the first matching pack, so keep the beds and their grass map intact.
"""

import argparse
import dataclasses
import json
import math
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import forest_beds  # pylint: disable=wrong-import-position
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import pbr_model_export  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_BANK = 0x1c97aff45069db20
_STONE = 0xe6f6a31960a894d2


@dataclasses.dataclass(frozen=True)
class Stand:
    """World positions on one patch of ground. Sizes are in game units."""

    center: tuple
    trees: tuple = ()
    stones: tuple = ()
    branches: tuple = ()
    fungi: tuple = ()
    sedge: tuple = ()


# Tree positions select the nearest trunk transforms in the zone.
_STANDS = (
    Stand((321, 185),
          trees=((331, 179), (318, 194), (309, 181), (298, 198)),
          stones=((323, 178, 1.22), (318, 180, .69), (316, 188, 1.32),
                  (319, 191, .65), (327.6, 184.3, .35), (326, 188, .82),
                  (310, 175, 1.5), (331, 180.7, .38)),
          branches=((325, 179, 1.35, 3.6), (320, 186, -.4, 3.7),
                    (330, 188.7, -.89, 2.7)),
          fungi=((329, 179.9, .48), (320, 192, .42), (327, 184, .36))),
    Stand((309, -161),
          trees=((310, -162), (322, -174)),
          stones=((313, -162, .78), (310.7, -158.4, .38),
                  (305.4, -159.3, .47), (302, -162, 1.05)),
          branches=((306, -158.9, .1, 2.8), (314, -163, 1.93, 2.9)),
          fungi=((311.75, -158.34, .48), (308.55, -158.32, .39),
                 (306.7, -158.7, .51), (312.6, -161.3, .44)),
          sedge=((311, -165, 1.1), (306.5, -163, 1.23), (303, -163, .9))),
    Stand((-62, -286),
          trees=((-56, -294), (-67, -295), (-42, -290)),
          stones=((-65, -287, 1.13), (-67, -277, .85), (-58, -290, .82)),
          branches=((-70, -282.4, -.1, 2.6), (-65, -289, 1.42, 3.2)),
          fungi=((-68, -282, .48),)),
    Stand((-370, -238),
          trees=((-362, -232), (-382, -226)),
          stones=((-372.5, -243.4, .98), (-374, -240, .72),
                  (-371, -235.7, .78), (-368.4, -235, .48),
                  (-368, -241.6, .58), (-375, -241.8, .7)),
          branches=((-369, -241.8, 1.18, 3.25), (-368.9, -235.6, 2.8, 2.1)),
          fungi=((-367.9, -240.6, .38), (-368.4, -235, .34)),
          sedge=((-372, -242.7, 1.07), (-373, -239.2, .92),
                 (-369.6, -236.5, .86), (-367.6, -241.9, .72),
                 (-368.2, -234.6, .8))),
    Stand((-500, 282),
          trees=((-487, 283), (-514, 290)),
          stones=((-504, 282, .82), (-502, 281.5, .49),
                  (-497, 282, .9), (-494, 280, .75), (-504, 279.7, .33)),
          branches=((-504, 280.7, -.2, 2.3), (-498, 280, .45, 3.1)),
          fungi=((-503.3, 280, .4), (-498.3, 280.4, .4)),
          sedge=((-502, 284, .95), (-500, 284.8, .75), (-497, 284, 1.2),
                 (-504, 282.6, 1.15), (-495, 283, .82))),
)


def _ground(source, center):
    """Include the unflagged bank faces where grass ends at a pond."""
    objects, models, textures, _ = source
    sheets = {key: (forest_beds.GROUND, *v[1:]) if v and v[0] == _BANK else v
              for key, v in textures.items()}
    return forest_beds.Terrain((objects, models, sheets, None), center, 32)


def _soil(ground, points):
    points = np.asarray(points)
    y, _ = ground.height(points[..., 0], points[..., 1])
    if not np.isfinite(y).all():
        raise ValueError(f'Missing ground near {points.reshape(-1, 2)[0]}')
    return y.reshape(points.shape[:-1])


def _unit(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


class Mesh:
    """Build strips with either smooth or separate face normals."""

    def __init__(self):
        self.verts = []
        self.tris = []

    def strip(self, flat, y, uv, shade, *, faceted=False):
        """Join adjacent rows. The first row lies at the base."""
        rows, cols = y.shape
        xyz = np.stack((flat[..., 0], y, flat[..., 1]), axis=-1)
        xyz = xyz.reshape(-1, 3)
        uv = np.broadcast_to(uv, (rows, cols, 2)).reshape(-1, 2)
        shade = np.broadcast_to(shade, y.shape).ravel()
        i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1))
        faces = (i.ravel()[:, None, None] +
                 [[0, 1, cols], [cols, 1, cols + 1]]).reshape(-1, 3)
        a, b, c = xyz[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        keep = np.linalg.norm(cross, axis=1) > 1e-9
        faces, cross = faces[keep], cross[keep]
        if faceted:
            ids = faces.ravel()
            xyz, uv, shade = xyz[ids], uv[ids], shade[ids]
            faces = np.arange(len(ids)).reshape(-1, 3)
        else:
            used, ids = np.unique(faces, return_inverse=True)
            xyz, uv, shade = xyz[used], uv[used], shade[used]
            faces = ids.reshape(-1, 3)
        normals = np.zeros_like(xyz)
        np.add.at(normals, faces, cross[:, None])
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-9)
        self.tris.extend((faces + len(self.verts)).tolist())
        self.verts.extend((p, n, (s, s, s, 1.), t)
                          for p, n, s, t in zip(xyz, normals, shade, uv))

    def primitive(self, name, sheet):
        """Use the source color alone so facets keep their own highlights."""
        return dict(verts=self.verts, tris=self.tris, mat_key=name,
                    mat_name=name, node_name=name, albedo_png=sheet,
                    metallic=0., roughness=.98, double_sided=True)


def _wood(mesh, ground, spine, widths, rises, rng):
    """Sink both margins of a crooked ridge into the slope."""
    along = np.gradient(spine, axis=0)
    side = along[:, ::-1] * [-1, 1]
    side /= np.linalg.norm(side, axis=1)[:, None]
    across = np.array([1., .62, .04, -.55, -1.])
    offset = widths[:, None] * across
    flat = spine[:, None] + offset[..., None] * side[:, None]
    soil = _soil(ground, flat)
    y = soil - rises[:, None] * [0, .66, 1, .72, 0]
    y[:, [0, -1]] += .09
    ridge = np.column_stack((spine, y[:, 2]))
    distance = np.linalg.norm(np.diff(ridge, axis=0), axis=1)
    v = np.r_[0., np.cumsum(distance)]
    u = rng.uniform(.6, .65) + .093 * across
    uv = np.stack(np.meshgrid(u, .008 + .73 * v / v[-1]), -1)
    mesh.strip(flat, y, uv, [.43, .66, .76, .64, .43])


def _roots(mesh, ground, tree, rng, rotation):
    center, scale = tree
    phase = rotation + rng.uniform(0, math.tau)
    for i in range(7):
        angle = phase + math.tau * (i + rng.uniform(-.22, .22)) / 7
        length = rng.uniform(2.7, 3.7)
        t = np.array([.55, .87, 1.12, 1.44, 1.83, 2.3, length])
        bend = rng.uniform(-.55, .55) * (t / length)**1.3
        spine = center + scale * t[:, None] * _unit(angle + bend)
        width = scale * rng.uniform(.8, 1.2)
        widths = width * np.array([.29, .41, .49, .45, .32, .23, .04])
        heights = scale * rng.uniform(.72, 1.25) * np.array(
            [2.36, 1.68, 1.05, .65, .4, .25, -.07])
        _wood(mesh, ground, spine, widths, heights, rng)
        if i % 2 == 0:
            _twig(mesh, ground, spine[4], angle - .73, 1.5 * scale, rng,
                  fork=True)


def _twig(mesh, ground, start, angle, length, rng, *, fork=False):
    t = np.array([0., .28, .61, .84, 1.])
    bend = rng.uniform(-.2, .2, len(t))
    spine = start + length * t[:, None] * _unit(angle + bend)
    widths = np.array([.17, .14, .11, .075, .025]) * min(length / 2, 1)
    heights = widths * 1.42
    heights[-1] = -.04
    if not fork:
        heights[0] = -.04
    _wood(mesh, ground, spine, widths, heights, rng)
    return spine


def _stone(mesh, ground, center, size, rng):
    """Cut a tilted crown and steep shoulders over a buried skirt."""
    angle = np.linspace(0, math.tau, 8) + rng.uniform(0, math.tau)
    rim = _unit(angle) * rng.uniform(.78, 1.15, (8, 1))
    rim[-1] = rim[0]
    rim *= [1, rng.uniform(.55, .91)]
    top = rng.uniform(-.22, .22, 2)
    flat = np.stack([rim, rim * .94, rim * .64 + top, rim * 0 + top])
    flat = center + size * flat
    h = rng.uniform(.52, .94) * size
    soil = _soil(ground, flat)
    _, level = ground.height(flat[..., 0], flat[..., 1])
    if level.min() < .86 or np.ptp(soil) > .64 * size:
        return
    y = _soil(ground, center) - h * np.array([0., .48, .9, 1.])[:, None]
    y = y + h * (.29 * rim[:, 0] + .13 * rim[:, 1])
    y[0] = np.maximum(soil[0], y[1]) + .28 * size
    y[1] = np.minimum(y[1], soil[1] - .08 * size)
    y[-1] = y[-1].mean()
    # The lower half of the stone sheet has the most moss.
    u = np.linspace(.02, .98, len(rim))
    uv = np.stack(np.meshgrid(u, [.04, .36, .72, .94]), -1)
    shade = np.array([.36, .54, .64, .68])
    mesh.strip(flat[:3], y[:3], uv[:3], shade[:3, None], faceted=True)
    crown = (flat[2:] - center) * .29 / size + [.5, .74]
    mesh.strip(flat[2:], y[2:], crown, shade[2:, None], faceted=True)


def _mushroom(mesh, ground, center, size, rng):
    """A bent stem, pale gills and a flared cap share one profile."""
    ring = _unit(np.linspace(0, math.tau, 10))
    r = np.array([.09, .052, .083, .42, .36, .16, 0.])
    lift = np.array([-.19, .32, .65, .61, .72, .88, 1.])
    lean = rng.uniform(-.19, .19, 2)
    stem = center + size * lift[:, None, None] * lean
    flat = stem + size * r[:, None, None] * ring
    y = _soil(ground, center) - size * lift[:, None]
    y = y + size * r[:, None] * (ring @ lean)
    y[0] = _soil(ground, flat[0]) + .05
    u = np.linspace(.26, .286, len(ring))
    uv = np.stack(np.meshgrid(u, [.97, .92, .88, .86, .84, .8, .77]), -1)
    shade = np.array([.31, .57, .46, .62])
    mesh.strip(flat[:4], y[:4], uv[:4], shade[:, None])
    uv[3:, :, 0] = np.linspace(.171, .246, len(ring)) + rng.choice([0., .58])
    mesh.strip(flat[3:], y[3:], uv[3:], .56)


def _tuft(mesh, ground, center, size, rng):
    """Bend the outer sedge blades further out than the tall inner ones."""
    for i in range(17):
        angle = i * 2.4 + rng.uniform(-.3, .3)
        reach = rng.uniform(.13, .64)
        height = size * (1.25 - reach) * rng.uniform(.76, 1.16)
        t = np.array([0., .42, .76, 1.])
        along = size * reach * (.2 + .83 * t**1.6)
        width = size * np.array([.018, .03, .021, 0.])
        side = _unit(angle + math.pi / 2)
        spine = center + along[:, None] * _unit(angle)
        flat = spine[:, None] + width[:, None, None] * side * [[1], [-1]]
        y = _soil(ground, flat[0]) + .047 - height * t[:, None]
        y[-1] += size * reach**2 * .48
        uv = np.stack(np.meshgrid([.334, .358], [.856, .825, .8, .76]), -1)
        mesh.strip(flat, y, uv, np.array([.24, .45, .55, .66])[:, None])


def _trunks(objects):
    scales = {f'_jag_w0{i}_m': size for i, size in
              enumerate((1., 1., .74, .74, .48), 1)}
    for obj in objects:
        name = obj['name']
        if name not in scales:
            continue
        world = np.asarray(obj['world']).reshape(4, 4)
        radius = scales[name]
        yield world[3, [0, 2]], radius * np.linalg.norm(world[0, :3])


def _populate(wood, stone, ground, stand, trunks, rng):
    for site in stand.trees:
        tree = min(trunks, key=lambda t, p=site: math.dist(p, t[0]))
        if math.dist(site, tree[0]) > 1:
            raise ValueError(f'Missing trunk near {site}')
        # Turn the longest roots away from the fern crowns on this hill.
        rotation = 1. if site == (331, 179) else 0.
        _roots(wood, ground, tree, rng, rotation)
    for x, z, angle, length in stand.branches:
        path = _twig(wood, ground, (x, z), angle, length, rng)
        _twig(wood, ground, path[1], angle + .72, length * .48, rng,
              fork=True)
        _twig(wood, ground, path[2], angle - .84, length * .32, rng,
              fork=True)
    for emit, mesh, groups, count, spacing, sizes in (
            (_stone, stone, stand.stones, 6, 1.13, (.19, .49)),
            (_mushroom, wood, stand.fungi, 6, .64, (.4, .87)),
            (_tuft, wood, stand.sedge, 5, .64, (.4, .87))):
        for x, z, size in groups:
            phase = rng.uniform(0, math.tau)
            for i in range(count):
                away = size * spacing * math.sqrt(i)
                offset = away * _unit(phase + 2.4 * i)
                scale = rng.uniform(*sizes)
                emit(mesh, ground, (x, z) + offset, size * (scale if i else 1),
                     rng)


def _sheet(textures, key):
    data = next(v for v in textures.values() if v and v[0] == key)
    image = Image.frombytes('RGBA', data[1:3], bytes(data[3]))
    pixels = np.array(image, dtype=float)
    if key == _STONE:
        pixels[:, :, :3] *= [1.37, 1.39, 1.23]
    else:
        bark = pixels[:384, 256:384, :3]
        bark[:] = (bark - 58) * 2.5 + [105, 111, 93]
        pixels[384:448, 168:192, :3] *= [.71, 1.12, .63]
    pixels[:, :, 3] = 255
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    return pbr_model_export.encode_png_rgba(*image.size, image.tobytes())


def build(source):
    """Bake the stands with the local bark, mushroom and mossy rock sheets."""
    trunks = list(_trunks(source[0]))
    wood, stone = Mesh(), Mesh()
    for index, stand in enumerate(_STANDS):
        ground = _ground(source, stand.center)
        _populate(wood, stone, ground, stand, trunks,
                  np.random.default_rng(831 + index))
    return [wood.primitive('woodland', _sheet(source[2], forest_beds.LEAVES)),
            stone.primitive('stone', _sheet(source[2], _STONE))]


def write_pack(beds, out, prims):
    """Append the detail mesh to a private copy of the fern zone."""
    relative = pathlib.Path('zones/104')
    base = beds / relative
    folder = out / relative
    config = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    folder.mkdir(parents=True)
    for name in ('beds.glb', 'marsh.png'):
        shutil.copyfile(base / name, folder / name)
    zone.write_zone_glb(folder / 'woodland.glb', prims, 'ffxi')
    config['meshes'].append({'file': 'woodland.glb', 'space': 'ffxi'})
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    pack = {'name': 'Jugner woodland', 'version': 1, 'priority': 217}
    (out / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--beds', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    dat = geometry.zone.resolve_zone_dat(args.game, 104)
    if not dat:
        parser.error('Cannot resolve Jugner Forest')
    prims = build(zone.load_zone_dat(dat))
    write_pack(args.beds, args.out, prims)
    for part in prims:
        print(part['mat_name'], len(part['tris']), 'triangles')


if __name__ == '__main__':
    main()
