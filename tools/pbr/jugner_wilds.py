"""Grow moss, shelf fungi and flowering thickets in Jugner Forest.

Use --game GAME --woodland PACK --out NEW. Zone packs take precedence
as a whole, so the output includes the woodland mesh and fern beds.
"""

import argparse
import json
import math
import pathlib
import shutil
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import forest_beds  # pylint: disable=wrong-import-position
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import jugner_detail  # pylint: disable=wrong-import-position
from pbr import pbr_model_export  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_UP = np.array([0., -1., 0.])
_TREE = 0x53c9ced168c3f15b
# Each patch gives the root position and the spread of the runners.
_PATCHES = (
    ((324, 180, 1.6), (321, 177, 1.8), (326, 182, 1.), (320, 185, 2.),
     (317, 187, 1.3), (323, 189, 1.4), (316, 179, 1.9), (328, 188, 1.),
     (322, 183, 1.25), (317, 181, 1.3)),
    ((307, -158.2, .85), (303, -158, 1.2), (314, -162, 1.),
     (310.4, -157.6, .7)),
    ((-371, -241, 1.3), (-369, -238.3, 1.2), (-367.2, -237, .8),
     (-373, -236, 1.5), (-376, -241, 1.6), (-366.7, -240.7, .8)),
    ((-505, 279.4, .9), (-502.1, 279.6, .85), (-499, 280, .95),
     (-498, 277.6, 1.)),
    ((-70, -276, 1.1), (-69, -285, 1.4), (-73, -286.5, 1.1)),
)
# Select the lower boughs by their tree bases.
_TREES = ((331, 179), (318, 194), (310, -162), (322, -174), (-67, -295),
          (-66, -282), (-70, -274))


def _unit(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _root(terrain, x, z):
    offset = np.array([0., .025, 0., -.025, 0.])
    height, slope = terrain.height(x + offset, z + np.roll(offset, 1))
    if slope.min() < .79 or np.ptp(height) > .03:
        return None
    return np.array([x, height[0], z])


def _strip(mesh, points, u, v, shade):
    uv = np.stack(np.meshgrid(u, v), -1) / 512
    mesh.strip(points[..., [0, 2]], points[..., 1], uv,
               np.asarray(shade)[:, None])


def _stalk(mesh, spine, radius):
    ring = np.array([_unit(i * math.tau / 3) for i in range(4)])
    points = spine[:, None] + radius * ring
    _strip(mesh, points, np.linspace(89, 104, 4),
           np.linspace(140, 170, len(spine)), np.linspace(.53, .8, len(spine)))


def _leaf(mesh, base, angle, size, rise, box):
    along, side = _unit(angle), _unit(angle + math.pi / 2)
    center = base + size * (.51 * along + (.12 + .61 * rise) * _UP)
    end = base + size * (along + rise * _UP)
    width = size * .47 * side
    points = np.array([[base, base], [center + width, center - width],
                       [end + .69 * width, end - .69 * width]])
    left, bottom, right, top = box
    _strip(mesh, points, [left, right], np.linspace(bottom, top, 3),
           [.42, .64, .71])


def _sprig(mesh, root, angle, size, bloom, rng):
    crown = root + size * (.34 * _unit(angle) + _UP)
    _stalk(mesh, np.array([root - .034 * _UP, crown]), .007)
    if bloom:
        for side in (-1, 1):
            _leaf(mesh, root + .48 * (crown - root), angle + 1.4 * side,
                  size * .26, .47, (76, 173, 116, 132))
        box = (174, 485, 187, 457) if bloom == 1 else (92, 475, 118, 397)
        for j in range(5):
            turn = angle + j * math.tau / 5
            _leaf(mesh, crown, turn, .15 * size, rng.uniform(.19, .62), box)
    else:
        for j in range(3):
            turn = angle + j * math.tau / 3
            _leaf(mesh, crown, turn, size * .57, rng.uniform(-.3, .31),
                  (76, 173, 116, 132))


def _arch(mesh, terrain, root, angle, size, rng):
    """A bramble cane touches soil at both ends."""
    along, side = _unit(angle), _unit(angle + math.pi / 2)
    tip = root + 1.28 * size * along
    end = _root(terrain, tip[0], tip[2])
    if end is None or abs(end[1] - root[1]) > .45 * size:
        return
    t = np.linspace(0, 1, 7)[:, None]
    bow = size * np.sin(math.pi * t)
    spine = root + t * (end - root) + bow * (.49 * _UP + .18 * side)
    spine[[0, -1]] -= .04 * _UP
    _stalk(mesh, spine, .014 * size)
    for j, point in enumerate(spine[1:-1]):
        turn = angle + (-1)**j * rng.uniform(.9, 1.9)
        for offset in (-.76, 0., .76):
            length = size * rng.uniform(.15, .29)
            _leaf(mesh, point, turn + offset, length, rng.uniform(-.3, .45),
                  (1, 190, 63, 129))


def _patch(mesh, terrain, patch, rng):
    x, z, spread = patch
    color = rng.integers(1, 3)
    scale = min(spread, 1.25)
    for i in range(30):
        angle = rng.uniform(0, math.tau)
        reach = spread * math.sqrt(rng.random())
        point = np.array([x, 0., z]) + reach * _unit(angle)
        root = _root(terrain, point[0], point[2])
        if root is None or not terrain.clear(root[0], root[2], 0):
            continue
        size = scale * rng.uniform(.68, 1.13)
        if i < 4:
            _arch(mesh, terrain, root, angle, size, rng)
        else:
            bloom = color if i < 10 else 0
            _sprig(mesh, root, angle, size * (.54 if bloom else .29), bloom,
                   rng)


def _drape(mesh, base, angle, length, width, rng, *, fern=False):
    """Curve a cutout away from its support and let the tip hang down."""
    along, side = _unit(angle), _unit(angle + math.pi / 2)
    t = np.linspace(0, 1, 4)[:, None]
    out = .7 if fern else .14
    offset = out * np.sin(2.2 * t) * along + .08 * t**2 * side
    center = base + length * (offset - (t**1.6 if fern else t) * _UP)
    across = width * (.16 + .37 * np.sin(t * 2.5)) * side
    points = np.stack((center + across, center - across), 1)
    if fern:
        _strip(mesh, points, [82, 128], np.linspace(383, 259, 4),
               [.49, .73, .68, .55])
    else:
        left = rng.choice([1, 41, 77, 116, 153, 191])
        _strip(mesh, points, [left, left + 60], np.linspace(2, 62, 4),
               [.53, .65, .71, .57])


def _anchors(tex, mask, tree, rng):
    """Find opaque texels above gaps in the two canopy sheets."""
    if tree:
        if tex[:, 1].max() < 250:
            return
        attempts = 600
    elif tex[:, 0].max() > 256:
        return
    elif tex[:, 1].max() <= 128:
        attempts = 10
    elif tex[:, 0].min() >= 191 and tex[:, 1].max() > 380:
        # The two long strands narrow to a few texels at the ends.
        matrix = np.vstack([tex.T, np.ones(3)])
        for u, v in ((204, 302), (205, 325), (229, 314), (230, 342)):
            weights = np.linalg.solve(matrix, [u + .5, v + .5, 1.])
            if weights.min() >= 0 and mask[v, u] > 60:
                yield weights
        return
    else:
        return
    for weights in rng.dirichlet([1., 1., 1.], attempts):
        u, v = (weights @ tex).astype(int)
        if tree and not 198 <= v <= 225:
            continue
        if mask[v, u] > 60 and mask[v + 4, u] < 60:
            yield weights


def _fringe(mesh, obj, model, textures, rng):
    world = np.asarray(obj['world']).reshape(4, 4)
    for sub in model['subs']:
        sheet, w, h, rgba = textures[sub['tex_key']]
        if sheet not in (forest_beds.LEAVES, _TREE):
            continue
        mask = np.frombuffer(rgba, np.uint8).reshape(h, w, 4)[:, :, 3]
        uv = np.array([v[-1] for v in sub['verts']]) * [w, h]
        xyz = np.array([v[0] for v in sub['verts']]) @ world[:3, :3]
        for ids in np.asarray(sub['tris']).reshape(-1, 3):
            if xyz[ids, 1].max() < -10:
                continue
            for weights in _anchors(uv[ids], mask, sheet == _TREE, rng):
                base = weights @ xyz[ids] + world[3, :3]
                angle = rng.uniform(0, math.tau)
                length = rng.uniform(.31, .69)
                if sheet != _TREE and uv[ids, 1].max() > 380:
                    length *= .52
                for turn in (angle, angle + 1.3):
                    _drape(mesh, base, turn, length * rng.uniform(.59, 1.17),
                           length * .19, rng)


def _surface(panel, along, down):
    """Interpolate on the same diagonal as the two bark triangles."""
    a, b = panel[0]
    c, d = panel[1]
    if along + down <= 1:
        return a + along * (c - a) + down * (b - a)
    return d + (1 - along) * (b - d) + (1 - down) * (c - d)


def _bracket(mesh, base, along, out, size, rng):
    """Layer a scalloped cap over a pale lip and recessed gills."""
    angle = np.linspace(-1.4, 1.4, 10)
    rim = np.sin(angle)[:, None] * along + .92 * np.cos(angle)[:, None] * out
    rim *= rng.uniform(.92, 1.07, (len(rim), 1))
    rim += .084 * np.sin(3 * angle)[:, None] * _UP
    profile = np.array([0., 1., .98, .86, .54, 0.])[:, None, None]
    lift = np.array([-.24, -.04, .035, .1, .17, .21])[:, None, None]
    points = base + size * (profile * rim + lift * _UP - .22 * out)
    u = np.linspace(173, 188, len(angle))
    _strip(mesh, points[:3], u, [502, 480, 477], [.31, .62, .7])
    _strip(mesh, points[2:], u, [477, 465, 489, 504], [.68, .42, .53, .29])


def _moss(mesh, panel, t, along, out, size, rng):
    """Embed a rough bark knot and drape small fronds from its crown."""
    base = _surface(panel, t, rng.uniform(.01, .52))
    normal = .8 * _UP + .6 * out
    angle = np.linspace(0, math.tau, 9)
    rim = 1.45 * np.cos(angle)[:, None] * along
    rim += np.sin(angle)[:, None] * (.8 * out - .6 * _UP)
    rim *= rng.uniform(.73, 1.16, (9, 1))
    rim[-1] = rim[0]
    points = base + size * np.stack([rim - .74 * normal,
                                     .81 * rim + .19 * normal,
                                     .41 * rim + .43 * normal,
                                     rim * 0 + .55 * normal])
    _strip(mesh, points[:, ::-1], np.linspace(265, 378, 9),
           [212, 184, 165, 148], [.31, .67, .77, .72])
    angle = math.atan2(out[2], out[0])
    count = rng.integers(2, 8)
    phase = rng.uniform(-1., 1.)
    for j in range(count):
        length = rng.uniform(1.04, 3.61) * size
        turn = angle + phase + (j - count / 2) * .58 + rng.uniform(-.3, .3)
        _drape(mesh, base + .31 * size * normal, turn, length, .46 * length,
               rng, fern=True)


def _dress(mesh, panel, rng):
    direction = panel[1, 0] - panel[0, 0]
    along = _unit(math.atan2(direction[2], direction[0]))
    out = np.cross(_UP, along)
    if np.dot(out, panel[0, 1] - panel[0, 0]) < 0:
        out = -out
    else:
        along = -along
    length = np.linalg.norm(direction)
    t = rng.uniform(.17, .43)
    while t < length - .13:
        _moss(mesh, panel, t / length, along, out, rng.uniform(.09, .21), rng)
        t += rng.uniform(.22, 1.05)
    for site in np.arange(.43, length - .31, 1.83):
        t = site + rng.uniform(-.08, .08)
        for shift, depth, radius in ((-.16, .83, .138), (0., .49, .19),
                                     (.21, .67, .12), (.09, .96, .093)):
            base = _surface(panel, (t + shift) / length, depth)
            _bracket(mesh, base, along, out, radius * rng.uniform(.87, 1.21),
                     rng)


def _fallen(mesh, terrain, start, end, rng):
    """Set the ragged ends and lower margins into the hillside."""
    line = np.linspace(start, end, 8)
    step = line[-1] - line[0]
    side = np.array([-step[1], step[0]]) / np.linalg.norm(step)
    width = rng.uniform(.29, .39, (8, 1, 1))
    across = np.array([-1., -.46, .49, 1.])[:, None] * side
    flat = line[:, None] + width * across
    y, _ = terrain.height(flat[..., 0], flat[..., 1])
    if not np.isfinite(y).all():
        raise ValueError('Missing ground under fallen wood')
    y = y.reshape(8, 4) + .13
    y[:, 1:3] -= 1.91 * width[:, 0]
    y[[0, -1], 1:3] += .83
    points = np.stack((flat[..., 0], y, flat[..., 1]), -1)
    _strip(mesh, points[:, ::-1], [260, 297, 339, 381], np.linspace(3, 373, 8),
           [.62, .73, .78, .78, .76, .8, .61, .34])
    for i in (1, 3, 5):
        _dress(mesh, points[i:i + 2, 2:][::-1], rng)


def _log(mesh, source, rng):
    objects, models, _, _ = source
    name = '_jag_w08_m'
    obj = next(o for o in objects if o['name'] == name and
               math.dist(o['world'][12:15], (307.77, .75, -159.55)) < .1)
    world = np.asarray(obj['world']).reshape(4, 4)
    verts = models[name]['subs'][0]['verts']
    xyz = np.array([v[0] for v in verts]) @ world[:3, :3] + world[3, :3]
    # The two upper faces meet at the bend, with a UV seam at vertex 71.
    for ids in ([[0, 2], [1, 3]], [[71, 54], [52, 53]]):
        _dress(mesh, xyz[ids], rng)


def _sheet(textures):
    _, w, h, rgba = next(t for t in textures.values()
                         if t and t[0] == forest_beds.LEAVES)
    pixels = np.frombuffer(rgba, np.uint8).reshape(h, w, 4).astype(float)
    pixels[:384, 256:384, :3] *= [1.51, 1.53, 1.22]
    pixels[:128, :256, :3] *= [1.48, 1.51, 1.25]
    pixels[128:384, :128, :3] *= [1.37, 1.35, 1.04]
    pixels[384:, 85:128, :3] *= [1.68, 1.56, 1.2]
    pixels[:, :, 3] = np.where(pixels[:, :, 3] > 60, 172, 0)
    return pbr_model_export.encode_png_rgba(
        w, h, np.clip(pixels, 0, 255).astype(np.uint8).tobytes())


def build(source):
    """Bake the woodland understory and hanging moss in world space."""
    objects, models, textures, _ = source
    mesh = jugner_detail.Mesh()
    for i, group in enumerate(_PATCHES):
        terrain = forest_beds.Terrain(source, group[0][:2], 24)
        rng = np.random.default_rng(794 + i)
        for patch in group:
            _patch(mesh, terrain, patch, rng)
        if i == 0:
            _fallen(mesh, terrain, (324, 188), (318, 182), rng)
        if i == 4:
            _fallen(mesh, terrain, (-72, -282), (-69, -276), rng)
    rng = np.random.default_rng(104)
    _log(mesh, source, rng)
    for obj in objects:
        if not obj['name'].startswith(('_jag_w0', '_jag_kabe')):
            continue
        position = obj['world'][12:15:2]
        if any(math.dist(position, site) < .7 for site in _TREES):
            _fringe(mesh, obj, models[obj['name']], textures, rng)
    part = mesh.primitive('wilds', _sheet(textures))
    part['alpha_test'] = True
    return [part]


def write_pack(woodland, out, prims):
    """Keep the source zone entries and append one mesh."""
    relative = pathlib.Path('zones/104')
    base = woodland / relative
    folder = out / relative
    config = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    folder.mkdir(parents=True)
    for name in ('beds.glb', 'woodland.glb', 'marsh.png'):
        shutil.copyfile(base / name, folder / name)
    zone.write_zone_glb(folder / 'wilds.glb', prims, 'ffxi')
    config['meshes'].append({'file': 'wilds.glb', 'space': 'ffxi'})
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    pack = {'name': 'Jugner wilds', 'version': 1, 'priority': 218}
    (out / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--woodland', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    dat = geometry.zone.resolve_zone_dat(args.game, 104)
    if not dat:
        parser.error('Cannot resolve Jugner Forest')
    prims = build(zone.load_zone_dat(dat))
    write_pack(args.woodland, args.out, prims)
    print(len(prims[0]['tris']), 'triangles')


if __name__ == '__main__':
    main()
