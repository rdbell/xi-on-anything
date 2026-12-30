"""Grow lilies, moss collars and bark ferns in Jugner Forest.

Run with --game GAME --wilds PACK --out NEW. The new zone includes
the wilds pack because the loader takes the first matching zone.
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
# The native floating leaves sit at Y=2 and Y=10. Follow the shallow
# side of each bank, leaving the deep water clear.
_PONDS = (
    (2., ((311, -172), (312.4, -175), (302.7, -168.3), (298, -168),
          (295, -171), (293, -174)),
     (((313.5, -171), (311.5, -173.8)), ((299, -166), (301.6, -168.2)),
      ((292, -171), (294, -173.5)))),
    (10., ((-498, 286.6), (-500.6, 288.8), (-503, 291.5), (-505, 293.1),
           (-494, 286.3), (-492, 289), (-489, 292)),
     (((-505.3, 290.4), (-501.5, 292.8)), ((-492, 285.2), (-496.6, 287.9)),
      ((-488.7, 289.6), (-491.5, 291.4)))),
)
# Bark triangles above the root flare and beside the lower forks.
_TREES = (
    ((310, -162), (405, 406, 413, 415, 416, 417, 421, 424)),
    ((331, 179), (407, 409, 410, 412, 453, 475, 478)),
    ((318, 194), (406, 407, 417, 454)),
    ((-56, -294), (115, 118, 119, 251, 252)),
    ((-67, -295), (28, 93, 96, 292, 296)),
)
# The tallest mushrooms in the woodland groups grow at these sites.
_LEDGE = ((-367.9, -240.6), (-368.4, -235))
_GROUPS = (
    ((311.75, -158.34), (308.55, -158.32), (306.7, -158.7), (312.6, -161.3)),
    ((329, 179.9), (320, 192), (327, 184)),
    ((-68, -282),),
    _LEDGE,
    ((-503.3, 280), (-498.3, 280.4)),
)


def _unit(angle):
    return np.stack((np.cos(angle), np.zeros_like(angle), np.sin(angle)), -1)


def _strip(mesh, points, u, v, shade):
    uv = np.stack(np.meshgrid(u, v), -1) / 512
    mesh.strip(points[..., [0, 2]], points[..., 1], uv,
               np.asarray(shade)[:, None])


def _petals(mesh, center, radius, rng):
    for i in range(11):
        angle = i * 2.4
        size = radius * rng.uniform(.4, .54)
        reach = .9 if i < 6 else .52
        tip = reach * _unit(angle) + (1.43 - reach) * _UP
        width = .31 * _unit(angle + math.pi / 2)
        mid = .58 * tip - .13 * _UP
        points = center + size * np.array([[0 * tip, 0 * tip],
                                           [mid + width, mid - width],
                                           [tip, tip]])
        _strip(mesh, points, [174, 189], [495, 485, 458], [.46, .74, .87])


def _pad(mesh, center, radius, rng):
    """Leave a wedge open and lift the rippled rim above the water."""
    theta = np.linspace(.2, math.tau - .2, 19)
    turn = rng.uniform(0, math.tau)
    rim = _unit(theta + turn) * rng.uniform(.93, 1.05, (len(theta), 1))
    lift = .041 + .031 * np.sin(3 * theta + turn)
    points = np.stack((rim + lift[:, None] * _UP, .77 * rim + .013 * _UP,
                       0 * rim))
    uv = np.stack((94 + 15 * points[..., 0], 153 + 17 * points[..., 2]), -1)
    points = center + radius * points
    mesh.strip(points[..., [0, 2]], points[..., 1], uv / 512,
               rng.uniform(.78, 1.) * np.array([[.79], [.65], [.48]]))


def _lilies(mesh, ground, level, site, placed, wood, rng):
    first = len(placed)
    for i in range(26):
        radius = rng.uniform(.18, .41)
        reach = rng.uniform(0, 1.48)
        point = site + reach * _unit(i * 2.4)[[0, 2]]
        if any(math.dist(point, p) < radius + r for p, r in placed):
            continue
        if np.linalg.norm(wood - point, axis=1).min() < radius + .23:
            continue
        edge = point + radius * _unit(np.arange(0, 6.28, .5))[:, [0, 2]]
        soil, _ = ground.height(edge[:, 0], edge[:, 1])
        if not np.isfinite(soil).all() or soil.min() < level + .04:
            continue
        center = np.array([point[0], level - .012, point[1]])
        _pad(mesh, center, radius, rng)
        placed.append((point, radius))
        if len(placed) - first == 7:
            break
    if len(placed) > first:
        point, radius = max(placed[first:], key=lambda pad: pad[1])
        center = np.array([point[0], level - .012, point[1]])
        _petals(mesh, center, radius, rng)


def _branch(mesh, path, radius, rng):
    """Taper from the buried end to a broken tip."""
    side = np.cross(path[-1] - path[0], _UP)
    side /= np.linalg.norm(side)
    angle = np.linspace(0, math.tau, 9)[:, None]
    ring = np.cos(angle) * _UP + np.sin(angle) * side
    ring *= rng.uniform(.82, 1.12, (9, 1))
    ring[-1] = ring[0]
    width = np.linspace(radius, .19 * radius, len(path))
    points = path[:, None] + width[:, None, None] * ring
    points = np.concatenate((points, [ring * 0 + path[-1]]))
    _strip(mesh, points, np.linspace(259, 381, 9),
           np.linspace(5, 375, len(points)), np.linspace(.48, .82, len(points)))


def _driftwood(mesh, start, end, level, rng):
    t = np.linspace(0, 1, 8)[:, None]
    line = start + t * (np.array(end) - start)
    height = level + np.array([.24, .02, -.12, -.18, -.06, .01, .02, .12])
    path = np.column_stack((line[:, 0], height, line[:, 1]))
    path[1:-1, 0] += rng.uniform(-.17, .17, 6)
    _branch(mesh, path, .26, rng)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    for i, turn in ((2, 1.14), (4, -.58), (5, .72)):
        direction = _unit(angle + turn)
        fork = np.stack([path[i], path[i] + .37 * direction + .31 * _UP,
                         path[i] + .64 * direction + .27 * _UP,
                         path[i] + .85 * direction - .11 * _UP])
        _branch(mesh, fork, .09, rng)


def _frond(mesh, base, along, length, rise):
    """Fold the leaf along its spine and curl the tip down."""
    side = np.cross(along, _UP)
    t = np.linspace(0, 1, 6)[:, None]
    mid = base + length * (np.sin(1.78 * t) * along +
                           (rise * t - .89 * t**2) * _UP)
    width = length * (.05 + .18 * np.sin(2.6 * t))
    fold = mid - .29 * width * _UP
    points = np.stack((fold - width * side, mid, fold + width * side), 1)
    _strip(mesh, points, [82, 104, 128], np.linspace(383, 259, 6),
           [.39, .62, .75, .8, .77, .69])


def _lichen(mesh, base, normal, side, size, rng):
    up = np.cross(normal, side)
    angle = np.linspace(0, math.tau, 10)[:, None]
    rim = np.cos(angle) * side + .61 * np.sin(angle) * up
    rim *= rng.uniform(.44, 1.26, (10, 1))
    rim[-1] = rim[0]
    points = base + size * np.stack((rim - .12 * normal,
                                     .83 * rim + .053 * normal,
                                     0 * rim + .068 * normal))
    _strip(mesh, points, np.linspace(390, 504, 10), [233, 194, 157],
           [.38, .72, .6])


def _colony(mesh, face, rng, fern):
    a, b, c = face
    normal = np.cross(c - a, b - a)
    normal /= np.linalg.norm(normal)
    side = np.cross(_UP, normal)
    side /= np.linalg.norm(side)
    center = rng.uniform(.11, .66, 3)
    center = center @ face / center.sum()
    for _ in range(7):
        base = .77 * center + .23 * (rng.dirichlet([1., 1., 1.]) @ face)
        _lichen(mesh, base, normal, side, rng.uniform(.034, .142), rng)
    if fern:
        angle = math.atan2(normal[2], normal[0])
        size = rng.uniform(.57, .91)
        for turn in np.linspace(-1.38, 1.38, 9):
            along = _unit(angle + turn + rng.uniform(-.15, .15))
            _frond(mesh, center - .042 * normal, along,
                   size * rng.uniform(.53, 1.16), rng.uniform(.26, 1.38))


def _model(obj, models):
    sub = models[obj['name']]['subs'][0]
    world = np.asarray(obj['world']).reshape(4, 4)
    points = np.array([v[0] for v in sub['verts']]) @ world[:3, :3]
    return points + world[3, :3], np.asarray(sub['tris']).reshape(-1, 3)


def _trees(mesh, source, rng):
    objects, models, _, _ = source
    for site, indices in _TREES:
        tree = next(o for o in objects if o['name'].startswith('_jag_w0')
                    and math.dist(o['world'][12:15:2], site) < .7)
        points, faces = _model(tree, models)
        for i, index in enumerate(indices):
            _colony(mesh, points[faces[index]], rng, i % 3 != 1)


def _foot(ground, points, faces):
    """Find the stem at the soil line, including its lean and offset."""
    soil, _ = ground.height(points[:, 0], points[:, 2])
    depth = points[:, 1] - soil
    edges = np.stack((faces, np.roll(faces, 1, axis=1)), -1)
    a, b = np.unique(np.sort(edges.reshape(-1, 2)), axis=0).T
    cross = (depth[a] >= 0) != (depth[b] >= 0)
    cross &= np.isfinite(depth[a]) & np.isfinite(depth[b])
    if not cross.any():
        raise ValueError('Missing mushroom base')
    a, b = a[cross], b[cross]
    t = depth[a] / (depth[a] - depth[b])
    return (points[a] + t[:, None] * (points[b] - points[a])).mean(0)


def _chip(mesh, ground, site, angle, size, rng):
    t = np.linspace(0, 1, 5)[:, None]
    along = _unit(angle)[[0, 2]]
    side = along[::-1] * [-1, 1]
    path = site + size * (t * along + .24 * t**2 * side)
    spread = size * rng.uniform(.08, .21, (5, 1)) * side
    flat = np.stack((path + spread, path - spread), 1)
    soil, _ = ground.height(flat[..., 0], flat[..., 1])
    if not np.isfinite(soil).all() or np.ptp(soil) > size * .75:
        return
    y = soil.reshape(5, 2) - size * np.array([[-.09], [.1], [.13], [.09],
                                              [.31]])
    y[1:, 1] += size * .074
    uv = np.stack(np.meshgrid([267, 323], np.linspace(78, 234, 5)), -1)
    mesh.strip(flat, y, uv / 512, rng.uniform(.53, .88))


def _collar(mesh, ground, site, size, rng):
    angle = np.linspace(0, math.tau, 15)
    ring = _unit(angle)[:, [0, 2]] * rng.uniform(.68, 1.19, (15, 1))
    ring[-1] = ring[0]
    radius = np.array([1., .58, .22, 0.])[:, None, None] * size
    flat = site + radius * ring
    soil, _ = ground.height(flat[..., 0], flat[..., 1])
    if not np.isfinite(soil).all():
        raise ValueError(f'Missing ground at {site}')
    y = soil.reshape(4, 15) - size * np.array([[-.14], [.19], [.33], [.4]])
    uv = np.stack(np.meshgrid(np.linspace(257, 382, 15),
                              [325, 245, 181, 136]), -1)
    mesh.strip(flat, y, uv / 512, np.array([[.31], [.65], [.74], [.53]]))
    for i in range(0, 14, 2):
        root = np.array([flat[1, i, 0], y[1, i], flat[1, i, 1]])
        length = size * rng.uniform(.53, 1.21)
        tip = _unit(angle[i]) + rng.uniform(.12, .72) * _UP
        side = .52 * _unit(angle[i] + math.pi / 2)
        mid = .57 * tip + .21 * _UP
        leaf = np.array([[-.3 * _UP, -.3 * _UP], [mid + side, mid - side],
                         [tip + .31 * side, tip - .31 * side]])
        _strip(mesh, root + length * leaf, [66, 127], [130, 154, 190],
               [.34, .68, .74])
    for i in range(15):
        turn = i * 2.4
        point = site + rng.uniform(.38, 1.51) * _unit(turn)[[0, 2]]
        _chip(mesh, ground, point, turn + 1., rng.uniform(.24, .56), rng)


def _sheet(textures):
    _, w, h, rgba = next(t for t in textures.values()
                         if t and t[0] == forest_beds.LEAVES)
    pixels = np.frombuffer(rgba, np.uint8).reshape(h, w, 4).astype(float)
    # A second crop of bark gives the lichen a pale olive edge.
    bark = pixels[:384, 256:384, :3]
    pixels[128:256, 384:, :3] = bark[128:256] * [1.85, 1.82, 1.51] + 24
    bark *= [1.55, 1.57, 1.22]
    pixels[128:192, 64:128, :3] *= [1.16, 1.29, .97]
    pixels[256:384, 80:128, :3] *= [1.59, 1.64, 1.22]
    alpha = pixels[:, :, 3]
    alpha[:] = np.where(alpha > 60, 255, 0)
    # Only the fronds and leaves use cutouts.
    alpha[:, 256:] = 255
    alpha[384:, 168:192] = 255
    alpha[133:174, 76:113] = 255
    return pbr_model_export.encode_png_rgba(
        w, h, np.clip(pixels, 0, 255).astype(np.uint8).tobytes())


def _shelf(mesh, ground, rng):
    """Seat two weathered roots on the dry ledge above the bank."""
    for start, end in (((-368.7, -236), (-365.8, -234.7)),
                       ((-370.4, -242.8), (-367.6, -241.7))):
        path = np.linspace(start, end, 9)
        path[:, 1] += rng.uniform(-.22, .22, 9)
        width = np.linspace(.23, .065, 9)
        rise = np.array([-.06, .22, .28, .2, .14, .1, .17, .09, -.03])
        # pylint: disable-next=protected-access
        jugner_detail._wood(mesh, ground, path, width, rise, rng)


def build(source):
    """Bake one matte mesh from the native pond, stem and tree sites."""
    mesh = jugner_detail.Mesh()
    rng = np.random.default_rng(1045)
    _trees(mesh, source, rng)
    for sites in _GROUPS:
        # pylint: disable-next=protected-access
        ground = jugner_detail._ground(source, sites[0])
        for site in sites:
            _collar(mesh, ground, site, .27, rng)
        if sites == _LEDGE:
            _shelf(mesh, ground, rng)
    for level, sites, branches in _PONDS:
        # Include the riverbank texture in the height samples.
        # pylint: disable-next=protected-access
        ground = jugner_detail._ground(source, sites[0])
        placed = []
        wood = np.concatenate([np.linspace(a, b, 21) for a, b in branches])
        for site in sites:
            _lilies(mesh, ground, level, site, placed, wood, rng)
        for start, end in branches:
            _driftwood(mesh, start, end, level, rng)
        for obj in source[0]:
            if obj['name'] not in ('_jag_w17_h', '_jag_w19_h'):
                continue
            if math.dist(obj['world'][12:15:2], sites[0]) < 17:
                foot = _foot(ground, *_model(obj, source[1]))
                _collar(mesh, ground, foot[[0, 2]], .43, rng)
    part = mesh.primitive('polish', _sheet(source[2]))
    part['alpha_test'] = True
    return [part]


def write_pack(wilds, out, prims):
    """Append a mesh without replacing any of the wilds zone assets."""
    relative = pathlib.Path('zones/104')
    base = wilds / relative
    folder = out / relative
    config = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    folder.mkdir(parents=True)
    for name in ('beds.glb', 'woodland.glb', 'wilds.glb', 'marsh.png'):
        shutil.copyfile(base / name, folder / name)
    zone.write_zone_glb(folder / 'polish.glb', prims, 'ffxi')
    config['meshes'].append({'file': 'polish.glb', 'space': 'ffxi'})
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    pack = {'name': 'Jugner pond and bark', 'version': 1, 'priority': 220}
    (out / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--wilds', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    dat = geometry.zone.resolve_zone_dat(args.game, 104)
    if not dat:
        parser.error('Cannot resolve Jugner Forest')
    prims = build(zone.load_zone_dat(dat))
    write_pack(args.wilds, args.out, prims)
    print(len(prims[0]['tris']), 'triangles')


if __name__ == '__main__':
    main()
