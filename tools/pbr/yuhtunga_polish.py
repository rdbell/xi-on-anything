"""Add trunk ferns, ginger and mossy wood to Yuhtunga Jungle.

Run with --game GAME --banks WATERFALL_BANKS_PACK --out NEW. Mount the
result first. The client reads only the first matching zone manifest.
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
from pbr import jungle_beds as jungle  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
# pylint: disable-next=wrong-import-position
from pbr import yuhtunga_detail as detail

_UP = np.array([0., -1., 0.])

# Bark contacts in world space, outward angle, leaf length and tint.
# The buttresses lean away from the base, so each crown has its own anchor.
_CROWNS = (
    ((21.795, -12.341, 129.908), 3.02, 1.73, 1.),
    ((21.312, -11.733, 127.601), 3.02, 1.03, .97),
    ((20.635, -8.488, 130.449), 2.93, 1.32, 1.),
    ((20.766, -9.675, 128.907), 3.08, .77, .98),
    ((21.758, -13.277, 127.129), 3.01, .72, .9),
    ((-518.486, -10.126, 162.687), -2.77, 1.32, 1.),
    ((-518.114, -10.79, 162.082), -2.76, .68, .95),
    ((-518.352, -7.769, 161.672), -2.75, .96, .98),
    ((-518.297, -11.47, 198.793), -1.67, 2.1, .95),
    ((-521.613, -11.924, 235.205), -1.27, 2.31, .58),
    ((-519.255, -10.143, 236.109), -.49, 1.5, .57),
    ((-489.701, -8.769, 239.712), -2.35, 2.09, .54),
    ((-489.22, -14.121, 238.918), -2.37, 1.5, .6),
    ((20.277, -3.736, 260.241), -1.82, 1.33, .59),
    ((20.441, -1.51, 260.126), -.78, 1.04, .63),
    ((21.256, -3.449, 285.777), -1.43, 1.76, .63),
    ((7.316, -20.202, 290.471), -1.59, 2.3, .62),
    ((36.804, -6.501, 306.527), -2.16, 2.4, .59),
)

# Ground contacts, mature height and the direction of the young shoots.
_CLUMPS = (
    ((13.44, -5.79, 127.21), .94, 2.1),
    ((15.02, -6.21, 126.07), .76, -1.1),
    ((15.49, -6.82, 124.13), .66, -.8),
    ((-497.12, .19, 204.56), .98, .32),
    ((-497.66, .63, 209.18), 1.23, .14),
    ((-502.77, .76, 207.03), 1.14, 2.9),
    ((26.62, .21, 245.67), .89, 0.),
    ((25.49, .10, 247.29), 1.02, -.24),
    ((22.66, 1.92, 267.09), 1.75, .49),
    ((384.20, 21.30, 246.2), 1.54, -1.44),
    ((390.73, 21.14, 244.82), 1.76, -1.25),
    ((405.50, 20.89, 237.16), 2.32, -.94),
    ((396.89, 21., 217.1), 1.95, -1.58),
    ((399.02, 21., 190.53), 2.3, -1.1),
)

# The thick end starts inside the bark. Bury the narrow end in the bank.
_ROOTS = (
    ((20.59, -6.67, 130.53), (17., -5.05, 129.74), .49),
    ((20.31, -6.1, 131.06), (17.61, -4.9, 130.89), .36),
    ((21.04, -6.77, 130.67), (18.2, -5.19, 129.14), .38),
    ((-518., -7.55, 161.14), (-520.56, -5.84, 159.68), .45),
    ((-518.3, -7.14, 161.9), (-521.2, -5.83, 161.48), .34),
    ((-489.7, -6.47, 239.95), (-493.6, -2.26, 238.1), .86),
    ((-489.41, -6.24, 239.72), (-490., -3.39, 235.31), .72),
    ((20.19, -.5, 260.28), (19.33, .88, 258.39), .32),
    ((20.54, -.29, 260.55), (21.9, 1., 258.21), .35),
)

_BRANCHES = (
    ((27.78, .35, 244.46), (27.39, -.02, 246.84), .17),
    ((-497.86, .39, 202.64), (-498.03, .46, 205.3), .15),
    ((385., 21.55, 246.97), (389.4, 21.28, 244.86), .29),
)

_ROCKS = (
    ((385.46, 21.38, 246.25), .76, .56),
    ((386.23, 21.39, 246.48), .46, .36),
    ((386.31, 21.26, 245.76), .31, .19),
    ((389.6, 21.49, 246.52), .74, .42),
    ((390.3, 21.5, 246.6), .43, .35),
)


def _direction(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _grid(mesh, points, normals, colors, u, v):
    shape = points.shape
    offset = len(mesh.verts)
    rgb = np.broadcast_to(colors, shape).reshape(-1, 3)
    uv = np.stack(np.broadcast_arrays(u, v), axis=-1).reshape(-1, 2)
    mesh.verts.extend((p, n, (*c, 1.), tex)
                      for p, n, c, tex in zip(points.reshape(-1, 3),
                                              normals.reshape(-1, 3), rgb, uv))
    # pylint: disable-next=protected-access
    mesh.tris.extend((beds._grid_faces(*shape[:2]) + offset).tolist())


def rosette(mesh, anchor, angle, size, rng, *, shade=1.):
    """Spread folded fronds over a half circle facing away from the bark."""
    outward = _direction(angle)
    origin = anchor - .055 * size * outward
    t = np.linspace(0, 1, 6)[:, None, None]
    side = np.array([-1., 0., 1.])[None, :, None]
    phase = rng.uniform(0, math.tau)
    upright = rng.integers(6, 11)
    for i in range(12):
        sweep = 1.42 * math.sin(2.4 * i + phase)
        ahead = _direction(angle + sweep)
        across = np.cross(_UP, ahead)
        length = size * rng.uniform(.79, 1.14)
        drop = 1.51 - .125 * i + rng.uniform(-.16, .16)
        reach = t * (.67 + .28 * abs(sweep) - .026 * i)
        spine = .18 * t * outward + reach * ahead + t * (1 - drop * t) * _UP
        broad = i >= upright or i == 3
        width = (.187 if broad else .278) * np.minimum(.09 + 2.7 * t, 1.)
        fold = .24 * abs(side) + side * t * rng.uniform(-.43, .43)
        wing = width * (side * across + fold * _UP)
        normal = _unit(_UP + (2 * t * drop - 1) * ahead - .43 * side * across)
        tone = shade * rng.uniform(.8, 1.) * (.74 + .26 * t)
        u = (.625 + .124 * side) if broad else .25 + .249 * side
        _grid(mesh, origin + length * (spine + wing), normal, tone,
              u[..., 0], .998 - .996 * t[..., 0])


def _tube(mesh, path, radii, side, color, sides, repeat=1.):
    tangent = _unit(np.gradient(path, axis=0))
    across = _unit(np.cross(tangent, side))
    side = np.cross(across, tangent)
    u = np.linspace(0, 1, sides + 1)
    angle = math.tau * u[:, None]
    normal = (np.cos(angle) * side[:, None] +
              np.sin(angle) * across[:, None])
    points = path[:, None] + np.asarray(radii)[:, None, None] * normal
    v = np.linspace(0, repeat, len(path))[:, None]
    _grid(mesh, points, normal, color, u, v)


def _wood(mesh, start, end, radius, rng, *, fallen):
    axis = np.subtract(end, start)
    side = _unit(np.cross(_UP, axis))
    t = np.linspace(0, 1, 9)[:, None]
    path = start + t * axis
    path += radius * np.sin(math.tau * t) * side * rng.uniform(-.7, .7)
    if fallen:
        path += 1.49 * radius * np.sin(math.pi * t) * _UP
        width = np.array([.65, 1., .85, .89, .74, .67, .56, .54, .28])
        spur = path[3] + radius * (2.6 * side + _UP)
        fork = np.array([path[3], spur, spur + .23 * axis + .6 * radius * _UP])
        _tube(mesh, fork, radius * np.array([.59, .36, .02]), side,
              (.48, .62, .38), 6)
    else:
        path -= 1.15 * radius * np.sin(math.pi * t) * _UP
        width = np.array([.64, .96, 1., .89, .66, .54, .38, .29, .14])
    moss = np.sin(math.pi * t)[:, None]
    color = (.59, .58, .48) + moss * np.array([.1, .23, .08])
    _tube(mesh, path, width * radius, side, color, 9, 1.8)


def _fiddlehead(mesh, base, angle, size):
    ahead = _direction(angle)
    side = np.cross(_UP, ahead)
    turn = np.linspace(0, 2.3 * math.pi, 17)[:, None]
    radius = .105 - .011 * turn
    curl = (.84 + radius * np.sin(turn)) * _UP
    curl += (.22 - radius * np.cos(turn)) * ahead
    path = np.vstack((np.zeros(3), .45 * _UP + .04 * ahead, curl))
    widths = np.linspace(.015, .009, len(path))
    color = np.linspace([.36, .42, .25], [.98, .92, .51], len(path))
    _tube(mesh, base + size * path, widths * size, side, color[:, None], 5)


def _ginger(stems, petals, base, angle, size, amber):
    ahead = _direction(angle)
    t = np.linspace(0, 1, 5)[:, None]
    path = base + size * (.92 * t * _UP + .24 * t**1.5 * ahead)
    _tube(stems, path, size * np.linspace(.021, .013, len(t)),
          np.cross(_UP, ahead), (.62, .66, .54), 6)
    # The bracts overlap in a spiral. Each tip curls away from the spike.
    side = np.array([-1., 0., 1.])[None, :, None]
    t = np.array([0., .44, .8, 1.])[:, None, None]
    width = np.array([.014, .061, .04, .004])[:, None, None]
    for i in range(12):
        out = _direction(angle + 2.4 * i)
        across = np.cross(_UP, out)
        stem = path[-1] + .89 * (1 - i / 11) * (path[-2] - path[-1])
        reach = (.116 - .008 * i) * t**1.6 - .028 * side**2 * t
        bract = .139 * t * _UP + reach * out + width * side * across
        normal = _unit(out + .55 * side * across + (.31 + t) * _UP)
        color = (.48 + .33 * t) * ([.97, 1., .58] if amber else [1., .4, .6])
        _grid(petals, stem + size * bract, normal, color,
              .5 + .47 * side[..., 0], .96 - .9 * t[..., 0])


def _tint(image, target):
    pixels = np.asarray(image, dtype=float)
    rgb = pixels[:, :, :3]
    visible = rgb[pixels[:, :, 3] > 127]
    if not visible.size:
        raise ValueError('Empty Yuhtunga plant texture')
    rgb *= target / np.maximum(visible.mean(0), 1.)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def build(textures):
    """Share the local leaf atlas with the bank ferns."""
    # pylint: disable=protected-access
    rng = np.random.default_rng(123)
    leaves, wood, rocks = beds._Mesh(), beds._Mesh(), beds._Mesh()
    stems, petals = beds._Mesh(), beds._Mesh()
    for anchor, angle, size, shade in _CROWNS:
        rosette(leaves, anchor, angle, size, rng, shade=shade)
    for i, (point, height, angle) in enumerate(_CLUMPS):
        base = np.asarray(point) - .06 * _UP
        _ginger(stems, petals, base, angle, height, i % 3 == 1)
        if i % 3 != 2:
            _ginger(stems, petals, base, angle + 2.79,
                    height * rng.uniform(.57, .82), bool(i % 2))
        if i % 4 != 3:
            curl = angle + rng.uniform(2.4, 4.4)
            _fiddlehead(stems, base, curl, height * rng.uniform(.8, 1.2))
        rosette(leaves, base, angle + 1.57, height * .82, rng,
                shade=.56)
    for start, end, radius in _ROOTS:
        _wood(wood, start, end, radius, rng, fallen=False)
    for start, end, radius in _BRANCHES:
        _wood(wood, start, end, radius, rng, fallen=True)
    for center, radius, height in _ROCKS:
        detail.stone(rocks, np.array(center), radius, height, rng)
    bud = detail._image(textures, 'yu_w03c').crop((9, 41, 22, 80))
    shoots = detail._image(textures, 'yu_w17c').crop((51, 24, 92, 90))
    bud = _tint(bud, (182, 116, 76))
    shoots = _tint(shoots, (157, 181, 78))
    sheet = _tint(jungle.leaf_sheet(textures), (138, 171, 78))
    parts = []
    for name, mesh, image in (
            ('crowns', leaves, sheet),
            ('ginger', petals, bud), ('shoots', stems, shoots),
            ('wood', wood, detail._image(textures, 'kabe_ki')),
            ('stones', rocks, detail._image(textures, 'iwa'))):
        if name != 'crowns':
            image = image.convert('RGB')
        part = detail._part(name, mesh, name, beds._png(image))
        part['alpha_test'] = name == 'crowns'
        parts.append(part)
    return parts


def write_pack(banks, out, parts):
    """Carry forward the waterfall banks and append a dry mesh."""
    source = banks / 'zones' / '123'
    config = json.loads((source / 'zone.json').read_text(encoding='utf-8'))
    if config.get('meshes') != [dict(file='beds.glb', space='ffxi'),
                                dict(file='detail.glb', space='ffxi',
                                     wet=False)]:
        raise ValueError('Expected the Yuhtunga waterfall banks pack')
    out.mkdir(parents=True)
    folder = out / 'zones' / '123'
    folder.mkdir(parents=True)
    for name in ('beds.glb', 'detail.glb', 'marsh.png'):
        shutil.copyfile(source / name, folder / name)
    zone.write_zone_glb(folder / 'polish.glb', parts, 'ffxi')
    config['meshes'].append(dict(file='polish.glb', space='ffxi', wet=False))
    (folder / 'zone.json').write_text(json.dumps(config, indent=2) + '\n',
                                      encoding='utf-8')
    pack = dict(name='Yuhtunga trunk ferns and ginger', version=1, priority=220)
    (out / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--banks', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    dat = zone.resolve_zone_dat(args.game, jungle.ZONE)
    if not dat:
        parser.error('Cannot find Yuhtunga Jungle')
    textures = zone.load_zone_dat(dat)[2]
    write_pack(args.banks, args.out, build(textures))


if __name__ == '__main__':
    main()
