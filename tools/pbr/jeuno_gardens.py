"""Grow leaves and roses on the existing shrubs and window boxes in Jeuno.

Run with --game GAME --out NEW. Prepend NEW to FFXI_PBR_PACKS.
The pack keeps the game's own foliage, stonework and collision.
"""

import argparse
import json
import math
import pathlib
import random
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import san_arch  # pylint: disable=wrong-import-position

_UP = np.array([0., -1., 0.])
_PINK = .625
_IVORY = .875
_HEDGES = {
    '_ju_w05_h': (0xf44673d33f3bdcfd, 'ju_w05c'),
    '_ju_w05c_h': (0x6919d534715504df, 'ju_w05c'),
}
_PLANTER = {'_ju_w03_h': (0xd8c7924ddc12bcbe, 'ju_w03c')}
_URN = {'_ju_w01_h': (0xa5adce6d84f944ba, 'ju_w01c')}
_BALCONY = {
    '_ju_w011_h': (0x8c508aa62de8537e, 'ju_w01c'),
    '_ju_w11a_h': (0x0ed558c28deae067, 'ju_w11c'),
    '_ju_w11b_h': (0x881c71a5f35acf1c, 'ju_w11c'),
}
_PLANTS = {243: _HEDGES, 244: _PLANTER | _URN,
           245: _PLANTER | _URN | _BALCONY, 246: _PLANTER}


def _sheet():
    """Shade the midrib, petal throats and pollen in a single opaque sheet."""
    y, x = np.mgrid[:64, :64] / 63
    rib = abs(2 * x - 1)
    vein = np.cos((y - rib * .14) * 32)
    leaf = .58 + .42 * y + .26 * np.exp(-rib * 16) + .06 * vein
    leaf = leaf[..., None] * [117, 152, 72]
    edge = .48 + .48 * y + .05 * np.sin(x * 24)
    edge = (edge - .08 * rib + .05 * np.sin((x - .5) * 36 * y))[..., None]
    pollen = np.full_like(leaf, [243, 177, 79])
    pink = edge * [229, 121, 149]
    ivory = edge * [254, 223, 192]
    rgb = np.hstack((leaf, pollen, pink, ivory))
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _radial(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _leaf(mesh, rng, root, tip):
    """Fold each blade along the vein and bend its tip over the rim."""
    reach = tip - root
    side = np.cross(_UP, reach)
    width = rng.uniform(.17, .26) * np.linalg.norm(reach)
    side *= width / np.linalg.norm(side)
    ridge = root + .52 * reach + _UP * width
    shade = rng.uniform(.57, .96)
    for sign in (-1, 1):
        edge = ridge + sign * side - _UP * .47 * width
        u = .125 + sign * .11
        mesh.face([root, ridge, edge], [(.125, .02), (.125, .52), (u, .52)],
                  sign > 0, shade)
        mesh.face([ridge, tip, edge], [(.125, .52), (.125, .98), (u, .52)],
                  sign > 0, shade)


def _rose(mesh, rng, root, center, radius, color):
    """Cup five petals around the end of a stem."""
    normal = center - root
    normal /= np.linalg.norm(normal)
    side = np.cross(_UP, normal)
    side /= np.linalg.norm(side)
    other = np.cross(normal, side)
    # Keep a stem visible when either face turns edge-on to the camera.
    for axis in (side, other):
        span = axis * min(.009, radius * .105)
        points = [root - span, root + span, center + span, center - span]
        uv = [(.07, .04), (.18, .04), (.18, .78), (.07, .78)]
        mesh.face(points, uv, True, .66)
    start = rng.random() * math.tau
    heart = []
    for i in range(5):
        angle = start + math.tau * i / 5
        axis = math.cos(angle) * side + math.sin(angle) * other
        across = math.cos(angle) * other - math.sin(angle) * side
        length = radius * rng.uniform(.9, 1.1)
        rim = center + length * (.69 * axis + .36 * normal)
        tip = center + length * (.98 * axis + .27 * normal)
        edge = length * .5 * across
        curl = length * .25 * across
        mesh.face([center, rim - edge, tip - curl, tip + curl, rim + edge],
                  [(color, .04), (color - .09, .74), (color - .05, .98),
                   (color + .05, .98), (color + .09, .74)], True)
        heart.append(center + radius * (.28 * axis + .19 * normal))
    mesh.face(heart, [(.375, .5)] * 5, True)


def _shrub(mesh, rng, base, size, color):
    """Follow the round crown of a potted shrub."""
    start = rng.random() * math.tau
    for i in range(18):
        axis = _radial(start + 2.4 * i)
        reach = rng.uniform(.32, .61)
        rise = .67 - 1.13 * reach + rng.uniform(-.11, .16)
        root = base + size * (.21 * axis + .04 * _UP)
        tip = base + size * (axis * reach + _UP * rise)
        _leaf(mesh, rng, root, tip)
    for i in range(rng.randint(6, 9)):
        angle = start + 2.4 * i + rng.uniform(-.3, .3)
        axis = _radial(angle)
        reach = rng.uniform(.1, .49)
        rise = .39 * math.sqrt(1 - (reach / .54)**2) + rng.uniform(-.02, .04)
        center = base + size * (axis * reach + _UP * rise)
        node = .51 * base + .49 * center
        tip = node + size * (.23 * _radial(angle + .81) + .08 * _UP)
        _leaf(mesh, rng, node, tip)
        _rose(mesh, rng, base, center, size * rng.uniform(.07, .122), color)


def _potted(mesh, rng):
    """Match the small roses on the urns. Keep the old crown visible."""
    start = rng.random() * math.tau
    for i in range(12):
        angle = start + 2.4 * i + rng.uniform(-.25, .25)
        axis = _radial(angle)
        reach = .14 + .41 * (i / 11)**.75
        rise = 1.668 - 1.28 * reach**2 + rng.uniform(-.036, .042)
        center = reach * axis + rise * _UP
        root = .33 * reach * axis + 1.265 * _UP
        node = .26 * root + .74 * center
        for sign in (-1, 1):
            tip = node + .136 * _radial(angle + sign) - .035 * _UP
            _leaf(mesh, rng, node, tip)
        _rose(mesh, rng, root, center, rng.uniform(.038, .058), _PINK)


def _box(mesh, rng, offset):
    """The two balcony baskets share one origin on the window."""
    for i in range(6):
        x = (i - 2.5) * .241 + rng.uniform(-.04, .04)
        root = np.array([offset + x, .16, -.65])
        center = root + [rng.uniform(-.08, .08), rng.uniform(-.39, .36),
                         rng.uniform(-.44, -.33)]
        _rose(mesh, rng, root, center, rng.uniform(.105, .15),
              _IVORY if i % 3 == 0 else _PINK)
        for _ in range(3):
            tip = root + [rng.uniform(-.22, .22), rng.uniform(.13, .56),
                          rng.uniform(-.45, -.29)]
            _leaf(mesh, rng, root, tip)


def _hedge(mesh, rng, length):
    """Keep low sprays on the clipped edge. Leave the corners clear."""
    count = round(length * 5)
    for i in range(count):
        x = length * ((i + rng.uniform(.23, .77)) / count - .5)
        side = rng.choice((-1, 1))
        root = np.array([x, -.44, side * .145])
        for _ in range(2):
            tip = root + [rng.uniform(-.14, .14), rng.uniform(-.25, -.015),
                          side * rng.uniform(.13, .26)]
            _leaf(mesh, rng, root, tip)
        if rng.random() < .42:
            center = root + [rng.uniform(-.06, .06), rng.uniform(-.28, -.1),
                             side * rng.uniform(.12, .19)]
            _rose(mesh, rng, root, center, rng.uniform(.06, .1), _IVORY)


def planting(name, seed):
    """Make one local planting with stable variation by placement."""
    rng = random.Random(seed)
    mesh = bastok_arch.Mesh()
    if name in _HEDGES:
        _hedge(mesh, rng, 1.03 if name == '_ju_w05_h' else 2.38)
    elif name in _PLANTER:
        pale = rng.choice((-1.02, 0., 0., 1.02))
        for x in (-1.02, 0., 1.02):
            base = np.array([x, -.995, 0.])
            color = _IVORY if x == pale else _PINK
            _shrub(mesh, rng, base, rng.uniform(.98, 1.03), color)
    elif name in ('_ju_w01_h', '_ju_w011_h'):
        _potted(mesh, rng)
    else:
        _box(mesh, rng, 2.79 if name == '_ju_w11b_h' else 0.)
    return mesh


def garden(number, objects, models):
    """Require the surveyed cutout mesh before adding a planting."""
    plants = _PLANTS[number]
    for name, (key, sheet) in plants.items():
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and s['flags'] == 0x2000 and
                   s['tex_key'] == ('model', sheet) for s in subs):
            raise ValueError(f'Unexpected garden mesh {name} in {number}')
    mesh = bastok_arch.Mesh()
    for item in objects:
        name = item['name']
        if name in plants:
            part = planting(name, number * 65536 + item['index'])
            san_arch.place(mesh, part, item)
    if not mesh.tris:
        raise ValueError(f'No plants in zone {number}')
    result = mesh.primitive('roses', _sheet(), divisor=1)
    result['double_sided'] = True
    return result


def write_pack(game, out):
    """Publish the four zone meshes together or leave no pack."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        for number in _PLANTS:
            dat = zone.resolve_zone_dat(str(game), number)
            if not dat:
                raise ValueError(f'Cannot resolve zone {number}')
            objects, models, _, _ = zone.load_zone_dat(dat)
            part = garden(number, objects, models)
            folder = pack / 'zones' / str(number)
            folder.mkdir(parents=True)
            zone.write_zone_glb(folder / 'roses.glb', [part], 'ffxi')
            config = dict(meshes=[dict(file='roses.glb', space='ffxi')])
            (folder / 'zone.json').write_text(json.dumps(config) + '\n',
                                              encoding='utf-8')
            print(number, len(part['tris']), 'triangles')
        info = dict(name='Jeuno gardens', priority=219, version=1)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=pathlib.Path)
    parser.add_argument('--out', required=True, type=pathlib.Path)
    args = parser.parse_args()
    try:
        write_pack(args.game, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
