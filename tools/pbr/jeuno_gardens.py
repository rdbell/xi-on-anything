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
    """Paint the pollen into each cup so it sits flush at every angle."""
    y, x = np.mgrid[:64, :64] / 63
    rib = abs(2 * x - 1)
    veins = np.cos(31 * (y - .27 * rib + .09 * rib**2))
    blade = .61 + .43 * y - .18 * rib + .16 * np.exp(-rib * 12)
    leaf = (blade + .036 * veins)[..., None] * [123, 161, 77]
    stem = (.53 + .25 * y + .25 * np.sin(x * math.pi))[..., None]
    stem = stem * [119, 151, 66]

    radius = np.hypot(2 * x - 1, 2 * y - 1)
    angle = np.arctan2(2 * y - 1, 2 * x - 1)
    fold = np.cos(5 * angle + 1.7 * radius)
    vein = np.cos(15 * angle - 2 * radius)
    light = np.clip(radius * 1.27 + .12 * fold + .04 * vein - .08, 0, 1)
    pink = [145, 28, 57] + light[..., None] * [120, 158, 149]
    ivory = [181, 103, 57] + light[..., None] * [84, 143, 161]
    rim = np.clip((radius - .64) / .26, 0, 1)
    pink *= 1. - .175 * rim[..., None]
    disk = np.clip((.227 + .012 * np.cos(10 * angle) - radius) * 12, 0, 1)
    gold = [242, 176, 69] + np.cos(29 * radius)[..., None] * [4, 8, 9]
    petals = [p + (gold - p) * disk[..., None] for p in (pink, ivory)]
    rgb = np.hstack((leaf, stem, *petals))
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _radial(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _patch(mesh, points, uv, faces, tint):
    """Smooth the shading across each blade or whorl of petals."""
    triangles = np.array(faces)
    a, b, c = np.array(points)[triangles].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    normals = np.zeros_like(points)
    np.add.at(normals, triangles, cross[:, None, :])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    start = len(mesh.verts)
    mesh.verts.extend((p, n, tint, t) for p, n, t in zip(points, normals, uv))
    mesh.tris.extend(start + triangles[:, ::-1])


def _blade(mesh, points, tint):
    uv = [(.125, .02), (.015, .41), (.043, .74), (.125, .98),
          (.212, .74), (.235, .41)]
    faces = [(0, 1, 5), (5, 1, 2), (5, 2, 4), (4, 2, 3)]
    _patch(mesh, points, uv, faces, tint)


def _leaf(mesh, rng, root, tip, *, urn=False):
    """Bend the shoulders over the rim and twist the blade toward the tip."""
    reach = tip - root
    side = np.cross(_UP, reach)
    width = rng.uniform(.17, .26) * np.linalg.norm(reach)
    if urn:
        width *= 1.22
    side *= width / np.linalg.norm(side)
    shade = rng.uniform(.64, 1.)
    roll = (shade - .82) * 3.28
    edge = side + roll * width * _UP
    ridge = root + .41 * reach + _UP * width * 1.27
    shoulder = root + .74 * reach + _UP * width * 1.04
    points = [root, ridge - edge, shoulder - .69 * side, tip,
              shoulder + .78 * side, ridge + .92 * edge]
    _blade(mesh, points, (shade, shade, shade * .93, 1.))


def _stem(mesh, root, center, radius, side, other):
    # The crossed faces keep the stem visible when seen edge-on.
    for axis in (side, other):
        span = axis * min(.009, radius * .107)
        neck = .62 * span
        points = [root - span, root + span, center + neck, center - neck]
        uv = [(.265, .04), (.485, .04), (.485, .96), (.265, .96)]
        mesh.face(points, uv, True, .79)


def _leaflets(mesh, root, center, radius, axes):
    """Place alternate leaves on the exposed stems above the urn."""
    side, other, normal = axes
    for sign in (-1, 1):
        t = .78 + sign * .055
        node = root + t * (center - root)
        tip = node + radius * (2.27 * sign * side + .43 * _UP + .56 * other)
        wing = sign * radius * (.65 * other + .5 * normal)
        base = node + .42 * (tip - node) + .39 * radius * _UP
        edge = node + .74 * (tip - node) + .29 * radius * _UP
        points = [node, base - wing, edge - .58 * wing, tip,
                  edge + .67 * wing, base + .91 * wing]
        _blade(mesh, points, (.79, .81, .74, 1.))


def _petals(mesh, center, frame, start, outlines, color, tint, *, inner=False):
    """Share each petal's outer corner with the next to close the cup."""
    side, other, normal = frame
    scale = .17 if inner else .113
    points = [center]
    uv = [(color, .5)]
    faces = []
    for i, outline in enumerate(outlines):
        first = len(points)
        last = first + len(outline) if i < len(outlines) - 1 else 1
        if inner:
            faces.extend([(0, first, first + 1), (0, first + 1, first + 2),
                          (0, first + 2, last)])
        else:
            # Fold the broad lip over the chord between the two corners.
            mid = first + 2
            faces.extend([(0, first, last), (first, mid, last),
                          (first, first + 1, mid), (mid, mid + 1, last)])
        for offset, reach, height in outline:
            angle = (i + offset) * math.tau / len(outlines)
            axis = math.cos(start + angle) * side
            axis += math.sin(start + angle) * other
            points.append(center + reach * axis + height * normal)
            uv.append((color + scale * reach * math.cos(angle),
                       .5 + 4 * scale * reach * math.sin(angle)))
    _patch(mesh, points, uv, faces, tint)


def _rose(mesh, rng, root, center, radius, color, *, double=False):
    """Give urn roses a second ring. Leave the ivory flowers more open."""
    normal = center - root
    normal /= np.linalg.norm(normal)
    side = np.cross(_UP, normal)
    side /= np.linalg.norm(side)
    other = np.cross(normal, side)
    _stem(mesh, root, center, radius, side, other)
    axes = (side, other, normal)
    frame = radius * np.array(axes)
    start = rng.random() * math.tau
    if double:
        _leaflets(mesh, root, center, radius, axes)
        inner = [(-.5, .44, .49), (-.27, .58, .63), (.24, .55, .67)]
        _petals(mesh, center, frame, start + math.pi / 5, [inner] * 5,
                color, (1., .83, .79, 1.), inner=True)

    # Keep one length draw per petal so folds never move the next stem.
    folds = random.Random(start)
    pink = color == _PINK
    cup = folds.uniform(.39, .52) if pink else folds.uniform(.29, .42)
    edge = .32 if pink else .25
    petals = []
    for _ in range(5):
        length = rng.uniform(.93, 1.03)
        lift = cup + folds.uniform(-.064, .07)
        tilt = folds.uniform(-.054, .06)
        petals.append([(-.5, .8 if pink else .64, .67 * cup),
                       (-edge, .9 * length, lift - tilt),
                       (.025, length, lift - .052),
                       (edge, .91 * length, lift + tilt)])
    blush = folds.uniform(.76, 1.)
    tint = (1., blush, .52 + .48 * blush, 1.)
    _petals(mesh, center, frame, start, petals, color, tint)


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
            _leaf(mesh, rng, node, tip, urn=True)
        _rose(mesh, rng, root, center, rng.uniform(.038, .058), _PINK,
              double=True)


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
