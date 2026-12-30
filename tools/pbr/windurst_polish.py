"""Add lotuses, bank stones and carved trim to Windurst Woods.

Run with --game GAME --base WOODS_FLORA --out NEW.
Prepend NEW to FFXI_PBR_PACKS.
"""

import argparse
import json
import math
import pathlib
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import windurst_arch  # pylint: disable=wrong-import-position

ZONE = 241
_UP = np.array([0., -1., 0.])


def _out(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _turn(mesh, base, size, profile, shade, sides=8):
    angles = np.arange(sides)[:, None] * math.tau / sides
    circle = np.cos(angles) * _out(0.) - np.sin(angles) * _out(math.pi / 2)
    rings = [base + size * (h * _UP + r * circle) for h, r in profile]
    mesh.loft(rings, np.linspace(.02, .98, len(rings)),
              np.linspace(.02, .98, sides), shade)


def _finial(wood, cord, base, size):
    _turn(wood, base, size, [
        (-.07, .16), (0., .19), (.06, .19), (.11, .115), (.18, .1),
        (.24, .14), (.31, .128), (.42, .06), (.51, .018)], .56)
    _turn(cord, base, size, [(.071, .154), (.1, .15), (.13, .133),
                             (.161, .135), (.18, .109)], .93)


def _charm(wood, cord, knot, size):
    """String a double gourd between a hanging cord and a bound fringe."""
    _turn(cord, knot, size, [(-.23, .018), (.025, .018)], .97, 5)
    _turn(wood, knot, size, [
        (-.492, .027), (-.47, .077), (-.413, .096), (-.368, .077),
        (-.325, .042), (-.285, .064), (-.247, .055), (-.215, .023)], .59)
    _turn(cord, knot, size, [(-.44, .093), (-.412, .1), (-.392, .094)],
          1.08)
    _turn(cord, knot, size, [(-.56, .032), (-.53, .046), (-.5, .042),
                             (-.48, .028)], .86, 6)
    strand = np.array([_out(-j * math.pi / 2) for j in range(4)])
    for i in range(6):
        radial = _out(i * math.tau / 6)
        tip = knot + size * (.053 * radial - (.74 + .026 * (i % 3)) * _UP)
        root = knot + size * (.018 * radial - .54 * _UP)
        cord.loft([tip + .025 * size * strand, root + .016 * size * strand],
                  [.02, .98], [.02, .34, .66, .98], .84 + .07 * (i % 3))


def pavilion(wood, cord):
    """Cap the alternating wide and narrow bows of the outer frame."""
    for i in range(6):
        radial = _out(i * math.pi / 3 - math.pi / 2)
        crest = (4.4 if i % 2 else 4.25) * radial + 2.875 * _UP
        _finial(wood, cord, crest + .08 * _UP, .83)
        _charm(wood, cord, crest + .084 * radial - .04 * _UP, .96)


def stall(wood, cord):
    """Leave space beside the paper lantern on the right."""
    _finial(wood, cord, 2.836 * _UP, .63)
    for i in (0, 2, 4, 6, 8, 11):
        end = 1.269 * _out(i * math.pi / 6) + 1.951 * _UP
        _charm(wood, cord, end, .61)


def gate(wood, cord):
    """Hang from the front lip of each arch binding."""
    for sign in (-1, 1):
        for x, h in ((2.828, 6.828), (4., 4.)):
            knot = np.array([sign * x, -h, -20.265])
            _turn(wood, knot, 1., [(-.047, .145), (.047, .145)], .56)
            _charm(wood, cord, knot, 1.48)


def arch(wood, cord):
    """Keep the ends above the lower crossbar."""
    for sign in (-1, 1):
        _finial(wood, cord, np.array([2.5 * sign, -6.75, 0.]), 1.65)
        _charm(wood, cord, np.array([1.68 * sign, -5.44, 0.]), 1.22)


def posts(wood, cord):
    """Fit the paired approach posts without a crossbar."""
    for sign in (-1, 1):
        _finial(wood, cord, np.array([2.5 * sign, -4.05, 0.]), 1.65)


def _petal(mesh, base, radial, reach, height, width):
    """Curl the edges up along the fold and open the tip."""
    near = base + .35 * reach * radial + .19 * height * _UP
    far = base + .7 * reach * radial + .59 * height * _UP
    tip = base + reach * radial + height * _UP
    for sign in (-1, 1):
        edge = sign * np.cross(radial, _UP) + .24 * _UP
        a, b = near + .77 * width * edge, far + width * edge
        u = .5 + sign * .45
        for reverse in (False, True):
            mesh.face([base, near, a], [(.5, .02), (.5, .34), (u, .34)],
                      reverse)
            mesh.face([near, far, b, a],
                      [(.5, .34), (.5, .72), (u, .72), (u, .34)], reverse)
            mesh.face([far, tip, b], [(.5, .72), (.5, .98), (u, .72)],
                      reverse)


def _lotus(petals, gold, center, size, angle):
    rings = [(9, 1., .47, .27), (7, .73, .76, .23), (5, .41, .84, .16)]
    for count, reach, height, width in rings:
        for i in range(count):
            radial = _out(angle + i * math.tau / count)
            lift = height + .064 * math.sin(i * 4.1)
            _petal(petals, center, radial, size * reach, size * lift,
                   size * width)
        angle += 1.7
    _turn(gold, center, size, [(0., .1), (.49, .16), (.56, .12)], 1.32)


def _stone(mesh, rng, base, size):
    """Sink the stone below the waterline and wrap moss over its crown."""
    angle = rng.uniform(0, math.tau)
    rim = np.array([_out(angle - i * math.pi / 4) * rng.uniform(.85, 1.1)
                    for i in range(8)]) * [1., 1., .81]
    rings = [base + size * (r * rim + h * _UP + .18 * h * _out(angle))
             for h, r in ((-.42, .76), (.07, 1.), (.44, .85), (.69, .48))]
    shade = rng.uniform(.84, 1.14)
    uv = [.5 + .45 * rim[:, [0, 2]] * r for r in (.76, 1., .85, .48)]
    for j in range(3):
        for i in range(8):
            corners = [(j, i - 1), (j + 1, i - 1), (j + 1, i), (j, i)]
            mesh.face([rings[a][b] for a, b in corners],
                      [uv[a][b] for a, b in corners], True,
                      shade * (.55 + .18 * j))
    mesh.face(rings[-1], uv[-1], False, shade)


def banks(petals, gold, leaves, stones):
    """Use the existing river pads and the shallows by the bridge feet."""
    for x, y, z, size in [(-13.02, 1.5, 61, .21), (-3.55, 1.5, 62.9, .2),
                          (-6.85, 1.5, 69, .25)]:
        _lotus(petals, gold, np.array([x, y - .018, z]), size, z)
    for x, y, z, size in [
            (-13.26, 4, -52.38, .29), (-12.79, 4, -52.56, .16),
            (-15.01, 1.5, 66.7, .38), (-15.43, 1.5, 67.36, .26),
            (-17.56, 1.5, 71.36, .31), (-5.22, 1.5, 68.01, .29)]:
        center = np.array([x, y - .018, z])
        windurst_arch.pad(leaves, center, size, x)
        _lotus(petals, gold, center, size * .78, x)
        windurst_arch.pad(leaves, center + 1.6 * size * _out(.4),
                          size * .51, z)
    rng = np.random.default_rng(ZONE)
    for x, y, z, size in [
            (-13.83, 4, -52.23, .25), (-13.69, 4, -52.58, .19),
            (-13.89, 4, -52.01, .145), (-16., 4, -51.24, .39),
            (-14.72, 1.5, 63.78, .69), (-14.81, 1.5, 64.64, .37),
            (-15.66, 1.5, 66.13, .47), (-16.4, 1.5, 68.72, .64),
            (-16.93, 1.5, 69.47, .46), (-17.35, 1.5, 70., .24),
            (-19.51, 1.5, 72.84, .66), (-19.98, 1.5, 73.63, .43),
            (-3.25, 1.5, 64.85, .58), (-3.56, 1.5, 65.56, .36),
            (-4.32, 1.5, 67.71, .4), (-5.96, 1.5, 69.11, .51),
            (-6.54, 1.5, 69.61, .3), (-8.69, 1.5, 71.82, .68),
            (-9.04, 1.5, 72.51, .38)]:
        _stone(stones, rng, np.array([x, y, z]), size)


def _crop(textures, name, key, box):
    actual, width, height, pixels = textures['model', name]
    if actual != key:
        raise ValueError(f'Unknown texture for {name}')
    return Image.frombytes('RGBA', (width, height), pixels).crop(box)


def _petal_colors():
    colors = np.array([[221, 141, 93], [255, 235, 189], [255, 228, 213],
                       [227, 132, 155]])
    steps = np.linspace(0, 1, 48)
    rows = [np.interp(steps, [0., .32, .68, 1.], c) for c in colors.T]
    return Image.fromarray(np.array(rows, dtype=np.uint8).T[:, None, :])


def build(source):
    """Check the host meshes before fitting the trim."""
    objects, models, textures, _ = source
    profiles = {
        'wi_hand20': (0x941bf0f59d334095, None),
        'wi_misr04': (0x3995e57f480fa5e1, None),
        'wi_fountain00': (0xbbc7377648fe6cf4, None),
        'wi_h_tent00': (0x5b561ea48f2f854a, pavilion),
        'wi_h_yatai': (0x3f14bffb8e6e0d13, stall),
        'wi_h_gate03': (0x7dc3bbb0de630f37, gate),
        'wi_k_arch08': (0xf324d53adeedd722, arch),
        'wi_k_arch09': (0xa6e0bd94525d20ef, posts),
    }
    wood, cord = bastok_arch.Mesh(), bastok_arch.Mesh()
    for name, (key, recipe) in profiles.items():
        if not any(s['mesh_hash'] == key and not s['flags']
                   for s in models[name]['subs']):
            raise ValueError(f'Unknown mesh for {name}')
        if recipe:
            for obj in objects:
                if obj['name'] == name:
                    start, knot = len(wood.verts), len(cord.verts)
                    recipe(wood, cord)
                    wood.place(obj, start)
                    cord.place(obj, knot)
    petals, gold, leaves, stones = (bastok_arch.Mesh() for _ in range(4))
    banks(petals, gold, leaves, stones)
    timber = _crop(textures, 't_win28d', 0x81422894b70d373d, (77, 32, 126, 246))
    weave = _crop(textures, 't_win28d', 0x81422894b70d373d, (17, 4, 34, 94))
    leaf = _crop(textures, 'win_m01c', 0x62870c89f628fa77, (71, 74, 89, 89))
    rock = _crop(textures, 't_win17d', 0x3173482aa1670e0c, (4, 24, 98, 121))
    pollen = Image.new('RGB', (4, 4), (247, 169, 61))
    along = Image.Transpose.TRANSPOSE
    return [wood.primitive('carvings', timber.transpose(along), divisor=1),
            cord.primitive('weave', weave.transpose(along)),
            petals.primitive('lotus', _petal_colors(), divisor=1),
            gold.primitive('pollen', pollen),
            leaves.primitive('pads', leaf, divisor=1),
            stones.primitive('stones', rock)]


def write_pack(base, out, prims):
    """Carry the grass map and both zone meshes into the first manifest."""
    src = base / 'zones' / str(ZONE)
    cfg = json.loads((src / 'zone.json').read_text(encoding='utf-8'))
    expected = dict(terrain_y=20, short_grass=True,
                    marsh_grass=['d138df29b58c6e00'],
                    meshes=[dict(file='woods.glb', space='ffxi'),
                            dict(file='flora.glb', space='ffxi')])
    if cfg != expected:
        raise ValueError('Expected Windurst Woods flora and craft')
    if not prims or any(not p['tris'] for p in prims):
        raise ValueError('Incomplete Windurst trim')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(ZONE)
        folder.mkdir(parents=True)
        for name in ('marsh.png', 'woods.glb', 'flora.glb'):
            shutil.copyfile(src / name, folder / name)
        zone.write_zone_glb(folder / 'polish.glb', prims, 'ffxi')
        cfg['meshes'].append(dict(file='polish.glb', space='ffxi'))
        (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
        info = dict(name='Windurst Woods lotus and charms', version=1,
                    priority=220)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if (args.out.exists() or args.out.is_symlink() or
            args.out.resolve().is_relative_to(args.game.resolve()) or
            args.out.resolve().is_relative_to(args.base.resolve())):
        parser.error('Choose a new output outside the game and base pack')
    dat = zone.resolve_zone_dat(str(args.game), ZONE)
    if not dat:
        parser.error('Cannot resolve Windurst Woods')
    prims = build(zone.load_zone_dat(dat))
    write_pack(args.base, args.out, prims)
    for prim in prims:
        print(f"{prim['mat_name']} {len(prim['tris'])} triangles")


if __name__ == '__main__':
    main()
