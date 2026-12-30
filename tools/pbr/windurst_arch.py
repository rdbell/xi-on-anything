"""Add timber frames and bank plants to Windurst Woods.

Run with --game GAME --terrain WOODS_TUFTS --out NEW.
Prepend NEW to FFXI_PBR_PACKS.
The pack adds one world mesh. All source draws stay in place.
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

ZONE = 241
_UP = np.array([0., -1., 0.])
_FRONT = np.array([0., 0., -1.])


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _radial(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _sections(path, guide):
    """Bisect each bend so both lengths share a cut."""
    along = _unit(np.diff(path, axis=0))
    axes = _unit(np.vstack((along[0], along[1:] + along[:-1], along[-1])))
    side = _unit(np.cross(axes, guide))
    return side, np.cross(side, axes)


def _beam(mesh, path, radius, guide=_FRONT, square=False):
    path = np.asarray(path)
    side, face = _sections(path, guide)
    if square:
        profile = np.array([(1, .74), (.74, 1), (-.74, 1), (-1, .74),
                            (-1, -.74), (-.74, -1), (.74, -1), (1, -.74)])
    else:
        angle = np.arange(10) * math.tau / 10
        profile = np.column_stack((np.cos(angle), np.sin(angle)))
    rings = path[:, None] + radius * (
        side[:, None] * profile[:, :1] + face[:, None] * profile[:, 1:])
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    u = np.r_[0., lengths.cumsum()] / 2.4
    mesh.loft(rings, u, np.linspace(.02, .98, len(profile)), .61)


def _binding(mesh, center, axis, radius):
    """Turn the cord over the lip of the joint at both ends."""
    axis = _unit(axis)
    guide = _FRONT if abs(axis @ _FRONT) < .9 else _UP
    side = _unit(np.cross(axis, guide))
    face = np.cross(side, axis)
    angle = np.arange(8)[:, None] * math.tau / 8
    section = side * np.cos(angle) + face * np.sin(angle)
    profile = [(-.72, 1.01), (-.58, 1.17), (-.39, 1.17),
               (0., 1.08), (.39, 1.17), (.58, 1.17), (.72, 1.01)]
    rings = [center + radius * (axis * h + r * section) for h, r in profile]
    mesh.loft(rings, [.01, .15, .3, .5, .7, .85, .99],
              np.linspace(0, 1, 8), .96)


# Half spans through the four-sided joints of the inner and outer frames.
# The two openings alternate around the pavilion.
_SPANS = (
    (((0, -3.55, -3.1), (1.15, -3.117, -3.15), (2.275, -1.908, -3.3)),
     ((0, -2.875, -4.25), (1.05, -2.617, -4.125), (2.1, -1.708, -3.85)),
     (2.625, 0, -3.425)),
    (((0, -3.525, 3.125), (.581, -3.201, 3.25), (1.058, -1.958, 3.875)),
     ((0, -2.875, 4.4), (.567, -2.626, 4.375), (1.058, -1.658, 4.3)),
     (1.4, 0, 4.15)),
)


def pavilion(wood, cord):
    """Join the two bows of each opening at their common feet."""
    for angle in np.arange(3) * math.tau / 3:
        right, back = _radial(angle), _radial(angle + math.pi / 2)
        for inner, outer, foot in _SPANS:
            bows = []
            for span in (inner, outer):
                half = np.array((*span, foot))
                whole = np.vstack((half[:0:-1] * [-1, 1, 1], half))
                path = whole @ np.stack((right, -_UP, back))
                bows.append(path)
                _beam(wood, path, .114, back)
                for i in (1, 2, 4, 5):
                    _binding(cord, path[i], path[i + 1] - path[i - 1], .12)
            for i in range(1, 6):
                _beam(wood, [bows[0][i], bows[1][i]], .076, right)
            for end in (0, -1):
                _binding(cord, bows[0][end] + _UP * .125, _UP, .14)


def stall(wood, cord):
    """Follow the twelve radial seams and the three counter posts."""
    top = _UP * 2.6
    rim = [_UP * 1.951 + _radial(i * math.tau / 12) * 1.269
           for i in range(12)]
    for i, end in enumerate(rim):
        _beam(wood, [top, end], .037, _UP)
        _beam(wood, [rim[i - 1], end], .043, _UP)
        _binding(cord, end, end - top, .049)
    for x in (-.745, 0., .745):
        base = np.array([x, -.818, 0.])
        _beam(wood, [base, base + 1.29 * _UP], .078)
        for h in (.12, 1.09):
            _binding(cord, base + h * _UP, _UP, .08)


def counter(wood, unused_cord):
    """Seat each bracket in the stone above the shutter, clear of the signs."""
    for sign in (-1, 1):
        x = sign * .82
        _beam(wood, [(sign * .995, -4.215, -.115), (x, -4.46, -.115)],
              .042, square=True)
        _beam(wood, [(x, -4.405, -.119), (x, -4.54, -.119)], .06,
              square=True)
        _beam(wood, [(sign * .995, -4.46, -.113), (sign * .62, -4.46, -.113)],
              .046, square=True)


def gate(wood, cord):
    """Line the inside edge of the stone arch."""
    arc = [(4 * math.cos(a), -4 - 4 * math.sin(a), -19.985)
           for a in np.linspace(0, math.pi, 9)]
    path = np.array([(4, 0, -19.985), *arc, (-4, 0, -19.985)])
    _beam(wood, path, .137)
    for i in range(1, 10, 2):
        _binding(cord, path[i], path[i + 1] - path[i - 1], .145)


def walkway(wood, cord, paths):
    """Cap the exposed edges. Leave each crossing open."""
    for edge in paths:
        path = np.array([(x, -4.23, z) for x, z in edge])
        _beam(wood, path, .102, _UP)
        for a, b in zip(path, path[1:]):
            _binding(cord, a + .12 * (b - a), b - a, .105)


def _approach(wood, cord):
    walkway(wood, cord, [
        [(-7.245, -3), (-6.171, -1.929), (-4.196, .046), (-1.871, 2.371),
         (.755, 5), (4.752, 5.005)],
        [(-4.755, -9), (-1.929, -6.171), (.046, -4.196), (2.371, -1.871),
         (3.245, -1), (4.752, -1.005)],
    ])


def _landing(wood, cord):
    walkway(wood, cord, [
        [(-7.248, 3.005), (-3.005, 7.248), (3.005, 7.248), (7.25, 3),
         (12, 3), (16, 3), (20, 3)],
        [(-7.248, -3.005), (-3.005, -7.248), (-3, -16), (-3, -20)],
        [(3, -20), (3, -16), (3.005, -7.248), (7.248, -3.005), (12, -3),
         (16, -3), (20, -3)],
    ])


def _leaf(mesh, points, shade):
    uv = [(.5, .98), (.03, .52), (.5, .02), (.97, .52)]
    for reverse in (True, False):
        mesh.face(points, uv[:len(points)], reverse, shade)


def reeds(mesh, root, size, rng):
    """Bend each blade away from the clump and taper it to a point."""
    for i in range(16):
        out = _radial(i * 2.4)
        width = np.cross(out, _UP) * size * rng.uniform(.014, .031)
        base = root + out * size * rng.uniform(.01, .23)
        high = _UP * size * rng.uniform(.62, 1.31)
        spread = out * size * rng.uniform(.12, .55)
        mid = base + .61 * high + .21 * spread
        tip = base + high + spread
        shade = rng.uniform(.53, 1.03)
        _leaf(mesh, [base - width, mid - width, mid + width, base + width],
              shade * .85)
        _leaf(mesh, [mid - width, tip, mid + width], shade)


def fern(mesh, root, size):
    """Put paired leaflets along the arch of each frond."""
    for i in range(7):
        out = _radial(i * 2.4)
        across = np.cross(_UP, out)
        length = size * (.84 + .16 * math.cos(i * 5))
        prev = root
        for j in range(1, 7):
            t = j / 6
            p = root + length * (out * t + _UP * t * (1.9 - 1.58 * t))
            width = across * .013 * size
            _leaf(mesh, [prev - width, p - width, p + width, prev + width],
                  .84)
            prev = p
            if j == 1:
                continue
            for sign in (-1, 1):
                span = length * (.31 - .21 * t)
                tip = p + span * (out + across * sign + .21 * _UP)
                mid = (p + tip) / 2 + .025 * size * _UP
                edge = out * .067 * size
                _leaf(mesh, [p, mid - edge, tip, mid + edge], .92 + .21 * t)


def pad(mesh, center, radius, turn):
    """Leave a narrow notch and lift the rim above the water."""
    rim = []
    for angle in np.linspace(turn, turn + 5.92, 15):
        rise = .06 + .035 * math.sin(angle * 3)
        rim.append(center + radius * (_radial(angle) + rise * _UP))
    for a, b in zip(rim, rim[1:]):
        mesh.face([center, a, b], [(.05, .95), (.75, .02), (.96, .21)],
                  True, 1.08)


def banks(blades, leaves):
    """Use the river and lower channel waterlines in world space."""
    rng = np.random.default_rng(241)
    reaches = [
        ((-13.5, 1.5, 56), (-14.5, 1.5, 63), (.52, .66, .73, .92)),
        ((-14.5, 1.5, 63), (-16.5, 1.5, 68.5), (.09, .24, .73)),
        ((-2.5, 1.5, 56), (-2.5, 1.5, 62.5), (.64, .76, .84)),
        ((-2.5, 1.5, 62.5), (-4.125, 1.5, 67.75), (.08, .2, .65)),
        ((-4.125, 1.5, 67.75), (-8, 1.5, 71), (.36, .49, .91)),
        ((-15.75, 4, -48), (-16.083, 4, -52.036), (.58, .73, .89)),
    ]
    for start, end, positions in reaches:
        for t in positions:
            root = np.array(start) * (1 - t) + np.array(end) * t
            size = rng.uniform(1.03, 1.64) if root[1] < 4 else .96
            reeds(blades, root - .19 * _UP, size, rng)
    for x, y, z in [(-14.92, .413, 60), (-15.6, .368, 63.2),
                    (-1.7, .425, 61.5), (-2.82, .455, 66.1),
                    (-17.14, 3, -51.63),
                    (52.25, -2.25, 105.75), (52, -2.172, 95.4),
                    (-17.25, .403, 68), (-3.3, .428, 68), (-6.7, .382, 71),
                    (-2, .47, 63), (-14.9, .454, 61), (-15.5, .42, 63.5)]:
        fern(leaves, np.array([x, y + .06, z]), rng.uniform(.58, .93))
    for x, y, z in [(-13.02, 1.5, 61), (-3.55, 1.5, 62.9),
                    (-6.85, 1.5, 69), (-14.95, 4, -51.68)]:
        for dx, dz, r in [(0, 0, .29), (.47, .23, .192), (-.25, .41, .14)]:
            pad(leaves, np.array([x + dx, y - .018, z + dz]), r,
                rng.uniform(0, math.tau))


def _crop(textures, name, key, box):
    actual, width, height, pixels = textures['model', name]
    if actual != key:
        raise ValueError(f'Unknown texture for {name}')
    return Image.frombytes('RGBA', (width, height), pixels).crop(box)


def build(source):
    """Match the reviewed meshes before applying their local profiles."""
    objects, models, textures, _ = source
    wood, cord, blades, leaves = (bastok_arch.Mesh() for _ in range(4))
    recipes = {
        'wi_h_tent00': (0x5b561ea48f2f854a, pavilion),
        'wi_h_yatai': (0x3f14bffb8e6e0d13, stall),
        'wi_h_gate03': (0x7dc3bbb0de630f37, gate),
        'wi_bri08h': (0xf0b5b87e66d2fd22, _approach),
        'wi_bri09h': (0x782f12ca8f26baae, _landing),
        'wi_h_auc_cou': (0xbc91db432854d9f6, counter),
    }
    for obj in objects:
        name = obj['name']
        if name not in recipes:
            continue
        key, recipe = recipes[name]
        if not any(s['mesh_hash'] == key and not s['flags']
                   for s in models[name]['subs']):
            raise ValueError(f'Unknown mesh for {name}')
        start, knot = len(wood.verts), len(cord.verts)
        recipe(wood, cord)
        wood.place(obj, start)
        cord.place(obj, knot)
    banks(blades, leaves)
    timber = _crop(textures, 't_win28d', 0x81422894b70d373d, (77, 32, 126, 246))
    rope = _crop(textures, 't_win14d', 0xc9d54b202b570c7b, (66, 40, 79, 46))
    grass = _crop(textures, 'win_ku02', 0x151d490061142a15, (25, 97, 30, 120))
    leaf = _crop(textures, 'win_m01c', 0x62870c89f628fa77, (71, 74, 89, 89))
    along = Image.Transpose.TRANSPOSE
    return [wood.primitive('timber', timber.transpose(along), divisor=1),
            cord.primitive('lashings', rope.transpose(along), divisor=1),
            blades.primitive('reeds', grass, divisor=1),
            leaves.primitive('leaves', leaf, divisor=1)]


def write_pack(terrain, out, prims):
    """The first zone manifest owns the grass map as well as the meshes."""
    base = terrain / 'zones' / str(ZONE)
    cfg = json.loads((base / 'zone.json').read_text(encoding='utf-8'))
    expected = dict(terrain_y=20, short_grass=True,
                    marsh_grass=['d138df29b58c6e00'])
    if cfg != expected or any(base.glob('*.glb')):
        raise ValueError('Expected the Windurst Woods grass pack')
    if not prims or any(not p['tris'] for p in prims):
        raise ValueError('Incomplete Windurst trim')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(ZONE)
        folder.mkdir(parents=True)
        zone.write_zone_glb(folder / 'woods.glb', prims, 'ffxi')
        shutil.copyfile(base / 'marsh.png', folder / 'marsh.png')
        cfg['meshes'] = [dict(file='woods.glb', space='ffxi')]
        (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
        info = dict(name='Windurst Woods timber and reeds', version=1,
                    priority=218)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--terrain', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if (args.out.exists() or args.out.is_symlink() or
            args.out.resolve().is_relative_to(args.game.resolve())):
        parser.error('Choose a new output outside the game')
    dat = zone.resolve_zone_dat(str(args.game), ZONE)
    if not dat:
        parser.error('Cannot resolve Windurst Woods')
    prims = build(zone.load_zone_dat(dat))
    write_pack(args.terrain, args.out, prims)
    for prim in prims:
        print(f"{prim['mat_name']} {len(prim['tris'])} triangles")


if __name__ == '__main__':
    main()
