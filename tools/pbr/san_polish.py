"""Plant Southern San d'Oria's tree beds and fit forged iron to the fixtures.

Run with --game GAME --base CIVIC_PACK --out NEW. Prepend NEW to
FFXI_PBR_PACKS. Only the first matching zone manifest is loaded.
"""

import argparse
import json
import math
import pathlib
import random
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import san_arch  # pylint: disable=wrong-import-position

_UP = np.array([0., -1., 0.])
_X = np.array([1., 0., 0.])
_Z = np.array([0., 0., 1.])
_CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
_FLOWERS = (
    ('boxwood', (41, 62, 27), (121, 154, 65)),
    ('crimson', (108, 15, 26), (237, 63, 66)),
    ('gold', (177, 78, 15), (255, 206, 79)),
)
_FILES = ('detail.glb', 'trim.glb', 'civic.glb')
_SOURCES = {
    'obj_kadan01': (0xfdf2b57a93037410, (121, 1417, 1418)),
    'mid_04': (0x4562375896e53155, (11,)),
    'obj_box02': (0x55d4759721a01af6, (576, 577, 583, 584, 585, 586)),
    'obj_light': (0xaeb08823743e08c8, (807, 808, 850, 851, 856, 857, 1123,
                                       1124, 1146, 1152, 1155, 1189)),
    'myroom_01': (0x4e033cb5a6f56fee, (155, 543)),
    'board_myroom01': (0x76a6e05cdcdcf36c, (1454,)),
}


def _radial(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def _blade(mesh, base, axis, side, fold, shade):
    """Fold a leaf or petal along its center, with the pale edge at the tip."""
    mid = base + .55 * axis
    corners = [base, mid - side, base + axis, mid + side]
    uv = [(.5, .03), (.02, .63), (.5, .97), (.98, .63)]
    for i in range(4):
        mesh.face([mid + fold, corners[i - 1], corners[i]],
                  [(.5, .57), uv[i - 1], uv[i]], True, shade)


def _bloom(petals, gold, tip, angle, radius):
    outward = _radial(angle)
    normal = .8 * _UP + .6 * outward
    across = np.cross(_UP, outward)
    along = np.cross(normal, across)
    rim = []
    for i in range(5):
        a = i * math.tau / 5 + angle
        ray = math.cos(a) * along + math.sin(a) * across
        _blade(petals, tip, radius * (ray + .51 * normal),
               .42 * radius * np.cross(normal, ray), -.16 * radius * normal,
               .95 if i % 2 else .83)
        rim.append(tip + radius * .28 * ray)
    for a, b in zip(rim, rim[1:] + rim[:1]):
        gold.face([tip + .39 * radius * normal, a, b],
                  [(.5, .94), (.1, .51), (.9, .51)], True)


def _spray(garden, rng, root, index):
    leaves, crimson, gold = garden
    phase = rng.uniform(0, math.tau)
    for i in range(6):
        angle = phase + i * 2.4
        direction = _radial(angle)
        height = rng.uniform(.32, .43) if i < 2 else rng.uniform(.19, .32)
        stem = height * _UP + direction * (.065 + .024 * i)
        side = np.cross(_UP, direction)
        for edge in (side, direction):
            width = .007 * edge
            leaves.face([root - width, root + width, root + stem + width,
                         root + stem - width],
                        [(0, 0), (1, 0), (1, .6), (0, .6)], True, .54)
        for j in range(8):
            reach = _radial(angle + j * 2.4)
            length = rng.uniform(.095, .152) * (1 - .04 * j)
            _blade(leaves, root + (.19 + .1 * j) * stem,
                   length * (reach + .55 * _UP),
                   length * .36 * np.cross(_UP, reach),
                   length * .12 * _UP, rng.uniform(.57, .96))
        if i == 0 or (i == 1 and index % 3 == 1):
            petals = gold if (index + 2 * i) % 4 == 0 else crimson
            _bloom(petals, gold, root + stem, angle, rng.uniform(.058, .08))


def garden_parts(item):
    """Use the soil plane inside the octagonal rim or along the lawn curb."""
    garden = [bastok_arch.Mesh() for _ in range(3)]
    rng = random.Random(item['index'])
    if item['name'] == 'obj_kadan01':
        for i in range(9):
            angle = (i + rng.uniform(-.21, .21)) * math.tau / 9
            root = rng.uniform(.51, .59) * _radial(angle) + .592 * _UP
            _spray(garden, rng, root, i)
    elif item['name'] == 'mid_04':
        # Local to the western lawn. The path runs diagonally into the steps.
        for i, (x, z) in enumerate(((-21., 18.23), (-20.68, 18.51),
                                    (-20.58, 17.88), (-20.27, 18.69),
                                    (-19.97, 19.06), (-19.53, 19.36),
                                    (-16.67, 19.46), (-16.41, 19.16),
                                    (-16.14, 19.52), (-15.89, 19.28))):
            _spray(garden, rng, np.array([x, 2.11, z]), i)
    else:
        raise ValueError('Unknown planting bed')
    return garden


def _bar(mesh, path, side, width, depth, shade=.84):
    """Bend rectangular stock along a flat curve."""
    rings = []
    for p, tangent in zip(path, np.gradient(path, axis=0)):
        normal = np.cross(side, tangent)
        offset = depth * normal / np.linalg.norm(normal)
        across = width * side
        rings.append([p - across - offset, p + across - offset,
                      p + across + offset, p - across + offset])
    mesh.loft(rings, np.linspace(.02, .98, len(rings)), [.1, .9, .1, .9],
              shade)


def _link(mesh, center, axis):
    rings = []
    for a in np.arange(8) * math.tau / 8:
        radial = math.cos(a) * axis + math.sin(a) * _UP
        point = center + .036 * radial + .023 * math.sin(a) * _UP
        offset = .01 * np.cross(axis, _UP)
        rings.append([point + s * .01 * radial + t * offset
                      for s, t in _CORNERS])
    for left, right in zip(rings, rings[1:] + rings[:1]):
        for j in range(4):
            mesh.face([left[j - 1], right[j - 1], right[j], left[j]],
                      [(.1, .1), (.9, .1), (.9, .9), (.1, .9)], True)


def hanger(mesh):
    """Return a hook over the lid. The upright joins the lamp's backplate."""
    _bar(mesh, [[0, -.354, -.033], [0, -.795, -.033],
                [0, -.946, -.083], [0, -1.005, -.201],
                [0, -1.006, -.317], [0, -.963, -.369],
                [0, -.913, -.351], [0, -.9, -.28],
                [0, -.936, -.25]], _X, .024, .018)
    _bar(mesh, [[0, -.643, -.034], [0, -.756, -.095],
                [0, -.828, -.165], [0, -.885, -.18],
                [0, -.926, -.15], [0, -.92, -.111]], _X, .016, .014)
    for i, axis in enumerate((_X, _Z, _X)):
        _link(mesh, np.array([0, -.657 - .091 * i, -.28]), axis)


def _stud(mesh, center, radius):
    rim = [center + radius * (math.cos(a) * _X + math.sin(a) * _UP)
           for a in np.arange(6) * math.tau / 6]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        mesh.face([center - .59 * radius * _Z, a, b],
                  [(.5, .92), (.1, .29), (.9, .29)], True)


def hinges(mesh):
    """Step over the top cleat and taper each strap onto the crate face."""
    for x in (-.303, .303):
        _bar(mesh, [[x - .098, -1.509, -.849], [x + .098, -1.509, -.849]],
             _UP, .033, .032)
        rings = []
        for y, z, width in ((-1.5, -.84, .069), (-1.398, -.84, .066),
                            (-1.365, -.788, .052), (-1.258, -.788, .042),
                            (-1.218, -.788, .061), (-1.16, -.788, .009)):
            rings.append(np.array([[x + s * width, y, z + t * .012]
                                   for s, t in _CORNERS]))
        mesh.loft(rings, np.linspace(.02, .98, len(rings)),
                  [.1, .9, .1, .9], .71)
        for y, z in ((-1.441, -.852), (-1.231, -.8)):
            _stud(mesh, np.array([x, y, z]), .026)


def portcullis(mesh, center=False):
    """Bind the wooden teeth and cap the two crossbar joints on each one."""
    positions = (-1.1, -2.2, 0) if center else (-1.1, -2.2)
    for x in positions:
        z = -2.439 if x else -2.4
        for y in (-9.6, -8.4, -7.72):
            _bar(mesh, [[x - .223, y, z - .118],
                        [x + .223, y, z - .118]],
                 _UP, .105, .044)
            _stud(mesh, np.array([x, y, z - .162]), .099)
        rings = []
        for y, w in ((-7.64, .208), (-7.12, .047), (-7.014, .009)):
            rings.append(np.array([[x + s * w, y, z + t * .115]
                                   for s, t in _CORNERS]))
        mesh.loft(rings, [.1, .75, .98], [.1, .9, .1, .9])


def sign(mesh):
    """Follow the pitch of the wooden balcony sign outside its crest."""
    for x in (-.72, .72):
        _bar(mesh, [[x, -7.37, -9.962], [x, -6.04, -9.824]],
             _X, .061, .046)
        for y, z in ((-7.23, -9.99), (-6.19, -9.882)):
            _stud(mesh, np.array([x, y, z]), .052)


def _ramp(start, end):
    strip = np.linspace(start, end, 32, dtype=np.uint8)
    return Image.fromarray(np.repeat(strip[:, None, :], 8, axis=1))


def build(objects, models):
    """Check the surveyed meshes and placements before fitting the parts."""
    by_id = {obj['index']: obj for obj in objects}
    garden = [bastok_arch.Mesh() for _ in range(3)]
    iron = bastok_arch.Mesh()
    metal = {'obj_light': hanger, 'obj_box02': hinges,
             'board_myroom01': sign}
    for name, source in _SOURCES.items():
        key, indices = source
        if not any(sub['mesh_hash'] == key and not sub['flags']
                   for sub in models.get(name, {}).get('subs', ())):
            raise ValueError(f'Missing reviewed mesh for {name}')
        local = bastok_arch.Mesh()
        if name in metal:
            metal[name](local)
        for index in indices:
            item = by_id.get(index)
            if not item or item['name'] != name:
                raise ValueError(f'Unexpected placement for {name}')
            if name == 'myroom_01':
                # Both halves share a single central tooth.
                teeth = bastok_arch.Mesh()
                portcullis(teeth, center=item['scale'][0] > 0)
                san_arch.place(iron, teeth, item)
            elif name in metal:
                san_arch.place(iron, local, item)
            else:
                for target, part in zip(garden, garden_parts(item)):
                    san_arch.place(target, part, item)
    parts = []
    for mesh, (label, start, end) in zip(garden, _FLOWERS):
        part = mesh.primitive(label, _ramp(start, end))
        part['double_sided'] = True
        parts.append(part)
    forged = iron.primitive('iron', _ramp((61, 54, 50), (123, 117, 109)))
    forged.update(metallic=.61, roughness=.68)
    return parts + [forged]


def write_pack(game, base, out):
    """Preserve both prior zone directories and mount a complete mesh list."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')
    source = base / 'civic' / '230'
    config = json.loads((source / 'zone.json').read_bytes())
    if config != dict(meshes=[dict(file=f, space='ffxi') for f in _FILES]):
        raise ValueError("Expected the Southern San d'Oria civic pack")
    dat = zone.resolve_zone_dat(str(game), 230)
    if not dat:
        raise ValueError('Cannot resolve zone 230')
    objects, models, _, _ = zone.load_zone_dat(dat)
    parts = build(objects, models)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        for folder in ('zones', 'civic'):
            shutil.copytree(base / folder / '230', pack / folder / '230')
        active = pack / 'polish' / '230'
        active.mkdir(parents=True)
        for name in _FILES:
            shutil.copyfile(source / name, active / name)
        zone.write_zone_glb(active / 'polish.glb', parts, 'ffxi')
        config['meshes'].append(dict(file='polish.glb', space='ffxi'))
        (active / 'zone.json').write_text(json.dumps(config) + '\n', 'utf-8')
        info = dict(name="Southern San d'Oria royal gardens", version=1,
                    priority=220, zones_dir='polish')
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)
    for part in parts:
        print(part['mat_name'], len(part['tris']), 'triangles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('--game', '--base', '--out'):
        parser.add_argument(arg, type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        write_pack(args.game, args.base, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
