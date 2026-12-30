"""Fit market cloth, ironwork and beveled trim to Southern San d'Oria.

Run with --game GAME --out NEW and the HD packs in FFXI_PBR_PACKS.
Prepend NEW to that list. Zone configs stop at the first match, so this
pack also builds the garden mesh with the original san_detail recipe.
"""

import argparse
import json
import math
import os
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageEnhance

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import san_detail  # pylint: disable=wrong-import-position

ZONE = 230
_DOWN = np.array([0., 1., 0.])
_STAIRS = {
    'mid_04': 0x71f0e553592dc969,
    'mid_05': 0x6d5defc3feaf881b,
    'rig_02': 0x32136c235b80e075,
    'step_03': 0xcd085793d7b5e4b4,
}
_PROPS = {
    'obj_light': (0xaeb08823743e08c8, 'komono2'),
    'obj_kadan01': (0xe426bf08c9a8540f, 'kadan'),
    'obj_box02': (0x55d4759721a01af6, 'komono0'),
    'ro_tent': (0xcdb7cea015fbf66e, 'tent0'),
    '_flag': (0x921c0fd3b7ea9435, 'hata'),
}


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def place(mesh, part, item):
    """Copy a local part, including the mirrored half of the terrace."""
    matrix = zone.make_trs_row(*item['pos'], *item['rot'], *item['scale'])
    basis = np.array(matrix).reshape(4, 4)[:3, :3]
    normals = np.linalg.inv(basis).T
    start = len(mesh.verts)
    for point, normal, color, uv in part.verts:
        mesh.verts.append((point @ basis + item['pos'],
                           _unit(normal @ normals), color, uv))
    faces = np.array(part.tris) + start
    if np.linalg.det(basis) < 0:
        faces = faces[:, ::-1]
    mesh.tris.extend(faces)


def _beam(mesh, a, b, width, height, shade):
    """Cut the grain along the length of a rail or diagonal brace."""
    axis = _unit(np.subtract(b, a))
    side = _unit(np.cross(axis, _DOWN))
    down = np.cross(side, axis)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    section = corners[:, :1] * side * width + corners[:, 1:] * down * height
    mesh.loft([a + section, b + section], [.02, .98], [.1, .9, .1, .9],
              shade)


def lantern(mesh):
    """Seat the collars above and below the luminous glass."""
    square = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]])
    for y in (-.62, -.052):
        rings = [square * r + [0, y + h, -.28]
                 for h, r in ((0, .119), (.016, .148), (.06, .134))]
        mesh.loft(rings, [.1, .3, .8], [.15, .85, .15, .85], .73)
    _beam(mesh, [0, .265, -.014], [0, .055, -.218], .03, .034, .66)


def banner(cloth, iron):
    """Leave the original crest exposed between the folds and the hem."""
    folds, border = [], []
    u = np.linspace(1 / 128, 63 / 128, 12)
    for t in np.linspace(0, 1, len(u)):
        x = .109 + 1.332 * t
        bow = math.sin(math.pi * t)
        fold = math.sin(6 * math.pi * t + .45 * bow)
        gather = (1 + fold) * bow
        top = .062 + .009 * gather
        depth = .068 + .038 * gather
        hem = 4.715 + .052 * bow + .01 * fold
        upper = ((-top, 0), (top, 0), (depth, .29), (.058, .93),
                 (-.058, .93), (-depth, .29))
        lower = ((-.059, 4.585), (.059, 4.585), (depth, hem - .08),
                 (depth - .009, hem), (.009 - depth, hem), (-depth, hem - .08))
        for rings, profile in ((folds, upper), (border, lower)):
            rings.append([np.array([x, y, z]) for z, y in profile])
    cloth.loft(folds, u, [.25, .25, .296, .399, .399, .296], .83)
    cloth.loft(border, u, [.98, .98, .989, .998, .998, .989], .88)
    angle = np.arange(8) * math.tau / 8
    circle = np.stack((np.zeros(8), np.sin(angle), np.cos(angle)), axis=1)
    ends = [circle * .086 + [x, 0, 0] for x in (.048, 1.55)]
    iron.loft(ends, [.04, .96], np.linspace(.1, .9, 8), .82)


def stall(cloth, wood):
    """Drape the striped edge between the posts and brace the open ends."""
    for side in (-1, 1):
        x = .035 + side * 2.492
        section = np.array([[-.09, -.11], [.09, -.11], [.11, -.09],
                            [.11, .09], [.09, .11], [-.09, .11],
                            [-.11, .09], [-.11, -.09]])
        for z in (-3.067, -.575, 1.918):
            post = [np.array([(x + dx, y, z + dz) for dx, dz in section])
                    for y in (-1.41, 1.47)]
            wood.loft(post, [.01, .99], [.1, .9, .95, .15] * 2, .55)
        _beam(wood, [x, -1.357, -3.12], [x, -1.357, 1.975],
              .109, .093, .56)
        for z, direction in ((-3.065, 1), (1.915, -1)):
            _beam(wood, [x, -.64, z], [x, -1.33, z + .64 * direction],
                  .073, .07, .53)
        rings = []
        for t in np.linspace(0, 1, 17):
            z = -3.16 + 5.17 * t
            wave = math.sin(8 * math.pi * t)
            y = -1.21 + .19 * math.sin(2 * math.pi * t)**2 + .018 * wave
            curl = .047 * wave + .034 * side
            profile = ((-.042, -1.44), (.042, -1.44), (curl + .025, y),
                       (curl - .025, y))
            rings.append([np.array([x + side * .145 - dx, dy, z])
                          for dx, dy in profile])
        cloth.loft(rings, np.linspace(.02, .96, len(rings)),
                   [.866, .866, .998, .998], .77)


def cleats(mesh):
    """Keep the crate battens below the stacking plane."""
    for side in (-1, 1):
        z = side * .797
        for y in (-1.472, -.178):
            _beam(mesh, [-.776, y, z], [.776, y, z], .037, .064, .56)
        _beam(mesh, [-.736, -.227, z], [.736, -1.42, z], .032, .058, .52)


def planter(mesh):
    """Meet the rounded stone from geometry_sandoria above the turf."""
    profile = ((.937, -.678), (.937, -.73), (.961, -.751),
               (1.053, -.751), (1.079, -.726), (1.079, -.679))
    angles = np.linspace(0, math.tau, 33)
    rings = [np.array([(r * math.sin(a), y, r * math.cos(a))
                       for r, y in profile]) for a in angles]
    rings[-1] = rings[0]
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        for j in range(1, len(profile)):
            u = i / 16
            v = j * .13
            mesh.face([a[j - 1], b[j - 1], b[j], a[j]],
                      [(u, v), (u + 1 / 16, v), (u + 1 / 16, v + .13),
                       (u, v + .13)], True)


def risers(rows):
    """Join the top edges of the riser strips, leaving the ramps open."""
    edges = {}
    for tri in rows:
        if not .22 < np.ptp(tri[:, 1]) < .35:
            continue
        # The riser occupies sixteen texels below the painted tread.
        if abs(np.ptp(tri[:, 8]) - .03125) > .002:
            continue
        edge = tri[tri[:, 1] == tri[:, 1].min(), :3]
        if len(edge) == 2:
            a, b = edge
            if np.cross(b - a, _DOWN) @ tri[:, 3:6].mean(0) < 0:
                a, b = b, a
            edges[tuple(a)] = tuple(b)
    for first in sorted(set(edges) - set(edges.values())):
        path = [first]
        while path[-1] in edges:
            path.append(edges.pop(path[-1]))
        # The source splits straight treads at each texture seam.
        axes = _unit(np.diff(path, axis=0))
        turns = np.linalg.norm(np.diff(axes, axis=0), axis=1) > .001
        yield np.array(path)[np.r_[True, turns, True]]


def coping(mesh, path, width, rise):
    """Miter a shallow bevel around each turn in the stair."""
    spans = np.diff(path, axis=0)
    sides = _unit(np.cross(spans, _DOWN))
    mid = (sides[:-1] + sides[1:]) / 2
    cuts = np.vstack([sides[0], mid / (mid * mid).sum(1)[:, None], sides[-1]])
    lip = rise * .51
    profile = np.array([[-width, .012], [-width + .03, -rise],
                        [-.012, -rise], [lip, .008], [lip * .75, .025],
                        [-.016, .053]])
    rings = [p + cut * profile[:, :1] + _DOWN * profile[:, 1:]
             for p, cut in zip(path, cuts)]
    u = np.cumsum(np.r_[0, np.linalg.norm(spans, axis=1)]) / 8
    mesh.loft(rings, u, [.18, .27, .66, .72, .79, .84])


def stairs(mesh, name, rows):
    """Fit the edging to the treads and the bordering low walls."""
    for path in risers(rows):
        coping(mesh, path, .113, .01)
    if name == 'mid_04':
        paths = [[(-20, 1.667, 20), (-20, 0, 26.667)]]
    elif name == 'rig_02':
        paths = [[(-5.99, 2, -18.01), (.01, 2, -12.01),
                  (3.859, 2, -11.859)],
                 [(-11.859, 2, 3.859), (-12, 2, 0), (-18, 2, -6)]]
    elif name == 'step_03':
        paths = [[(19, 2, -13), (15, 0, -9)], [(17, 0, -7), (21, 2, -11)]]
    else:
        paths = []
    for path in paths:
        coping(mesh, np.array(path), .225, .069)


def _source(models, name, key, sheet):
    for sub in models.get(name, {}).get('subs', []):
        if (sub['mesh_hash'] == key and not sub['flags'] and
                sub['tex_key'] == ('model', sheet)):
            return geometry.triangles(sub)
    raise ValueError(f'Missing reviewed mesh for {name}')


def _sheet(packs, key, box):
    for pack in packs:
        path = pack / 'materials' / f'{key}_albedo.dds'
        if path.is_file():
            with Image.open(path) as image:
                return image.crop(tuple(round(f * n) for f, n in
                                        zip(box, image.size * 2)))
    raise ValueError(f'Missing HD texture {key}')


def _parts(models, stone, cloth, wood, silk, iron):
    for name, (key, sheet) in _PROPS.items():
        _source(models, name, key, sheet)
    lamp, rim, box = [bastok_arch.Mesh() for _ in range(3)]
    flag, rod, fabric, beam = [bastok_arch.Mesh() for _ in range(4)]
    lantern(lamp)
    planter(rim)
    cleats(box)
    banner(flag, rod)
    stall(fabric, beam)
    parts = {'obj_kadan01': [(stone, rim)], 'obj_light': [(iron, lamp)],
             'obj_box02': [(wood, box)], '_flag': [(silk, flag), (iron, rod)],
             'ro_tent': [(cloth, fabric), (wood, beam)]}
    for name, key in _STAIRS.items():
        trim = bastok_arch.Mesh()
        stairs(trim, name, _source(models, name, key, 'jimeni_0'))
        parts[name] = [(stone, trim)]
    return parts


def build(objects, models, textures, packs):
    """Bake only the reviewed props and stairs into world coordinates."""
    stone, cloth, wood, silk, iron = [bastok_arch.Mesh() for _ in range(5)]
    parts = _parts(models, stone, cloth, wood, silk, iron)
    for item in objects:
        name = item['name']
        if name == 'obj_light' and item['scale'][0] != 1:
            continue
        if name == 'obj_box02' and item['index'] not in (
                133, 576, 577, 583, 584, 585, 586):
            continue
        for mesh, part in parts.get(name, ()):
            place(mesh, part, item)
    key, w, h, rgba = textures['model', 'hata']
    if key != 0xa34b3b09bff8de8c:
        raise ValueError('Unexpected banner texture')
    crest = Image.frombytes('RGBA', (w, h), rgba)
    limestone = _sheet(packs, '29aecb37af7211e2', (0, .645, 1, .716))
    boards = _sheet(packs, '49c59c9b9bc01674', (.51, 0, .741, 1))
    boards = boards.transpose(Image.Transpose.TRANSPOSE)
    boards = ImageEnhance.Brightness(boards).enhance(1.85)
    metal = _sheet(packs, 'd7d5ceb1c56a11ad', (.32, .11, .6, .23))
    canvas = _sheet(packs, '6c0a173788fdc3f8', (0, 0, .5, 1))
    return [stone.primitive('coping', limestone),
            cloth.primitive('canvas', canvas, divisor=8),
            wood.primitive('timber', boards),
            silk.primitive('banner', crest, divisor=1),
            iron.primitive('iron', metal)]


def write_pack(game, out):
    """Keep the garden and architectural meshes in one zone config."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')
    dat = zone.resolve_zone_dat(str(game), ZONE)
    if not dat:
        raise ValueError(f'Cannot resolve zone {ZONE}')
    packs = [pathlib.Path(p) for p in
             os.getenv('FFXI_PBR_PACKS', '').split(os.pathsep) if p]
    objects, models, textures, _ = zone.load_zone_dat(dat)
    trim = build(objects, models, textures, packs)
    gardens = san_detail.geometry(objects, models, textures)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(ZONE)
        folder.mkdir(parents=True)
        meshes = []
        for file, parts in [('detail.glb', gardens), ('trim.glb', trim)]:
            if any(not part['tris'] for part in parts):
                raise ValueError(f'Incomplete mesh in {file}')
            zone.write_zone_glb(folder / file, parts, 'ffxi')
            meshes.append(dict(file=file, space='ffxi'))
        cfg = dict(meshes=meshes)
        (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
        info = dict(name="Southern San d'Oria trim", version=1, priority=218)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)
    for part in trim:
        print(part['mat_name'], len(part['tris']), 'triangles')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        write_pack(args.game, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
