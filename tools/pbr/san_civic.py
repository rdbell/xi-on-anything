"""Fit stone moldings, market fittings and ivy to Southern San d'Oria.

Run with --game GAME --base TRIM_PACK --out NEW and the HD packs in
FFXI_PBR_PACKS. Prepend NEW to that list.
"""

import argparse
import json
import math
import os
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

_ZONE = 230
_SOURCES = {
    'obj_taru': 0x00a8e935d6cfda2c,
    'obj_box02': 0x55d4759721a01af6,
    'ro_box': 0x79d55b77676e1bb9,
    'ro_tubo02': 0x67b53088a5304761,
    'mid_03s': 0x6bdb8ed7d9c2646a,
    'piller_01': 0x9b9c1a29c91760fb,
    'piller_02': 0x1aa216ec3a018869,
    'obj_kadan01': 0xe426bf08c9a8540f,
    'obj_mihari': 0x5aea8816a13948a7,
}
_MARKET = {
    'obj_taru': {537, 538, 539, 540, 541, 542, 563, 564, 575, 582, 1480},
    'obj_box02': {133, 576, 577, 583, 584, 585, 586},
    'ro_tubo02': {74, 880, 1261},
}
# Front corners with paving at the foot of the buttress.
_CORNERS = {
    589: (-1, 1), 665: (-1, 1), 702: (-1, 1), 710: (-1,), 712: (1,),
    728: (1,), 802: (-1,), 1203: (1,), 1282: (1,), 1285: (-1,),
}
_DOWN = np.array([0., 1., 0.])


def _unit(v):
    return v / np.linalg.norm(v)


def _strip(mesh, rings, shade, size=None):
    """Join profiles along the exposed faces. Both edges enter the source."""
    v = np.linspace(.04, .96, len(rings[0]))
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        if size:
            # Keep the stone grain at the same scale on the short returns.
            u = .01
            end = u + np.linalg.norm(b[0] - a[0]) / size[0]
            spans = np.linalg.norm(np.diff(a, axis=0), axis=1)
            v = .03 + np.cumsum(np.r_[0, spans]) / size[1]
        else:
            u = i / (len(rings) - 1)
            end = (i + 1) / (len(rings) - 1)
        for j, (top, bottom) in enumerate(zip(v, v[1:])):
            mesh.face([a[j], b[j], b[j + 1], a[j + 1]],
                      [(u, top), (end, top), (end, bottom), (u, bottom)],
                      True, shade)


def _turn(mesh, center, profile, count, shade):
    rings = []
    for a in np.arange(count) * math.tau / count:
        radial = np.array([math.sin(a), 0, math.cos(a)])
        rings.append([center + r * radial + y * _DOWN for r, y in profile])
    _strip(mesh, rings + rings[:1], shade)


def _rivet(mesh, center, front):
    side = np.cross(_DOWN, front)
    rim = [center + .024 * (math.cos(a) * side + math.sin(a) * _DOWN)
           for a in np.arange(6) * math.tau / 6]
    for a, b in zip(rim, rim[1:] + rim[:1]):
        mesh.face([center + .006 * front, a, b],
                  [(.5, .16), (.2, .28), (.8, .28)], True, 1.)
        mesh.face([a - .012 * front, b - .012 * front, b, a],
                  [(.2, .7), (.8, .7), (.8, .15), (.2, .15)], True, .82)


def barrel(mesh):
    """Follow the two painted bands on the rounded market staves."""
    # The closest pair of casks has 95.3 cm between axes.
    upper = ((.421, -.94), (.451, -.939), (.462, -.926),
             (.475, -.853), (.449, -.839))
    lower = [(r, -1.2 - y) for r, y in reversed(upper)]
    for profile in (upper, lower):
        _turn(mesh, np.zeros(3), profile, 32, .78)
    for a in np.arange(6) * math.tau / 6:
        radial = np.array([math.sin(a), 0, math.cos(a)])
        for y in (-.891, -.309):
            _rivet(mesh, .47 * radial + y * _DOWN, radial)
    _turn(mesh, np.array([.14, -1.16, 0]),
          ((.043, .003), (.046, -.022), (.069, -.022), (.079, .005)),
          16, .9)


def _rail(mesh, a, b, width, depth, shade):
    """Bevel the four edges along the grain."""
    axis = _unit(np.subtract(b, a))
    side = _unit(np.cross(axis, _DOWN))
    down = np.cross(side, axis)
    cut = min(width, depth) * .38
    profile = ((-width + cut, -depth), (width - cut, -depth),
               (width, -depth + cut), (width, depth - cut),
               (width - cut, depth), (-width + cut, depth),
               (-width, depth - cut), (-width, -depth + cut))
    section = np.array([x * side + y * down for x, y in profile])
    mesh.loft([a + section, b + section], [.02, .98], [.05, .95] * 4, shade)


def bins(mesh):
    """Each tray has its own skew and shares the slope of the stand."""
    for x, z, dx, dz in ((-1.184, -.548, 0, 0), (-.589, -.534, .01, -.005),
                         (.054, -.548, -.043, .02), (.625, -.522, .053, -.026)):
        front = np.array([x, 1.472, z])
        back = np.array([x + dx, 1.246, z + 1.063])
        across = np.array([.512, 0, dz])
        for t in (.035, .965):
            _rail(mesh, front + across * t, back + across * t, .026, .038,
                  .54)
        for end in (front, back):
            _rail(mesh, end, end + across, .037, .037, .52)
    for y, z in ((1.63, -.555), (1.96, -.555), (1.38, .632)):
        _rail(mesh, [-1.28, y, z], [1.28, y, z], .045, .043, .51)
    for x in (-1.26, 1.26):
        _rail(mesh, [x, 1.626, -.564], [x, 1.374, .648], .048, .043, .53)


def straps(mesh):
    """Seat iron straps across the ends of the market crate cleats."""
    for side in (-1, 1):
        for x in (-.69, .69):
            for y in (-1.47, -.18):
                z = side * .835
                _rail(mesh, [x - .065, y, z], [x + .065, y, z],
                      .01, .073, .69)
                _rivet(mesh, np.array([x, y, z + side * .015]),
                       np.array([0, 0, side]))


def pottery(mesh, z, top, radius, height):
    """Roll a lip over the six-sided mouth and loop handles to the shoulder."""
    center = np.array([.003, top, z])
    rim = ((-.068, .014), (-.047, -.019), (-.012, -.026),
           (.008, -.014), (.012, .013), (-.04, .048))
    _turn(mesh, center, [(radius + r, y) for r, y in rim], 20, .87)
    for sign in (-1, 1):
        path = np.array([[radius - .04, .017], [radius + .048, .011],
                         [.316, height * .126], [.36, height * .32],
                         [.36, height * .56],
                         [.315, height * .8], [.22, height]])
        path[:, 0] *= sign
        rings = []
        for point, tangent in zip(path, np.gradient(path, axis=0)):
            x, y = point
            dx, dy = _unit(tangent)
            normal = np.array([-dy, dx, 0])
            rings.append([center + [x, y, .034 * math.sin(a)] +
                          normal * (.032 * math.cos(a))
                          for a in np.arange(6) * math.tau / -6])
        mesh.loft(rings, np.linspace(.01, .99, len(rings)),
                  [.05, .35, .65, .95, .65, .35], .85)


def arch(mesh):
    """Run two fillets along the polygonal arch above the lanterns."""
    # Miter the sloping sides against the horizontal crown.
    rings = []
    for x, y, dx, dy in ((16.99, -1.8, -1.25, 0), (18.49, -3.8, -.5, -1),
                         (21.49, -3.8, .5, -1), (22.99, -1.8, 1.25, 0)):
        rings.append([np.array([x + dx * d, y + dy * d, 21.37 + z])
                      for d, z in ((.65, -.03), (.608, .046), (.53, .046),
                                   (.49, .01), (.295, .01), (.24, .089),
                                   (.115, .089), (.047, -.025))])
    for end in (0, -1):
        stop = [v + [0, .067, -.102] for v in rings[end]]
        rings.insert(0 if end == 0 else len(rings), stop)
    _strip(mesh, rings, 1., (3.5, 1.1))
    sections = []
    for z, inset in ((21.34, 0), (21.485, 0), (21.528, .047)):
        sections.append(np.array([
            [19.62 + inset, -4.58 + inset, z],
            [19.766 + inset, -3.76 - inset, z],
            [20.214 - inset, -3.76 - inset, z],
            [20.36 - inset, -4.58 + inset, z]]))
    for a, b in zip(sections, sections[1:]):
        for i in range(4):
            mesh.face([a[i - 1], b[i - 1], b[i], a[i]],
                      [(.1, .1), (.3, .1), (.3, .9), (.1, .9)], True, .96)
    mesh.face(sections[-1], [(.2, .08), (.23, .92), (.4, .92), (.43, .08)],
              False, 1.)


def _leaf(mesh, root, axis, side, tint, lobed):
    """Fold each blade along the midrib and curl its tip away from the wall."""
    front = _unit(np.cross(axis, side))
    if lobed:
        edge = [(-.41, -.06), (-.47, .25), (-.29, .39), (-.42, .53),
                (0, 1), (.42, .53), (.29, .39), (.47, .25), (.41, -.06)]
    else:
        edge = [(-.26, .42), (0, 1), (.26, .42)]
    mid = root + .36 * axis + .11 * np.linalg.norm(axis) * front
    points = [root + x * side + y * axis for x, y in [(0, 0)] + edge]
    for i, (a, b) in enumerate(zip(points, points[1:] + points[:1])):
        mesh.face([mid, a, b], [(.45, .4), (.19, .09), (.75, .86)], True,
                  tint * (.88 if i < len(points) / 2 else 1.))


def sprig(mesh, rng, origin, height):
    """A crooked runner and two shorter shoots share one crevice."""
    for lean, scale in ((.18, 1), (-.68, .62), (1.13, .38)):
        count = round(8 * scale)
        last = np.array(origin)
        for i in range(1, count + 1):
            rise = height * i * scale / count
            x = lean * rise + .034 * math.sin(11 * rise + lean)
            p = origin + np.array([x, -rise, -.027 - .014 * math.sin(i)])
            for side in (-1, 1):
                offset = np.array([.009 * side, 0, .009])
                mesh.face([last, last + offset, p + offset, p],
                          [(0, 0), (0, 1), (1, 1), (1, 0)], True, .37)
            length = rng.uniform(.104, .163) * (1 - .34 * i / count)
            angle = rng.uniform(.36, 1.38) * (-1)**i
            axis = np.array([math.sin(angle), math.cos(angle), -.36])
            side = np.array([math.cos(angle), -math.sin(angle), .12])
            _leaf(mesh, p, axis * length, side * length,
                  rng.uniform(.59, .98), True)
            last = p
    for _ in range(5):
        root = origin + np.array([rng.uniform(-.45, .45), 0, -.049])
        for _ in range(6):
            a = rng.uniform(-1.55, 1.55)
            size = rng.uniform(.06, .172)
            axis = np.array([math.sin(a), -rng.uniform(.42, 1), -math.cos(a)])
            side = np.array([math.cos(a), 0, math.sin(a)])
            _leaf(mesh, root, size * axis, size * side,
                  rng.uniform(.46, .85), False)


def _plants(mesh, item):
    index = item['index']
    name = item['name']
    rng = random.Random(index)
    local = bastok_arch.Mesh()
    if name in ('piller_01', 'piller_02'):
        y = 2 if name == 'piller_02' else 0
        for side in _CORNERS.get(index, ()):
            sprig(local, rng, (side * .96, y, -1.613), rng.uniform(.51, .8))
    elif name == 'mid_03s':
        # The gate faces positive Z. The other roots face negative Z.
        item = dict(item, scale=np.array(item['scale']) * [1, 1, -1])
        for x in (16.38, 23.58):
            sprig(local, rng, (x, 2, -21.38), rng.uniform(.49, .73))
    elif name == 'obj_kadan01' and index in (121, 1417, 1418, 1419):
        sprig(local, rng, (0, 0, 0), .51)
        # Wrap the roots around the outside of the tree bed.
        curved = []
        for (x, y, z), normal, color, uv in local.verts:
            angle = .62 * x / 1.09 + 1.83
            c, s = math.cos(angle), math.sin(angle)
            rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            position = [0, -.49 + .56 * y, -1.09 + .62 * z] @ rotation
            curved.append((position, normal @ rotation, color, uv))
        local.verts = curved
    elif name == 'obj_mihari' and index in (470, 471):
        sprig(local, rng, (2.146, 2, -2.464), .59)
    if local.tris:
        san_arch.place(mesh, local, item)


def _crop(packs, key, bounds):
    for pack in packs:
        path = pack / 'materials' / f'{key}_albedo.dds'
        if path.is_file():
            with Image.open(path) as sheet:
                return sheet.crop(tuple(round(f * n) for f, n in
                                        zip(bounds, sheet.size * 2)))
    raise ValueError(f'Missing HD texture {key}')


def build(objects, models, packs):
    """Fit only the surveyed source meshes, including mirrored placements."""
    for name, key in _SOURCES.items():
        if not any(sub['mesh_hash'] == key and not sub['flags']
                   for sub in models.get(name, {}).get('subs', [])):
            raise ValueError(f'Missing reviewed mesh for {name}')
    iron, wood, clay, blue, trim, ivy = [bastok_arch.Mesh() for _ in range(6)]
    recipes = [('mid_03s', trim, arch),
               ('obj_taru', iron, barrel), ('obj_box02', iron, straps),
               ('ro_box', wood, bins)]
    for name, mesh, recipe in recipes:
        local = bastok_arch.Mesh()
        recipe(local)
        for item in objects:
            if item['name'] != name:
                continue
            if name in _MARKET and item['index'] not in _MARKET[name]:
                continue
            san_arch.place(mesh, local, item)
    for item in objects:
        if (item['name'] == 'ro_tubo02' and
                item['index'] in _MARKET['ro_tubo02']):
            for target, shape in ((clay, (.445, -1.094, .213, .399)),
                                  (blue, (-.29, -.803, .192, .224))):
                local = bastok_arch.Mesh()
                pottery(local, *shape)
                san_arch.place(target, local, item)
        if item['name'] in _SOURCES:
            _plants(ivy, item)
    boards = _crop(packs, '49c59c9b9bc01674', (.51, 0, .741, 1))
    boards = boards.transpose(Image.Transpose.TRANSPOSE)
    parts = [wood.primitive('rails', boards)]
    for mesh, label, key, box in (
            (iron, 'iron', '49c59c9b9bc01674', (.01, .054, .49, .07)),
            (clay, 'clay', '47f063a9a2a035af', (.55, .42, .94, .6)),
            (blue, 'glaze', '47f063a9a2a035af', (.03, .084, .47, .24)),
            (trim, 'arch', 'd0f66cf7ec7bde34', (.04, .865, .96, .98)),
            (ivy, 'ivy', '900e96f3b0da628c', (.1, .14, .41, .3))):
        part = mesh.primitive(label, _crop(packs, key, box))
        if mesh is iron:
            part.update(metallic=.56, roughness=.72)
        if mesh is ivy:
            part['double_sided'] = True
        parts.append(part)
    return parts


def write_pack(game, base, out):
    """Keep the source manifest intact and mount the extended one."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')
    source = base / 'zones' / str(_ZONE)
    manifest = source / 'zone.json'
    config = json.loads(manifest.read_bytes())
    files = ('detail.glb', 'trim.glb')
    if config != dict(meshes=[dict(file=f, space='ffxi') for f in files]):
        raise ValueError('Expected the garden and trim pack')
    dat = zone.resolve_zone_dat(str(game), _ZONE)
    if not dat:
        raise ValueError(f'Cannot resolve zone {_ZONE}')
    objects, models, _, _ = zone.load_zone_dat(dat)
    packs = [pathlib.Path(p) for p in
             os.getenv('FFXI_PBR_PACKS', '').split(os.pathsep) if p]
    parts = build(objects, models, packs)
    if any(not part['tris'] for part in parts):
        raise ValueError('Incomplete civic mesh')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        original = pack / 'zones' / str(_ZONE)
        active = pack / 'civic' / str(_ZONE)
        original.mkdir(parents=True)
        active.mkdir(parents=True)
        shutil.copyfile(manifest, original / 'zone.json')
        for name in files:
            shutil.copyfile(source / name, original / name)
            shutil.copyfile(original / name, active / name)
        zone.write_zone_glb(active / 'civic.glb', parts, 'ffxi')
        config['meshes'].append(dict(file='civic.glb', space='ffxi'))
        (active / 'zone.json').write_text(json.dumps(config) + '\n', 'utf-8')
        info = dict(name="Southern San d'Oria courtyard", version=1,
                    priority=219, zones_dir='civic')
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
