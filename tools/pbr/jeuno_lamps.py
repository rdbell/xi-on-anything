"""Fit bronze brackets and amber glass to Jeuno's street lamps.

Run with --game GAME --out NEW. Use --base PACK to keep earlier zone
meshes such as the gardens. Prepend NEW to FFXI_PBR_PACKS.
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
from pbr import san_arch  # pylint: disable=wrong-import-position

_X, _DOWN, _Z = np.eye(3)
# The fog pass draws each halo this far above its light in world space.
_FOG_LIFT = 1.5
# These game lights sit between the gate lamps. Keep their light on
# the stone without drawing bright spots over the carved emblems.
_GATE_LIGHTS = {
    244: ((13.617, -3.088, -16.004), (8.966, -2.988, -18.802)),
    245: ((4.606, -2.921, 23.865), (7.298, -2.921, 22.159)),
    246: ((-122.464, -2.713, -2.268), (-122.209, -2.813, 2.318)),
}
# Ru'Lude has eight spare lights. The side doors share a light between
# their sconces. The passages need a wider pool to reach the steps.
_COURT_DOORS = ((20.620, 6.5, -36.256), (-19.932, 6.5, -50.210))
_PASSAGES = ((-3.201, -.7, 26.371), (3.142, -.7, 26.326),
             (54.103, 7., -73.002), (43.836, 7.1, -73.017))
_COURT_LIGHTS = _COURT_DOORS + _PASSAGES + (
    (3.931, 6.5, -63.809), (.053, -2.589, -105.715), (.039, -.046, 126.224))
_IRON = ((.02, .03), (.02, .97), (.48, .97), (.48, .03))
_PANE = ((.02, .02), (.02, .98), (.98, .98), (.98, .02))
_BRASS = tuple((u + .5, v) for u, v in _IRON)
_FIXTURES = {
    243: {'_lamp04': (0xd31ceae85493a5e4, 'lamp'),
          '_lamp01': (0x5ede080edd466809, 'map07'),
          '_lamp02': (0xbfa45a1734d1a8c2, 'map07')},
    244: {'gaitou01': (0xcfc348538f01214d, 'bronze'),
          'lanp2': (0x053d9a8823aafc51, 'bronze'),
          'lamp': (0xd67d70406882c46f, 'komono_2')},
    245: {'gaitou01': (0x3aa85317bf07a033, 'cho_01'),
          'gaitou02': (0x3691f125f6654c83, 'cho_01'),
          'lamp': (0x6631c5e7f4d4c150, 'cho_01'),
          'lamp2': (0x370a59573f8de0e3, 'cho_01'),
          'lamp3': (0x2fe42b64a9ae318e, 'cho_01')},
    246: {'gaitou01': (0xff510d1e5ac7fae2, 't'),
          'lamp': (0x37638a647905c351, 'l'),
          'lamp2': (0x8767761fcd9b6a8b, 'l')},
}


def _metal():
    """Keep warm, rubbed edges over dark iron and weathered brass."""
    y, x = np.mgrid[:64, :64] / 63
    grain = np.random.default_rng(41).standard_normal(x.shape)
    patina = .92 + .08 * np.sin(17 * x + y * 9) + .055 * grain
    rim = np.exp(-((abs(x - .5) - .43) * 19)**2)
    tone = (patina + .28 * rim)[..., None]
    sheet = np.hstack((tone * [73, 66, 59], tone * [153, 121, 78]))
    return Image.fromarray(np.clip(sheet, 0, 255).astype(np.uint8))


def _glass():
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    glow = np.exp(-1.7 * (x * x + .4 * y * y))[..., None]
    panes = [118, 68, 31] + glow * [132, 148, 115]
    return Image.fromarray(panes.astype(np.uint8))


def _radial(angle):
    return math.cos(angle) * _X + math.sin(angle) * _Z


def _turn(mesh, center, profile, uv=_IRON, sides=8):
    """Turn the profile from top to bottom in game coordinates."""
    axes = np.array([_radial(math.tau * i / sides) for i in range(sides)])
    levels = [center + h * _DOWN + r * axes for h, r in profile]
    for top, bottom in zip(levels, levels[1:]):
        for i in range(sides):
            mesh.face([top[i - 1], bottom[i - 1], bottom[i], top[i]], uv,
                      True)


def _band(mesh, center, radius, width):
    profile = [(-1, .83), (-.64, 1), (.64, 1), (1, .83)]
    _turn(mesh, center, [(y * width, r * radius) for y, r in profile], _BRASS)


def _bar(mesh, path, axis, width):
    """Sweep square stock along a curve in a vertical plane."""
    side = np.cross(_DOWN, axis)
    across = np.cross(np.gradient(path, axis=0), side)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    rings = [p + width * np.array([side + v, side - v, -side - v, v - side])
             for p, v in zip(path, across)]
    mesh.loft(rings, np.linspace(.03, .45, len(rings)), [.05, .95] * 2,
              cap_uv=_IRON)


def _scroll(mesh, start, axis, scale):
    """Curl the end of a forged brace back toward the post."""
    points = [(0., 0.), (.11, -.045), (.25, -.19)]
    for t in np.linspace(-2.3, 2.6, 13):
        radius = .24 - (t + 2.3) * .037
        points.append((.42 + radius * math.cos(t),
                       -.38 + radius * math.sin(t)))
    path = [start + scale * (z * axis + y * _DOWN) for z, y in points]
    _bar(mesh, path, axis, .025 * scale)


def _pendant(metal, glass, center, radius, height):
    """Frame the original diamond with a crown, four ribs and a finial."""
    def shape(profile):
        return [(y * height, r * radius) for y, r in profile]

    _turn(glass, center, shape([(-.66, .55), (0, 1.09), (.73, .45)]),
          _PANE)
    _turn(metal, center, shape([(-1.08, .16), (-.91, .4), (-.63, .72),
                                (-.57, .46)]))
    _turn(metal, center, shape([(.67, .38), (.72, .51), (1.06, .09)]))
    _band(metal, center, 1.155 * radius, .083 * height)
    for i in range(4):
        axis = _radial(i * math.pi / 2)
        path = [center + h * _DOWN + r * axis for h, r in
                shape([(-.67, .56), (0., 1.07), (.74, .43)])]
        _bar(metal, path, axis, .085 * radius)


def _post(metal, glass):
    center = np.array([0., -6.184, .825])
    _pendant(metal, glass, center, .216, .416)
    _scroll(metal, -6.03 * _DOWN, _Z, .89)
    _scroll(metal, -6.71 * _DOWN, -_Z, .69)
    for y, radius, width in [(-6.03, .147, .07), (-3., .167, .09),
                             (-2.32, .48, .075), (-1.19, .48, .065)]:
        _band(metal, _DOWN * y, radius, width)
    return center


def _garden(metal, glass):
    """The three arms of the garden post descend in a spiral."""
    for i in range(3):
        axis = _radial(math.pi + i * math.tau / 3)
        top = -4.396 + .26 * i
        center = axis * .622 + top * _DOWN
        _turn(glass, center, [(0., .168), (.326, .129)], _PANE)
        _turn(metal, center, [(-.178, .042), (-.06, .159), (0., .205),
                              (.023, .15)])
        _band(metal, center + .315 * _DOWN, .154, .029)
        for j in range(4):
            rib = _radial(math.pi * j / 2)
            path = [center + rib * .17, center + .32 * _DOWN + rib * .127]
            _bar(metal, path, rib, .013)
        _scroll(metal, _DOWN * (top + .82), axis, .77)
    for y, radius in [(-3.36, .099), (-.64, .158), (-.092, .269)]:
        _band(metal, _DOWN * y, radius, .064)
    return np.array([0., -3.98, 0.])


def _fixture(number, name):
    metal, glass = bastok_arch.Mesh(), bastok_arch.Mesh()
    light = None
    if name == '_lamp04':
        light = (_garden(metal, glass), 6., [.42, .275, .13])
    elif name == 'gaitou01':
        light = (_post(metal, glass), 7.8, [.37, .24, .118])
    elif name in ('_lamp01', '_lamp02'):
        x, y = (-.313, -.504) if name == '_lamp01' else (-.281, -.575)
        center = np.array([x, y, .001])
        _turn(glass, center, [(0., .163), (.28, .119)], _PANE)
        _band(metal, center, .219, .036)
        _band(metal, center + .28 * _DOWN, .139, .025)
        if name == '_lamp01':
            light = (center + .14 * _DOWN, 4.2, [.21, .1323, .06426])
    else:
        if name == 'gaitou02':
            pos, radius, height = (0., .561, 1.602), .24, .478
        elif name == 'lamp3':
            pos, radius, height = (0., .453, .003), .202, .376
        elif name == 'lamp':
            pos, radius, height = (0., .526, .626), .139, .225
        elif number == 245:
            pos, radius, height = (0., .208, .579), .176, .287
        else:
            pos, radius, height = (-.714, .094, .001), .164, .35
        center = np.array(pos)
        _pendant(metal, glass, center, radius, height)
        if number == 244 or name == 'lamp' or (
                number == 245 and name in ('lamp2', 'lamp3')):
            light = (center, 4.2, [.15, .095, .046])
    return metal, glass, light


def _place_light(number, item, light):
    center, reach, color = light
    pos = list(zone.row_xform_pt(item['world'], center))
    fade = .45
    if item['name'] == '_lamp01':
        if any(math.dist(pos, p) < 2.5 for p in _PASSAGES):
            reach, color = 7.8, [.36, .2268, .11016]
        elif not any(math.dist(pos, p) < 3.55 for p in _COURT_DOORS):
            return None
        fade = 1.
    pos[1] += _FOG_LIFT
    if item['name'] == 'lamp':
        if any(math.dist(pos, p) < 2 for p in _GATE_LIGHTS[number]):
            color = [.36, .227, .11]
            fade = 1.
        elif number != 244:
            return None
    return dict(pos=pos, range=reach, color=color, day_fade=fade)


def fittings(number, objects, models):
    """Match surveyed meshes before placing the local fittings and lights."""
    parts = {}
    for name, (key, sheet) in _FIXTURES[number].items():
        subs = models.get(name, {}).get('subs', ())
        if not any(s['mesh_hash'] == key and s['tex_key'] == ('model', sheet)
                   and not s['flags'] for s in subs):
            raise ValueError(f'Unexpected lamp mesh {name} in {number}')
        parts[name] = _fixture(number, name)
    metal, glass = bastok_arch.Mesh(), bastok_arch.Mesh()
    lights = []
    sconces = []
    for item in objects:
        if item['name'] not in parts:
            continue
        iron, bulb, light = parts[item['name']]
        san_arch.place(metal, iron, item)
        san_arch.place(glass, bulb, item)
        if light:
            placed = _place_light(number, item, light)
            if placed:
                group = sconces if item['name'] == '_lamp01' else lights
                group.append(placed)
    if not metal.tris or not glass.tris:
        raise ValueError(f'No lamps in zone {number}')
    iron = metal.primitive('bronze', _metal(), divisor=1)
    iron.update(metallic=.38, roughness=.43)
    panes = glass.primitive('amber', _glass(), divisor=1)
    return iron, panes, lights + sconces


def _halo_masks(number):
    if number == 243:
        masks = [dict(pos=p, range=6, quadratic=1 / 3) for p in _COURT_LIGHTS]
        masks.append(dict(pos=[23, 0, 64], range=10, quadratic=.5))
        masks.append(dict(pos=[-23, 0, 64], range=6, quadratic=.5))
    else:
        falloff = .125 if number == 245 else .25
        masks = [dict(pos=p, range=6, quadratic=falloff)
                 for p in _GATE_LIGHTS[number]]
        if number == 244:
            # The light above the temple arch changes falloff at dusk.
            masks.append(dict(pos=[-36.357, -4.615, 25.032], range=6,
                              quadratic='variable'))
    return masks


def write_zone(folder, parts):
    """Keep the glass emission separate from the dark metal."""
    config = folder / 'zone.json'
    cfg = json.loads(config.read_text('utf-8')) if config.exists() else {}
    meshes = cfg.setdefault('meshes', [])
    lights = cfg.setdefault('lights', [])
    masks = cfg.setdefault('no_halo', [])
    masks.extend(_halo_masks(int(folder.name)))
    if len(masks) > 32:
        raise ValueError('Too many lights without halos')
    metal, glass, lamps = parts
    if len(lights) + len(lamps) > 32 or len(meshes) + 2 > 64:
        raise ValueError('Combined pack exceeds zone limits')
    lights.extend(lamps)
    for file, part in [('ironwork.glb', metal), ('amber.glb', glass)]:
        dest = folder / file
        if dest.exists():
            raise ValueError(f'Base already supplies {file}')
        zone.write_zone_glb(dest, [part], 'ffxi')
        mesh = dict(file=file, space='ffxi')
        if file == 'amber.glb':
            mesh.update(emissive=[.33, .165, .052], day_fade=.35)
        meshes.append(mesh)
    config.write_text(json.dumps(cfg) + '\n', 'utf-8')


def write_pack(game, out, base=None):
    """Preserve earlier meshes. A zone loads only its first config."""
    if (out.exists() or out.is_symlink() or
            out.resolve().is_relative_to(game.resolve()) or
            base and out.resolve().is_relative_to(base.resolve())):
        raise ValueError('Choose a new output outside the inputs')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        for number in _FIXTURES:
            dat = zone.resolve_zone_dat(str(game), number)
            if not dat:
                raise ValueError(f'Cannot resolve zone {number}')
            folder = pack / 'zones' / str(number)
            if base:
                prior = base / 'zones' / str(number)
                if not (prior / 'zone.json').is_file():
                    raise ValueError(f'Missing base config for {number}')
                shutil.copytree(prior, folder)
            else:
                folder.mkdir(parents=True)
            objects, models, _, _ = zone.load_zone_dat(dat)
            parts = fittings(number, objects, models)
            write_zone(folder, parts)
            print(number, sum(len(m['tris']) for m in parts[:2]), 'triangles',
                  len(parts[2]), 'lights')
        info = dict(name='Jeuno lamps', version=1, priority=220)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--base', type=pathlib.Path)
    args = parser.parse_args()
    try:
        write_pack(args.game, args.out, args.base)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
