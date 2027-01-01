"""Bake both Ronfaure fields with matte relief on the original terrain.

Run with --game GAME --out NEW. The zone meshes carry their own plant
and gate textures. Only the four local terrain sheets get material maps.
"""

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import cobbles  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import ronfaure_east  # pylint: disable=wrong-import-position
from pbr import ronfaure_west  # pylint: disable=wrong-import-position
from pbr import starter_fields_mats  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position

# pylint: disable=protected-access

_SHEETS = {'ron_wf': 0x75917b11a77a911b, 'ron_ro': 0x76268e8c8217eddf,
           'ron_riv': 0x516674764b75ab28, 'ron_jim0': 0x5fccd7ee95ad4b01}
_PACK = dict(name='Ronfaure fields', version=1, priority=237,
             materials_dir='materials')
_MATTE = """normal_scale=1
roughness_scale=1
metallic_scale=0
spec_boost=0.32
pom_scale=0
wet_zone=0
keep_alpha=1
fixed_albedo=1
"""


def maps(name, image):
    """Follow the painted rock seams and vary the grain across each verge."""
    rng = np.random.default_rng(_SHEETS[name])
    size = tuple(4 * v for v in image.size)
    resize = starter_fields_mats._resize
    light = np.asarray(image.convert('L'), np.float32)
    fine = light - cobbles.blur(light, 1.15)
    relief = resize(np.tanh(fine / 19).astype(np.float32), size)
    rgb = np.asarray(image.convert('RGB'), np.float32)
    red, green, blue = np.moveaxis(rgb, 2, 0)
    grass = np.clip((green - .5 * (red + blue) - 5) / 21, 0, 1)
    turf = resize(cobbles.blur(grass, 1.).astype(np.float32), size)
    w, h = size
    grit = resize(rng.standard_normal((h // 2, w // 2), np.float32), size)
    fibers = resize(rng.standard_normal((h // 6, w // 2), np.float32), size)
    grain = grit + turf * (fibers - grit)
    pores = np.clip(-grain - .6 * relief - 1.1, 0, 1)
    height = (.87 - .26 * turf) * relief + .28 * grain - .16 * pores
    rough = np.clip(.91 + .045 * turf - .04 * relief - .02 * grain, .86, .98)
    ao = 1 + .31 * np.minimum(relief, 0) - .47 * pores
    orm = np.dstack((ao, rough, np.zeros_like(ao)))
    return {'normal': starter_fields_mats._normal(height),
            'orm': Image.fromarray(np.uint8(orm * 255 + .5))}


def _materials(folder, cooker, west, east):
    folder.mkdir()
    for name, key in _SHEETS.items():
        label = ('model', name)
        if any(sheets[label][0] != key for sheets in (west, east)):
            raise ValueError(f'Unexpected Ronfaure sheet {name}')
        _, w, h, pixels = west[label]
        source = Image.frombytes('RGBA', (w, h), bytes(pixels))
        stem = f'{key:016x}'
        (folder / f'{stem}.mat').write_text(_MATTE, encoding='utf-8')
        for kind, image in maps(name, source).items():
            steps.encode(cooker, image, kind, folder / f'{stem}_{kind}.dds')


def _write_zone(out, number, parts):
    folder = out / 'zones' / str(number)
    folder.mkdir(parents=True)
    zone.write_zone_glb(folder / 'ronfaure.glb', parts, 'ffxi')
    config = {'meshes': [{'file': 'ronfaure.glb', 'space': 'ffxi'}]}
    (folder / 'zone.json').write_text(json.dumps(config) + '\n', 'utf-8')
    print(number, sum(len(p['tris']) for p in parts), 'triangles')


def build(game, out, cooker):
    """Check both fields before publishing the combined pack."""
    if (out.exists() or out.is_symlink() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')

    def load(number):
        path = zone.resolve_zone_dat(str(game), number)
        if not path:
            raise ValueError(f'Missing zone {number}')
        return zone.load_zone_dat(path)

    west, east = load(100), load(101)
    jugner = load(104)[2]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        _write_zone(pack, 100, ronfaure_west.build(west, jugner, load(102)[2]))
        _write_zone(pack, 101, ronfaure_east.build(east, jugner))
        _materials(pack / 'materials', cooker, west[2], east[2])
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=pathlib.Path)
    parser.add_argument('--out', required=True, type=pathlib.Path)
    parser.add_argument('--cooker', type=pathlib.Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.out, cooker)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
