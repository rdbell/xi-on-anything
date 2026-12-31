"""Build the Valkurm Dunes scenery pack from a local game installation.

Use python3 tools/pbr/valkurm.py --game GAME --out PACK with NumPy and Pillow.
Mount PACK with FFXI_PBR_PACKS and enable FFXI_PBR_VALKURM=1 on Metal.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_texpack  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import valkurm_beds  # pylint: disable=wrong-import-position
from pbr import valkurm_coast  # pylint: disable=wrong-import-position
from pbr import valkurm_craft  # pylint: disable=wrong-import-position
from pbr import valkurm_groves  # pylint: disable=wrong-import-position
from pbr import valkurm_leaves  # pylint: disable=wrong-import-position
from pbr import valkurm_palm  # pylint: disable=wrong-import-position
from pbr import valkurm_rock  # pylint: disable=wrong-import-position
from pbr import valkurm_shade  # pylint: disable=wrong-import-position
from pbr import valkurm_surf  # pylint: disable=wrong-import-position

_SHEETS = {
    'kin_w02c': 0x0702817f8bb2d53e,
    'kin_w03c': 0x5c10057a7688b465,
    'kin_w04c': 0xef5b1defd050a8a1,
    'kin_w06c': 0x123e6c3ddd305064,
    'kin_w07c': 0x67ed6488d4403e49,
}


def _source(game):
    path = zone.resolve_zone_dat(game, 103)
    if not path:
        raise ValueError('Cannot find Valkurm Dunes')
    source = zone.load_zone_dat(path)
    textures = source[2]
    for name, key in _SHEETS.items():
        sheet = textures.get(('model', name))
        if not sheet or sheet[0] != key:
            raise ValueError(f'Expected the original {name} in Valkurm Dunes')
    return source


def mip_chain(image, palm):
    """Keep fine leaves above the game's alpha test as they recede."""
    levels = make_texpack.mip_chain(np.array(image))
    for i, level in enumerate(levels[1:], 1):
        alpha = level[..., 3]
        if palm:
            # Leave the bark opaque. Keep sky gaps between distant leaflets.
            tips = alpha[:, :alpha.shape[1] // 2]
            tips[:] = np.rint(tips * max(.64, 1 - i * .072))
        else:
            alpha[:] = np.minimum(136, alpha * min(1.65, 1 + .23 * i)).round()
    return levels


def _roots(folder, objects):
    """Bake local shade for the palm trunks missing from the terrain pass."""
    # Two samples per world unit. Alpha stores shade and green stores height.
    atlas = np.zeros((2048, 4096, 4), dtype=np.uint8)
    for obj in objects:
        if not obj['name'].startswith('_kin_w01'):
            continue
        x, y, z = obj['pos']
        u, v = 2048 + 2 * x, 1024 + 2 * z
        col, row = int(u), int(v)
        if not 16 <= col < 4080 or not 16 <= row < 2032:
            continue
        patch = atlas[row-16:row+16, col-16:col+16]
        j, i = np.mgrid[row-16:row+16, col-16:col+16]
        radius = (i + .5 - u)**2 + (j + .5 - v)**2
        radius /= (2 * obj['scale'][1])**2
        shade = .66 * np.exp(-radius / .81) + .24 * np.exp(-radius / 11)
        mask = shade * 255 > patch[..., 3]
        patch[mask, 1] = np.clip((y + 32) * 5, 0, 255)
        patch[mask, 3] = np.rint(255 * shade[mask])
    if atlas.any():
        make_texpack.write_dds(folder / 'roots.dds',
                               make_texpack.mip_chain(atlas))


def _write(pack, source, detail):
    folder = pack / 'zones' / '103'
    folder.mkdir(parents=True)
    for name, key in _SHEETS.items():
        # kin_w03c supplies the leaf shapes on the ground cover.
        if name == 'kin_w03c':
            continue
        palm = name == 'kin_w02c'
        if palm:
            image = valkurm_palm.build()
            if detail:
                shade = valkurm_shade.build(source, image)
                zone.write_zone_glb(folder / 'shade.glb', shade, 'ffxi')
        else:
            _, width, height, rgba = source[2]['model', name]
            sheet = Image.frombytes('RGBA', (width, height), rgba)
            image = valkurm_leaves.paint(name, sheet)
        levels = mip_chain(image, palm)
        make_texpack.write_dds(folder / f'{key:016x}.dds', levels)
    _roots(folder, source[0])
    recipes = {'beds': valkurm_beds}
    if detail:
        recipes.update(groves=valkurm_groves, coast=valkurm_coast,
                       craft=valkurm_craft, rock=valkurm_rock)
    cfg = {'meshes': []}
    for name, recipe in recipes.items():
        mesh = f'valkurm_{name}.glb'
        geometry = recipe.build(source)
        if recipe is valkurm_coast:
            wash = valkurm_surf.build(source, geometry)
            wash.putalpha(valkurm_surf.contacts(geometry))
            wash.save(folder / 'wash.png')
        zone.write_zone_glb(folder / mesh, geometry, 'ffxi')
        cfg['meshes'].append({'file': mesh, 'space': 'ffxi'})
    title = 'Valkurm Dunes' if detail else 'Valkurm grove'
    meta = {'name': title, 'version': 1, 'priority': 219}
    for path, data in ((folder / 'zone.json', cfg), (pack / 'pack.json', meta)):
        path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def build(game, out, detail=False):
    """Create a new pack outside the game folder, leaving the source intact."""
    if out.is_symlink() or out.exists():
        raise ValueError('Choose a new output folder')
    game, out = game.resolve(), out.resolve()
    if out.is_relative_to(game):
        raise ValueError('Choose an output folder outside the game')
    source = _source(game)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        pack = Path(work) / 'grove'
        _write(pack, source, detail)
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--detail', action='store_true',
                        help='Add groves, rock ledges, surf and timber details')
    args = parser.parse_args()
    try:
        build(args.game, args.out, args.detail)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
