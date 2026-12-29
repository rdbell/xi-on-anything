"""Build mesh-specific foliage for Southern San d'Oria and Windurst.

Run python3 tools/pbr/leaf_detail.py --game GAME --out PACK.
For guided restoration add --weights realesr-general-wdn-x4v3.pth.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


@dataclasses.dataclass(frozen=True)
class Plant:
    """A reviewed cutout and the area that can support extra shoots."""

    number: int
    texture: int
    mesh: int
    sprig: str = ''
    flags: int = 0x2000


# The tree shares its sheet with the trunk. The clipped bushes and fruit
# need their painted silhouettes so the berries stay on the branches.
PLANTS = (
    Plant(230, 0x02e70ff0c92ffa1a, 0x0787c188333f7af8, '0 .5 .5 1'),
    Plant(230, 0xec3cfc90bc06a508, 0xc019e255538de333),
    Plant(230, 0xec3cfc90bc06a508, 0x0b384daea751aa1a),
    Plant(238, 0x6d551f1a9df4462d, 0x825296e4691a7582),
    Plant(239, 0x6d551f1a9df4462d, 0xf8d917ad32dfa228),
    Plant(238, 0x0ad3aac12b5dbb28, 0x9562b29db0e0d7a3, '0 0 1 1'),
    Plant(239, 0x0ad3aac12b5dbb28, 0x3e84f8d48dc9e978, '0 0 1 1', 0),
)
PACK = dict(name='City foliage', priority=188, version=1,
            materials_dir='materials')


def sources(game, plants):
    """Read each zone once and check every mesh before sharing its maps."""
    images = {}
    for number in sorted({p.number for p in plants}):
        path = zone.resolve_zone_dat(game, number)
        if not path:
            raise ValueError(f'Cannot resolve zone {number}')
        _, models, textures, _ = zone.load_zone_dat(path)
        needed = {p.mesh: p for p in plants if p.number == number}
        for model in models.values():
            for sub in model['subs']:
                plant = needed.get(sub['mesh_hash'])
                if not plant or sub['flags'] != plant.flags:
                    continue
                data = textures.get(sub['tex_key'])
                if not data or data[0] != plant.texture:
                    continue
                _, width, height, rgba = data
                key = f'{plant.texture:016x}'
                images[key] = Image.frombytes('RGBA', (width, height), rgba)
                del needed[plant.mesh]
        if needed:
            raise ValueError(f'Missing foliage mesh in zone {number}')
    return images


def _cook(game, cooker, work, images, weights):
    art = work / 'art'
    art.mkdir()
    dest = work / 'cooked'
    numbers = sorted({p.number for p in PLANTS})
    cmd = [cooker, '--game', game, '--zones', ','.join(map(str, numbers)),
           '--out', dest, '--compact', '--art-dir', art]
    if weights:
        from pbr import world_guide  # pylint: disable=import-outside-toplevel
        params = world_guide.load(weights, 'cpu')
        row = dict(finish='foliage', tileable='0', protect='')
        for key, image in images.items():
            guide = world_guide.restore(image, row, params)
            guide.save(art / (key + '.png'))
    for key in images:
        cmd.extend(['--detail', 'foliage', key])
    subprocess.run(cmd, check=True)
    folder = dest / 'materials'
    for key, image in images.items():
        row = {'hash': key, 'class': 'foliage', 'finish': 'foliage',
               'alpha': 'cutout', 'tileable': '0'}
        report = world_check.check(folder, row, image)
        if report['flags']:
            raise ValueError(f"Rejected {key} for {report['flags']}")
    return folder


def bind(source, dest, plant):
    """Keep other users of a shared atlas on their original material."""
    key = f'{plant.texture:016x}'
    target = f'{key}-{plant.mesh:016x}'
    settings = (source / (key + '.mat')).read_text(encoding='utf-8')
    if plant.sprig:
        settings += f'canopy=sprig {plant.sprig}\n'
    for suffix in ('_albedo.dds', '_normal.dds', '_orm.dds'):
        shutil.copyfile(source / (key + suffix), dest / (target + suffix))
    (dest / (target + '.mat')).write_text(settings, encoding='utf-8')


def build(game, out, cooker, weights=None):
    """Publish only a complete pack outside the game directory."""
    game = game.resolve()
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    images = sources(game, PLANTS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        source = _cook(game, cooker, Path(tmp), images, weights)
        result = Path(tmp) / 'pack'
        dest = result / 'materials'
        dest.mkdir(parents=True)
        for plant in PLANTS:
            bind(source, dest, plant)
        (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--cooker', type=Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.out, cooker, args.weights)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
