"""Build a single local HD pack for all four Jeuno districts.

Run with --game GAME --base WORLD_PACK --out NEW. Mount NEW in place of
the individual Jeuno trials. A district loads only its first zone file.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import jeuno_arch  # pylint: disable=wrong-import-position
from pbr import jeuno_awnings  # pylint: disable=wrong-import-position
from pbr import jeuno_banners  # pylint: disable=wrong-import-position
from pbr import jeuno_benches  # pylint: disable=wrong-import-position
from pbr import jeuno_craft  # pylint: disable=wrong-import-position
from pbr import jeuno_gardens  # pylint: disable=wrong-import-position
from pbr import jeuno_lamps  # pylint: disable=wrong-import-position
from pbr import jeuno_masonry  # pylint: disable=wrong-import-position
from pbr import jeuno_palace  # pylint: disable=wrong-import-position
from pbr import jeuno_paving  # pylint: disable=wrong-import-position
from pbr import jeuno_quay  # pylint: disable=wrong-import-position
from pbr import jeuno_rails  # pylint: disable=wrong-import-position
from pbr import jeuno_signs  # pylint: disable=wrong-import-position
from pbr import jeuno_topiary  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_PACK = dict(name='Jeuno', version=1, priority=223, materials_dir='materials')
_DISTRICTS = {
    243: {'benches': jeuno_benches.benches, 'topiary': jeuno_topiary.topiary},
    244: {'rails': jeuno_rails.rails},
    245: {'banners': jeuno_banners.banners},
    246: {'quay': jeuno_quay.quay, 'awnings': jeuno_awnings.awnings},
}


def _meshes(number, objects, models, textures):
    yield 'roses', [jeuno_gardens.garden(number, objects, models)]
    if number == 243:
        yield 'palace', jeuno_palace.palace(objects, models)
    else:
        yield 'architecture', jeuno_arch.architecture(number, objects, models)
        yield 'craft', jeuno_craft.craft(number, objects, models, textures)
    if number in (244, 246):
        yield 'signs', jeuno_signs.signs(number, objects, models, textures)
    for name, recipe in _DISTRICTS[number].items():
        yield name, recipe(objects, models, textures)


def _district(game, pack, number):
    path = zone.resolve_zone_dat(str(game), number)
    if not path:
        raise ValueError(f'Cannot resolve zone {number}')
    objects, models, textures, _ = zone.load_zone_dat(path)
    folder = pack / 'zones' / str(number)
    folder.mkdir(parents=True)
    meshes = []
    for name, parts in _meshes(number, objects, models, textures):
        if not parts or not all(p['tris'] for p in parts):
            raise ValueError(f'Empty {name} in zone {number}')
        file = name + '.glb'
        if (folder / file).exists():
            raise ValueError(f'Duplicate {file} in zone {number}')
        zone.write_zone_glb(folder / file, parts, 'ffxi')
        meshes.append(dict(file=file, space='ffxi'))
    config = folder / 'zone.json'
    config.write_text(json.dumps(dict(meshes=meshes)) + '\n', 'utf-8')
    lamps = jeuno_lamps.fittings(number, objects, models)
    jeuno_lamps.write_zone(folder, lamps)


def build(game, base, out, cooker):
    """Stage the complete pack before exposing any of the zone files."""
    if (out.is_symlink() or out.exists() or
            any(out.resolve().is_relative_to(p.resolve())
                for p in (game, base))):
        raise ValueError('Choose a new output outside the game and world pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        paving = Path(temp) / 'paving'
        jeuno_masonry.build(base, pack, cooker)
        jeuno_paving.build(base, paving, cooker)
        for src in (paving / 'materials').iterdir():
            dest = pack / 'materials' / src.name
            if dest.exists():
                raise ValueError(f'Conflicting material {src.name}')
            src.rename(dest)
        for number in _DISTRICTS:
            _district(game, pack, number)
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.base, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
