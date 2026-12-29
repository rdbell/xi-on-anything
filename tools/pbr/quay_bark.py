"""Build the optional bark binding for the Bastok Markets quay tree.

Run python3 tools/pbr/quay_bark.py --game GAME --out PACK.
"""

import argparse
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_TEXTURE = 0xb3cf3f96c896b575
_TRUNK = 0x0a10fa6bf29bdd6b
_PACK = dict(name='Bastok quay bark', priority=205, version=1,
             materials_dir='materials')


def _verify(game):
    path = zone.resolve_zone_dat(game, 235)
    if not path:
        raise ValueError('Cannot resolve Bastok Markets')
    _, models, textures, _ = zone.load_zone_dat(path)
    for model in models.values():
        for sub in model['subs']:
            if sub['mesh_hash'] != _TRUNK or sub['flags']:
                continue
            data = textures.get(sub['tex_key'])
            if not data or data[:3] != (_TEXTURE, 256, 256):
                continue
            # The leaf cutouts and garden base occupy the lower half.
            if sub['verts'] and all(0 <= u < 1 and 0 <= v < .5
                                    for *_, (u, v) in sub['verts']):
                return
    raise ValueError('Missing quay trunk or unexpected bark coordinates')


def build(game, out):
    """Use the renderer's distance fade and the original texture and alpha."""
    game = game.resolve()
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    _verify(game)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        pack = pathlib.Path(folder) / 'pack'
        dest = pack / 'materials'
        dest.mkdir(parents=True)
        binding = dest / f'{_TEXTURE:016x}-{_TRUNK:016x}.mat'
        binding.write_text('keep_alpha=1\nbark=rough 0 0 1 0.5\n',
                           encoding='utf-8')
        (pack / 'pack.json').write_text(json.dumps(_PACK, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
