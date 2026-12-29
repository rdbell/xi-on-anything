"""Build a pack for the painted shop boards in Bastok Markets.

Run python3 tools/pbr/shop_signs.py --game GAME --out PACK.
Requires Pillow and NumPy.
"""

import argparse
import dataclasses
import json
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position


@dataclasses.dataclass(frozen=True)
class Board:
    """Face bounds and the lower left emblem are in source texels."""

    mesh: int
    box: tuple
    paper_lift: int
    emblem: tuple = ()


TEXTURE = 0x988063991ba7d9d7
BOARDS = (
    Board(0x51e7cad817e83011, (48, 64, 90, 96), 14),
    Board(0xf0edcf283ea42775, (1, 65, 47, 95), 32, (17, 80)),
)
PACK = dict(name='Bastok shop signs', priority=205, version=1,
            materials_dir='materials')
SETTINGS = """keep_alpha=1
roughness_scale=1.25
spec_boost=0.15
"""


def _source(game):
    path = zone.resolve_zone_dat(game, 235)
    if not path:
        raise ValueError('Cannot resolve Bastok Markets')
    _, models, textures, _ = zone.load_zone_dat(path)
    key = ('model', 's_sign')
    sheet = textures.get(key)
    if not sheet or sheet[:3] != (TEXTURE, 128, 128):
        raise ValueError('Missing shop sign sheet')
    meshes = {sub['mesh_hash'] for model in models.values()
              for sub in model['subs']
              if sub['tex_key'] == key and not sub['flags']}
    if any(board.mesh not in meshes for board in BOARDS):
        raise ValueError('Missing shop sign mesh')
    return Image.frombytes('RGBA', sheet[1:3], sheet[3])


def paint(source, board):
    """Adjust each texel in place so narrow strokes keep their shape."""
    left, top, right, bottom = board.box
    face = source.crop(board.box)
    light = np.asarray(face.convert('L'))
    # A monotone curve separates the ink from the faded paper.
    delta = np.interp(light, (0, 40, 95, 155, 210, 255),
                      (0, 0, -23, board.paper_lift, 0, 0))

    # The bag is drawn over a painted circle. Keep its backing intact.
    y, x = np.mgrid[top:bottom, left:right]
    edge = np.minimum.reduce((x - left, right - 1 - x, y - top, bottom - 1 - y))
    if board.emblem:
        u, v = board.emblem
        edge = np.minimum(edge, np.maximum(x - u, v - 1 - y))
    shift = np.rint(delta * np.clip(edge / 3, 0, 1))
    pixels = np.array(face)
    rgb = pixels[:, :, :3]
    rgb[:] = np.clip(rgb + shift[:, :, None], 0, 255)
    result = source.copy()
    result.paste(Image.fromarray(pixels), board.box)
    return result


def build(game, out):
    """Publish both exact bindings together in a new directory."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new output folder outside the game')
    source = _source(game)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        pack = pathlib.Path(work) / 'pack'
        dest = pack / 'materials'
        dest.mkdir(parents=True)
        for board in BOARDS:
            name = f'{TEXTURE:016x}-{board.mesh:016x}'
            paint(source, board).save(dest / f'{name}_albedo.png')
            (dest / f'{name}.mat').write_text(SETTINGS, encoding='utf-8')
        (pack / 'pack.json').write_text(json.dumps(PACK, indent=2),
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
