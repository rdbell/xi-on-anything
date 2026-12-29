"""Refine the painted cutouts shared by Yuhtunga and Yhoator.

Run python3 tools/pbr/petals.py --game GAME --out PACK with NumPy and Pillow.
Fixed foliage uses a native-size color map with the original alpha bytes.
"""

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import leaf_detail  # pylint: disable=wrong-import-position

TEXTURE = 0x05baadae8854770b
KEY = f'{TEXTURE:016x}'
PLANTS = (
    leaf_detail.Plant(123, TEXTURE, 0xf9b6cb7eb629f34f),
    leaf_detail.Plant(123, TEXTURE, 0x6fc38c81f8bf1d6e, flags=0),
)
PACK = dict(name='Jungle flowers and leaves', priority=205, version=1,
            materials_dir='materials')
SETTINGS = 'source_cutout=1\n'


def _paint(crop):
    # Ignore transparent neighbors when finding the local leaf color.
    blur = ImageFilter.GaussianBlur(1.2)
    light = crop.convert('L')
    mask = crop.getchannel('A').point(lambda a: 255 if a else 0)
    covered = Image.composite(light, Image.new('L', crop.size), mask)
    weight = np.asarray(mask.filter(blur), dtype=float) / 255
    mean = np.asarray(covered.filter(blur)) / np.maximum(weight, .1)
    luma = np.asarray(light, dtype=float)
    gain = 1 + np.clip(.75 * (luma - mean) / (luma + 20), -.16, .16)
    gain[np.asarray(mask) == 0] = 1
    rgb = np.asarray(crop.convert('RGB')) * gain[..., None]
    return Image.fromarray(np.uint8(np.clip(rgb + .5, 0, 255)))


def refine(sheet):
    """Isolate the plant and flower from the bark and hanging vines."""
    if sheet.size != (128, 256) or sheet.mode != 'RGBA':
        raise ValueError('Expected the 128 by 256 cutout sheet')
    color = sheet.copy()
    for box in ((0, 0, 128, 128), (102, 192, 128, 256)):
        color.paste(_paint(sheet.crop(box)), box)
    color.putalpha(sheet.getchannel('A'))
    return color


def build(game, out):
    """Require the same two mesh bindings and source art in both jungles."""
    game = game.resolve()
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    source = leaf_detail.sources(game, PLANTS)[KEY]
    other = [leaf_detail.Plant(124, TEXTURE, p.mesh, flags=p.flags)
             for p in PLANTS]
    if leaf_detail.sources(game, other)[KEY] != source:
        raise ValueError('The jungle cutout sheets differ')
    image = refine(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pack = pathlib.Path(tmp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for plant in PLANTS:
            key = f'{KEY}-{plant.mesh:016x}'
            (folder / f'{key}.mat').write_text(SETTINGS, encoding='utf-8')
            image.save(folder / f'{key}_albedo.png')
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
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
