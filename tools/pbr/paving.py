"""Soften reflections on cobble edges in both eras of Bastok Markets.

Run with --base RECONSTRUCTED_STONE_PACK --out PACK. Needs Pillow and NumPy.
"""

import argparse
import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image as pil_image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import world_check  # pylint: disable=wrong-import-position


_PAVING = '1480bf01110a7df4'
_SIZE = (4096, 2048)
_PACK = dict(name='Bastok paving', version=1, priority=191,
             materials_dir='materials')


def _roughen(blocks, weight):
    # BC7 mode 6 shares palette indices across channels. Edit only the two
    # seven-bit green endpoints so the original occlusion survives exactly.
    if np.any(blocks & 0x7f != 0x40):
        raise ValueError('Expected BC7 mode 6 paving')
    for shift in (21, 28):
        green = ((blocks >> shift) & 0x7f).astype(np.float32)
        change = np.maximum(120 - green, 0) * weight
        blocks += np.rint(change).astype(np.uint64) << shift


def roughen(data, normal):
    """Raise roughness on the sides of the stones across the mip chain."""
    # The normal's blue channel measures tilt. Leave the worn tops alone
    # and grade the shoulders from about 14 to 33 degrees.
    slope = normal.getchannel('B').point(lambda z: (251 - z) * 255 / 16)
    words = np.frombuffer(data, dtype='<u8', offset=148)[::2]
    for level in range(max(normal.size).bit_length()):
        size = tuple(max(1, side >> (level + 2)) for side in normal.size)
        mask = slope.resize(size, pil_image.Resampling.BOX)
        weight = np.asarray(mask, dtype=np.float32).ravel() / 255
        _roughen(words[:weight.size], weight)
        words = words[weight.size:]


def build(base, out):
    """Write a separate pack using the reconstructed stone maps."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            base.resolve()):
        raise ValueError('Choose a new folder outside the base pack')
    folder = base / 'materials'
    maps = {}
    for kind in ('albedo', 'normal', 'orm'):
        path = folder / f'{_PAVING}_{kind}.dds'
        world_check.check_map(path, _SIZE, 98)
        maps[kind] = path
    data = bytearray(maps['orm'].read_bytes())
    with pil_image.open(maps['normal']) as normal:
        roughen(data, normal)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        dest = pack / 'materials'
        dest.mkdir(parents=True)
        for path in (folder / f'{_PAVING}.mat', maps['albedo'], maps['normal']):
            shutil.copyfile(path, dest / path.name)
        (dest / maps['orm'].name).write_bytes(data)
        (pack / 'pack.json').write_text(json.dumps(_PACK, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        build(args.base, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
