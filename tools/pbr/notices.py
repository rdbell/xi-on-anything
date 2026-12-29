"""Build an optional pack for the painted Windurst Woods auction notices.

Run python3 tools/pbr/notices.py --game GAME --base WORLD_PACK --out PACK.
Requires NumPy and Pillow.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import joinery  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


# The shutters share this sheet. Only the notice mesh uses this binding.
NOTICE = joinery.Atlas(0x0a2f3ac4fd71385d, 0x2e4984c9b693accf, 256,
                       (160, 192, 244, 244))
PACK = dict(name='Windurst auction notices', priority=191, version=1,
            materials_dir='materials')


def _verify(game):
    path = zone.resolve_zone_dat(game, 241)
    if not path:
        raise ValueError('Cannot resolve Windurst Woods')
    _, models, textures, _ = zone.load_zone_dat(path)
    expected = (NOTICE.texture, NOTICE.side, NOTICE.side)
    for model in models.values():
        for sub in model['subs']:
            if sub['mesh_hash'] != NOTICE.mesh or sub['flags']:
                continue
            texture = textures.get(sub['tex_key'])
            if texture and texture[:3] == expected:
                return
    raise ValueError('Missing auction notice texture and mesh pair')


def paint(guide):
    """Deepen the ink and painted rule without tracing new strokes."""
    left, top, right, bottom = NOTICE.region()
    if guide.size != (right - left, bottom - top):
        raise ValueError('Unexpected notice size')
    rgb = np.asarray(guide.convert('RGB'), dtype=float)
    light = np.asarray(guide.convert('L'), dtype=float)

    # A monotone curve keeps the order of tones across each ink edge.
    # Leave the darkest ink and the light paper alone.
    tone = np.interp(light, (0, 25, 66, 100, 124, 255),
                     (0, 25, 45, 108, 124, 255))

    # The face starts at (161, 195) inside the block-aligned crop.
    # Fade over two original texels where the paper meets the frame.
    y, x = np.indices(light.shape)
    dx = np.minimum(x - steps.SCALE, guide.width - 1 - x)
    dy = np.minimum(y - 3 * steps.SCALE, guide.height - 1 - y)
    weight = np.clip(np.minimum(dx, dy) / (2 * steps.SCALE), 0, 1)
    gain = 1 + weight * (tone - light) / np.maximum(light, 1)
    pixels = np.clip(rgb * gain[..., None] + .5, 0, 255)
    return Image.fromarray(np.uint8(pixels))


def _write(base, folder, cooker, patch):
    key = f'{NOTICE.texture:016x}'
    binding = f'{key}-{NOTICE.mesh:016x}'
    params = base / f'{key}.mat'
    alpha = [line for line in params.read_text(encoding='utf-8').splitlines()
             if line.startswith('keep_alpha=')]
    if alpha != ['keep_alpha=1']:
        raise ValueError('Expected the original alpha mask')
    shutil.copyfile(params, folder / f'{binding}.mat')
    for kind, (skip, fmt) in joinery.MAPS.items():
        src = base / f'{key}_{kind}.dds'
        dest = folder / f'{binding}_{kind}.dds'
        side = NOTICE.size(skip)
        world_check.check_map(src, (side, side), fmt)
        if kind != 'albedo':
            shutil.copyfile(src, dest)
            continue
        with Image.open(src) as guide:
            image = paint(guide.crop(NOTICE.region()))
        steps.encode(cooker, image, kind, patch)
        dest.write_bytes(joinery.merge(src, patch, side, NOTICE.region(),
                                       fmt, cropped=True))


def build(game, base, out, cooker):
    """Publish the notice binding outside the game and source pack."""
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, base, out = game.resolve(), base.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game) or out.is_relative_to(base):
        raise ValueError('Choose a new output folder outside the inputs')
    _verify(game)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        result = Path(work) / 'pack'
        folder = result / 'materials'
        folder.mkdir(parents=True)
        _write(base / 'materials', folder, cooker, Path(work) / 'patch.dds')
        (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path, help='Prebuilt texture cooker')
    args = parser.parse_args()
    cooker = args.cooker.resolve() if args.cooker else pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.base, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
