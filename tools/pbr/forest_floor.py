"""Build a forest floor overlay for Jugner and Yuhtunga from a local HD pack.

Run with --base WORLD_PACK --out PACK. Requires NumPy and Pillow.
The same terrain sheets also appear in zones 1, 2, 82 and 124.
Add --soil-detail to build only the close soil overlay for zones 123 and 124.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image as pil_image
from PIL import ImageFilter as image_filter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import joinery  # pylint: disable=wrong-import-position
from pbr import lawn  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


JUGNER = 'ec6b58f0691e21c8'
SOIL = 'cf69195df3eb6d7f'
SHEETS = {
    JUGNER: (2048, 4096),
    '449e3a05b6579487': (2048, 1024),
    'ed87449e9573b67d': (1024, 1024),
    SOIL: (1024, 2048),
}
PACK = dict(name='Forest floors', version=1, priority=190,
            materials_dir='materials')
SOIL_PACK = dict(PACK, name='Yuhtunga soil', priority=191)
LUMA = np.array([.26, .62, .12], dtype=np.float32)


def _image(values):
    return pil_image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _blur(image, radius):
    """Sample across the wrap so marks stay whole at tile boundaries."""
    pad = 3 * radius
    data = np.pad(np.asarray(image), ((pad, pad), (pad, pad), (0, 0)),
                  mode='wrap')
    blur = pil_image.fromarray(data).filter(image_filter.GaussianBlur(radius))
    return np.asarray(blur, dtype=np.float32)[pad:-pad, pad:-pad]


def _resize(values, size):
    height, width = values.shape
    image = pil_image.fromarray(np.pad(values, 4, mode='wrap'))
    box = (4, 4, width + 4, height + 4)
    return np.asarray(image.resize(size, pil_image.Resampling.BICUBIC, box))


def _slope(height, axis):
    return .5 * (np.roll(height, -1, axis) - np.roll(height, 1, axis))


def _lighting(fine, middle, broad, soil, soil_detail):
    # Roots and leaves stand above the surrounding soil. Limit their slopes
    # so a bright painted edge cannot turn into a wet highlight.
    flecks = np.tanh((fine - middle) @ LUMA / 25)
    ridges = np.tanh((middle - broad) @ LUMA / 17)
    height = .32 * flecks + .95 * ridges
    dx, dy = _slope(height, 1), _slope(height, 0)
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    relief = .35 * flecks + .87 * ridges
    rough = (.71 if soil else .75) - .17 * relief
    ao = 1.01 + .37 * relief
    if soil_detail:
        # Shade small crevices without making the ridges glossy.
        rough = np.maximum(.65, rough)
        ao = np.maximum(.52, ao + .18 * flecks)
    ao = np.minimum(1, ao)
    orm = np.dstack((ao, rough, np.zeros_like(ao)))
    return _image(127.5 * (normal + 1)), _image(255 * orm)


def maps(image, key, *, soil_detail=False):
    """Return the proposed maps and a mask for the ground on the sheet."""
    size = (image.width // 2, image.height // 2)
    rgb = image.convert('RGB')
    half = rgb.resize(size, pil_image.Resampling.BOX)
    fine = np.asarray(half, dtype=np.float32)
    middle = _blur(half, 2)
    broad = _blur(half, 24)
    soil_detail = soil_detail and key == SOIL
    normal, orm = _lighting(fine, middle, broad, key == SOIL, soil_detail)
    mask = np.ones(fine.shape[:2], dtype=np.float32)
    if key == JUGNER:
        # The upper quarter is cliff. Grey rock also breaks through the moss.
        tint = _blur(half, 7)
        mask = np.clip((tint[..., 1] - tint[..., 2] - 9) / 18, 0, 1)
        y = np.arange(half.height, dtype=np.float32)[:, None]
        edge = np.minimum(y - half.height // 4, half.height - 1 - y)
        mask *= np.clip(edge / 64, 0, 1)

    # Separate the local colors without amplifying individual bright pixels.
    change = 12 * np.tanh((middle - broad) / 13) - .15 * (fine - middle)
    change -= change.mean(axis=(0, 1), dtype=np.float64)
    color = np.array(rgb, dtype=np.float32)
    if soil_detail:
        # Lift faint marks at full resolution. Fade out on bright root edges.
        delta = (color - _blur(rgb, 1)) @ LUMA
        detail = 1.8 * delta / (1 + (delta / 19) ** 2)
        color += (detail - detail.mean())[..., None]
    for channel in range(3):
        color[..., channel] += _resize(change[..., channel], image.size)
    albedo = _image(color)
    if 'A' in image.getbands():
        albedo.putalpha(image.getchannel('A'))
    return dict(albedo=albedo, normal=normal, orm=orm), mask


def _write(base, dest, key, cooker, soil_detail):
    params = base / f'{key}.mat'
    lines = params.read_text(encoding='utf-8').splitlines()
    alpha = [line for line in lines if line.startswith('keep_alpha=')]
    if alpha != ['keep_alpha=1']:
        raise ValueError(f'Expected original alpha for {key}')
    sources = {}
    for kind, (skip, fmt) in joinery.MAPS.items():
        src = base / f'{key}_{kind}.dds'
        world_check.check_map(src, tuple(n >> skip for n in SHEETS[key]), fmt)
        sources[kind] = src
    with pil_image.open(sources['albedo']) as image:
        images, mask = maps(image, key, soil_detail=soil_detail)
    for kind, src in sources.items():
        with pil_image.open(src) as original:
            size = original.size
            weight = _image(255 * _resize(mask, size))
            patch = images[kind].resize(size, pil_image.Resampling.BOX)
            result = pil_image.composite(patch, original.convert(patch.mode),
                                         weight)
        path = dest / src.name
        steps.encode(cooker, result, kind, path)
        # Keep the original compressed blocks at distance and on bare rock.
        data = lawn.merge(src.read_bytes(), path.read_bytes(), mask, size)
        path.write_bytes(data)
    shutil.copyfile(params, dest / params.name)


def build(base, out, cooker, *, soil_detail=False):
    """Publish the overlay only after all selected sheets pass validation."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            base.resolve()):
        raise ValueError('Choose a new output outside the HD pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pack = pathlib.Path(tmp) / 'pack'
        dest = pack / 'materials'
        dest.mkdir(parents=True)
        keys = (SOIL,) if soil_detail else SHEETS
        for key in keys:
            _write(base / 'materials', dest, key, cooker, soil_detail)
        info = SOIL_PACK if soil_detail else PACK
        (pack / 'pack.json').write_text(json.dumps(info, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path)
    parser.add_argument('--soil-detail', action='store_true',
                        help='Build only the close soil overlay')
    args = parser.parse_args()
    cooker = args.cooker.resolve() if args.cooker else pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.base, args.out, cooker, soil_detail=args.soil_detail)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
