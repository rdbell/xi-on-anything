"""Restore fine grass on mixed soil and lawn sheets in the city HD pack.

Run with --base WORLD_PACK --out PACK. Requires NumPy and Pillow.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import joinery  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


# The two Windurst sheets also contain footpaths and underwater mud.
SHEETS = {
    'd6e60d9d5e08a6ba': (4096, 4096),
    '4fa59474c8e28e3f': (4096, 4096),
    '900e96f3b0da628c': (512, 1024),
}
PACK = dict(name='City lawns', version=1, priority=187,
            materials_dir='materials')


def _resize(field, size):
    return np.asarray(Image.fromarray(field).resize(
        size, Image.Resampling.BICUBIC), dtype=np.float32)


def _soft(field, size, scale):
    small = tuple(max(1, n // scale) for n in size)
    return _resize(_resize(field, small), size)


def coverage(image):
    """Feather the grass boundary without following every dark fleck."""
    size = tuple(max(1, n // 12) for n in image.size)
    color = np.asarray(image.convert('RGB').resize(
        size, Image.Resampling.BOX), dtype=np.float32)
    r, g, b = np.moveaxis(color, -1, 0)
    mask = np.minimum((g - r + 7) / 12, (g - b - 26) / 11)
    mask = _resize(np.clip(mask, 0, 1), image.size)
    # Keep the original atlas borders and their wrap behavior.
    y, x = np.indices(image.size[::-1], dtype=np.float32, sparse=True)
    border = np.minimum(np.minimum(x, image.width - 1 - x),
                        np.minimum(y, image.height - 1 - y))
    t = np.clip(np.minimum(mask, border / 12), 0, 1)
    return t * t * (3 - 2 * t)


def _fan(rng, roots, heading, scale):
    """Draw tapering strokes in loose fans with a shared direction."""
    count = len(roots)
    angle = heading + rng.normal(0, .73, count)
    reach = rng.uniform(9, 27, count) * scale
    along = np.column_stack((np.cos(angle), np.sin(angle)))
    across = np.column_stack((-along[:, 1], along[:, 0]))
    root = roots + rng.normal(0, 3.5 * scale, roots.shape)
    bend = rng.normal(0, .09, count)
    center = root + (along * .50 + across * bend[:, None]) * reach[:, None]
    tip = root + along * reach[:, None]
    width = rng.uniform(.53, 1.31, count) * scale
    side = across * width[:, None]
    points = np.column_stack((root - side * .59, center - side, tip,
                              center + side, root + side * .59))
    return np.rint(points * 2).astype(int)


def blades(mask, seed, scale):
    """Each lawn uses a deterministic field in texture space."""
    h, w = mask.shape
    rng = np.random.default_rng(seed)
    field = rng.normal(size=(max(2, h // 88), max(2, w // 88)))
    flow = _resize(field.astype(np.float32), (w, h))
    count = int(w * h / (scale * 12.8)**2)
    roots = rng.integers([w, h], size=(count, 2))
    roots = roots[mask[roots[:, 1], roots[:, 0]] > 0]
    angle = 2.4 * flow[roots[:, 1], roots[:, 0]] + rng.normal(
        0, .7, len(roots))
    sheet = Image.new('L', (2 * w, 2 * h), 63)
    pen = ImageDraw.Draw(sheet)
    for first in range(0, len(roots), 4096):
        group = slice(first, first + 4096)
        origin = np.repeat(roots[group], 15, axis=0)
        direction = np.repeat(angle[group], 15)
        points = _fan(rng, origin, direction, scale)
        value = np.clip(rng.normal(132, 44, len(points)), 64, 247)
        for poly, light in zip(points.tolist(), value.astype(int).tolist()):
            pen.polygon(poly, fill=light)
            pen.polygon(poly[2:8], fill=min(254, light + 22))
    image = sheet.resize((w, h), Image.Resampling.LANCZOS)
    light = np.asarray(image, dtype=np.float32)
    return (light - _soft(light, (w, h), round(40 * scale))) / 58


def _bytes(values):
    return np.uint8(np.clip(values + .5, 0, 255))


def surface(image, seed, scale=1.):
    """Keep the painted patches and add fine grass between them."""
    size = image.size
    mask = coverage(image)
    detail = blades(mask, seed, scale)
    color = np.array(image.convert('RGB'), dtype=np.float32)
    for i, strength in enumerate((.185, .169, .13)):
        channel = color[:, :, i]
        broad = _soft(channel, size, round(16 * scale))
        change = .51 * (broad - channel) + broad * (strength * detail - .008)
        channel += mask * change
    albedo = Image.fromarray(_bytes(color))
    if 'A' in image.getbands():
        albedo.putalpha(image.getchannel('A'))
    return albedo, mask, detail


def _relief(kind, image, mask, detail):
    data = np.array(image.convert('RGB'), dtype=np.float32)
    weight = np.clip(_resize(mask, image.size), 0, 1)
    grain = _resize(detail, image.size)
    if kind == 'normal':
        dy, dx = np.gradient(.26 * grain)
        normal = np.dstack((-dx, dy, np.ones_like(dx)))
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        target = (normal + 1) * 127.5
    else:
        target = np.dstack((231 + 13 * grain, 201 - 8 * grain,
                            np.zeros_like(grain)))
    data += weight[:, :, None] * (target - data)
    return Image.fromarray(_bytes(data))


def merge(old, fresh, mask, size):
    """Only replace BC blocks under grass. Keep the distant mips intact."""
    data = bytearray(old)
    offset = 148
    w, h = size
    for _ in range(4):
        if min(w, h) < 4:
            break
        blocks = (w // 4) * (h // 4)
        selected = _resize(mask, (w // 4, h // 4)).ravel() > .03
        count = blocks * 16
        dst = np.frombuffer(data, np.uint8, count, offset).reshape(-1, 16)
        src = np.frombuffer(fresh, np.uint8, count, offset).reshape(-1, 16)
        dst[selected] = src[selected]
        offset += count
        w, h = w // 2, h // 2
    return data


def _write(base, out, key, size, cooker):
    params = (base / f'{key}.mat').read_text(encoding='utf-8')
    if 'keep_alpha=1' not in params.splitlines():
        raise ValueError(f'Expected original alpha for {key}')
    for kind in ('albedo', 'normal', 'orm'):
        skip, fmt = joinery.MAPS[kind]
        src = base / f'{key}_{kind}.dds'
        dims = tuple(n >> skip for n in size)
        world_check.check_map(src, dims, fmt)
        with Image.open(src) as image:
            if kind == 'albedo':
                scale = .65 if key == '900e96f3b0da628c' else 1.
                result, mask, detail = surface(image, int(key, 16), scale)
            else:
                result = _relief(kind, image, mask, detail)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'map.dds'
            steps.encode(cooker, result, kind, path)
            data = merge(src.read_bytes(), path.read_bytes(), mask, dims)
            (out / src.name).write_bytes(data)
    (out / f'{key}.mat').write_text(params, encoding='utf-8')


def build(base, out, cooker):
    """Publish a complete overlay in a new directory."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            base.resolve()):
        raise ValueError('Choose a new output outside the HD pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for key, size in SHEETS.items():
            _write(base / 'materials', folder, key, size, cooker)
        (pack / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path)
    args = parser.parse_args()
    cooker = args.cooker.resolve() if args.cooker else pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.base, args.out, cooker)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
