"""Build stone and glazed clay maps for reviewed city meshes.

Run python3 tools/pbr/vessels.py --base WORLD_PACK --out PACK.
Requires NumPy, Pillow and the compact HD world pack.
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
from pbr import geometry_columns  # pylint: disable=wrong-import-position
from pbr import geometry_sandoria  # pylint: disable=wrong-import-position
from pbr import geometry_windurst  # pylint: disable=wrong-import-position
from pbr import joinery  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

_PACK = dict(name='Carved stone and fired clay', priority=186, version=1,
             materials_dir='materials')
# Stone charts occupy a small part of each sheet. The shaft needs twice
# the linear resolution because a single chart spans four metres.
_STONE = (
    (geometry_columns.PAIRS[1], (512, 1024), (0, 0, 800, 1088), 2, (0, 768)),
    (geometry_columns.PAIRS[0], (2048, 1024), (1248, 224, 1824, 416), 1, None),
    (geometry_sandoria.PAIRS[1], (1024, 1024), (0, 32, 1024, 544), 1,
     (0, 1024)),
)


def _field(values, size):
    return np.asarray(Image.fromarray(values.astype(np.float32)).resize(
        size, Image.Resampling.BICUBIC))


def _noise(rng, size, pitch, aspect=1):
    shape = (max(1, round(size[1] / pitch)),
             max(1, round(size[0] / pitch / aspect)))
    return _field(rng.standard_normal(shape), size)


def _soft(values, scale):
    h, w = values.shape
    return _field(_field(values, (w // scale, h // scale)), (w, h))


def _maps(rgb, relief, ao, rough):
    dy, dx = np.gradient(relief)
    norm = np.stack((-dx, dy, np.ones_like(dx)), axis=2)
    norm /= np.linalg.norm(norm, axis=2, keepdims=True)
    orm = np.stack((ao, rough, np.zeros_like(ao)), axis=2)

    def image(data):
        return Image.fromarray(np.uint8(np.clip(data + .5, 0, 255)))

    return dict(albedo=image(rgb), normal=image((norm + 1) * 127.5),
                orm=image(orm * 255))


def stitch(image, left, right, top, bottom):
    """Blend both ends of a wrapped chart and pad across the UV cut."""
    band = np.array(image.crop((0, top, image.width, bottom)), np.float32)
    offset = np.arange(16)
    weight = (.5 * (1 - offset / 15) ** 2)[None, :, None]
    a = band[:, left + offset]
    b = band[:, right - 1 - offset]
    band[:, left + offset] = a + weight * (b - a)
    band[:, right - 1 - offset] = b + weight * (a - b)
    pad = np.arange(8)
    band[:, left - 1 - pad] = band[:, right - 1 - pad]
    band[:, (right + pad) % image.width] = band[:, left + pad]
    image.paste(Image.fromarray(np.uint8(band + .5)), (0, top))


def stone(image, seed):
    """Derive mineral flecks and shallow pores from the painted weathering."""
    rgb = np.array(image.convert('RGB'), dtype=np.float32)
    light = rgb.mean(axis=2)
    rng = np.random.default_rng(seed)
    dust, sand, grit, vein, wear = (
        _noise(rng, image.size, scale) for scale in (1.6, 3, 6, 13, 26))
    coarse = _soft(light, 24)
    spots = np.tanh((light - coarse) / 26)
    pits = np.clip((-.72 * grit - .76 * sand - .43 * vein -
                    .31 * dust - .55 * spots - 1.1) * 1.35, 0, 1)
    fleck = np.tanh(.57 * dust + .66 * sand + .42 * grit)
    mineral = np.tanh(.65 * vein + .48 * wear + .66 * grit)
    detail = .09 * fleck + .043 * mineral - .164 * pits
    detail += .07 * np.tanh((light - _soft(light, 7)) / 14)
    # Keep broad changes in value, including the waterline on the base.
    rgb *= (1 + detail - _soft(detail, 48))[:, :, None]
    relief = .27 * spots + .16 * mineral + .14 * fleck - .49 * pits
    rough = np.clip(.72 - .068 * spots + .11 * pits + .06 * mineral, .5, .94)
    return _maps(rgb, relief, .95 - .21 * pits, rough)


def clay(image):
    """Follow painted bands and let exposed clay scatter more light."""
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    light = rgb.mean(axis=2)
    rng = np.random.default_rng(239)
    grain = _noise(rng, image.size, 1.7)
    flecks = _noise(rng, image.size, 4.5)
    streaks = _noise(rng, image.size, 2.4, 14)
    wear = _noise(rng, image.size, 13)
    edge = light - _soft(light, 9)
    accent = np.tanh((light - _soft(light, 26)) / 25)
    blue = np.clip((rgb[..., 2] - rgb[..., 0] + 6) / 18, 0, 1)
    glaze = np.clip(.23 + .68 * blue + .24 * accent + .09 * wear, 0, 1)
    chips = np.clip(-.85 * flecks - .45 * grain - .52 * wear - 1.4, 0, 1)
    tone = .032 * accent + .026 * grain + .019 * flecks + .016 * streaks
    tone += np.clip(edge * .004, -.06, .06) - .09 * chips
    color = rgb + .28 * (rgb - light[..., None])
    color *= (1 + tone - _soft(tone, 32))[..., None]
    relief = .14 * accent + .085 * streaks + .04 * flecks + .028 * grain
    relief += .16 * glaze - .15 * chips
    rough = .63 - .27 * glaze + .034 * flecks + .13 * chips
    return _maps(color, relief, .94 - .11 * chips, np.clip(rough, .31, .9))


def _base(folder, texture, size):
    key = f'{texture:016x}'
    text = (folder / f'{key}.mat').read_text(encoding='utf-8')
    if 'keep_alpha=1' not in text.splitlines():
        raise ValueError(f'Missing original alpha for {key}')
    paths = {}
    for kind, (skip, fmt) in joinery.MAPS.items():
        path = folder / f'{key}_{kind}.dds'
        world_check.check_map(path, tuple(v >> skip for v in size), fmt)
        paths[kind] = path
    return text, paths


def _stone(folder, cooker, spec, base):
    (mesh, texture), size, box, scale, seam = spec
    text, paths = _base(base, texture, size)
    key = f'{texture:016x}-{mesh:016x}'
    with Image.open(paths['albedo']) as src:
        full = src.convert('RGB').resize(tuple(v * scale for v in size),
                                         Image.Resampling.LANCZOS)
    maps = stone(full.crop(box), mesh)
    for kind, patch in maps.items():
        if kind == 'albedo':
            image = full
        else:
            image = Image.new('RGB', full.size, (128, 128, 255)
                              if kind == 'normal' else (242, 184, 0))
        image.paste(patch, box)
        if seam:
            stitch(image, *seam, box[1], box[3])
        steps.encode(cooker, image, kind, folder / f'{key}_{kind}.dds',
                     int(kind == 'orm'))
    (folder / f'{key}.mat').write_text(text, encoding='utf-8')


def _pottery(folder, cooker, pairs, base):
    texture = pairs[0][1]
    text, paths = _base(base, texture, (2048, 2048))
    keys = [f'{t:016x}-{m:016x}' for m, t in pairs if t == texture]
    # The upper left quarter holds the painted bodies. Leave the wood
    # and handles on their own charts and retain the original coarse mips.
    with Image.open(paths['albedo']) as src:
        maps = clay(src.crop((0, 0, 1024, 1024)))
    for kind, patch in maps.items():
        for left in (8, 264, 520):
            stitch(patch, left, left + 240, 0, 512)
        stitch(patch, 8, 504, 544, 1024)
        skip, fmt = joinery.MAPS[kind]
        side = 2048 >> skip
        out = folder / f'{keys[0]}_{kind}.dds'
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'crop.dds'
            steps.encode(cooker, patch, kind, path, skip)
            box = 0, 0, side // 2, side // 2
            out.write_bytes(joinery.merge(paths[kind], path, side, box, fmt,
                                          True))
        for key in keys[1:]:
            shutil.copyfile(out, folder / f'{key}_{kind}.dds')
    for key in keys:
        (folder / f'{key}.mat').write_text(text, encoding='utf-8')


def build(base, out, cooker):
    """Publish a complete, mesh-specific overlay outside the input pack."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            base.resolve()):
        raise ValueError('Choose a new output folder outside the world pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for spec in _STONE:
            _stone(folder, cooker, spec, base / 'materials')
        for pairs in (geometry_windurst.PAIRS, geometry_windurst.WATERS_PAIRS):
            _pottery(folder, cooker, pairs, base / 'materials')
        (pack / 'pack.json').write_text(json.dumps(_PACK, indent=2),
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
