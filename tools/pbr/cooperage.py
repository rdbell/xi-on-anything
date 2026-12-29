"""Build wood and iron maps for two city barrels from a local HD pack.

Run python3 tools/pbr/cooperage.py --game GAME --base WORLD_PACK --out PACK.
Requires Pillow and NumPy.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import joinery  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


@dataclasses.dataclass(frozen=True)
class Barrel:
    """A reviewed mesh and the size of its shared texture in the DAT."""

    zone: int
    texture: int
    mesh: int
    size: tuple


# The same wood is painted onto pipes and awnings. Bind by mesh as well.
BASTOK = Barrel(235, 0x8e29d869093cf0f9, 0xc0e395f5c5c707d0, (256, 256))
SANDORIA = Barrel(230, 0x49c59c9b9bc01674, 0x00a8e935d6cfda2c, (128, 256))
PACK = dict(name='City barrels', priority=185, version=1,
            materials_dir='materials')
SETTINGS = """normal_scale=1.0
roughness_scale=1.0
metallic_scale=1.0
spec_boost=1.0
pom_scale=0.0
wet_zone=0.35
antitile=0
keep_alpha=1
fixed_albedo=1
"""


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _image(array):
    return Image.fromarray(np.uint8(np.clip(array + .5, 0, 255)))


def _wood(size, seed):
    """Follow the staves without warping their painted seams."""
    rng = np.random.default_rng(seed)
    width, height = size
    y, x = np.indices((height, width))

    def field(sx, sy):
        z = rng.normal(size=(round(height / sy), round(width / sx)))
        im = Image.fromarray(z.astype(np.float32))
        return np.asarray(im.resize(size, Image.Resampling.BICUBIC))

    bend = 2.3 * field(38, 102) + 1.0 * field(22, 51) + .48 * field(9, 21)
    sample = x + bend
    left = np.floor(sample).astype(int)
    t = sample - left

    def warp(sx, sy):
        z = field(sx, sy)
        return (1 - t) * z[y, left % width] + t * z[y, (left + 1) % width]

    long = warp(4, 53)
    fine = warp(1.85, 18)
    pits = field(2, 2)
    grain = .48 * long + .68 * fine + .23 * pits + .29 * field(5, 10)
    cracks = _ease((-fine - .38 * long - .12 * pits - .97) * 1.4)
    gaps = [4.5, 15.5, 25.5, 36.5, 47.5, 57.5]
    edge = np.minimum.reduce([abs(x + .5 - k * 8) for k in gaps])
    edge += .37 * field(7, 37) + .25 * pits
    joint = 1 - _ease((edge - .75) / 1.8)
    bevel = 1 - _ease((edge - 1.1) / 4.9)
    lip = np.exp(-((edge - 4.4) / 1.9)**2)
    gain = .16 * grain - .14 * cracks - .42 * joint - .12 * bevel + .16 * lip
    relief = .235 * grain - .29 * cracks - .72 * joint - .9 * bevel
    rough = .67 - .042 * grain + .073 * cracks + .11 * bevel
    ao = .99 - .19 * joint - .12 * bevel - .07 * cracks
    return gain, relief, rough, ao, pits, field(7, 4)


def _hoops(barrel, pits, flecks):
    y, x = np.indices(pits.shape)
    # In Bastok the upper right quarter is the lid. Its boards have no hoops.
    mask = (barrel == SANDORIA) | (x < 300) | (y >= 256)
    band = abs((y + .5) % 256 - 128)
    delta = np.minimum(band - 13, np.minimum(y, 511 - y) - 16)
    delta = delta + .33 * pits + .53 * flecks
    iron = mask * (1 - _ease((delta + 1.3) / 2.6))
    rolled = mask * (1 - _ease((delta + 3.5) / 6))
    wear = iron * np.exp(-((delta + 2.6) / 2.3)**2)
    rust = _ease((flecks + pits * .55 + .2) * .7)
    return iron, rolled, wear, rust


def _join(data):
    # At the waist one Bastok panel jumps 32 texels across the sheet.
    # Continue its grain below the cut and fade back around the lower hoop.
    t = _ease((np.arange(256) - 12) / 90)[:, None, None]
    data[256:, 256:] = data[256:, :256] * (1 - t) + data[256:, 256:] * t


def surface(guide, barrel):
    """Resolve joints and hoops in the first 64 by 64 original texels."""
    if guide.size != (512, 512):
        raise ValueError('Expected the HD barrel cell')
    source = np.asarray(guide.convert('RGB'), dtype=float)
    gain, relief, rough, ao, pits, flecks = _wood(guide.size, barrel.texture)
    iron, rolled, wear, rust = _hoops(barrel, pits, flecks)
    metal = iron * (.46 - .24 * rust) + .12 * wear
    light = .125 * pits + .08 * flecks + .47 * wear + .12
    color = source.copy()
    # The world pack restores the San d'Oria wood. Keep the fine scratches.
    if barrel == BASTOK:
        blur = guide.convert('RGB').filter(ImageFilter.GaussianBlur(5))
        color = .6 * color + .4 * np.asarray(blur)
    else:
        gain *= .7
        relief *= .72
        light *= .7
    color *= 1 + ((1 - iron) * gain + iron * light)[..., None]
    color *= source.mean(axis=(0, 1)) / np.maximum(color.mean(axis=(0, 1)), 1)
    height = (1 - iron) * relief + 1.5 * rolled + iron * .21 * pits
    rough = (1 - iron) * rough + iron * (.38 + .15 * rust - .1 * wear)
    ao = (1 - iron) * ao + iron * .99
    orm = np.dstack([ao, rough, metal])
    if barrel == BASTOK:
        color += (1 - iron[..., None]) * np.array([4., 1., -1.])
        for field in (color, height[..., None], orm):
            _join(field)
    dy, dx = np.gradient(height)
    normal = np.dstack([-dx, dy, np.ones_like(dy)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return dict(albedo=_image(color), normal=_image(127.5 * (normal + 1)),
                orm=_image(255 * orm))


def maps(albedo, barrel):
    """Keep UV coordinates, including the wrapped upper strip."""
    size = tuple(v * steps.SCALE for v in barrel.size)
    if albedo.size != size:
        raise ValueError('Unexpected HD atlas size')
    images = {
        'albedo': albedo.convert('RGB'),
        'normal': Image.new('RGB', size, (128, 128, 255)),
        'orm': Image.new('RGB', size, (255, 180, 0)),
    }
    cell = albedo.crop((0, 0, 512, 512))
    for kind, patch in surface(cell, barrel).items():
        sheet = images[kind]
        sheet.paste(patch, (0, 0))
        # Extend the edges sampled at the exact UV boundaries.
        for box, dest, pad in (
                ((511, 0, 512, 512), (512, 0), (16, 512)),
                ((0, 0, 512, 1), (0, size[1] - 16), (512, 16)),
                ((0, 0, 1, 512), (size[0] - 16, 0), (16, 512)),
                ((0, 511, 512, 512), (0, 512), (512, 16))):
            sheet.paste(patch.crop(box).resize(pad), dest)
    return images


def _write(game, base, cooker, folder, barrel):
    try:
        source = steps.source(game, barrel.zone, barrel)
    except ValueError as exc:
        raise ValueError(f'No matching barrel in zone {barrel.zone}') from exc
    if source.size != barrel.size:
        raise ValueError('Unexpected barrel atlas size')
    albedo = base / 'materials' / f'{barrel.texture:016x}_albedo.dds'
    size = tuple(v * steps.SCALE for v in barrel.size)
    world_check.check_map(albedo, size, 98)
    with Image.open(albedo) as image:
        images = maps(image, barrel)
    key = f'{barrel.texture:016x}-{barrel.mesh:016x}'
    for kind, image in images.items():
        dest = folder / f'{key}_{kind}.dds'
        steps.encode(cooker, image, kind, dest, joinery.MAPS[kind][0])
    (folder / f'{key}.mat').write_text(SETTINGS, encoding='utf-8')


def build(game, base, out, cooker):
    """Publish both mesh-specific overlays in a fresh directory."""
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, base, out = game.resolve(), base.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game) or out.is_relative_to(base):
        raise ValueError('Choose a new output folder outside the inputs')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        result = Path(work) / 'pack'
        folder = result / 'materials'
        folder.mkdir(parents=True)
        for barrel in (BASTOK, SANDORIA):
            _write(game, base, cooker, folder, barrel)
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
