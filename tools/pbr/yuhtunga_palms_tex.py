"""Paint the moving tree fern sheet for Yuhtunga Jungle.

Mount the output with both --textures and FFXI_PBR_PACKS. The moving
crowns and the world pass look up the same sheet with different keys.
"""

import argparse
import json
import math
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import make_texpack  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

PALM = '84fe4076572c0651'
UPLOAD = '8e7ceaea0fd6bb63_128x256.dds'
_SETTINGS = """normal_scale=0
roughness_scale=1
metallic_scale=0
spec_boost=0.12
pom_scale=0
wet_zone=0
keep_alpha=0
foliage=1
"""


def _samples(leaf):
    """Use the hanging leaflets for color and the pale petiole for grain."""
    rgb = np.asarray(leaf.crop((0, 211, 113, 249)))
    palette = np.percentile(rgb[rgb[:, :, 3] > 90, :3], [20, 82], axis=0)
    strip = leaf.crop((112, 80, 128, 160)).convert('L')
    grain = np.asarray(strip, float)
    grain -= grain.mean(axis=0)
    return palette, grain


def _blade(height, span, rng):
    """Return the center line and half width from the rib to the point."""
    length = (40 + 313 * span) * rng.uniform(.80, 1.06)
    along = np.arange(math.ceil(length)) / length
    slope = .61 + .63 * (1 - height / 1500)**2
    bend = rng.uniform(.00123, .00165) * length
    rise = min(height - 28, slope * length)
    axis = height - rise * along + bend * length * along**2.58
    axis += rng.uniform(-10, 10) * np.sin(math.pi * along)
    width = rng.uniform(16, 20.5) * (.64 + .36 * span)
    radius = width * (.65 + .52 * np.sin(math.pi * along)**.65)
    radius *= (1 - along**2)**.59
    return along, axis, radius


def _pinna(half, height, samples, rng):
    (shade, sun), grain = samples
    span = math.sin(math.pi * (height - 65) / 1290)**.74
    along, axis, radius = _blade(height, span, rng)
    x = np.arange(len(along))
    y = np.round(axis).astype(int) + np.arange(-26, 27)[:, None]
    across = (y - axis) / radius
    edge = np.abs(across)
    alpha = np.clip(radius * (1 - edge) + .5, 0, 1)
    # The fold twists along the blade. Keep its finer veins parallel.
    phase = rng.uniform(0, math.tau)
    fold = np.tanh(across * 9) * np.cos(phase + along * 3)
    veins = np.cos(22 * across + .6 * np.sin(along * 8))
    light = rng.uniform(.68, 1.21) + .18 * fold - .17 * edge
    light += .33 * np.exp(-125 * across**2) + .048 * veins
    row = (x // 2 + height) % len(grain)
    col = np.clip((7.5 + across * 7).astype(int), 0, grain.shape[1] - 1)
    light += grain[row, col] * .009
    color = shade * [.79, .97, 1.05] + (sun - shade) * along[:, None]**.68
    color *= [1.08 + .07 * math.cos(phase), 1.02, .90]
    rgb = light[..., None] * color
    pixels = half[y, x]
    active = alpha * 255 > pixels[:, :, 3]
    pixels[active, :3] = rgb[active]
    pixels[active, 3] = alpha[active] * 255
    half[y, x] = pixels


def frond(leaf):
    """Stagger the two rows and leave a bare stalk at the trunk."""
    samples = _samples(leaf)
    rng = np.random.default_rng(123)
    art = np.full((1536, 832, 4), [46, 68, 27, 0], float)
    for side, half in enumerate((art[:, 415::-1], art[:, 416:])):
        for index in range(27):
            height = 109 + index * 47 + 13 * side + rng.integers(-10, 11)
            _pinna(half, height, samples, rng)
    y, x = np.ogrid[:1536, :832]
    t = y / 1536
    axis = 416 + 95 * (1 - t)**4 - 25 * np.sin(math.tau * t)
    offset = (x - 415.5) / (2 + t * 10)
    width = np.sin(np.clip((y - 14) / 105, 0, 1) * math.pi) * 11
    tip = np.abs(x - 415.5) < width
    art[tip & (x < 416)] = [65, 83, 32, 255]
    art[tip & (x >= 416)] = [44, 65, 26, 255]
    stem = (y > 36) & (np.abs(offset) < 1)
    light = .94 - .31 * t + .34 * np.cos(3 * offset + .45)
    art[stem, :3] = light[stem, None] * [83, 82, 41]
    art[stem, 3] = 255
    u = np.clip(x + 416 - axis, 0, 830)
    left = u.astype(int)
    blend = (u - left)[..., None]
    pixels = art[y, left] * (1 - blend) + art[y, left + 1] * blend
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def atlas(source, leaf):
    """Keep the bark above row 64 and the liana beyond column 106."""
    # Opaque DAT pixels alternate between alpha 119 and 136.
    sheet = source.copy()
    sheet.putalpha(source.getchannel('A').point(lambda a: min(255, a * 2)))
    sheet = sheet.resize((1024, 2048), Image.Resampling.BICUBIC)
    sheet = sheet.filter(ImageFilter.UnsharpMask(4, 100, 3))
    sheet.paste((46, 68, 27, 0), (0, 512, 848, 2048))
    sheet.paste(frond(leaf), (0, 512))
    return sheet


def mipmaps(sheet):
    """Keep the frond's cutout area without thickening the vine."""
    levels = make_texpack.mip_chain(np.asarray(sheet))
    coverage = (levels[0][512:, :832, 3] >= 128).mean()
    for level in levels[1:]:
        height, width = level.shape[:2]
        if width < 8:
            break
        alpha = level[height // 4:, :round(width * 104 / 128), 3]
        threshold = np.quantile(alpha, 1 - coverage)
        alpha[:] = np.clip(alpha * (128 / max(1, threshold)), 0, 255)
    return levels


def write_pack(out, sheet):
    """Write the same compressed cutout for both texture loaders."""
    out.mkdir(parents=True)
    folder = out / 'materials'
    folder.mkdir()
    path = folder / f'{PALM}_albedo.dds'
    make_texpack.write_dds(path, mipmaps(sheet))
    shutil.copyfile(path, out / UPLOAD)
    orm = np.full((4, 4, 4), [255, 224, 0, 255], np.uint8)
    make_texpack.write_dds(folder / f'{PALM}_orm.dds',
                           make_texpack.mip_chain(orm))
    (folder / f'{PALM}.mat').write_text(_SETTINGS, encoding='utf-8')
    config = dict(name='Yuhtunga tree fern leaves', version=1,
                  priority=219, materials_dir='materials')
    (out / 'pack.json').write_text(json.dumps(config, indent=2) + '\n',
                                   encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True, type=pathlib.Path)
    parser.add_argument('--out', required=True, type=pathlib.Path)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.game.resolve()):
        parser.error('Choose a new output folder outside the game')
    path = zone.resolve_zone_dat(args.game, 123)
    if not path:
        parser.error('Cannot find Yuhtunga Jungle')
    _, _, textures, _ = zone.load_zone_dat(path)
    images = []
    for name, key in [('yu_w10c', PALM), ('yu_w14c', 'a8241d05a3691d96')]:
        digest, width, height, raw = textures['model', name]
        if digest != int(key, 16) or (width, height) != (128, 256):
            parser.error(f'Unexpected sheet for {name}')
        images.append(Image.frombytes('RGBA', (width, height), bytes(raw)))
    write_pack(args.out, atlas(images[0], images[1]))


if __name__ == '__main__':
    main()
