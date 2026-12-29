"""Round the street cobbles in both eras of Bastok Markets.

Run with --base RECONSTRUCTED_STONE_PACK --out PACK. Needs Pillow and NumPy.
The painted joints stay in place. Relief follows the painted stones.
"""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

KEY = '1480bf01110a7df4'
SIZE = (4096, 2048)
PACK = dict(name='Bastok cobbles', version=1, priority=215,
            materials_dir='materials')
# Parallax also casts a hard shadow from each joint, so it stays off.
SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost={spec:.2f}
pom_scale=0.000
wet_zone=0.45
antitile=0
keep_alpha=1
subsurface=0.00
sheen=0.00
"""
# Texel radii split the paint into grain, stones and broad stains.
GRAIN, STONE, STAIN = 3, 7, 60
LOOK = dict(grain=.45, contrast=1.0, relief=2.5, green=.015, spec=.5)


def blur(values, sigma):
    """Apply a Gaussian that wraps like the texture."""
    height, width = values.shape
    y = np.fft.fftfreq(height)[:, None]
    x = np.fft.rfftfreq(width)
    gain = np.exp(-2 * (np.pi * sigma) ** 2 * (x * x + y * y))
    return np.fft.irfft2(np.fft.rfft2(values) * gain, s=values.shape)


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _normal(height):
    # The renderer flips green before it applies the UV basis.
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2
    vector = np.dstack((-dx, dy, np.ones_like(dx)))
    vector /= np.linalg.norm(vector, axis=2, keepdims=True)
    return _image((vector + 1) * 127.5)


def maps(albedo, height, look=None):
    """Return the three maps from the base color and its height mask."""
    look = {**LOOK, **(look or {})}
    color = np.asarray(albedo.convert('RGB'), np.float32)
    light = color.mean(axis=2)
    soft = blur(light, GRAIN)
    stain = blur(light, STAIN)
    # Stones are painted darker than the lime around them.
    paint = _smooth(.5 + (stain - blur(light, STONE)) / 26)
    mask = blur(np.asarray(height, np.float32) / 255, STONE + 3)
    dome = .6 * paint + .4 * _smooth((mask - .3) / .5)

    tone = stain + look['contrast'] * (soft - stain)
    tone += look['grain'] * (light - soft)
    tone += light.mean() - tone.mean()
    hue = np.dstack([blur(color[:, :, i], GRAIN) for i in range(3)])
    hue /= np.maximum(soft, 1)[:, :, None]
    # Dusk skylight is short on green, which turns grey stone purple.
    tint = 1 + look['green'] * np.array((0, 1, -.4), np.float32)
    rgb = _image(np.maximum(tone, 4)[:, :, None] * hue * tint)
    rgb.putalpha(albedo.getchannel('A'))

    normal = _normal(look['relief'] * dome)
    # Wet joints near the canals read this height.
    normal.putalpha(_image(70 + 150 * dome))
    # Pale joints must stay pale in shade, so occlusion only hints at depth.
    shade = .95 + .05 * dome
    rough = .86 - .06 * dome
    orm = _image(255 * np.dstack((shade, rough, np.zeros_like(dome))))
    return dict(albedo=rgb, normal=normal, orm=orm)


def build(base, out, cooker, look=None):
    """Write a separate pack with the rounded cobbles."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            base.resolve()):
        raise ValueError('Choose a new folder outside the base pack')
    source = {}
    for kind in ('albedo', 'normal'):
        path = base / 'materials' / f'{KEY}_{kind}.dds'
        world_check.check_map(path, SIZE, 98)
        with Image.open(path) as image:
            source[kind] = image.convert('RGBA')
    images = maps(source['albedo'], source['normal'].getchannel('A'), look)

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for kind, image in images.items():
            # BC5 has no room for height, so the normal uses BC7 like ORM.
            encoding = 'orm' if kind == 'normal' else kind
            steps.encode(cooker, image, encoding, folder / f'{KEY}_{kind}.dds',
                         dict(albedo=0, normal=1, orm=2)[kind])
        spec = {**LOOK, **(look or {})}['spec']
        (folder / f'{KEY}.mat').write_text(SETTINGS.format(spec=spec),
                                          encoding='utf-8')
        (pack / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    for name, value in LOOK.items():
        parser.add_argument(f'--{name}', type=float, default=value)
    args = parser.parse_args()
    cooker = pbr_cook.binary_path()
    if pbr_cook.needs_build(cooker) and not pbr_cook.build_cooker(cooker):
        parser.error('Could not build the texture cooker')
    try:
        build(args.base, args.out, cooker,
              {name: getattr(args, name) for name in LOOK})
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
