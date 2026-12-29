"""Rebuild the squared stones on San d'Oria's walls.

Run with --base WORLD_PACK --out PACK. Needs Pillow and NumPy. The painted
joints stay in place. They become recessed mortar between worn blocks.
Pale lime stays in broken patches along edges that had it.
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

SHEET = 256
SCALE = 8
SIZE = (SHEET * SCALE, SHEET * SCALE)
# Head joints of each course in original texels, read off the game art.
WALLS = {
    # kabe_0, the large stones.
    'a9c1c77f481799dd': (
        (48, 113, 176, 200),
        (32, 97, 152, 224),
        (25, 72, 160, 200, 240),
        (7, 81, 144, 184, 232),
        (49, 96, 176, 240),
        (32, 112, 160, 224),
        (16, 96, 147, 200),
        (31, 72, 112, 159, 208),
    ),
    # kabe, the small stones.
    '047e588f8750947c': (
        (24, 57, 99, 153, 177, 224, 248),
        (17, 48, 80, 113, 160, 184, 208, 240),
        (12, 40, 81, 100, 119, 140, 165, 199, 231),
        (3, 40, 72, 93, 116, 136, 168, 200, 237),
        (24, 50, 88, 120, 152, 185, 224, 248),
        (16, 54, 84, 112, 144, 176, 216, 239),
        (9, 49, 72, 95, 136, 168, 199, 229),
        (15, 34, 54, 80, 106, 144, 176, 208, 236),
        (25, 50, 87, 120, 151, 184, 216, 249),
        (16, 54, 84, 113, 145, 175, 209, 240),
        (13, 41, 76, 89, 104, 140, 200, 232),
        (10, 44, 72, 92, 115, 136, 172, 210, 244),
        (24, 55, 97, 113, 162, 185, 200, 223, 241),
        (15, 48, 72, 89, 120, 136, 152, 175, 208, 232, 248),
        (40, 77, 95, 116, 144, 169, 201, 244),
        (9, 41, 72, 108, 136, 173, 206, 231),
    ),
}
PACK = dict(name="San d'Oria squared stone", version=1, priority=215,
            materials_dir='materials')
SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.70
pom_scale=0.000
wet_zone=0.45
antitile=0
keep_alpha=1
subsurface=0.00
sheen=0.00
"""
LOOK = dict(mortar=.70, block=.4, stain=.15, grain=.95, grit=.02,
            lime=.75, sand=.09, vary=.25, thin=1)


def blur(values, sigma):
    """Apply a Gaussian that wraps like the texture."""
    height, width = values.shape
    y = np.fft.fftfreq(height)[:, None]
    x = np.fft.rfftfreq(width)
    gain = np.exp(-2 * (np.pi * sigma)**2 * (x * x + y * y))
    return np.fft.irfft2(np.fft.rfft2(values) * gain, s=values.shape)


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _noise(rng, sigma):
    """Return wrapping noise with unit spread. Sigma is in original texels."""
    field = blur(rng.standard_normal(SIZE[::-1]), sigma * SCALE)
    return field / field.std()


def layout(rng, heads):
    """Return the distance to the nearest joint and a block number.

    The distance is in original texels on the large stones. Small stones
    count faster, so their joints and worn edges stay in proportion.
    """
    course = SHEET // len(heads)
    scale = (course / 32)**.7
    y, x = (np.mgrid[:SIZE[1], :SIZE[0]] + .5) / SCALE
    # Hand cut edges wander a little. The joints stay on the painted line.
    x += .22 * scale * _noise(rng, 3)
    y += .22 * scale * _noise(rng, 3)
    row = np.floor(y / course).astype(int) % len(heads)
    bed = np.abs(y - course * np.round(y / course))
    head = np.full_like(x, SHEET)
    block = np.zeros_like(row)
    first = 0
    for i, line in enumerate(heads):
        inside = row == i
        spot = x[inside] % SHEET
        line = np.array(line) + .5
        gap = np.abs(spot[:, None] - line)
        head[inside] = np.minimum(gap, SHEET - gap).min(axis=1)
        block[inside] = first + np.searchsorted(line, spot) % line.size
        first += line.size
    head, bed = head / scale, bed / scale
    # Corners wear away before the rest of an edge.
    corner = np.maximum(2.5 - np.abs(head - bed), 0)
    return np.minimum(head, bed) - corner * corner / 10, block, scale


def maps(guide, key, look=None):
    """Return the color, relief and roughness maps for a wall."""
    if guide.size != SIZE:
        raise ValueError('Unexpected wall size')
    look = dict(LOOK, **(look or {}))
    rng = np.random.default_rng(int(key, 16))
    dist, block, scale = layout(rng, WALLS[key])
    dist -= .22 * np.maximum(_noise(rng, 1.2), 0)
    # A second generator keeps the block shapes fixed when wear changes.
    aging = np.random.default_rng((int(key, 16), 1))
    dist += look['vary'] * np.clip(_noise(aging, 5), -1.5, 1.5)
    patch = _smooth((_noise(aging, 1.6) + .5) / 1.4)
    clump, sand = _noise(aging, .6), _noise(aging, .13)
    joint = 1 - _smooth((dist - .2) / .7)
    lip = 1 - _smooth((dist - .15) / 2.4)

    color = np.asarray(guide.convert('RGB'), float)
    light = color.mean(axis=2)
    tone = np.log(light + 8)
    # Leave the joints out of the averages so their paint cannot spread.
    face = _smooth((dist - .8) / 1.6)
    weight = np.maximum(blur(face, 3 * SCALE), 1e-3)
    stain = blur(tone * face, 3 * SCALE) / weight
    size = np.bincount(block.ravel(), face.ravel())
    mean = np.bincount(block.ravel(), (tone * face).ravel()) / size
    whole = (tone * face).sum() / face.sum()
    soft = blur(tone, .35 * SCALE)
    wear = soft - stain
    # Only joints with pale paint in the original leave lime on the edges.
    lime = (blur(joint * np.maximum(wear, 0), .8 * SCALE) /
            np.maximum(blur(joint, .8 * SCALE), .05))
    rim = _smooth((dist - .4) / .5) * (1 - _smooth((dist - 1) / 1.1))
    lime = np.clip(lime, 0, .3) * patch * rim
    # Drop most lime from the mortar and keep the dark cracks.
    wear -= (.85 - .3 * patch) * joint * np.maximum(wear, 0)
    fine = tone - soft
    fine -= .5 * joint * np.maximum(fine, 0)
    # The strongest lime would still read as a white line.
    wear -= .8 * lip * np.maximum(wear - .2, 0)
    fine -= .8 * lip * np.maximum(fine - .1, 0)

    level = blur(mean[block] - whole, .5 * SCALE)
    paint = (stain + look['block'] * level +
             look['stain'] * (stain - whole - level) +
             wear * (1 - .6 * lip) + look['grain'] * fine)
    paint += look['lime'] * scale**look['thin'] * lime
    paint += look['sand'] * joint * (clump + sand)
    # Mortar is darkest where the lime has washed out. Thin joints flicker
    # in motion, so the small stones get less contrast.
    depth = (1 - look['mortar']) * scale**look['thin']
    paint += np.log(1 - depth * joint * (1.15 - .4 * patch))
    gain = np.exp(paint - tone)
    gain *= light.mean() / (light * gain).mean()
    albedo = _image(color * gain[..., None])
    albedo.putalpha(guide.convert('RGBA').getchannel('A'))

    # Relief is in original texels. Dark painted hollows sit a little lower.
    lean = rng.uniform(-.35, .35, size.size)[block]
    hollow = np.tanh(3 * blur(tone - stain, .6 * SCALE)) * (1 - lip)
    height = (.30 * hollow + .10 * _noise(rng, .8) * (1 - joint) +
              blur(lean, .4 * SCALE) - .65 * lip - .60 * joint)
    height += .10 * joint * clump
    height = blur(height, .12 * SCALE) * scale
    height += look['grit'] * (_noise(rng, .14) * (1 - joint) +
                              1.5 * sand * joint)
    dy, dx = (np.roll(height, -1, a) - np.roll(height, 1, a) for a in (0, 1))
    slope = np.dstack((-dx, dy)) * SCALE / 2 * .55
    normal = np.dstack((slope, np.ones_like(height)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    rough = .74 + .14 * joint - .05 * np.tanh(3 * wear)
    shade = 1 - .45 * joint - .16 * lip
    orm = _image(255 * np.dstack((shade, rough, np.zeros_like(shade))))
    return dict(albedo=albedo, normal=_image(127.5 * (normal + 1)), orm=orm)


def build(base, out, cooker, look=None):
    """Publish both walls in a new folder outside the source pack."""
    base, final = base.resolve(), out.resolve()
    if out.is_symlink() or final.exists() or final.is_relative_to(base):
        raise ValueError('Choose a new output folder outside the base pack')
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent) as work:
        pack = pathlib.Path(work) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for key in WALLS:
            path = base / 'materials' / f'{key}_albedo.dds'
            world_check.check_map(path, SIZE, 98)
            with Image.open(path) as image:
                images = maps(image.convert('RGBA'), key, look)
            for kind, image in images.items():
                steps.encode(cooker, image, kind, folder / f'{key}_{kind}.dds',
                             1 if kind == 'orm' else 0)
            (folder / f'{key}.mat').write_text(SETTINGS, encoding='utf-8')
        (pack / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                        encoding='utf-8')
        pack.rename(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.base, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
