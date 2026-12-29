"""Build the square paving of Southern San d'Oria from its original art.

Run python3 tools/pbr/flagstones.py --game GAME --base WORLD_PACK --out PACK.
The DAT supplies the painted joints and slab tones. The world pack supplies
the restored color. Needs Pillow and NumPy.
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
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

PAVING = 0x2e6228be6856c114
ZONE = 230
SCALE = 8
_PITCH = 64
_FIRST = 32
_PACK = dict(name="San d'Oria paving", priority=215, version=1,
             materials_dir='materials')
_SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.85
pom_scale=0.004
wet_zone=0.45
antitile=0
keep_alpha=1
subsurface=0.00
sheen=0.00
"""


def source(game):
    """Return the painted sheet from the player's DAT."""
    path = zone.resolve_zone_dat(game, ZONE)
    if not path:
        raise ValueError(f'Cannot resolve zone {ZONE}')
    for key, width, height, rgba in zone.load_zone_dat(path)[2].values():
        if key == PAVING:
            return Image.frombytes('RGBA', (width, height), rgba)
    raise ValueError(f'Missing paving {PAVING:016x}')


def _blur(values, sigma, axes=(0, 1)):
    # The sheet repeats, so filter in the frequency domain to wrap.
    for axis in axes:
        freq = np.fft.rfftfreq(values.shape[axis])
        gain = np.exp(-2 * (np.pi * sigma * freq) ** 2)
        shape = [1] * values.ndim
        shape[axis] = gain.size
        spectrum = np.fft.rfft(values, axis=axis) * gain.reshape(shape)
        values = np.fft.irfft(spectrum, values.shape[axis], axis)
    return values


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _grow(values):
    # Pixel centers of both sizes line up under this periodic resize.
    padded = np.pad(values, 4, mode='wrap').astype(np.float32)
    size = tuple((n + 8) * SCALE for n in reversed(values.shape))
    image = Image.fromarray(padded).resize(size, Image.Resampling.BICUBIC)
    edge = 4 * SCALE
    return np.asarray(image, np.float64)[edge:-edge, edge:-edge]


def _grain(rng, size, sigma):
    values = _blur(rng.standard_normal((size, size)), sigma)
    return values / values.std()


def _trace(light, line):
    """Follow one painted vertical joint and tell cracks from pale lime."""
    offsets = np.arange(-3, 3)
    ridge = light - (np.roll(light, 3, 1) + np.roll(light, -3, 1)) / 2
    band = ridge[:, line + offsets]
    weight = _blur(np.abs(band), 5, (0,))
    center = (weight * (offsets + .5)).sum(1) / weight.sum(1)
    crack = _blur(np.maximum(-band, 0).max(1), 2.5, (0,))
    lime = _blur(np.maximum(band, 0).max(1), 2.5, (0,))
    return center, np.clip((crack - lime) / 16, -1, 1)


def _spread(line):
    values = np.pad(line, 4, mode='wrap')
    old = np.arange(-4, line.size + 4) + .5
    new = (np.arange(line.size * SCALE) + .5) / SCALE
    return np.interp(new, old, values)


def _upright(light):
    """Measure pixels to the nearest vertical joint, and how dark it is."""
    size = light.shape[0] * SCALE
    near = np.full((size, size), np.inf)
    tone = np.zeros((size, size))
    x = np.arange(size) + .5
    for line in range(_FIRST, light.shape[0], _PITCH):
        center, crack = (_spread(v) for v in _trace(light, line))
        gap = np.abs(x - (line + center[:, None]) * SCALE)
        gap = np.minimum(gap, size - gap) - 3.8 - 1.8 * crack[:, None]
        tone = np.where(gap < near, crack[:, None], tone)
        near = np.minimum(near, gap)
    return near, tone


def _joints(light):
    """Join both directions into one distance and tone."""
    across, first = _upright(light)
    down, second = (v.T for v in _upright(light.T))
    # Corners wear before the rest of an edge.
    corner = np.maximum(12 - np.abs(across - down), 0)
    edge = np.minimum(across, down) - corner * corner / 48
    return edge, np.where(across < down, first, second)


def _slabs(light):
    """Return each slab's painted tone and a slight tilt that follows it."""
    count = light.shape[0] // _PITCH
    order = np.roll(light, (-_FIRST, -_FIRST), (0, 1))
    cells = order.reshape(count, _PITCH, count, _PITCH).swapaxes(1, 2)
    cells = cells[:, :, 6:-6, 6:-6]
    tone = cells.mean((2, 3)) / light.mean() - 1
    ramp = np.linspace(-1, 1, cells.shape[2])
    tilt = np.stack([(cells * ramp).mean((2, 3)),
                     (cells * ramp[:, None]).mean((2, 3))])
    tilt /= max(np.abs(tilt).max(), 1e-6)
    full = np.ones((_PITCH * SCALE, _PITCH * SCALE))
    shift = _FIRST * SCALE
    return [np.roll(np.kron(v, full), (shift, shift), (0, 1))
            for v in (tone, *tilt)]


def _faces(color, edge):
    """Replace the painted joint lines with the stone beside them."""
    keep = _smooth((edge - 6) / 10)
    weight = _blur(keep, 14) + 1e-4
    base = np.dstack([_blur(color[:, :, i] * keep, 14) / weight
                      for i in range(3)])
    # Borrow grain from the middle of the slabs.
    half = _PITCH * SCALE // 2
    detail = color.mean(2)
    detail = np.roll(detail - _blur(detail, 6), (half, half), (0, 1))
    fill = base + detail[:, :, None]
    return fill + (color - fill) * keep[:, :, None], base


def _bytes(values):
    return np.uint8(np.clip(values + .5, 0, 255))


def maps(raw, guide):
    """Rebuild the seams while keeping the painted color and tones."""
    count = _PITCH * 4
    if raw.size != (count, count) or guide.size != (count * SCALE,) * 2:
        raise ValueError('Unexpected paving size')
    light = np.asarray(raw.convert('L'), np.float64)
    color = np.asarray(guide.convert('RGB'), np.float64)
    size = guide.width
    rng = np.random.default_rng(PAVING)
    fine, grit, nick, wear = (
        _grain(rng, size, s) for s in (1.1, 3, 8, 22))

    edge, crack = _joints(light)
    edge = edge - wear - .5 * grit - 5 * np.maximum(nick - 1.2, 0)
    joint = 1 - _smooth(edge / 4 + .5)
    bevel = 1 - _smooth(edge / 20)
    tone, lean_x, lean_y = _slabs(light)
    face, base = _faces(color, edge)

    # Small painted dark spots are chips. Skip the joints themselves.
    spots = light - _blur(light, 5)
    pits = _smooth((-_grow(spots) - 11) / 14) * (1 - bevel)

    # Lime survives in broken stretches where the art paints a pale line.
    lime = _smooth((.1 * wear + .03 * grit - crack - .06) / .45)
    relief = .11 * fine + .11 * grit + .5 * wear - 1.5 * pits
    relief -= 4.2 * bevel + (3 - 1.2 * lime) * joint
    # Differences across the border keep the relief seamless.
    dx = (np.roll(relief, -1, 1) - np.roll(relief, 1, 1)) / 2
    dy = (np.roll(relief, -1, 0) - np.roll(relief, 1, 0)) / 2
    flat = 1 - bevel
    dx += .022 * lean_x * flat
    dy += .022 * lean_y * flat
    # The world shader flips green before applying the UV basis.
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    height = 212 + 2 * grit - 20 * pits - 40 * bevel - 80 * joint
    normal = _bytes(np.dstack((normal * 127.5 + 127.5, height)))

    broad = base.mean(2) / base.mean() - 1
    gain = 1 + 2.2 * tone + .5 * np.clip(broad, -.15, .15)
    gain *= 1 + .025 * np.tanh(grit) - .12 * pits
    rim = bevel * (1 - joint)
    gain *= 1 + rim * (.2 * lime - .08)
    gain *= 1 - joint * (.3 - .52 * lime)
    face = np.maximum(face * gain[:, :, None], 0)
    # Match each channel's linear mean so the light in the scene holds.
    goal, now = (((v / 255) ** 2.2).mean((0, 1)) for v in (color, face))
    albedo = Image.fromarray(_bytes(face * (goal / now) ** (1 / 2.2)))
    albedo.putalpha(guide.getchannel('A'))

    rough = .605 - .5 * tone + .01 * wear + .01 * grit + .12 * joint
    rough += .03 * bevel + .1 * pits
    ao = 1 - (.4 - .2 * lime) * joint - .1 * bevel - .15 * pits
    orm = np.dstack((ao, np.clip(rough, .5, .9), np.zeros_like(ao)))
    return dict(albedo=albedo, normal=Image.fromarray(normal),
                orm=Image.fromarray(_bytes(orm * 255)))


def build(game, base, out, cooker):
    """Write a separate pack outside the game and the base pack."""
    if out.is_symlink() or out.exists() or any(
            out.resolve().is_relative_to(p.resolve()) for p in (game, base)):
        raise ValueError('Choose a new folder outside the inputs')
    path = base / 'materials' / f'{PAVING:016x}_albedo.dds'
    world_check.check_map(path, (2048, 2048), 98)
    with Image.open(path) as image:
        images = maps(source(game), image.convert('RGBA'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for kind, image in images.items():
            # The BC7 encoding keeps the height in the normal's alpha.
            encoding = 'orm' if kind == 'normal' else kind
            steps.encode(cooker, image, encoding,
                         folder / f'{PAVING:016x}_{kind}.dds',
                         1 if kind == 'orm' else 0)
        (folder / f'{PAVING:016x}.mat').write_text(_SETTINGS, 'utf-8')
        (pack / 'pack.json').write_text(json.dumps(_PACK, indent=2), 'utf-8')
        shutil.move(pack, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.base, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
