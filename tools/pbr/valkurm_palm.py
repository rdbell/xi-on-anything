"""Paint Valkurm's palm fronds and trunks on the kin_w02c sheet.

The model mirrors the left half across each frond's spine. The trunk
wraps between columns 65 and 127 and repeats down the full sheet.
"""

import numpy as np
from PIL import Image

_SCALE = 8
_SIZE = 128 * _SCALE
_LENGTH = (48, 49, 53, 56, 58, 61, 62, 59, 58, 53, 48, 39, 27, 15)
_RISE = (32, 36, 37, 35, 36, 36, 37, 35, 33, 30, 25, 20, 16, 10)


def _smooth(low, high, value):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _noise(nx, ny, seed):
    """Keep a one-texel margin of the next wrap on either side."""
    data = np.random.default_rng(seed).standard_normal((ny, nx))
    src = Image.fromarray(np.tile(data, (3, 3)).astype('f'))
    w, h = _SIZE // 2 - 2 * _SCALE, _SIZE
    image = src.resize((w * 3, h * 3), Image.Resampling.BICUBIC)
    return np.asarray(image.crop((w - _SCALE, h, 2 * w + _SCALE, 2 * h)))


def _leaflet(i, x, y, rng, mist, dust):
    """Curve and taper each leaflet. Split a few tips along the fold."""
    start = 2 + 8.62 * i + rng.uniform(-1.3, 1.3)
    length = _LENGTH[i] * .94
    k = np.clip((x - 1.25) / length, 0, 1)
    mid = start + _RISE[i] * k
    mid += (4.6 + rng.uniform(-1.3, 1.6)) * np.sin(k * np.pi)
    mid += 1.1 * k * np.sin(k * 5 + i) + .08 * mist
    width = (2.02 + .36 * np.cos(i * 1.5)) * (1 - k ** 2.05)
    width *= .67 + .45 * _smooth(0, .36, k)
    width += .09 * mist + .025 * dust
    tilt = (y - mid) / np.maximum(.16, width)
    distance = np.maximum(abs(y - mid) - width, x - 1.25 - length)
    if i % 3 == 2:
        cut = abs(tilt - .28 + .7 * (1 - k))
        split = (.14 - cut) * width - np.maximum(0, .7 - k) * 12
        distance = np.maximum(distance, split)
    return distance, tilt, k


def _frond(x, y):
    rng = np.random.default_rng(413)
    mist = _noise(17, 18, 31)
    dust = _noise(137, 249, 17)
    base = np.empty((*x.shape, 3), dtype='f')
    edge = np.full_like(x, np.inf)
    for i in reversed(range(len(_LENGTH))):
        distance, tilt, k = _leaflet(i, x, y, rng, mist, dust)
        # Extend the nearest leaflet's color through the transparent gaps.
        paint = distance < edge
        edge = np.minimum(edge, distance)
        tilt, k = tilt[paint], k[paint]
        light = .86 + rng.uniform(-.15, .15) + .19 * np.tanh(tilt * -6)
        shine = .12 * _smooth(.4, .97, k)
        light += shine + .047 * mist[paint] + .035 * dust[paint]
        light -= .30 * (1 - _smooth(.04, .44, k))
        light += .30 * np.exp(-((tilt + .03) * 9) ** 2)
        light += .11 * np.exp(-((abs(tilt) - .89) * 9) ** 2)
        light += .05 * np.sin(tilt * 24 + k * 3) + .035 * np.sin(tilt * 53)
        yellow = .22 + .38 * k + rng.uniform(-.21, .20) + .08 * mist[paint]
        color = [52, 100, 43] + yellow[:, None] * [58, 25, 3]
        color += _smooth(.82, 1, k)[:, None] * [25, 0, -2]
        base[paint] = color * light[:, None]

    stem = 3.65 - .022 * y + .085 * mist
    vein = (x - 1.05) / stem
    light = 1. + .18 * np.cos(vein * np.pi) + .06 * mist + .03 * dust
    light += .08 * np.sin(vein * 16 + y * .2)
    ochre = [134, 143, 69] - y[..., None] * [.38, .22, .27]
    base = np.where((x < stem)[..., None], light[..., None] * ochre, base)
    coverage = 1 - _smooth(stem - .1, stem + .1, x)
    coverage *= 1 - _smooth(116, 120, y)
    return base, np.maximum(coverage, 1 - _smooth(-.12, .12, edge))


def _bark(x, y):
    """Wrap leaf scars and fibrous channels around the trunk."""
    broad = _noise(6, 8, 19)
    scale = _noise(12, 23, 94)
    lichen = _noise(22, 57, 871)
    chips = _noise(55, 119, 632)
    fiber = _noise(256, 29, 720)
    dust = _noise(340, 488, 45)
    t = (x - 1) / 62
    z = y / 128
    band = 12 * z + .15 * broad + .057 * scale + .037 * lichen + .02 * chips
    band += .16 * np.sin(2 * np.pi * (t * 3 + z * 2))
    r = (band + .5) % 1 - .5
    lip = np.exp(-((r + .117) * 11) ** 2)
    hollow = np.exp(-(r * 12) ** 2)
    scars = 1 - _smooth(.02, .085, abs(r))
    strips = t * 14 + .38 * broad + .25 * scale + .076 * lichen + .032 * fiber
    split = 1 - _smooth(0., .097, abs((strips + .5) % 1 - .5))
    light = 1. + .10 * broad + .071 * scale + .079 * lichen + .086 * chips
    light += .097 * fiber + .064 * dust + .072 * np.sin(2 * np.pi * strips * 2)
    ridge = .34 * lip - .32 * hollow - .12 * scars
    light += ridge + .12 * np.sin(band * 2 * np.pi)
    light -= .25 * split * _smooth(-.42, .37, scale + .36 * lichen)
    salt = lichen * .6 - scale * .3 + chips * .32 + .23 * fiber
    tone = [83, 66, 48] + _smooth(-.98, 1.03, salt)[..., None] * [65, 66, 67]
    return tone * np.maximum(.18, light[..., None])


def build():
    """Return a 1024 px RGBA sheet with the game's 128 alpha ceiling."""
    y, x = (np.indices((_SIZE, _SIZE // 2), dtype='f') + .5) / _SCALE
    leaves, mask = _frond(x, y)
    rgb = np.hstack((leaves, _bark(x, y)))
    alpha = np.hstack((mask, np.ones_like(mask)))
    rgba = np.dstack((rgb, 128 * alpha))
    return Image.fromarray(np.clip(rgba + .5, 0, 255).astype('uint8'))
