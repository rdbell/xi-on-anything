"""Paint Valkurm's mangrove and flowers at their original texture coordinates.

Leaf bases, tips and flower centers use pixels on the unscaled sheets.
"""

import typing

import numpy as np
from PIL import Image
from PIL import ImageFilter

_SEEDS = {'kin_w04c': 4 * 4091, 'kin_w06c': 6 * 4091, 'kin_w07c': 7 * 4091}


class _Samples(typing.NamedTuple):
    """Source coordinates, brightness and grain for the same pixels."""

    x: np.ndarray
    y: np.ndarray
    light: np.ndarray
    fleck: np.ndarray

    def region(self, area):
        return _Samples(*(channel[area] for channel in self))


def _ramp(value):
    return np.clip(value, 0, 1)


def _ridge(value):
    return np.exp(-value * value)


def _blend(base, color, weight):
    delta = np.asarray(color, np.float32) - base
    return base + delta * _ramp(weight)[..., None]


def _palette(value, shade, mid, sun):
    low = _blend(np.asarray(shade, np.float32), mid, value * 2)
    return _blend(low, sun, value * 2 - 1)


def _noise(rng, shape, width, height=None):
    h, w = shape
    grid = (round(h / (height or width)), round(w / width))
    field = rng.standard_normal(grid, dtype=np.float32)
    return np.array(Image.fromarray(field).resize((w, h)))


def _smooth(field, radius):
    image = Image.fromarray(np.uint8(_ramp(field) * 255))
    blurred = image.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(blurred, dtype=np.float32) / 255


def _blade(samples, endpoints, index, count):
    """Bend pairs of veins outward from the stem to the tip."""
    bx, by, tx, ty = endpoints
    dx, dy = tx - bx, ty - by
    length = np.float32(np.hypot(dx, dy))
    x, y = samples.x - bx, samples.y - by
    along = (x * dx + y * dy) / length ** 2
    across = (y * dx - x * dy) / length ** 2
    bend = .025 * np.sin(1.5 + 4 * index) * np.sin(np.pi * along)
    v = across + bend + .002 * samples.fleck
    distance = abs(v) + np.maximum(0, abs(along - .5) - .5)

    t = _ramp(along)
    side = np.tanh(v * 80)
    phase = count * (t - abs(v) * (.54 + 1.3 * abs(v)))
    phase += side * .14 + .11 * np.sin(t * 15 + index) + .014 * samples.fleck
    fold = np.sin(phase * 2 * np.pi)
    edge = _ridge(np.sin(phase * np.pi) * 5.5)
    ribs = _ramp(1.25 - 3.5 * abs(v)) * _ramp(t * 8) * _ramp((1 - t) * 7)
    mid = _ridge(v / (.013 - .009 * t + .08 / length))
    sub = _ridge(np.sin(phase * 3 * np.pi + v * 20) * 5)
    veins = mid * (.78 - .37 * t) + ribs * (.27 * edge + .073 * sub)
    form = .32 * (t - .46) + .075 * side + .074 * np.sin(index * 4)
    form += .14 * _ridge((abs(v) - .1) * 9) - .1 * _ridge(v * 35)
    form += ribs * (.071 * fold - .085 * _ridge((fold + .45) * 4))
    return distance, form, veins


def _blades(samples, leaves, count=6):
    """Shade each pixel from the closest curved leaf axis."""
    nearest = np.full_like(samples.x, np.inf)
    value = np.zeros_like(samples.x)
    veins = np.zeros_like(samples.x)
    for index, endpoints in enumerate(leaves):
        distance, form, ribs = _blade(samples, endpoints, index, count)
        take = distance < nearest
        nearest = np.minimum(distance, nearest)
        veins[take] = ribs[take]
        value[take] = form[take]
    tone = .42 + .031 * samples.fleck + value + (samples.light - 96) * .005
    leaf = _palette(tone, (14, 53, 39), (58, 120, 49), (170, 191, 71))
    return _blend(leaf, (203, 215, 105), veins)


def _bark(samples, rng, scale):
    """Follow the original buttresses with twisting vertical fissures."""
    def field(width, length):
        return _noise(rng, samples.x.shape, width * scale, length * scale)

    warp = field(5, 16) * 1.12 + field(2, 6) * .28 + field(.7, 1.8) * .09
    u = samples.x + warp
    lines = np.sin(1.59 * u + field(3, 13) * .65)
    grain = np.sin(5.5 * u + field(1, 9) * 1.5)
    light = samples.light / 255
    coarse = _smooth(light, 1.45 * scale)
    value = .54 + (coarse - .408) * 1.85 + (light - coarse) * .47
    value += .082 * lines + .05 * grain + .052 * field(.38, 6)
    value += .03 * field(.27, 1.1) + .03 * field(4, 8)
    cuts = _ridge((lines + .97) * 9) * _ramp(.2 + field(2, 6))
    cuts += .55 * _ridge((grain + .96) * 11) * _ramp(.35 + field(1, 4))
    value += .115 * np.roll(cuts, max(1, scale // 3), axis=1) - .26 * cuts
    freckles = field(1.8, 1.4) + .52 * field(.5, .32) + .29 * field(.19, .18)
    value += .18 * _ramp((freckles - 1.55) * 1.6)
    value -= .14 * _ramp((-freckles - 1.62) * 1.8)
    wood = _palette(value, (48, 31, 27), (134, 99, 66), (221, 188, 137))
    moss = _ramp(field(6, 8) * .65 + freckles * .38 - .68)
    return _blend(wood, (143, 139, 90), moss * .62)


def _ground_plants(samples):
    x, y, light, fleck = samples
    ray = np.where(y < 160, np.arctan2(y - 157, x - 65),
                   np.arctan2(y - 190, x - 95))
    tone = (light - 37) / 111 + .041 * fleck + .09 * np.sin(ray * 73)
    grass = _palette(tone, (43, 33, 25), (110, 103, 51), (186, 160, 82))
    sprout = y >= 224
    grass[sprout] = _palette(tone[sprout], (20, 44, 22), (77, 123, 39),
                             (160, 173, 65))
    return grass


def _mangrove(samples, edge, rng, scale):
    wood = _bark(samples, rng, scale)
    # The four quarters of the trunk meet at u=1 and u=63.
    seam = .5 * (wood[:, scale] + wood[:, 63 * scale])
    weight = _ridge((abs(samples.x - 32) - 31) / 1.35) * (samples.x < 64)
    wood = _blend(wood, seam[:, None], weight)
    crown = np.s_[:64 * scale, 64 * scale:]
    leaf = _blades(samples.region(crown), [(65, 61, 119, 7)], count=9)
    wood[crown] = _blend(leaf, (202, 204, 86), edge[crown] * .55)
    fan = np.s_[96 * scale:, 64 * scale:]
    wood[fan] = _ground_plants(samples.region(fan))
    return wood


_IVORY_TIPS = (
    (80, [(69, 22), (91, 21), (68, 34), (92, 32), (69, 51),
          (92, 48), (68, 69), (92, 60), (69, 80), (92, 77)]),
    (112, [(101, 24), (126, 27), (99, 33), (127, 41), (98, 54),
           (127, 52), (100, 59), (127, 69), (100, 73), (126, 81),
           (99, 82)]),
)


def _pollen(samples):
    x, y, light, fleck = samples
    radius = np.hypot(x - 21, y - 19)
    angle = np.arctan2(y - 19, x - 21)
    pollen = .5 + .0028 * (light - 184) + .11 * fleck
    seeds = np.cos(9 * angle + radius * 2) * np.cos(13 * angle - radius)
    pollen += .24 * seeds * _ramp(radius * .4) + .07 * np.sin(radius * 5)
    return _palette(pollen, (122, 55, 25), (239, 155, 44), (255, 239, 157))


def _trumpet(samples, green):
    x, y, light, fleck = samples
    stripe = (y - 48) / (4.7 + 9 * _ramp((x - 32) / 30) ** 3)
    folds = .085 * np.cos(stripe * 13) + .029 * np.sin(stripe * 41)
    white = _palette(.6 + folds + .04 * fleck + .21 * np.cos(stripe * 3),
                     (119, 104, 122), (247, 216, 180), (255, 254, 244))
    trumpet = _blend(green, white, _ramp((x - 19) / 16))
    # The white trumpet has opaque black margins outside the petal mesh.
    return trumpet * _ramp(light / 58)[..., None]


def _ivory(samples, edge):
    x, y, light, fleck = samples
    green = _palette((light - 41) / 137 + .04 * fleck,
                     (16, 54, 40), (69, 124, 62), (174, 199, 96))
    for start, tips in _IVORY_TIPS:
        offset = abs(x - start)
        area = (offset < 16) & (offset > 1.1) & (y > 20) & (y < 96)
        leaves = [(start, v + (10 if i < 6 else 6), u, v)
                  for i, (u, v) in enumerate(tips)]
        green[area] = _blades(samples.region(area), leaves)

    left = (x >= 9) & (x < 64)
    rosette = left & (y >= 64)
    tips = [(11, 76), (62, 76), (12, 127), (60, 126)]
    leaves = [(36, 103, u, v) for u, v in tips]
    green[rosette] = _blades(samples.region(rosette), leaves)
    stem = np.where(x > 64, (x - 64) % 32 - 16, x - 4)
    green = _blend(green, (152, 178, 88), _ridge((stem + .33) * 2) * .71)
    green = _blend(green, (197, 208, 112), edge * .24)

    buds = (x > 64) & (y <= 21)
    petal = .35 + (light[buds] - 128) / 175
    petal += .14 * np.sin(x[buds] * 3.2 + y[buds] * .78)
    cream = _palette(petal, (81, 104, 53), (227, 200, 126), (255, 252, 225))
    green[buds] = _blend(green[buds], cream, (21 - y[buds]) / 4)
    disk = left & (y < 32)
    green[disk] = _pollen(samples.region(disk))
    tube = left & (y >= 32) & (y < 64)
    green[tube] = _trumpet(samples.region(tube), green[tube])
    return green


def _spike(samples):
    """Layer the overlapping bracts of the golden flower spike."""
    x, y, light, fleck = samples
    v = (x - 74.4 - .8 * np.sin(y / 22)) / (5.4 + .035 * y)
    row = y / 4.05 - .54 * v ** 2 + .027 * fleck
    u = v * 2.6 + .5 * np.floor(row) + .05 * np.sin(y)
    center = np.cos(u * np.pi) ** 2
    scale = np.cos((row - .27 * center) * 2 * np.pi)
    petal = .12 * center + .095 * scale + .07 * np.sin(row * 2 * np.pi)
    value = .47 + .0025 * (light - 180) + .048 * fleck + petal
    amber = _palette(value, (134, 46, 18), (242, 137, 35), (255, 239, 139))
    dry = _palette(value, (72, 45, 33), (179, 125, 65), (252, 209, 125))
    return _blend(amber, dry, (y - 29 - 5 * fleck) / 83)


_VINES = (
    (48, 64, [(71, 36, 72), (74, 58, 75), (85, 34, 90), (85, 57, 87),
              (100, 37, 104), (105, 54, 107), (114, 43, 124)]),
    (112, 0, [(5, 100, 11), (9, 127, 19), (22, 101, 29), (28, 124, 37),
              (39, 99, 51), (40, 124, 41), (50, 125, 61), (59, 98, 68),
              (65, 123, 74), (72, 103, 79), (84, 98, 95), (85, 125, 100),
              (97, 104, 108), (99, 121, 110), (112, 101, 123),
              (113, 124, 124)]),
)

_BLOOMS = ((11, 76), (21, 82), (10, 89), (5, 97), (20, 99), (12, 103),
           (20, 111), (11, 120))


def _flowers(samples, rgb, green):
    x, y, light, fleck = samples
    nearest = np.full_like(x, np.inf)
    pink = np.zeros_like(green)
    base = .48 + (light - 90) * .0036 + .06 * fleck
    for i, (cx, cy) in enumerate(_BLOOMS):
        dx, dy = x - cx, y - cy
        theta = np.arctan2(dy, dx) + i
        r = np.hypot(dx, dy) * (1 - .12 * np.cos(5 * theta))
        tone = base + (.13 * np.sin(theta * 5 + r * .3)
                       + .05 * np.cos(theta * 15))
        flower = _palette(tone, (79, 14, 47), (192, 44, 86), (255, 170, 163))
        flower = _blend(flower, (81, 12, 35), _ridge(r / 2))
        pollen = np.hypot(dx + .37 * np.cos(i), dy + .31 * np.sin(i))
        pollen += .13 * fleck + .14 * np.sin(6 * theta)
        flower = _blend(flower, (255, 213, 122), _ridge(pollen / .85))
        take = r < nearest
        pink[take] = flower[take]
        nearest = np.minimum(r, nearest)
    red = rgb[..., 0] - rgb[..., 1]
    mask = np.maximum(_ramp((red + 3) / 32), _ramp((3.4 - nearest) / 1.5))
    return _blend(green, pink, mask)


def _rose(samples, edge, rgb):
    x, y, light, fleck = samples
    ray = np.arctan2(y - 32, x - 32)
    blade = np.sin(55 * ray + .1 * fleck) * (y < 64) * (x < 64)
    blade *= _ramp(np.hypot(x - 32, y - 32) / 12)
    value = .44 + .006 * (light - 94) + .05 * fleck + .09 * blade
    green = _palette(value, (13, 42, 32), (70, 119, 42), (172, 197, 88))
    green = _blend(green, (171, 190, 69), .42 * edge)
    for stem_x, top, tips in _VINES:
        offset = abs(x - stem_x)
        section = (offset < 16) & (offset > .86) & (y >= top)
        leaves = [(stem_x, base, u, v) for base, u, v in tips]
        ivy = _blades(samples.region(section), leaves, count=4)
        green[section] = .67 * ivy + .33 * green[section]

    stem = (x >= 87) & (x < 96)
    green[stem] = _blend(green[stem], (180, 189, 87),
                         .53 * _ridge((x[stem] - 90) / 1.3))
    grain = (x >= 64) & (x < 87)
    green[grain] = _spike(samples.region(grain))
    bloom = (x < 32) & (y >= 64)
    green[bloom] = _flowers(samples.region(bloom), rgb[bloom], green[bloom])
    return green


def _samples(rgb, rng, scale):
    shape = rgb.shape[:2]
    y, x = np.indices(shape, dtype=np.float32)
    light = rgb @ np.array([.28, .6, .12], np.float32)
    fleck = _noise(rng, shape, scale * 1.35)
    fleck += .72 * _noise(rng, shape, scale * .42)
    fleck += .44 * _noise(rng, shape, scale * .2)
    return _Samples((x + .5) / scale, (y + .5) / scale, light, fleck)


def _finish(color, fleck, cover, scale):
    # Keep one-texel blades and restore the sheet's alternating alpha values.
    soft = .6 * cover + .4 * _smooth(cover, .65 * scale)
    coverage = _ramp((soft - .495) / .18 + .5)
    y, x = np.ogrid[:cover.shape[0], :cover.shape[1]]
    alpha = np.uint8(np.rint(coverage * np.where((x + y) % 2, 119, 136)))
    rgb = np.clip(color + fleck[..., None] * 1.8, 0, 255)
    sheet = Image.fromarray(np.dstack((np.uint8(np.rint(rgb)), alpha)))

    # Extend the tint under transparent texels for filtered atlas edges.
    tint = sheet.convert('RGBa').filter(ImageFilter.GaussianBlur(scale * .8))
    fill = tint.convert('RGBA')
    fill.putalpha(0)
    mask = sheet.getchannel('A').point(lambda a: 255 if a else 0)
    return Image.composite(sheet, fill, mask)


def paint(name, source, scale=8):
    """Return a scaled RGBA image from a retail Valkurm plant sheet.

    Use kin_w04c for the ivory flowers, kin_w06c for the mangrove or
    kin_w07c for the pink flowers. Supply the original Pillow image and
    a positive integer scale.
    """
    height = 256 if name == 'kin_w06c' else 128
    if name not in _SEEDS or source.size != (128, height):
        raise ValueError('Expected a retail Valkurm plant sheet')
    if not isinstance(scale, int) or scale < 1:
        raise ValueError('Scale must be a positive integer')

    # Separate coverage from the original alpha dither before resampling.
    image = source.convert('RGBA')
    image.putalpha(image.getchannel('A').point(lambda a: 255 if a else 0))
    size = (source.width * scale, source.height * scale)
    pixels = np.asarray(image.resize(size), dtype=np.float32)
    cover = pixels[..., 3] / 255
    rgb = pixels[..., :3]
    edge = _ramp((.86 - _smooth(cover, scale * .92)) * 2.7)
    rng = np.random.default_rng(_SEEDS[name])
    samples = _samples(rgb, rng, scale)
    if name == 'kin_w06c':
        color = _mangrove(samples, edge, rng, scale)
    elif name == 'kin_w04c':
        color = _ivory(samples, edge)
    else:
        color = _rose(samples, edge, rgb)
    return _finish(color, samples.fleck, cover, scale)
