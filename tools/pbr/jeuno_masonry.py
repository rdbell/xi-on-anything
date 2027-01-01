"""Rebuild Jeuno's brick courses, dressed stone and carved surrounds.

Run with --base WORLD_PACK --out NEW. The palace sheets are also used in
both Dynamis versions of Jeuno. Keep the separate paving overlay mounted.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import cobbles  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

# The world pack has four samples per original texel.
_SCALE = 4
_GATE = 'a30e6c88877e89f4'
_ARCH = 'f1413bfd69fe881a'
_QUAY = '7de178ad1f05318d'
_WHITE = '0d407dc9fc62a4d8'
_CHURCH = '0946e0099124f665'
_BRICKS = {
    _GATE, _ARCH, _CHURCH, '6ca1129f5ba8b8de', 'b05f0f0861df418f',
    'aa17bae1626c7dd7', '30a98c35d34cbef9',
}
_FLAGS = {'fb280d5fdd4e5558', '5b82185a0cd0e5f1'}
# Dressed stone beside the brickwork. The palace sheets also serve Dynamis.
_STONE = {
    '1ff9a7bd5657e0d7': (512, 256),
    '4b866f9bef69e991': (256, 256),
    '7dde6331618cced8': (128, 256),
    '881ff7957ae6fb8c': (256, 256),
    '9a43a497a2f00984': (256, 128),
    'ba4785bf70f1d3ff': (256, 128),
    '10b5bff8d61268cd': (256, 256),
}
# Preserve the marks and emblems on the shared sheets. Coordinates are
# half-open rectangles on the original DAT texture.
_PROTECT = {
    '881ff7957ae6fb8c': ((172, 160, 256, 256),),
    '10b5bff8d61268cd': ((0, 0, 64, 136),),
    '4278fe3430b77ffb': ((128, 64, 160, 96),),
    '2b4ff0459bacf955': ((60, 128, 96, 160), (32, 192, 56, 248),
                         (92, 192, 128, 256)),
    '32efc407d3fe8de8': ((40, 48, 84, 96), (52, 216, 72, 252)),
}
SHEETS = {
    **{key: (256, 256) for key in _BRICKS | _FLAGS},
    **_STONE,
    _GATE: (512, 512),
    _QUAY: (128, 256),
    _WHITE: (256, 256),
    '0f9f61415cbbaf5b': (128, 512),
    '742b38c7d39db311': (256, 256),
    'ccda9b471e51feb5': (128, 256),
    'bdc71689624646b7': (256, 256),
    'a537f56f0f2eb301': (128, 128),
    '2b4ff0459bacf955': (128, 256),
    'c9d6555ae74bfee2': (256, 128),
    '4278fe3430b77ffb': (256, 128),
    'd28c6330c68c8f45': (128, 256),
    '33539e3636f8943f': (256, 256),
    '32efc407d3fe8de8': (256, 256),
}
_PACK = dict(name='Jeuno masonry', version=1, priority=222,
             materials_dir='materials')
_SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.78
pom_scale=0.000
wet_zone=0.48
antitile=0
keep_alpha=1
fixed_albedo=1
"""


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _noise(rng, size, pitch):
    w, h = size
    field = rng.standard_normal((h // pitch, w // pitch), dtype=np.float32)
    h, w = field.shape
    padded = Image.fromarray(np.pad(field, 2, mode='wrap'))
    box = (2, 2, w + 2, h + 2)
    resized = padded.resize(size, Image.Resampling.BICUBIC, box)
    return np.asarray(resized)


def _blur(values, width):
    return cobbles.blur(values, width).astype(np.float32)


def _seams(light):
    """Trace continuous lines of either dark grout or pale lime."""
    soft = _blur(light, 1.35)
    result = np.zeros_like(soft)
    for axis in (0, 1):
        a, b = (np.roll(soft, i, axis) for i in (-5, 5))
        line = np.maximum(soft - np.maximum(a, b), np.minimum(a, b) - soft)
        along = sum(np.roll(line, n, 1 - axis) for n in (-8, -4, 0, 4, 8))
        result = np.maximum(result, .18 * along + .1 * line)
    return _smooth((result - 2.5) / 9)


def _distance(x, period):
    return abs(x - period * np.rint(x / period))


def _course_edges(key, light):
    """Fit head joints independently on each painted course."""
    h, w = light.shape
    count, offset = 52, 2.5
    if key == _CHURCH:
        count, offset = 28, 5.5
    elif key == _WHITE:
        count, offset = 16, .5
    pitch = 256 * _SCALE / count
    offset *= _SCALE
    y = np.arange(h, dtype=np.float32) + .5
    x = np.arange(w, dtype=np.float32) + .5
    bed = _distance(y - offset, pitch)
    heads = np.full_like(light, pitch)
    soft = _blur(light, 1.7)
    if key in _BRICKS:
        # A stripe of lime can separate two bricks of the same shade.
        left, right = (np.roll(soft, i, 1) for i in (-5, 5))
        stripe = abs(soft - .5 * (left + right))
        edge = np.maximum(.8 * abs(left - right), 1.12 * stripe)
        spacing = 1.24 * pitch
    else:
        edge = abs(np.roll(soft, 4, 1) - np.roll(soft, -4, 1))
        spacing = .84 * pitch
    for i in range(round(h / pitch)):
        start = round(i * pitch + offset)
        stop = round((i + 1) * pitch + offset)
        row = np.arange(start, stop) % h
        strength = edge[row[4:-4]].mean(axis=0)
        gap = np.full_like(x, w)
        for col in np.argsort(-strength):
            if strength[col] < 9:
                break
            if gap[col] < spacing:
                continue
            gap = np.minimum(gap, _distance(x - x[col], w))
        heads[row] = gap
    return np.minimum(heads, bed[:, None])


def _brick_mask(key, x, y, light):
    # The gate has stone bands, pale quoins and inset windows. The arch
    # also has pale wedge stones where the brick courses must stop.
    mask = 1 - _smooth((_blur(light, 4) - 119) / 33)
    if key == _GATE:
        bands = (x < 200) & (abs(y - 83 - 113 * (y > 140)) < 8)
        bands |= (x < 256) & (abs(y - 423) < 9)
        bands |= (x > 191) & (x < 384) & ((y < 16) | (abs(y - 120) < 9))
        # Dark corner stones alternate with the white ones.
        bands |= (y < 256) & ((abs(x - 196) < 4) | (abs(x - 380) < 4))
        windows = (y > 434) & (x < 240) & (_distance(x, 64) < 13)
        windows |= (y > 413) & (y < 495) & (abs(x - 320) < 14)
        mask[bands | windows] = 0
    return mask


def _layout(key, light, wear, chips):
    y, x = (np.indices(light.shape, dtype=np.float32) + .5) / _SCALE
    clay = 0.
    if key in _BRICKS or key == _WHITE:
        distance = _course_edges(key, light)
        if key in _BRICKS:
            clay = _brick_mask(key, x, y, light)
            distance += 9 * (1 - clay)
            distance -= .42 * wear + 1.72 * chips
            seam = 1 - _smooth((distance - .58) / 1.63)
            bevel = 1 - _smooth((distance - .75) / 3.87)
            return seam, bevel, clay
    elif key in _FLAGS:
        distance = np.minimum(_distance(x - 32, 64), _distance(y - 32, 64))
        distance *= _SCALE
    elif key == _QUAY:
        # The diamond course ends at two straight strips of coping stones.
        across = np.minimum(_distance(x + y, 16), _distance(x - y, 16))
        border = abs(x - 64) - 48
        along = np.where(border > 0, _distance(y - 16, 32), across * .7071)
        distance = _SCALE * np.minimum(abs(border), along)
    else:
        seam = _seams(light)
        return seam, _smooth(1.8 * _blur(seam, 2.6)), clay
    distance -= .68 * wear + 2.15 * chips
    return 1 - _smooth((distance - .5) / 2.6), 1 - _smooth(distance / 6), clay


def _normal(height):
    # A positive slope in texture V faces up in the shader's green channel.
    dy, dx = ((np.roll(height, -1, i) - np.roll(height, 1, i)) / 2
              for i in (0, 1))
    n = np.dstack((-dx, dy, np.ones_like(dx)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return _image((n + 1) * 127.5)


def _mortar(rgb, light, grain, wear):
    """Keep pale lime in sound joints and the dark gaps where it fell out."""
    local = _blur(light, 7)
    lime = _smooth(.53 + (light - local) / 42 + .14 * grain + .11 * wear)
    grout = .5 * rgb + (.5 * local + 56 * lime)[..., None]
    grout += [9, 3, -4]
    return grout


def _fired_grain(height, color, flecks):
    """Run the grain along the course so sunlit ramps stay calm in motion."""
    height = _blur(height, .77)
    height = .25 * (np.roll(height, -1, 1) + 2 * height + np.roll(height, 1, 1))
    sides = np.roll(color, -1, 1) + np.roll(color, 1, 1)
    color = .15 * sides + .70 * color
    flecks = .12 * sum(np.roll(flecks, i, 1) for i in range(-2, 3))
    return height, color, flecks


def maps(key, guide):
    """Bring back fired clay, chalk mortar, cut edges and the carved frieze."""
    size = tuple(v * _SCALE for v in SHEETS.get(key, ()))
    if not size or guide.size != size:
        raise ValueError('Unexpected Jeuno wall sheet')
    rgb = np.asarray(guide.convert('RGB'), np.float32)
    light = rgb.mean(2)
    rng = np.random.default_rng(int(key, 16))
    dust, grain, wear = (_noise(rng, guide.size, n) for n in (1, 3, 10))
    chips = _smooth((-grain - .54 * wear - 1.02) / 1.52)
    seam, bevel, clay = _layout(key, light, wear, chips)
    fine = np.tanh((light - _blur(light, 5)) / 21)
    block = np.tanh((_blur(light, 4) - _blur(light, 41)) / 21)
    pits = chips * (.36 + .64 * bevel)
    micro = .072 * dust + .15 * grain + .23 * wear - .94 * pits
    height = micro + .54 * fine + .86 * block - 1.72 * bevel - .83 * seam
    gain = 1 + .085 * fine + .155 * block + .033 * wear + .028 * grain
    gain += .12 * (bevel - seam) - .28 * seam - .29 * pits
    color = rgb * gain[..., None]
    if key in _BRICKS:
        # Let the cooler lime contrast with the warm brick faces.
        face = clay * (1 - seam)
        color += face[..., None] * [13., 1., -4.]
    else:
        color += block[..., None] * [4., 2., -1.]
    # Dressed limestone is smoother than fired brick and the quay flags.
    if key in _BRICKS:
        strength = .84
    elif key in _FLAGS or key in (_WHITE, _QUAY, '0f9f61415cbbaf5b'):
        strength = .64
    else:
        strength = .43
    height *= strength
    if key == _ARCH:
        # The carved arch stones frame the brickwork on the same sheet.
        height *= .42 + .58 * clay
    color = rgb + (color - rgb) * strength
    rough = .65 + .16 * bevel + .08 * pits - .052 * block
    ao = .99 - strength * (.25 * seam + .12 * bevel + .22 * pits)
    if key in _BRICKS or key in _STONE:
        grit = _noise(rng, guide.size, 2)
        pore = _smooth((-dust - .59 * grit - .4 * wear - 1.65) / 1.5)
        flecks = .07 * dust + .032 * grit - .21 * (pore - pore.mean())
        if key in _BRICKS:
            grout = _mortar(rgb, light, grain, wear)
            color += (grout - color) * (.92 * clay * seam)[..., None]
            rim = (bevel - seam) * clay
            color *= (1 - .30 * rim + .018 * clay)[..., None]
            ao -= .09 * rim
            height -= .29 * rim
            flecks *= (.55 + .45 * clay) * (1 - .32 * seam)
            if key not in (_GATE, _ARCH):
                height, color, flecks = _fired_grain(height, color, flecks)
        else:
            color *= (1 + .095 * (bevel - seam) - .092 * seam)[..., None]
        color *= (1 + flecks)[..., None]
        height += 1.12 * flecks
        rough += .07 * pore
    normal = _normal(height)
    for rect in _PROTECT.get(key, ()):
        left, top, right, bottom = box = tuple(v * _SCALE for v in rect)
        area = np.s_[top:bottom, left:right]
        color[area] = rgb[area]
        normal.paste((128, 128, 255), box)
        ao[area] = 1
        rough[area] = .78
    albedo = _image(color)
    albedo.putalpha(guide.getchannel('A'))
    orm = _image(255 * np.dstack((ao, rough, np.zeros_like(ao))))
    return dict(albedo=albedo, normal=normal, orm=orm)


def build(base, out, cooker):
    """Reject partial source sets and publish all four districts together."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(base.resolve())):
        raise ValueError('Choose a new folder outside the world pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for key, size in sorted(SHEETS.items()):
            path = base / 'materials' / f'{key}_albedo.dds'
            world_check.check_map(path, tuple(v * _SCALE for v in size), 98)
            with Image.open(path) as source:
                images = maps(key, source)
            for kind, image in images.items():
                dest = folder / f'{key}_{kind}.dds'
                steps.encode(cooker, image, kind, dest, int(kind == 'orm'))
            (folder / f'{key}.mat').write_text(_SETTINGS, encoding='utf-8')
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path)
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
