"""Build worn stone paving for Jeuno from the local world pack.

Run with --base WORLD_PACK --out NEW. Prepend NEW to FFXI_PBR_PACKS.
The two Dynamis versions of Jeuno share the Ru'Lude mosaic.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import cobbles  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

GARDENS = 'a7c46cea72ba7a4f'
UPPER = '91340dbe62847d18'
LOWER = 'c8660bf394f84948'
PORT = 'f5f45a11952c33d8'
# Bind only the six street meshes. The other half of their sheet
# supplies the departure boards, windows and netting.
_STREETS = ('6606be6c97e9c716', '82098348f186b748', '3d1326e51271ad96',
            '92ba93598fee5160', 'eab58b0e2f155b2e', 'd578bd40a13de8b2')
_SIZE = (1024, 1024)
_PACK = dict(name='Jeuno paving', version=1, priority=219,
             materials_dir='materials')
_SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.75
pom_scale=0.000
wet_zone=0.65
antitile=0
keep_alpha=1
fixed_albedo=1
"""


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _noise(rng, pitch):
    """Interpolate a repeating field with a two-sample bicubic margin."""
    side = _SIZE[0] // pitch
    field = rng.standard_normal((side, side), dtype=np.float32)
    padded = Image.fromarray(np.pad(field, 2, mode='wrap'))
    box = 2, 2, side + 2, side + 2
    return np.asarray(padded.resize(_SIZE, Image.Resampling.BICUBIC, box))


def _mosaic(x, y):
    """Trace the nested squares and the cuts across each border."""
    x, y = x % 256 - 128, y % 256 - 128
    radius = np.maximum(abs(x), abs(y))
    edge = np.minimum(abs(radius - 108), abs(radius - 80))
    # Carry the cuts through the corners of the pale surround.
    cut = np.maximum(abs(x) - 80, 0)
    edge = np.minimum(edge, np.hypot(cut, abs(y) - 32))
    cut = np.maximum(abs(y) - 80, 0)
    edge = np.minimum(edge, np.hypot(cut, abs(x) - 32))
    # Cross-shaped joints where the four border stones meet.
    return np.minimum(edge, np.hypot(np.maximum(108 - radius, 0),
                                     np.minimum(abs(x), abs(y))))


def _courses(light):
    """Trace pale mortar and dark cracks along the irregular Upper streets."""
    soft = cobbles.blur(light, 1.25).astype(np.float32)
    score = np.zeros_like(soft)
    for axis in (0, 1):
        left, right = (np.roll(soft, n, axis) for n in (-5, 5))
        # A light or dark seam must stand out from both neighbors.
        peak = soft - np.maximum(left, right)
        dip = np.minimum(left, right) - soft
        ridge = np.maximum(np.maximum(peak, dip), 0)
        # A joint continues along its course. Isolated pits do not.
        along = sum(np.roll(ridge, n, 1 - axis) for n in range(-9, 10, 3))
        score = np.maximum(score, along / 7 + .15 * ridge)
    return _smooth((score - 3.4) / 7.5)


def _fans(x, y, face, ridge, stain):
    """Trace the lime joints along each fan and across its stones."""
    # The side fans cut through the top and bottom ones at radius 495.
    across = np.hypot(512 - abs(x - 512), y - 512)
    dx = np.where(across < 495, (x + 512) % 1024 - 512, x - 512)
    dy = np.where(across < 495, y - 512, (y + 512) % 1024 - 512)
    radius = np.hypot(dx, dy)
    # The first course surrounds a solid center 94 texels across.
    center = 63 + 32 * np.maximum((radius - 47) // 32, 0)
    seam = np.minimum(abs(across - 495), abs(abs(radius - center) - 16))
    ring = 1 - _smooth((seam - .55) / 3.2)

    # Spokes vary in spacing. Look along a radius within one course so
    # a single fleck of lime cannot carve a joint through the stone.
    lime = np.clip(ridge, -6, 16)
    streak = np.zeros_like(face)
    tone = np.zeros_like(face)
    for offset in (-9, -4.5, 0, 4.5, 9):
        step = (center + offset - radius) / radius
        col = np.floor(x + step * dx).astype(int) % 1024
        row = np.floor(y + step * dy).astype(int) % 1024
        streak += lime[row, col]
        tone += face[row, col]
    spoke = _smooth((streak / 5 - 1.7) / 6.7) * _smooth((radius - 43) / 6)
    joint = np.maximum(spoke, ring * (.58 + .42 * _smooth((ridge - 1) / 14)))
    bevel = _smooth(2 * cobbles.blur(joint, 2.75))
    inside = _smooth((radius - 43) / 12) * (1 - ring)
    stone = face + .6 * inside * (tone / 5 - face)
    stone = np.tanh((stone - stain) / 8.5)
    return joint, bevel, stone


def _slabs(x, y, light, wear, pits):
    """Round the corners where two worn edges meet."""
    dx, dy = abs(x % 128 - 64), abs(y % 128 - 64)
    edge = np.minimum(dx, dy) - 1.05 * wear - 2.8 * pits
    edge -= 1.4 * np.exp(-abs(dx - dy) / 4)
    joint = 1 - _smooth((edge - .65) / 3.4)
    bevel = 1 - _smooth(edge / 12)

    # Each slab takes its tone from the paint around its center.
    centers = cobbles.blur(light, 29)[::128, ::128]
    row = ((y + 64) // 128).astype(int) % 8
    col = ((x + 64) // 128).astype(int) % 8
    stone = np.tanh((centers[row, col] - light.mean()) / 6.2)
    return joint, bevel, stone * (1 - joint)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _normal(height):
    # The shader flips green. Take differences across the wrap boundary.
    dy, dx = ((np.roll(height, -1, i) - np.roll(height, 1, i)) / 2
              for i in (0, 1))
    vector = np.dstack((-dx, dy, np.ones_like(dx)))
    vector /= np.linalg.norm(vector, axis=2, keepdims=True)
    return _image((vector + 1) * 127.5)


def _streets(key, light):
    """Use the same worn edges for the color, normal and wet stone height."""
    y, x = np.indices(light.shape, dtype=np.float32) + .5
    face = cobbles.blur(light, 6)
    soft = cobbles.blur(light, 1.2)
    ridge = soft - face
    pits = _smooth((-ridge - 5) / 18)
    wear = np.tanh(-ridge / 13)
    stain = cobbles.blur(light, 39)
    vein = np.tanh((face - stain) / 11)
    mean = max(light.mean(), 1)
    if key == PORT:
        joint, bevel, stone = _slabs(x, y, light, wear, pits)
        # The street meshes flip half-sheets at slab centers. Match their
        # broad tones at the join while keeping the grain across it.
        border = np.minimum(abs((x + 256) % 512 - 256),
                            abs((y + 256) % 512 - 256))
        fade = _smooth((border - 2) / 27)
        stone *= fade
        gain = 1 + .15 * stone + .16 * vein * fade
        gain += (1 - fade) * (mean - face) / mean
        # Soften bright flecks that flicker in a shallow pan.
        gain += .16 * (soft - light) / mean
        gain += .11 * (bevel - joint) - (.375 + .05 * vein) * joint
        relief = .87 * stone - 1.04 * joint - 3.08 * bevel
        ao = .99 - .25 * joint - .13 * bevel
    else:
        joint, bevel, stone = _fans(x, y, face, ridge, stain)
        # Pale lime stays visible between the darker shoulders.
        gain = 1 + .22 * stone + .025 * vein + .16 * joint
        gain += .22 * (face - light) / mean * (1 - joint)
        gain -= .17 * (bevel - joint)
        relief = .525 * stone - 1.86 * bevel - .37 * joint
        ao = .99 - .115 * joint - .1 * bevel

    fine = .18 * vein - .14 * wear - .4 * pits * (.45 + 1.2 * bevel)
    normal = _normal(fine + relief)
    height = 201 + 18 * fine + 14 * stone - 61 * bevel - 88 * joint
    normal.putalpha(_image(height))
    rough = .71 - .052 * stone - .028 * vein + .12 * bevel + .07 * pits
    orm = _image(255 * np.dstack((ao - .065 * pits, rough, np.zeros_like(ao))))
    return np.maximum(.1, gain - .045 * pits), normal, orm


def _terraces(key, light):
    rng = np.random.default_rng(int(key, 16))
    grit, grain, wear = (_noise(rng, p) for p in (1, 3, 9))
    chips = _smooth((-grain - .55 * wear - 1.12) / 1.4)
    if key == GARDENS:
        y, x = np.indices(light.shape, dtype=np.float32) + .5
        edge = _mosaic(x, y) - (.65 * wear + 2.2 * chips)
        joint = 1 - _smooth((edge - .45) / 2)
        bevel = 1 - _smooth(edge / 7)
    else:
        joint = _courses(light)
        bevel = _smooth(1.7 * cobbles.blur(joint, 2.3).astype(np.float32))
    tone = cobbles.blur(light, 6) - cobbles.blur(light, 45)
    stone = np.tanh(tone.astype(np.float32) / 19)
    fine = .035 * grit + .12 * grain + .27 * wear - .48 * chips
    relief = fine + .45 * stone - 1.38 * bevel - .76 * joint
    if key == GARDENS:
        relief *= .64
    normal = _normal(relief)
    normal.putalpha(_image(203 + 18 * fine - 59 * bevel - 77 * joint))
    rough = .67 - .048 * stone + .026 * grain + .12 * bevel + .06 * chips
    ao = .99 - .25 * joint - .12 * bevel - .12 * chips
    orm = _image(255 * np.dstack((ao, rough, np.zeros_like(ao))))

    gain = 1 + .16 * stone + .024 * grain + .033 * wear - .19 * chips
    gain += .07 * (bevel - joint) - .29 * joint
    if key == GARDENS:
        gain = 1 + (gain - 1) * .45
    return gain, normal, orm


def maps(key, guide):
    """Retain the painted tones and limit glare on pale stone."""
    if guide.size != _SIZE or key not in (GARDENS, UPPER, LOWER, PORT):
        raise ValueError('Unexpected paving sheet')
    color = np.asarray(guide.convert('RGB'), np.float32)
    if key == PORT:
        # Wrap the paving itself so the signs cannot bleed into the stone.
        color = np.tile(color[:, 512:], (1, 2, 1))
    light = color.mean(2)
    if key in (PORT, LOWER):
        gain, normal, orm = _streets(key, light)
    else:
        gain, normal, orm = _terraces(key, light)
    face = color * gain[:, :, None]
    target, actual = (((rgb / 255) ** 2.2).mean((0, 1))
                      for rgb in (color, face))
    face *= (target / np.maximum(actual, 1e-8)) ** (1 / 2.2)
    if key == GARDENS:
        # Pale mosaic tiles already approach white in full sun.
        face = np.minimum(face, np.maximum(color - 1, 167))
    rgb = _image(face)
    rgb.putalpha(guide.getchannel('A'))
    return dict(albedo=rgb, normal=normal, orm=orm)


def _write(folder, cooker, key, images):
    names = [f'{key}-{mesh}' for mesh in _STREETS] if key == PORT else [key]
    for name in names:
        (folder / f'{name}.mat').write_text(_SETTINGS, encoding='utf-8')
    for kind, image in images.items():
        paths = [folder / f'{name}_{kind}.dds' for name in names]
        # BC7 keeps the height in the fourth channel of the normal map.
        encoding = 'orm' if kind == 'normal' else kind
        steps.encode(cooker, image, encoding, paths[0], int(kind == 'orm'))
        for path in paths[1:]:
            shutil.copyfile(paths[0], path)


def build(base, out, cooker):
    """Publish only a complete pack, outside the input directory."""
    if (out.is_symlink() or out.exists() or
            out.resolve().is_relative_to(base.resolve())):
        raise ValueError('Choose a new folder outside the world pack')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for key in (GARDENS, UPPER, LOWER, PORT):
            path = base / 'materials' / f'{key}_albedo.dds'
            world_check.check_map(path, _SIZE, 98)
            with Image.open(path) as guide:
                _write(folder, cooker, key, maps(key, guide))
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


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
