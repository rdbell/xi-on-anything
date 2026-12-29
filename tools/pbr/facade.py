"""Build weathered stone for Southern San d'Oria and Bastok Markets.

Run python3 tools/pbr/facade.py --base WORLD_PACK --out PACK.
Use Pillow and NumPy. List --base packs in descending priority.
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
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

_GUILD = 0xa9c1c77f481799dd
_COUNTER = 0x047e588f8750947c
_PLINTH = 0xd0f66cf7ec7bde34
_SHOP = 0x09ca6508d7149ec2
_PARAPET = 0xa78de73ab26b3b36

# Bastok also uses these sheets on pipes and pots.
WALLS = {
    230: {
        _GUILD: (0xd2a60fab1155ed4f, 0xf8ca9c2ca8daf929, 0xf5dd9d62fcb9c17a),
        _COUNTER: (0x939003a780f09f4f,),
        _PLINTH: (0x5653226bb7b61542, 0xc8e8ec18cb10d630, 0x0b2b0dad31fa8144),
    },
    235: {
        _SHOP: (0xe2b5d05915f99d0d, 0xf464f0e7ed0593be, 0x91c4cedc8b8707df,
                0x1fb8cb8e8923203d),
        _PARAPET: (0xb9282d7f595f4d8a, 0xc95c80e5a9e9c2ea, 0x3293765d54b10290,
                   0x5153f32e7c157868),
    },
}
_PACK = dict(name='Weathered facades', priority=190, version=1,
             materials_dir='materials')
_SETTINGS = """normal_scale=0.90
roughness_scale=1.00
metallic_scale=0.00
spec_boost=0.85
pom_scale={depth:.3f}
wet_zone=0.45
antitile=0
keep_alpha=1
"""
_SCALE = 8


def _source(bases, key):
    for base in bases:
        prefix = base / 'materials' / f'{key:016x}'
        settings = prefix.with_suffix('.mat')
        if not settings.exists():
            continue
        if 'keep_alpha=1' not in settings.read_text('utf-8').splitlines():
            raise ValueError(f'Missing original alpha for {key:016x}')
        path = prefix.with_name(f'{key:016x}_albedo.dds')
        size = (4096 if key == _PARAPET else 2048, 2048)
        world_check.check_map(path, size, 98)
        height = None
        if key == _PLINTH:
            normal = prefix.with_name(f'{key:016x}_normal.dds')
            world_check.check_map(normal, size, 98)
            with Image.open(normal) as image:
                height = image.getchannel('A')
        with Image.open(path) as image:
            return image.convert('RGBA'), height
    raise ValueError(f'Missing wall material {key:016x}')


def _field(rng, size, pitch):
    width, height = size
    shape = height // pitch, width // pitch
    values = rng.standard_normal(shape, dtype=np.float32)
    padded = Image.fromarray(np.pad(values, 2, mode='wrap'))
    box = 2, 2, shape[1] + 2, shape[0] + 2
    return np.asarray(padded.resize(size, Image.Resampling.BICUBIC, box))


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _courses(light, pitch, size):
    # Head joints can be dark cracks or pale lime. Look for a ridge that
    # continues down the course, ignoring isolated flecks in the stone.
    ridge = light - .5 * (np.roll(light, 2, 1) + np.roll(light, -2, 1))
    rows = ridge.reshape(-1, pitch, light.shape[1])[:, 2:-2]
    strength = np.abs(rows.mean(axis=1))
    result = np.full((size[1], size[0]), 100, dtype=np.float32)
    x = np.arange(size[0], dtype=np.float32) + .5
    for i, scores in enumerate(strength):
        row = result[i * pitch * _SCALE:(i + 1) * pitch * _SCALE]
        for index in np.argsort(-scores):
            if scores[index] < 10:
                break
            center = int(index) * _SCALE + _SCALE // 2
            if row[0, center] < 6 * _SCALE:
                continue
            distance = np.abs(x - center)
            row[:] = np.minimum(row, np.minimum(distance, size[0] - distance))
    y = (np.arange(size[1], dtype=np.float32) + .5) % (pitch * _SCALE)
    # Worn corners round off before the rest of a block edge.
    bed = np.minimum(y, pitch * _SCALE - y)[:, None]
    corner = np.maximum(12 - np.abs(result - bed), 0)
    return np.minimum(result, bed) - corner * corner / 48


def _joints(raw, key, size, wear, chips, height):
    # The plinth mixes dark cracks with pale courses. Their depth survives
    # in the world pack even where their painted contrast changes sign.
    if key == _PLINTH:
        depth = (215 - np.asarray(height, np.float32)) / 155
        return _smooth((depth - .25) * 1.4), _smooth(depth)

    light = raw.convert('L')
    if key in (_GUILD, _COUNTER):
        pitch = 32 if key == _GUILD else 16
        dist = _courses(np.asarray(light, np.float32), pitch, size)
        edge = dist - 1.8 - 1.2 * wear - 6 * chips
        return 1 - _smooth(edge / 3.5), 1 - _smooth(edge / 10)

    # Bastok's fieldstones sit in pale mortar.
    blurred = light.filter(ImageFilter.GaussianBlur(.65))
    broad = light.filter(ImageFilter.GaussianBlur(4))
    ridge = np.asarray(blurred, np.float32) - np.asarray(broad)
    line = np.asarray(Image.fromarray(ridge).resize(size))
    return _smooth((line - 5) / 17), _smooth((line + 5) / 23)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _blend_edges(values):
    # The dressed stone wraps across the block ends and the bed joints.
    for axis in (0, 1):
        rows = np.swapaxes(values, 0, axis)
        for i in range(_SCALE):
            change = (rows[-1 - i] - rows[i]) * .5 * (1 - i / _SCALE) ** 2
            rows[i] += change
            rows[-1 - i] -= change


def _normal(height):
    # The world shader flips the green channel before applying the UV basis.
    dy, dx = np.gradient(height)
    vector = np.dstack((-dx, dy, np.ones_like(dx)))
    vector /= np.linalg.norm(vector, axis=2, keepdims=True)
    return _image((vector + 1) * 127.5)


def maps(guide, key, height=None, *, plaster=False):
    """Wear block edges while keeping the painted color and mask."""
    if plaster and key not in WALLS[235]:
        raise ValueError('Expected a Bastok wall')
    if key == _PLINTH and (height is None or height.size != guide.size):
        raise ValueError('Missing plinth height')
    size = guide.size
    rgb = guide.convert('RGB')
    raw = rgb.resize(tuple(v // _SCALE for v in size), Image.Resampling.BOX)
    rng = np.random.default_rng(key)
    dust, grain, grit, wear = (
        _field(rng, size, pitch) for pitch in (1, 2, 5, 12))
    if plaster and key == _PARAPET:
        # The parapet guide already carries fine grain across the lime.
        soft = rgb.filter(ImageFilter.GaussianBlur(2))
        rgb = Image.blend(rgb, soft, .20)
    color = np.array(rgb, np.float32)
    base = raw.convert('L').filter(ImageFilter.GaussianBlur(2))
    tone = np.asarray(base.resize(size), np.float32)
    light = color.mean(axis=2)
    spots = np.tanh((light - tone) / 28)
    pore = np.clip(-.73 * grain - .59 * grit - .34 * wear - .47 * spots -
                   1.08, 0, 1)
    joint, bevel = _joints(raw, key, size, wear, pore, height)
    surface = np.tanh(.73 * dust + .66 * grain + .47 * grit)
    chips = pore * (.62 + .38 * bevel)
    relief = .22 * surface + .15 * grit + .23 * wear + .26 * spots
    if plaster:
        # The HD plaster already has grain. Reduce the extra wear while
        # keeping the full depth of the painted joints.
        strength = .4
        relief *= strength
        surface *= strength
        wear = wear * strength
        chips *= strength
    relief -= 1.13 * chips + 2.15 * bevel + .82 * joint
    if key in WALLS[230]:
        _blend_edges(relief)
        _blend_edges(bevel)
    normal = _normal(relief)
    if key in (_COUNTER, _PLINTH):
        normal.putalpha(_image(197 + 14 * relief - 94 * bevel))
    rough = .69 + .09 * joint + .08 * chips - .045 * surface + .026 * wear
    ao = .97 - .21 * joint - .105 * bevel - .21 * chips
    orm = _image(255 * np.dstack((ao, rough, np.zeros_like(ao))))
    gain = .094 * surface + .022 * wear - .34 * chips
    if key in (_GUILD, _COUNTER):
        gain += .17 * (bevel - joint) - .32 * joint
    else:
        gain += .062 * spots - .036 * joint
    if key in WALLS[235]:
        # Keep pale plaster distinct from the darker, exposed stones.
        contrast = .15 if plaster and key == _SHOP else .064
        gain += contrast * np.tanh((tone - tone.mean()) / 27)
    gain -= (gain * light).mean() / max(light.mean(), 1)
    color *= (1 + gain)[:, :, None]
    if key in WALLS[230]:
        _blend_edges(color)
    albedo = _image(color)
    albedo.putalpha(guide.getchannel('A'))
    return dict(albedo=albedo, normal=normal, orm=orm)


def _write(folder, cooker, key, meshes, images):
    depth = .004 if images['normal'].mode == 'RGBA' else 0
    names = [f'{key:016x}-{mesh:016x}' for mesh in meshes]
    for name in names:
        (folder / f'{name}.mat').write_text(_SETTINGS.format(depth=depth),
                                             encoding='utf-8')
    for kind, image in images.items():
        # Height needs the fourth channel of BC7. Metal reconstructs Z from XY.
        encoding = 'orm' if depth and kind == 'normal' else kind
        skip = 2 if kind == 'orm' else int(encoding == 'normal')
        paths = [folder / f'{name}_{kind}.dds' for name in names]
        steps.encode(cooker, image, encoding, paths[0], skip)
        for path in paths[1:]:
            shutil.copyfile(paths[0], path)


def build(bases, out, cooker, *, plaster=False):
    """Build a mesh-specific overlay outside the input packs."""
    if out.is_symlink() or out.exists() or any(
            out.resolve().is_relative_to(base.resolve()) for base in bases):
        raise ValueError('Choose a new output folder outside the input packs')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        info = _PACK
        zones = WALLS.values()
        if plaster:
            info = dict(_PACK, name='Bastok plaster', priority=191)
            zones = (WALLS[235],)
        for walls in zones:
            for key, meshes in walls.items():
                guide, height = _source(bases, key)
                images = maps(guide, key, height, plaster=plaster)
                _write(folder, cooker, key, meshes, images)
        (pack / 'pack.json').write_text(json.dumps(info, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, action='append',
                        help='Repeat for overlays, highest priority first.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path)
    parser.add_argument('--plaster', action='store_true',
                        help='Build only the smoother Bastok wall overlay.')
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.base, args.out, cooker, plaster=args.plaster)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
