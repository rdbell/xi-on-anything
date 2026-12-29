"""Build recessed joints for the Windurst Woods auction house walls.

Run python3 tools/pbr/rubble.py --game GAME --base WORLD_PACK --out PACK.
Requires Pillow and NumPy. Metal reads the height for parallax.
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
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position

TEXTURE = 0x7011ec4d2bff28dd
MESHES = (0x910c782c7bc08aa2, 0xe8f8e8e0a472e004)
SIZE = (512, 256)
# The walls only use the stones on the left. Wood and trim fill the rest.
WALL = 320
# Relief is worked out at four pixels per original texel.
FINE = 4
# About two centimeters on the upright walls. Deeper cuts smear at an angle.
DEPTH = .004
PACK = dict(name='Windurst auction stone', priority=215, version=1,
            materials_dir='materials')
SETTINGS = """normal_scale=1.00
roughness_scale=1.00
metallic_scale=0.00
spec_boost=1.05
pom_scale={depth:.4f}
masonry=1
wet_zone=0.35
antitile=0
keep_alpha=1
subsurface=0.00
sheen=0.00
"""


def source(game):
    """Require both reviewed pairs before using their sheet layout."""
    path = zone.resolve_zone_dat(game, 241)
    if not path:
        raise ValueError('Cannot resolve Windurst Woods')
    _, models, textures, _ = zone.load_zone_dat(path)
    found = {}
    for model in models.values():
        for sub in model['subs']:
            texture = textures.get(sub['tex_key'])
            if (sub['mesh_hash'] in MESHES and not sub['flags'] and texture and
                    texture[:3] == (TEXTURE, *SIZE)):
                found[sub['mesh_hash']] = texture[3]
    if len(found) != len(MESHES):
        raise ValueError('Missing auction wall texture and mesh pair')
    raw = Image.frombytes('RGBA', SIZE, found[MESHES[0]])
    return raw.convert('RGB')


def _blur(data, sigma):
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-x * x / (2 * sigma * sigma))
    kernel /= kernel.sum()
    for axis in (0, 1):
        pad = [(0, 0)] * data.ndim
        pad[axis] = (radius, radius)
        wide = np.pad(data, pad, 'edge')
        length = data.shape[axis]
        data = sum(k * np.take(wide, range(i, i + length), axis)
                   for i, k in enumerate(kernel))
    return data


def _ease(value, low, high):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _luma(rgb):
    return rgb @ np.array([.2126, .7152, .0722])


def _valley(luma, sigma):
    """Measure dark lines from curvature. Edges and gradients score low."""
    tone = _blur(np.log(luma + 12), sigma)
    dy, dx = np.gradient(tone)
    dyy, dxy = np.gradient(dy)
    dxx = np.gradient(dx, axis=1)
    bend = (dxx + dyy) / 2 + np.hypot((dxx - dyy) / 2, dxy)
    return np.maximum(bend, 0) * sigma * sigma


def relief(raw, color):
    """Find joints in the original art and return height, joints and grass.

    Args:
        raw: The original wall art as an RGB image.
        color: The restored wall art, FINE times larger.
    """
    art = np.asarray(raw.resize(color.size, Image.Resampling.BICUBIC), float)
    rgb = np.asarray(color, float)
    old, new = _luma(art), _luma(rgb)
    line = .5 * (_valley(old, 5) + _valley(new, 4)) + .5 * _valley(new, 7)
    mean = _blur(art, 4)
    green = mean[..., 1] - np.maximum(mean[..., 0], mean[..., 2])
    grass = _ease(green, 5, 20)
    joint = _ease(_blur(line, 2.2), .04, .165) * (1 - grass)
    # Pits and stains are short. Joints run on around the stones.
    joint *= _ease(_blur(joint, 10), .10, .24)
    # Wide shoulders round the stones. The pit stays narrow.
    shoulder = _blur(joint, 7)
    face = _blur(np.log(new + 12), 3) - _blur(np.log(new + 12), 16)
    height = (.93 - .55 * joint - .28 * shoulder +
              .10 * np.clip(face, -.6, .6) * (1 - joint))
    height = height * (1 - grass) + .80 * grass
    return np.clip(_blur(height, 1.8), .08, .97), joint, grass


def gain(height):
    """Match the brightness the Metal masonry path gives each height."""
    return .46 + 1.04 * _ease(height, .25, .88)


def _linear(rgb):
    return (rgb / 255)**2.2


def _image(data):
    return Image.fromarray(np.uint8(np.clip(data + .5, 0, 255)))


def _fit(data, size):
    image = Image.fromarray(data.astype(np.float32))
    return np.asarray(image.resize(size, Image.Resampling.BILINEAR), float)


def _edge(height):
    """Level the strip's sides so displaced UVs stay on the stones."""
    rows, cols = height.shape
    x = np.arange(cols) + .5
    y = np.arange(rows)[:, None] + .5
    side = np.minimum(np.minimum(x, cols - x), np.minimum(y, rows - y))
    keep = _ease(side, FINE, 4 * FINE)
    return 1 + (height - 1) * keep


def maps(raw, albedo, normal, orm):
    """Cut the joints into the restored maps and keep the wall's color."""
    fine = tuple(n * FINE for n in SIZE)
    wall = (0, 0, WALL * FINE, fine[1])
    small = albedo.resize(fine, Image.Resampling.BOX)
    cut, joint, _ = relief(raw.crop((0, 0, WALL, SIZE[1])), small.crop(wall))

    height = np.ones(fine[::-1])
    height[:, :wall[2]] = _edge(cut)
    pits = np.zeros_like(height)
    pits[:, :wall[2]] = joint

    # Undo the shader's gain and keep a little of its extra joint contrast.
    big = _fit(height, albedo.size)
    shade = 1 - .38 * _fit(pits, albedo.size)
    color = _linear(np.asarray(albedo, float))
    lit = color * shade[..., None]
    left = np.s_[:, :WALL * albedo.width // SIZE[0]]
    lit[left] *= _luma(color[left]).mean() / _luma(lit[left]).mean()
    out = 255 * (lit / gain(big)[..., None])**(1 / 2.2)

    slope = np.asarray(normal.resize(fine), float)[..., :2] / 127.5 - 1
    dy, dx = np.gradient(cut * DEPTH * fine[1])
    slope[:, :wall[2]] *= .55
    slope[:, :wall[2]] += np.dstack([-dx, dy])
    tilt = np.dstack([slope, np.ones_like(height)])
    tilt /= np.linalg.norm(tilt, axis=2, keepdims=True)
    packed = np.dstack([127.5 * (tilt + 1), 255 * height])

    rough = np.array(orm, float)
    deep = _fit(pits, orm.size)
    rough[..., 0] *= 1 - .42 * deep
    rough[..., 1] += (235 - rough[..., 1]) * .5 * deep
    return dict(albedo=_image(out), normal=_image(packed), orm=_image(rough))


def build(game, base, out, cooker, depth=DEPTH):
    """Publish both walls together outside the game and source pack."""
    if not .001 < depth <= .01:
        raise ValueError('Choose a depth above 0.001 and up to 0.01')
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, base, out = game.resolve(), base.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game) or out.is_relative_to(base):
        raise ValueError('Choose a new output folder outside the inputs')
    raw = source(game)
    images = {}
    for kind, scale, fmt in (('albedo', 8, 98), ('normal', 4, 83),
                             ('orm', 2, 98)):
        path = base / 'materials' / f'{TEXTURE:016x}_{kind}.dds'
        world_check.check_map(path, tuple(n * scale for n in SIZE), fmt)
        with Image.open(path) as image:
            images[kind] = image.convert('RGB')
    images = maps(raw, **images)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        result = Path(work) / 'pack'
        folder = result / 'materials'
        folder.mkdir(parents=True)
        first = f'{TEXTURE:016x}-{MESHES[0]:016x}'
        for kind, image in images.items():
            # The cooker's normal format has no room for height.
            fmt = 'orm' if kind == 'normal' else kind
            steps.encode(cooker, image, fmt, folder / f'{first}_{kind}.dds')
        text = SETTINGS.format(depth=depth)
        (folder / f'{first}.mat').write_text(text, encoding='utf-8')
        for path in list(folder.iterdir()):
            name = path.name.replace(first, f'{TEXTURE:016x}-{MESHES[1]:016x}')
            (folder / name).write_bytes(path.read_bytes())
        (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--depth', type=float, default=DEPTH,
                        help='Joint depth as a share of the sheet height')
    parser.add_argument('--cooker', type=Path, help='Prebuilt texture cooker')
    args = parser.parse_args()
    cooker = args.cooker.resolve() if args.cooker else pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.base, args.out, cooker, args.depth)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
