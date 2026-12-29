"""Build bark for the reviewed city trees from local DATs.

Run python3 tools/pbr/bark.py --game GAME --out PACK.
For guided restoration add --weights realesr-general-wdn-x4v3.pth.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import geometry_trees  # pylint: disable=wrong-import-position
from pbr import leaf_detail  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position

TREES = tuple(leaf_detail.Plant(n, t, m, flags=0)
              for n, pairs in geometry_trees.PAIRS.items() for m, t in pairs)
PACK = dict(name='City bark', priority=189, version=1,
            materials_dir='materials')
SETTINGS = """normal_scale=1.0
roughness_scale=1.0
metallic_scale=0.0
spec_boost=0.20
pom_scale=0.0
antitile=0
keep_alpha=1
fixed_albedo=1
"""


def _grain(size, seed):
    """Stretch fine grooves in the direction of the painted bark."""
    width, height = size
    rng = np.random.default_rng(seed)

    def noise(sx, sy):
        field = rng.normal(size=(height // sy, width // sx))
        image = Image.fromarray(field.astype(np.float32))
        return np.asarray(image.resize(size, Image.Resampling.BICUBIC))

    y, x = np.indices((height, width))
    u = x + 3 * noise(27, 67) + .95 * noise(9, 22) + .33 * noise(3, 6)
    i = np.floor(u).astype(int)
    t = u - i

    def warp(sx, sy):
        data = noise(sx, sy)
        return data[y, i % width] * (1 - t) + data[y, (i + 1) % width] * t

    fiber = warp(2, 19)
    grain = .60 * fiber + .44 * warp(5, 43) + .35 * noise(2, 3)
    cracks = np.clip(-fiber - .6 * grain - 1.25, 0, 1)
    return grain, cracks


def _image(pixels):
    return Image.fromarray(np.uint8(np.clip(pixels + .5, 0, 255)))


def maps(raw, guide, texture):
    """Limit the grain to bark. The same sheets also contain cutouts."""
    if raw.size != (256, 256) or raw.mode != 'RGBA':
        raise ValueError('Expected a 256 by 256 tree atlas')
    size = (1024, 1024)
    guide = guide.convert('RGB').resize(size, Image.Resampling.BICUBIC)
    visible = np.zeros(size, dtype=bool)
    visible[:, 512:] = True
    if texture == 0x02e70ff0c92ffa1a:
        visible[:512, :] = True
    grain, cracks = _grain(size, texture)
    rgb = np.asarray(guide, dtype=np.float32)
    soft = np.asarray(guide.filter(ImageFilter.GaussianBlur(6)))
    detail = (rgb - soft).mean(axis=2)
    # Moss softens the grain and catches less light than bare ridges.
    moss = np.clip((rgb[:, :, 1] - rgb[:, :, 0] - 2) / 19, 0, 1)
    gain = (.145 * grain - .19 * cracks) * (1 - .58 * moss)
    color = rgb * (1 + gain[..., None]) + .27 * detail[..., None]
    # The original Windurst bark sits in deep shade under the canopy.
    if texture == 0x65db1b36d222c505:
        color *= .85
    height = (.33 * grain - .38 * cracks) * (1 - .48 * moss)
    height += .027 * np.clip(detail, -28, 28)
    dy, dx = np.gradient(height)
    normal = np.dstack([-dx, dy, np.ones_like(dy)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    rough = .81 + .08 * moss + .08 * cracks - .05 * grain
    ao = .99 - .14 * cracks + .002 * np.minimum(detail, 0)
    orm = np.dstack([ao, rough, np.zeros_like(ao)])
    original = raw.resize(size, Image.Resampling.NEAREST)
    color[~visible] = np.asarray(original)[~visible, :3]
    normal[~visible] = (0, 0, 1)
    orm[~visible] = (1, .84, 0)
    albedo = _image(color)
    albedo.putalpha(original.getchannel('A'))
    return dict(albedo=albedo, normal=_image(127.5 * (normal + 1)),
                orm=_image(255 * orm))


def build(game, out, cooker, weights=None):
    """Verify each local mesh before binding its bark texture."""
    game = game.resolve()
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    images = leaf_detail.sources(game, TREES)
    if weights:
        from pbr import world_guide  # pylint: disable=import-outside-toplevel
        params = world_guide.load(weights, 'cpu')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        root = Path(folder)
        pack = root / 'pack'
        dest = pack / 'materials'
        dest.mkdir(parents=True)
        for key, raw in images.items():
            guide = raw
            if weights:
                row = dict(finish='surface', tileable='0', protect='')
                guide = world_guide.restore(raw, row, params)
            for kind, image in maps(raw, guide, int(key, 16)).items():
                path = root / f'{key}_{kind}.dds'
                steps.encode(cooker, image, kind, path, int(kind == 'orm'))
            (root / f'{key}.mat').write_text(SETTINGS, encoding='utf-8')
        for tree in {t.mesh: t for t in TREES}.values():
            leaf_detail.bind(root, dest, tree)
        (pack / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    cooker = pbr_cook.binary_path()
    if pbr_cook.needs_build(cooker) and not pbr_cook.build_cooker(cooker):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.out, cooker, args.weights)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
