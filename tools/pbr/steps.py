"""Build a Metal material pack for the tiled shop steps in Bastok Markets.

Run python3 tools/pbr/steps.py --game GAME --out PACK --zone 235.
Add --zone 87 for Bastok Markets [S]. Pillow and NumPy are required.
For the restoration guide, pass --weights realesr-general-x4v3.pth
in an environment with PyTorch.
"""

import argparse
import dataclasses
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
from pbr import world_check  # pylint: disable=wrong-import-position


@dataclasses.dataclass(frozen=True)
class Tile:
    """The source rectangle and joint spacing are in original texels."""

    texture: int
    mesh: int
    other_lod: int = 0
    box: tuple = (64, 96, 128, 224)
    pitch: int = 16
    relief: tuple = (.11, .09, .23)


# The sheet also wraps an iron pot. Limit the maps to the two stair meshes.
# In the past, the game draws the present day's close mesh over its own art.
_CLOSE = 0x3753288e05b05276
TILES = {
    235: Tile(0x02d13744ae384863, _CLOSE, 0x9dc03d22a050b396),
    87: Tile(0xe2be7acb59b0fbc1, 0x5cecdb243456cde2, _CLOSE,
             relief=(.053, .08, .14)),
}
SCALE = 8
PACK = dict(name='Shop steps', priority=175, version=1,
            materials_dir='materials')
SETTINGS = """normal_scale=1.0
roughness_scale=1.00
metallic_scale=0.00
spec_boost=1.00
pom_scale=0.000
wet_zone=0.00
antitile=0
keep_alpha=1
subsurface=0.00
sheen=0.00
face_normal=0.80
"""


def source(game, number, tile):
    """Require the reviewed mesh and texture together in the local DAT."""
    path = zone.resolve_zone_dat(game, number)
    if not path:
        raise ValueError(f'Cannot resolve zone {number}')
    _, models, textures, _ = zone.load_zone_dat(path)
    for model in models.values():
        for sub in model['subs']:
            if sub['mesh_hash'] != tile.mesh or sub['flags']:
                continue
            texture = textures.get(sub['tex_key'])
            if texture and texture[0] == tile.texture:
                _, width, height, rgba = texture
                return Image.frombytes('RGBA', (width, height), rgba)
    raise ValueError(f'No matching shop steps in zone {number}')


def _noise(seed, size, scale):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(size[1] // scale, size[0] // scale))
    field = Image.fromarray(values.astype('float32'))
    return np.array(field.resize(size, Image.Resampling.BICUBIC))


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _gap(value, pitch, wear):
    # The two bright texels at a painted joint straddle the cell boundary.
    return np.abs((value + 1.3 + wear * .69 + pitch / 2) % pitch - pitch / 2)


def _bytes(pixels):
    return np.uint8(np.clip(pixels + .5, 0, 255))


def _surface(tile, guide):
    color = np.asarray(guide, dtype=np.float32)
    grain, pits, vein, wx, wy, wear = (
        _noise(tile.mesh, guide.size, n) for n in (2, 4, 11, 8, 9, 15))
    grains = .62 * grain + .63 * pits + .34 * vein
    y, x = np.indices(grains.shape, dtype=np.float32)
    pitch = tile.pitch * SCALE
    distance = np.minimum(_gap(x, pitch, wx), _gap(y, pitch, wy))
    chips = _smooth((-pits - .58 * wx - .25 * vein - 1) * .77)
    width = np.maximum(.95, 1.85 + .45 * wear + chips * 2.1)
    joint = 1 - _smooth((distance - width + .6) / 2.35)
    bevel = 1 - _smooth((distance - width + 1.05) / (5.8 + 1.1 * np.tanh(wx)))
    edge = np.exp(-((distance - width - 3.4) / 2.4) ** 2)

    # Both sheets have the same painted midtone and contrast.
    variation = (color.mean(axis=-1) - 76) / 21
    grain_depth, stone_depth, chip_depth = tile.relief
    relief = grain_depth * grains + stone_depth * variation
    height = -1.4 * bevel + relief - chip_depth * chips
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, -dy, np.ones_like(dy)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = _bytes(normal * 127.5 + 127.5)
    normal[:, :, 1] = 255 - normal[:, :, 1]
    rough = np.clip(.765 + .071 * np.tanh(vein) + .06 * joint +
                    .054 * np.tanh(grains) - .065 * variation, .51, .94)
    ao = np.clip(.975 - .21 * joint - .12 * bevel - .13 * chips, .48, 1)
    orm = np.stack((ao, rough, np.zeros_like(ao)), axis=-1)
    light = 1 + .069 * np.tanh(grains * .9) - .092 * chips
    light += .065 * edge
    light *= 1 - .27 * joint - .07 * bevel
    rgb = _bytes(color * (light * .84)[:, :, None])
    return rgb, normal, _bytes(orm * 255)


def maps(tile, raw, guide):
    """Keep alpha and all other atlas regions on the original pixels."""
    size = (raw.width * SCALE, raw.height * SCALE)
    box = tuple(v * SCALE for v in tile.box)
    crop = guide.resize(size, Image.Resampling.BICUBIC).crop(box)
    rgb, norm, orm = _surface(tile, crop)
    albedo = raw.resize(size, Image.Resampling.NEAREST)
    alpha = albedo.getchannel('A')
    albedo.paste(Image.fromarray(rgb), box)
    albedo.putalpha(alpha)
    normal = Image.new('RGB', size, (128, 127, 255))
    normal.paste(Image.fromarray(norm), box)
    material = Image.new('RGB', size, (255, 206, 0))
    material.paste(Image.fromarray(orm), box)
    return {'albedo': albedo, 'normal': normal, 'orm': material}


def encode(cooker, image, kind, output, skip=0):
    """Write a new DDS with the cooker's BC format and mip filter."""
    with tempfile.TemporaryDirectory() as folder:
        png = Path(folder) / 'map.png'
        image.save(png, compress_level=1)
        subprocess.run([cooker, '--encode-dds', kind, png, output,
                        '--skip-mips', str(skip)], check=True)
    size = tuple(max(1, v >> skip) for v in image.size)
    world_check.check_map(output, size, 83 if kind == 'normal' else 98)


def _write(cooker, materials, tile, images):
    key = f'{tile.texture:016x}-{tile.mesh:016x}'
    for kind, image in images.items():
        path = materials / f'{key}_{kind}.dds'
        encode(cooker, image, kind, path, 1 if kind == 'orm' else 0)
    (materials / f'{key}.mat').write_text(SETTINGS, encoding='utf-8')
    if tile.other_lod:
        alias = f'{tile.texture:016x}-{tile.other_lod:016x}'
        for path in materials.glob(key + '*'):
            shutil.copyfile(path, materials / (alias + path.name[len(key):]))


def build(game, out, numbers, cooker, weights=None):
    """Publish only complete packs in a new directory outside the game."""
    game, out = game.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    if weights:
        from pbr import world_guide  # pylint: disable=import-outside-toplevel
        params = world_guide.load(weights, 'cpu')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        result = Path(folder) / 'pack'
        materials = result / 'materials'
        materials.mkdir(parents=True)
        for number in dict.fromkeys(numbers):
            tile = TILES[number]
            raw = source(game, number, tile)
            guide = raw.convert('RGB')
            if weights:
                row = dict(finish='stone', tileable='0', protect='')
                guide = world_guide.restore(raw, row, params)
            _write(cooker, materials, tile, maps(tile, raw, guide))
        (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--zone', type=int, choices=TILES, action='append',
                        help='Repeat for both zones. Defaults to 235.')
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    cooker = pbr_cook.binary_path()
    if pbr_cook.needs_build(cooker) and not pbr_cook.build_cooker(cooker):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.out, args.zone or [235], cooker, args.weights)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
