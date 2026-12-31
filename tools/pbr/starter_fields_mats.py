"""Build matte relief for Ronfaure, Gustaberg and Sarutabaruta.

Run with --game GAME --out NEW. The game supplies all color and alpha.
Static cutouts keep their original sampler. Moving plants have no mesh key.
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
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position

_RON = (100, 101)
_GUS = (106, 107)
_SAR = (115, 116)
# North and South Gustaberg have different art under three shared names.
SHEETS = {
    '6fca3156980226bf': ('ron_k01c', _RON),
    '3b66e7d88db18435': ('hata1', (100,)),
    '8a105e47d8cccc64': ('hyousiki', _RON),
    'c7e606fa884286b4': ('ron_mark', _RON),
    'be3fc78da81dbc99': ('gus_01', _GUS),
    '80bc547460baa528': ('gu_w11c', _GUS),
    'b5f51de882c4735c': ('gus_02', _GUS),
    '1338d912d6c4a3e1': ('gu_wo6c', _GUS),
    '37f0acc8091b5db6': ('gu_to01c', (107,)),
    '595d767842f23da8': ('gu_w05c', (106,)),
    '068a0aa3a5aa3a80': ('gu_to01c', (106,)),
    '6559f8cbfcc0eef0': ('gateston', _GUS),
    'a1820ce7fe80fae6': ('gus_06', _GUS),
    '953e2e276d1d7a6f': ('gu_w05c', (107,)),
    'a57e0984d01f4726': ('sek_g02c', (107,)),
    '5f2a986df87da0e2': ('sek_g01c', (106,)),
    '40053351f80aeda7': ('sar_mad', _SAR),
    'b321ce5921811bec': ('sar_kaw1', _SAR),
    'ae7d10a67d4a7864': ('sar_dou1', _SAR),
}
_CUTOUTS = {'ron_k01c', 'gu_w11c', 'gu_wo6c', 'gu_w05c', 'hata1'}
_LAYERED = {'gus_01', 'gus_02'}
_SCALE = 4
_PACK = dict(name='Starter fields', version=1, priority=229,
             materials_dir='materials')
_MATTE = """normal_scale=1
roughness_scale=1
metallic_scale=0
spec_boost=0.18
pom_scale=0
wet_zone=0
keep_alpha=1
painted_shade=1
"""


def sources(game):
    """Check each local sheet and collect only its static mesh bindings."""
    images = {}
    meshes = {}
    for number in _RON + _GUS + _SAR:
        path = zone.resolve_zone_dat(game, number)
        if not path:
            raise ValueError(f'Cannot resolve zone {number}')
        _, models, textures, _ = zone.load_zone_dat(path)
        for key, (name, numbers) in SHEETS.items():
            if number not in numbers:
                continue
            label = ('model', name)
            data = textures.get(label)
            if not data or data[0] != int(key, 16):
                raise ValueError(f'Unexpected {name} in zone {number}')
            _, width, height, rgba = data
            if key not in images:
                images[key] = Image.frombytes('RGBA', (width, height), rgba)
            if name in _CUTOUTS | _LAYERED:
                # Only the second terrain pass uses the source sampler.
                found = {s['mesh_hash'] for model in models.values()
                         for s in model['subs'] if s['tex_key'] == label
                         and s['mesh_hash'] and
                         (name in _CUTOUTS or s['flags'] & 0x8000)}
                if not found:
                    raise ValueError(f'No static {name} in zone {number}')
                meshes.setdefault(key, set()).update(found)
    return images, meshes


def _resize(field, size):
    """Interpolate across the wrap boundary, including the bicubic margin."""
    h, w = field.shape
    padded = Image.fromarray(np.pad(field, 2, mode='wrap'))
    box = (2, 2, w + 2, h + 2)
    return np.asarray(padded.resize(size, Image.Resampling.BICUBIC, box))


def _normal(height):
    # The world shader flips green.
    dy, dx = ((np.roll(height, -1, i) - np.roll(height, 1, i)) * .5
              for i in (0, 1))
    n = np.dstack((-dx, dy, np.ones_like(dx)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return Image.fromarray(np.uint8(128 + 127.5 * n))


def _cutout(name, source, light, size, rng):
    # Do not turn the black between stems into a raised rim.
    mask = (np.asarray(source.getchannel('A')) > 0).astype(np.float32)
    weight = cobbles.blur(mask, 1.15)
    mean = cobbles.blur(light * mask, 1.15) / np.maximum(weight, .01)
    grain = np.tanh((light - mean) / 24) * mask
    height = .37 * _resize(grain.astype(np.float32), size)
    w, h = size
    if name == 'hata1':
        # The torn cloth is left of the post and rope.
        y, x = np.ogrid[:h, :w]
        weave = np.cos(x * np.pi / 2) * np.sin(y * np.pi / 2)
        height[:, :w // 2] += .055 * weave[:, :w // 2]
    if name in ('gu_w11c', 'gu_wo6c', 'hata1'):
        fibers = rng.standard_normal((h // 12, w // 2), dtype=np.float32)
        bark = _resize(fibers, size) * .14
        bark[:h // 4 if name == 'gu_wo6c' else h, :w // 2] = 0
        height += bark
    return _normal(height * np.clip(_resize(mask, size), 0, 1))


def _stone(name, light, size, rng):
    # Zero alpha also covers solid stone. It selects a second terrain pass.
    fine = light - cobbles.blur(light, 1.2)
    detail = _resize(np.tanh(fine / 23).astype(np.float32), size)
    w, h = size
    sand = rng.standard_normal((h, w), dtype=np.float32)
    grit = rng.standard_normal((h // 2, w // 2), dtype=np.float32)
    grains = _resize(grit, size)
    chips = np.clip(-grains - .6 * detail - 1.25, 0, 1)
    grain = .052 * sand + .13 * grains - .24 * chips
    relief = .52 * detail + grain
    if name in ('ron_mark', 'sek_g01c', 'sek_g02c', 'sar_dou1'):
        # Keep the carving legible against the smoother tablet.
        relief = .46 * detail + .32 * grain
    elif name == 'hyousiki':
        # The wood grain runs along the sign above the lettering.
        fibers = rng.standard_normal((h // 2, w // 16), dtype=np.float32)
        wood = _resize(fibers, size)
        relief[:h // 2, :w // 2] = .14 * wood[:h // 2, :w // 2]
        relief[h * 9 // 16:h * 11 // 16, :w // 2] = 0
    elif name == 'gateston':
        # Leave the blue device on the gate flat.
        relief[:h // 2, 3 * w // 8:2 * w // 3] = 0
    elif name == 'gus_06':
        relief += .28 * detail - .18 * chips
    roughness = .925 - .035 * detail + .025 * chips
    ao = 1 - .06 * chips + .04 * np.minimum(detail, 0)
    if name in _LAYERED:
        # Both passes cover much of the screen. Put the grit and the
        # narrow fissures in occlusion to avoid two normal lookups.
        ao = np.clip(.62 + .19 * detail + .12 * grain - .24 * chips, .2, 1)
        roughness = np.clip(roughness - .05 * grain, .87, .98)
    orm = np.dstack((ao, roughness, np.zeros_like(ao)))
    result = dict(orm=Image.fromarray(np.uint8(orm * 255 + .5)))
    if name not in _LAYERED:
        result['normal'] = _normal(relief)
    return result


def maps(key, source):
    """Keep original alpha for cutouts and terrain blends."""
    name, _ = SHEETS[key]
    size = tuple(v * _SCALE for v in source.size)
    light = np.asarray(source.convert('L'), np.float32)
    rng = np.random.default_rng(int(key, 16))
    if name in _CUTOUTS:
        return dict(normal=_cutout(name, source, light, size, rng))
    return _stone(name, light, size, rng)


def _write(folder, cooker, keys, settings, images, skip):
    for key in keys:
        (folder / f'{key}.mat').write_text(settings, encoding='utf-8')
    for kind, image in images.items():
        files = [folder / f'{key}_{kind}.dds' for key in keys]
        levels = skip if kind == 'orm' else 0
        steps.encode(cooker, image, kind, files[0], levels)
        for dest in files[1:]:
            shutil.copyfile(files[0], dest)


def build(game, out, cooker):
    """Publish the complete material pack outside the game directory."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new output folder outside the game')
    images, meshes = sources(game)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for key, source in images.items():
            art = maps(key, source)
            if SHEETS[key][0] not in _CUTOUTS:
                _write(folder, cooker, [key], _MATTE, art, 1)
            if key in meshes:
                names = [f'{key}-{mesh:016x}' for mesh in sorted(meshes[key])]
                _write(folder, cooker, names, 'source_cutout=1\n', art, 2)
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--cooker', type=pathlib.Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.out, cooker)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
