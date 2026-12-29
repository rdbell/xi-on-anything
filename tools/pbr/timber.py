"""Build an optional timber pack for the Windurst Woods auction house.

Run python3 tools/pbr/timber.py --game GAME --base WORLD_PACK --out PACK.
Requires Pillow and NumPy.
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
from pbr import joinery  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


@dataclasses.dataclass(frozen=True)
class Panel:
    """Bounds and joint positions use the original sheet's texel coordinates."""

    box: tuple
    joints: tuple = ()
    vertical: bool = False
    slats: bool = False

    def region(self, skip=0):
        return tuple(n * steps.SCALE >> skip for n in self.box)


@dataclasses.dataclass(frozen=True)
class Timber:
    """One reviewed texture and mesh pair."""

    texture: int
    mesh: int
    side: int
    panels: tuple


# The dark row below each painted lip varies by a texel between slats.
SHUTTER = Panel((160, 64, 212, 136),
                (70, 77, 84, 92, 99, 107, 114, 121, 128, 135), slats=True)
COUNTER = Timber(0x0a2f3ac4fd71385d, 0xbc91db432854d9f6, 256, (
    SHUTTER,
    Panel((232, 32, 256, 160), vertical=True),
    Panel((0, 128, 64, 160)),
    Panel((64, 192, 160, 256), (203.5, 227.5)),
))
SIGN = Timber(0xc9d54b202b570c7b, 0xa2052b3e1c606c15, 128, (
    Panel((0, 0, 64, 80), (8.5, 29.5, 48.5), vertical=True),
    Panel((0, 80, 64, 128)),
))
PACK = dict(name='Windurst auction timber', priority=190, version=1,
            materials_dir='materials')


def _verify(game):
    path = zone.resolve_zone_dat(game, 241)
    if not path:
        raise ValueError('Cannot resolve Windurst Woods')
    _, models, textures, _ = zone.load_zone_dat(path)
    pairs = {(sub['mesh_hash'], textures[sub['tex_key']][:3])
             for model in models.values() for sub in model['subs']
             if not sub['flags'] and sub['tex_key'] in textures}
    for item in (COUNTER, SIGN):
        if (item.mesh, (item.texture, item.side, item.side)) not in pairs:
            raise ValueError('Missing auction texture and mesh pair')


def _grain(shape, seed):
    """Bend the fine fibers around the same growth lines as the deep pores."""
    height, width = shape
    rng = np.random.default_rng(seed)

    def noise(sx, sy):
        grid = rng.normal(size=(round(height / sy), round(width / sx)))
        image = Image.fromarray(grid.astype(np.float32))
        return np.asarray(image.resize((width, height),
                                       Image.Resampling.BICUBIC))

    y, x = np.indices(shape)
    sample = y + 2.7 * noise(94, 31) + .8 * noise(38, 13) + .25 * noise(9, 5)
    row = np.floor(sample).astype(int)
    t = sample - row

    def warp(sx, sy):
        field = noise(sx, sy)
        return ((1 - t) * field[row % height, x] +
                t * field[(row + 1) % height, x])

    long = warp(75, 5)
    fine = warp(23, 2)
    pores = np.clip(-fine - .46 * long - .31 * noise(5, 2) - .96, 0, 1)
    return .50 * long + .62 * fine + .15 * noise(2, 2), pores


def _profile(panel, grain, pores):
    """Stepped slats overlap. Flat boards meet in a recessed joint."""
    if not panel.joints:
        return 0., 0., 0.
    start = panel.box[0 if panel.vertical else 1]
    y = np.arange(len(grain))[:, None] + .5 + start * steps.SCALE
    y = y + .32 * grain + .45 * pores
    edges = np.array(panel.joints) * steps.SCALE
    nearest = np.searchsorted((edges[:-1] + edges[1:]) / 2, y)
    dist = y - edges[nearest]
    if panel.slats:
        # The face tips out above each lip and falls away into shadow below.
        lip = np.exp(-((dist + 3.6) / 2.5)**2)
        gap = np.exp(-((dist - 3.5) / 4.5)**2)
        falloff = np.maximum(0, 1 - (dist / 28)**2)**2
        relief = -1.6 * np.tanh(dist / 2.8) * falloff
    else:
        lip = np.exp(-((abs(dist) - 6) / 2.7)**2)
        gap = np.exp(-(dist / 3.3)**2)
        relief = -1.55 * np.exp(-(dist / 5.5)**2)
    return lip, gap, relief


def surface(guide, panel):
    """Keep the local wood color and derive roughness and relief together."""
    left, top, right, bottom = panel.region()
    if guide.size != (right - left, bottom - top):
        raise ValueError('Unexpected timber panel size')
    color = np.asarray(guide.convert('RGB'), dtype=np.float32)
    if panel.vertical:
        color = color.transpose(1, 0, 2)
    grain, pores = _grain(color.shape[:2], panel.box)
    # The flat boards already have painted grain. The slats have only mottling.
    if not panel.slats:
        grain *= .75
        pores *= .75
    lip, gap, relief = _profile(panel, grain, pores)
    gain = .18 * grain - .15 * pores + .31 * lip - .34 * gap
    timber = color * (1 + gain[..., None])
    timber *= color.mean((0, 1)) / np.maximum(timber.mean((0, 1)), 1)
    height = relief + .26 * grain - .24 * pores
    rough = .67 - .05 * grain + .07 * pores - .10 * lip + .11 * gap
    ao = .92 - .055 * pores - .27 * gap
    orm = np.dstack([ao, rough, np.zeros_like(grain)])
    if panel.vertical:
        timber = timber.transpose(1, 0, 2)
        orm = orm.transpose(1, 0, 2)
        height = height.T
    dy, dx = np.gradient(height)
    normal = np.dstack([-dx, dy, np.ones_like(dx)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    def image(pixels):
        return Image.fromarray(np.uint8(np.clip(pixels + .5, 0, 255)))

    return dict(albedo=image(timber), normal=image(127.5 * (normal + 1)),
                orm=image(255 * orm))


def _write(item, base, folder, cooker):
    key = f'{item.texture:016x}'
    binding = f'{key}-{item.mesh:016x}'
    params = base / f'{key}.mat'
    alpha = [line for line in params.read_text(encoding='utf-8').splitlines()
             if line.startswith('keep_alpha=')]
    if alpha != ['keep_alpha=1']:
        raise ValueError('Expected the original alpha mask')
    shutil.copyfile(params, folder / f'{binding}.mat')
    for kind, (skip, fmt) in joinery.MAPS.items():
        src = base / f'{key}_{kind}.dds'
        side = item.side * steps.SCALE >> skip
        world_check.check_map(src, (side, side), fmt)
        shutil.copyfile(src, folder / f'{binding}_{kind}.dds')

    # The other UV islands include lettering and stone. Replace only complete
    # blocks, leaving the original shared mip levels in place.
    with Image.open(base / f'{key}_albedo.dds') as guide:
        for panel in item.panels:
            images = surface(guide.crop(panel.region()), panel)
            for kind, (skip, fmt) in joinery.MAPS.items():
                dest = folder / f'{binding}_{kind}.dds'
                patch = folder.parent / 'patch.dds'
                steps.encode(cooker, images[kind], kind, patch, skip)
                side = item.side * steps.SCALE >> skip
                data = joinery.merge(dest, patch, side, panel.region(skip),
                                     fmt, cropped=True)
                dest.write_bytes(data)
                patch.unlink()


def build(game, base, out, cooker):
    """Publish both bindings together outside the game and source pack."""
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, base, out = game.resolve(), base.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game) or out.is_relative_to(base):
        raise ValueError('Choose a new output folder outside the inputs')
    _verify(game)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        result = Path(work) / 'pack'
        folder = result / 'materials'
        folder.mkdir(parents=True)
        for item in (COUNTER, SIGN):
            _write(item, base / 'materials', folder, cooker)
        (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cooker', type=Path, help='Prebuilt texture cooker')
    args = parser.parse_args()
    cooker = args.cooker.resolve() if args.cooker else pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.base, args.out, cooker)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
