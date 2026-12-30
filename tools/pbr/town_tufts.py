"""Grow short grass at stone and soil edges in Windurst Woods.

Run with --game GAME --out NEW_PACK. The city grass pass shades each blade
from the ground beneath it, outside the zone's bounce light pass.
"""

import argparse
import json
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import city_grass  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_ZONE = 241
_LAWN = 0xd138df29b58c6e00
_SIDE = 576


def _edges():
    """Walk the planted strips in world XZ, leaving gaps at the steps."""
    for z in (-128, -120, -112, -104):
        yield 250, ((63.25, z - 2.25), (63.25, z - 1.25),
                    (62.75, z - .75), (62.75, z + .75))
        if z != -104:
            yield 250, ((63.25, z + 1.25), (63.25, z + 2.25))

    # Tent flanks and the cliff behind the crates.
    yield 245, ((13.25, -57.25), (13.75, -59.25), (14.25, -59.75))
    yield 245, ((15.25, -53.25), (16.25, -52.25), (17.25, -51.75))
    yield 235, ((15.25, -64.25), (17.25, -62.75))

    # The channel curves away from the stone apron at the last corner.
    yield 228, ((-23.25, -54.25), (-21.25, -53.25), (-20.25, -52.75),
                (-18.75, -52.25), (-17.25, -52.25))
    yield 235, ((-16.75, -51.75), (-16.75, -49.25))


def mask(lawn):
    """Keep the terrain heights around each strip for root interpolation."""
    start = (lawn.width - _SIDE) // 2
    data = np.array(lawn.crop((start, start, start + _SIDE, start + _SIDE)))
    density = np.zeros((_SIDE, _SIDE), dtype=float)
    axis = (np.arange(_SIDE) + .5 - _SIDE / 2) / 2
    for strength, points in _edges():
        for (x, z), (u, v) in zip(points, points[1:]):
            rows = (axis >= min(z, v) - 1) & (axis <= max(z, v) + 1)
            cols = (axis >= min(x, u) - 1) & (axis <= max(x, u) + 1)
            row, col = np.ix_(rows, cols)
            dx, dz = axis[col] - x, axis[row] - z
            length = (u - x)**2 + (v - z)**2
            t = np.clip((dx * (u - x) + dz * (v - z)) / length, 0, 1)
            d = np.hypot(dx - t * (u - x), dz - t * (v - z))
            value = strength * np.clip((.63 - d) * 3, 0, 1)
            density[row, col] = np.maximum(density[row, col], value)
    # Extend the flat bank height across the last filter footprint. The
    # channel has no ground samples on the water side of the rim.
    bank = (axis[:, None] < -47) & (axis[:, None] > -56) & (axis < -14)
    data[bank & (axis > -25), 1:3] = divmod(17000, 256)
    density[bank & (axis > -16.5)] = 0
    density[(data[..., 1] == 0) & (data[..., 2] == 0)] = 0
    data[..., 3] = density * (.90 + .10 * data[..., 3] / 186.)
    return Image.fromarray(data)


def build(game, out):
    """Write only the Woods grass map and its pack settings."""
    if (out.exists() or out.is_symlink() or
            out.resolve().is_relative_to(game.resolve())):
        raise ValueError('Choose a new output outside the game')
    dat = zone.resolve_zone_dat(str(game), _ZONE)
    if not dat:
        raise ValueError('Cannot resolve Windurst Woods')
    objects, models, textures, _ = zone.load_zone_dat(dat)
    lawn = city_grass.mask(objects, models, textures, _LAWN)
    image = mask(lawn)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = pathlib.Path(temp) / 'pack'
        folder = pack / 'zones' / str(_ZONE)
        folder.mkdir(parents=True)
        image.save(folder / 'marsh.png')
        cfg = dict(terrain_y=20, short_grass=True,
                   marsh_grass=[f'{_LAWN:016x}'])
        (folder / 'zone.json').write_text(json.dumps(cfg) + '\n', 'utf-8')
        info = dict(name='Windurst Woods tufts', version=1, priority=99)
        (pack / 'pack.json').write_text(json.dumps(info) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
