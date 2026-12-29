"""Bake ground cover and optional Pashhow water from local zone meshes."""

import argparse
import csv
import json
import math
from pathlib import Path
import random

from PIL import Image
from PIL import ImageChops
from PIL import ImageDraw
from PIL import ImageFilter

import pbr_zone_export as zone

_SIZE = 3072
_BED = 25.0
_GROUND = ('or_ft1', 'or_fg1', 'or_da2', 'or_da1')


def profiles(path):
    """Read reviewed terrain materials. Pashhow uses its own bed mask."""
    result = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            zone_id = int(row['zone'])
            origin = float(row['terrain_y'])
            names = row['materials'].split()
            if (zone_id in result or zone_id == 109 or not 1 <= zone_id <= 299
                    or not math.isfinite(origin) or not names):
                raise ValueError(f'Invalid terrain profile for zone {zone_id}')
            result[zone_id] = (origin, names)
    return result


def _raster(pixels, tri, origin, limit_slope=False):
    """Store the highest surface at each texel center, in millimeters."""
    (x, y, z), (a, b, c), (d, e, f) = tri
    a, b, c = a - x, b - y, c - z
    d, e, f = d - x, e - y, f - z
    det = a * f - c * d
    if abs(det) < 1.e-6:
        return
    if limit_slope and ((b * f - c * e)**2 + (a * e - b * d)**2 >
                        .49 * det**2):
        return
    half = _SIZE / 2
    left = max(0, int(half + 2 * (x + min(0, a, d))))
    right = min(_SIZE, int(half + 2 * (x + max(0, a, d))) + 1)
    top = max(0, int(half + 2 * (z + min(0, c, f))))
    bottom = min(_SIZE, int(half + 2 * (z + max(0, c, f))) + 1)
    for row in range(top, bottom):
        dz = (row + .5 - half) / 2 - z
        for col in range(left, right):
            dx = (col + .5 - half) / 2 - x
            u = (dx * f - dz * d) / det
            v = (dz * a - dx * c) / det
            if min(u, v, 1 - u - v) < -1.e-6:
                continue
            height = round((origin - y - b * u - e * v) * 1000)
            if pixels[col, row] < height <= 65535:
                pixels[col, row] = height


def _ground(objects, models, names):
    for obj in objects:
        for sub in models.get(obj['name'], {}).get('subs', []):
            name = sub['tex_key'][1]
            if name not in names:
                continue
            points = [zone.row_xform_pt(obj['world'], v[0])
                      for v in sub['verts']]
            for indices in sub['tris']:
                yield name, [points[i] for i in indices]


def basin(objects, models, grass=False):
    """Keep the level bed. The same materials also cover higher ground."""
    image = Image.new('L', (_SIZE, _SIZE))
    draw = ImageDraw.Draw(image)
    heights = Image.new('I', image.size) if grass else None
    pixels = heights.load() if grass else None
    for name, tri in _ground(objects, models, _GROUND):
        if grass and min(p[1] for p in tri) < _BED - .01:
            _raster(pixels, tri, _BED)
        if (name in ('or_ft1', 'or_fg1') and
                all(abs(y - _BED) < .01 for _, y, _ in tri)):
            draw.polygon([(x * 2 + _SIZE / 2, z * 2 + _SIZE / 2)
                          for x, _, z in tri], fill=255)
    if not image.getbbox():
        raise ValueError('No Pashhow marsh bed found')
    # The mesh has no bathymetry. Estimate depth from the width of the pool.
    edge = image.filter(ImageFilter.GaussianBlur(1.4))
    pool = image.filter(ImageFilter.GaussianBlur(9))
    water = Image.blend(edge, pool, .45)
    if not grass:
        return water
    return _mask(water, heights)


def _mask(water, heights, zone_id=None):
    raw = heights.tobytes('raw', 'I;32S')
    high = Image.frombytes('L', heights.size, raw[1::4])
    low = Image.frombytes('L', heights.size, raw[::4])
    # Avoid placing roots across cliffs and the edges of the height map.
    peak = high.filter(ImageFilter.MaxFilter(3))
    base = high.filter(ImageFilter.MinFilter(3))
    slope = ImageChops.subtract(peak, base)
    cover = ImageChops.multiply(heights.convert('L'),
                                slope.point(lambda n: (6 - n) * 64))
    if zone_id:
        # A missing neighbor would pull a bilinear root off the ground.
        cover = ImageChops.multiply(cover, base.point(lambda n: n * 255))
        rng = random.Random(zone_id)
        side = _SIZE // 8
        noise = Image.frombytes('L', (side, side), rng.randbytes(side * side))
        patch = noise.resize(cover.size, Image.Resampling.BICUBIC)
        cover = ImageChops.multiply(cover, patch.point(lambda n: 112 + .75 * n))
    return Image.merge('RGBA', (water, high, low, cover))


def terrain(objects, models, zone_id, profile):
    """Bake dry ground only on the zone's natural terrain materials."""
    origin, names = profile
    heights = Image.new('I', (_SIZE, _SIZE))
    pixels = heights.load()
    for _, tri in _ground(objects, models, names):
        _raster(pixels, tri, origin, limit_slope=True)
    if not heights.getbbox():
        raise ValueError(f'No terrain found in zone {zone_id}')
    return _mask(Image.new('L', heights.size), heights, zone_id)


def _write_zone(args, zone_id, dry):
    objects, models, textures, _ = zone.load_zone_dat(
        zone.resolve_zone_dat(args.game, zone_id))
    if zone_id == 109:
        mask = basin(objects, models, args.grass)
        config = {'marsh_y': _BED - .06}
        names = _GROUND if args.grass else ()
    else:
        mask = terrain(objects, models, zone_id, dry[zone_id])
        origin, names = dry[zone_id]
        config = {'terrain_y': origin}
    if names:
        hashes = sorted({f'{info[0]:016x}' for key, info in textures.items()
                         if key[1] in names})
        if not hashes:
            raise ValueError(f'No terrain textures found in zone {zone_id}')
        if len(hashes) > 8:
            raise ValueError(f'Zone {zone_id} exceeds eight terrain textures')
        config['marsh_grass'] = hashes
    output = args.out / 'zones' / str(zone_id)
    output.mkdir(parents=True)
    mask.save(output / 'marsh.png')
    (output / 'zone.json').write_text(
        json.dumps(config) + '\n', encoding='utf-8')


def main():
    """Write a standalone zone pack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--grass', action='store_true',
                        help='Add grass to the Pashhow water mask')
    parser.add_argument('--zones', type=int, nargs='+', default=[109],
                        help='Zone IDs (default 109)')
    parser.add_argument('--profiles', type=Path,
                        default=Path(__file__).with_name('terrain.csv'),
                        help='Dry ground materials and height origins')
    args = parser.parse_args()
    dry = profiles(args.profiles) if set(args.zones) != {109} else {}
    missing = set(args.zones) - {109} - dry.keys()
    if missing:
        parser.error(f'Missing terrain profiles for {sorted(missing)}')
    if (args.out / 'pack.json').exists():
        parser.error('Choose a fresh output folder')
    for zone_id in dict.fromkeys(args.zones):
        _write_zone(args, zone_id, dry)
    with (args.out / 'pack.json').open('x', encoding='utf-8') as file:
        json.dump({'name': 'Terrain', 'version': 1, 'priority': 100}, file)


if __name__ == '__main__':
    main()
