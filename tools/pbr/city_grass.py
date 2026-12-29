"""Place short grass on the painted lawns of Windurst Walls and Waters.

Run python3 tools/pbr/city_grass.py --game GAME --out PACK.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

_LAWNS = {238: 0x4fa59474c8e28e3f, 239: 0xd6e60d9d5e08a6ba}
_ORIGIN = 20
_SIDE = 1536
_PACK = dict(name='Windurst lawns', priority=98, version=1)


def coverage(image):
    """Find grass on terrain sheets that also carry paths and exposed soil."""
    rgb = image.convert('RGB').filter(ImageFilter.GaussianBlur(4))
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.float32), 2, 0)
    green = np.minimum((g - r - 2) / 8, (g - b - 12) / 12)
    return np.clip(green, 0, 1)


def _paint(heights, density, tri, uv, lawn):
    """Sample the original UVs at the grass renderer's half-metre cells."""
    x, y, z = tri[0]
    (a, b, c), (d, e, f) = tri[1:] - tri[0]
    det = a * f - c * d
    if (abs(det) < 1.e-6 or
            (b * f - c * e)**2 + (a * e - b * d)**2 > .20 * det**2):
        return
    half = len(heights) // 2
    left = max(0, int(half + 2 * (x + min(0, a, d))))
    right = min(len(heights), int(half + 2 * (x + max(0, a, d))) + 1)
    top = max(0, int(half + 2 * (z + min(0, c, f))))
    bottom = min(len(heights), int(half + 2 * (z + max(0, c, f))) + 1)
    if right <= left or bottom <= top:
        return
    dx = (np.arange(left, right) + .5 - half) / 2 - x
    dz = (np.arange(top, bottom)[:, None] + .5 - half) / 2 - z
    u = (dx * f - dz * d) / det
    v = (dz * a - dx * c) / det
    rise = np.rint((_ORIGIN - y - b * u - e * v) * 1000)
    target = heights[top:bottom, left:right]
    inside = (u >= -1.e-6) & (v >= -1.e-6) & (u + v <= 1.000001)
    keep = inside & (rise > target) & (rise <= 65535)
    if not np.any(keep):
        return
    target[keep] = rise[keep]
    texels = uv[0] + u[keep, None] * (uv[1] - uv[0])
    texels += v[keep, None] * (uv[2] - uv[0])
    col, row = np.floor(texels * lawn.shape[::-1]).astype(int).T
    col %= lawn.shape[1]
    row %= lawn.shape[0]
    density[top:bottom, left:right][keep] = lawn[row, col]


def _clear_props(objects, density, heights):
    for obj in objects:
        if not obj['name'].startswith(('wi_k_tubo', 'wi_k_kago', 'wi_k_hako',
                                       'wi_k_dai', 'wi_k_tana')):
            continue
        x, y, z = obj['pos']
        cx, cz = int(x * 2 + _SIDE / 2), int(z * 2 + _SIDE / 2)
        radius = 3 if obj['name'].startswith(('wi_k_dai', 'wi_k_tana')) else 2
        area = np.s_[max(0, cz - radius):max(0, cz + radius + 1),
                     max(0, cx - radius):max(0, cx + radius + 1)]
        density[area][abs(heights[area] - (_ORIGIN - y) * 1000) < 900] = 0


def mask(objects, models, textures, texture):
    """Reject cliffs and invalid neighbors before sampling the height field."""
    heights = np.zeros((_SIDE, _SIDE), dtype=np.int32)
    density = np.zeros_like(heights, dtype=np.float32)
    sheets = {k: coverage(Image.frombytes('RGBA', (w, h), rgba))
              for k, (tag, w, h, rgba) in textures.items() if tag == texture}
    for obj in objects:
        for sub in models.get(obj['name'], {}).get('subs', []):
            lawn = sheets.get(sub['tex_key'])
            if lawn is None or sub['flags']:
                continue
            pos = np.array([zone.row_xform_pt(obj['world'], v[0])
                            for v in sub['verts']])
            uv = np.array([v[3] for v in sub['verts']])
            for indices in sub['tris']:
                idx = list(indices)
                _paint(heights, density, pos[idx], uv[idx], lawn)
    _clear_props(objects, density, heights)
    high = Image.fromarray(np.uint8(heights >> 8))
    low = Image.fromarray(np.uint8(heights & 255))
    # Reject discontinuities before the shader interpolates root heights.
    # The steepest allowed half-metre step rises 224 mm (317 diagonally).
    padded = np.pad(heights, 1)
    for i in range(3):
        for j in range(3):
            neighbor = padded[i:i + _SIDE, j:j + _SIDE]
            limit = 317 if i != 1 and j != 1 else 224
            density[(neighbor == 0) | (abs(heights - neighbor) > limit)] = 0
    if not np.any(density > .8):
        raise ValueError('No lawn samples found')
    grass = Image.fromarray(np.uint8(density * 186))
    return Image.merge('RGBA', (Image.new('L', high.size), high, low, grass))


def build(game, out):
    """Keep optional grass masks outside the local game directory."""
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new output outside the game')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        for number, texture in _LAWNS.items():
            path = zone.resolve_zone_dat(game, number)
            if not path:
                raise ValueError(f'Missing zone {number}')
            objects, models, textures, _ = zone.load_zone_dat(path)
            image = mask(objects, models, textures, texture)
            folder = pack / 'zones' / str(number)
            folder.mkdir(parents=True)
            image.save(folder / 'marsh.png')
            cfg = dict(terrain_y=_ORIGIN, short_grass=True,
                       marsh_grass=[f'{texture:016x}'])
            (folder / 'zone.json').write_text(json.dumps(cfg), encoding='utf-8')
        (pack / 'pack.json').write_text(json.dumps(_PACK), encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
