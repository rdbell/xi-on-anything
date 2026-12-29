"""Fit the submerged roots of Windurst's animated reeds to local terrain.

Run python3 tools/pbr/reed_beds.py --game GAME --out PACK.
Add PACK to FFXI_PBR_PACKS alongside the optional water pack.
"""

import argparse
import bisect
import hashlib
import json
import math
import pathlib
import struct
import tempfile

import pbr_zone_export as zone

# Check placements, mesh chunks and the reed sheet. Other artwork may vary.
SOURCES = {
    238: (
        'e54aa2a0f84dcd1e5cf714297f18756a29a7da8ad24d31d268dd3344c9829343', 22),
    239: (
        'e39f4d21fcaddbc7e890d2c8ddb5f85ef4920eda8ccd8aaf0e9140c7f46c33d2', 25),
}
_BED = {238: ('t_win00a', 't_win09a'), 239: ('t_win00',)}
_CARD = '_win_k02h'
_BOTTOM = 1.3471
# Four intervals on each side of the center fold, in original texels.
_U = (1., 16.75, 32.5, 48.25, 64., 79.25, 94.5, 109.75, 125.)


def _geometry(raw, number):
    digest = hashlib.sha256()
    meshes = []
    placement = None
    for kind, tag, data in zone.mdl.walk_dat_chunks(raw):
        if kind == 0x1c:
            placement = data
        elif kind == 0x2e:
            meshes.append(data)
        elif kind != 0x20 or data[1:17] != b'model   win_k02c':
            continue
        digest.update(struct.pack('<B4sI', kind, tag, len(data)))
        digest.update(data)
    if placement is None or digest.hexdigest() != SOURCES[number][0]:
        raise ValueError(f'Unknown reed or terrain data for zone {number}')
    objects, _ = zone.parse_mzb(zone.decrypt_mzb(placement))
    models = {}
    for mesh in meshes:
        model = zone.parse_mmb(zone.decrypt_mmb(mesh))
        if model:
            models[model['name']] = model['subs']
    return objects, models


def _anchors(objects, models):
    # The left, center and right bottom vertices share the V=62/64 row.
    vertices = models[_CARD][0]['verts']
    for obj in objects:
        if obj['name'] != _CARD:
            continue
        base = [zone.row_xform_pt(obj['world'], vertices[i][0])
                for i in (5, 2, 3)]
        if all(abs(y - _BOTTOM) < .01 for _, y, _ in base):
            yield [(x, z) for x, _, z in base]


def _columns(anchors):
    """Check terrain under every source column, including between samples."""
    for index, base in enumerate(anchors):
        for column in range(128):
            side = int(column >= 64)
            left, right = _U[4 * side], _U[4 * side + 4]
            t = min(1., max(0., (column + .5 - left) / (right - left)))
            (x, z), (a, b) = base[side:side + 2]
            yield x + t * (a - x), z + t * (b - z), index, column


def _terrain(objects, models, number):
    for obj in objects:
        if obj['name'].startswith('_'):
            continue
        for sub in models.get(obj['name'], ()):
            if (sub['flags'] or not sub['mesh_hash'] or
                    sub['tex_key'][1] not in _BED[number]):
                continue
            coords = [zone.row_xform_pt(obj['world'], vertex[0])
                      for vertex in sub['verts']]
            for a, b, c in sub['tris']:
                yield coords[a], coords[b], coords[c]


def bed_heights(anchors, triangles):
    """Intersect vertical rays with the highest opaque bed. Y points down."""
    heights = [[math.inf] * 128 for _ in anchors]
    columns = sorted(_columns(anchors))
    xs = [point[0] for point in columns]
    for (x, y, z), (a, b, c), (d, e, f) in triangles:
        if max(y, b, e) < -.02 or min(y, b, e) > 4.5:
            continue
        start = bisect.bisect_left(xs, min(x, a, d))
        end = bisect.bisect_right(xs, max(x, a, d))
        low, high = min(z, c, f), max(z, c, f)
        a, b, c = a - x, b - y, c - z
        d, e, f = d - x, e - y, f - z
        det = a * f - c * d
        if abs(det) < 1.e-5:
            continue
        for px, pz, index, column in columns[start:end]:
            if not low <= pz <= high:
                continue
            u = ((px - x) * f - (pz - z) * d) / det
            v = (a * (pz - z) - c * (px - x)) / det
            if min(u, v, 1 - u - v) >= -1.e-5:
                height = y + b * u + e * v
                if -.02 <= height < heights[index][column]:
                    heights[index][column] = height
    return heights


def _extension(heights, u):
    # Put the root tips slightly inside the bed so depth clips the ends.
    i = int(u - .5)
    t = u - .5 - i
    y = heights[i] + t * (heights[i + 1] - heights[i])
    delta = max(0., y + .20 - _BOTTOM)
    if delta > 2.5:
        raise ValueError('Unsupported reed depth')
    return round(delta * 1000) / 1000


def extract(raw, number):
    """Write the three XZ anchors and nine root extensions for each card."""
    if number not in SOURCES:
        raise ValueError(f'Unsupported reed zone {number}')
    objects, models = _geometry(raw, number)
    anchors = list(_anchors(objects, models))
    heights = bed_heights(anchors, _terrain(objects, models, number))
    records = bytearray()
    for base, bed in zip(anchors, heights):
        if not all(map(math.isfinite, bed)):
            continue
        coords = [v for pair in base for v in pair]
        deltas = [_extension(bed, u) for u in _U]
        records.extend(struct.pack('<15f', *coords, *deltas))
    count = SOURCES[number][1]
    if len(records) != count * 60:
        raise ValueError(f'Incomplete reed contacts in zone {number}')
    return struct.pack('<4sIII', b'XRBD', 1, number, count) + records


def build(game, out):
    """Write both zones to a new pack outside the installation."""
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, out = game.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    pack = dict(name='Windurst reeds', priority=100, version=1,
                zones_dir='zones')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        result = pathlib.Path(folder) / 'pack'
        for number in SOURCES:
            path = zone.resolve_zone_dat(game, number)
            if not path:
                raise ValueError(f'Cannot resolve zone {number}')
            blob = extract(pathlib.Path(path).read_bytes(), number)
            target = result / pack['zones_dir'] / str(number)
            target.mkdir(parents=True)
            (target / 'reeds.bin').write_bytes(blob)
        (result / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
