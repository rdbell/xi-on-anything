"""Build a water pack for Windurst Woods or Yuhtunga Jungle.

Run python3 tools/pbr/stream.py --game GAME --out PACK for Windurst Woods.
Pass --zone 123 and a separate output folder for the waterfall pool.
Add PACK to FFXI_PBR_PACKS alongside the regular packs.
The game still draws its own tint and flowing texture.
"""

import argparse
import json
import math
import pathlib
import struct
import tempfile

import water

ZONE = 241
_VERTEX = struct.Struct('<4f')
NAMES = {241: 'Windurst Woods water', 123: 'Yuhtunga waterfall pool'}
_LEVELS = {b'wthc': (4.,), b'rgco': (2.3618, 3.12545)}
_POOL_STRIPS = (0x4b5155f5a83fcddf, 0xdd5fe53a2283655e)
_POOL_PLACE = 0x10226c2c54d4423e

# Each entry pins the placement tag, client strip and placement data.
SURFACES = {
    b'04wc': (b'col3', 0xfd0dc635cb884a3e, 0x1ef34c38ef7c236d),
    b'07wc': (b'col2', 0xe087d924934f5307, 0x201a99733d4cdd6e),
    b'wthc': (b'col4', 0x99f74ab9e889f75a, 0x400376976dd585f1),
    b'rgco': (b'rcol', 0xe4c43bbba8f0aab7, 0xaf173a0d65d29a7f),
}
# This reach slopes down from the falls, so it cannot reflect. The level
# river fades out where the two meet.
SLOPE = {b'10wc': (b'col1', 0x6daa98806feb5ee9, 0xb73dc68917ee0c83)}


def _parts(raw, folder, expected):
    stack = []
    parts = {}
    for kind, tag, data in water.zone.mdl.walk_dat_chunks(raw):
        if kind == 1:
            stack.append(tag)
        elif kind == 0:
            if not stack:
                raise ValueError('Unexpected end of DAT directory')
            stack.pop()
        elif stack == folder and (kind, tag) in expected:
            if tag in parts:
                raise ValueError(f'Duplicate river part {tag!r}')
            parts[tag] = data
    if stack or len(parts) != len(expected):
        raise ValueError('Incomplete river effects')
    return parts


def _strip(parts, tag, entry):
    """Yield world positions with the game's shoreline alpha."""
    place, mesh_hash, expected = entry
    data = parts[place]
    if water.zone.mdl.fnv1a(data) != expected or data[156:160] != tag:
        raise ValueError(f'Unknown river placement {place!r}')
    origin = struct.unpack_from('<3f', data, 164)
    pitch, yaw, roll = struct.unpack_from('<3f', data, 196)
    expected_yaw = math.radians(20) if tag == b'rgco' else 0.
    if (pitch or roll or not abs(yaw - expected_yaw) < .00001 or
            struct.unpack_from('<3f', data, 212) != (1, 1, 1)):
        raise ValueError(f'Unsupported river placement {place!r}')
    strip = water._strip(  # pylint: disable=protected-access
        tag, parts[tag], mesh_hash)
    for pos, _, color, _ in strip:
        yield _place(pos, origin, yaw, 1.), color >> 24


def _place(pos, origin, yaw, scale):
    x, y, z = pos
    c, s = math.cos(yaw), math.sin(yaw)
    rotated = (x * c + z * s, y, z * c - x * s)
    return tuple(o + scale * v for o, v in zip(origin, rotated))


def _key(pos):
    return tuple(round(v, 2) for v in pos)


def extract(raw):
    """Pack XWTR records followed by world-space XYZ and shoreline alpha."""
    expected = {(0x2e, tag) for tag in SURFACES | SLOPE}
    expected |= {(5, v[0]) for v in (SURFACES | SLOPE).values()}
    parts = _parts(raw, [b't_wi', b'effe', b'rive'], expected)
    joint = {_key(pos) for tag, entry in SLOPE.items()
             for pos, _ in _strip(parts, tag, entry)}
    records = bytearray(struct.pack('<4sIII', b'XWTR', 1, ZONE,
                                    len(SURFACES)))
    vertices = bytearray()
    for tag, entry in SURFACES.items():
        first = len(vertices) // _VERTEX.size
        # The ring joins its two flat tiers with degenerate triangles.
        levels = _LEVELS.get(tag, (1.5,))
        limit = 128 if tag == b'rgco' else 127
        for pos, alpha in _strip(parts, tag, entry):
            height = min(abs(pos[1] - h) for h in levels)
            if (not all(abs(v) < 512 for v in pos) or
                    height >= .001 or alpha > limit):
                raise ValueError(f'Invalid river vertex in {tag!r}')
            cover = 0. if _key(pos) in joint else alpha / 255.
            vertices.extend(_VERTEX.pack(*pos, cover))
        count = len(vertices) // _VERTEX.size - first
        # The client does not lift this river. The final flag says so.
        records.extend(struct.pack('<QII2f4sI', entry[1], first, count,
                                   0., 65536., tag, 1))
    return bytes(records + vertices)


def _pool_strips(raw):
    """Keep both the open water and the soft edge in client strip order."""
    data = water.zone.decrypt_mmb(raw)
    model = water.zone.parse_mmb(data)
    if (not model or len(data) < 96 or data[4] != 1 or
            struct.unpack_from('<I', data, 32)[0] != 1 or
            struct.unpack_from('<II', data, 60) != (64, 2) or
            tuple(s['mesh_hash'] for s in model['subs']) != _POOL_STRIPS):
        raise ValueError('Unknown waterfall pool')
    offset = 96
    for sub, flags in zip(model['subs'], (0, 0x8000)):
        if sub['tex_key'] != ('effect', 'nami01') or sub['flags'] != flags:
            raise ValueError('Unknown pool material')
        offset += 20 + len(sub['verts']) * sub['stride']
        count = struct.unpack_from('<I', data, offset)[0]
        indices = struct.unpack_from(f'<{count}H', data, offset + 4)
        yield sub['mesh_hash'], [sub['verts'][i] for i in indices]
        offset = (offset + 4 + 2 * count + 3) & ~3


def extract_pool(raw):
    """Pack the flat pool only. The falls and foam are separate draws."""
    parts = _parts(raw, [b'f_yu', b'effe', b'wate'],
                   {(5, b'ra10'), (0x2e, b'riv2')})
    data = parts[b'ra10']
    if (len(data) != 352 or water.zone.mdl.fnv1a(data) != _POOL_PLACE or
            data[172:176] != b'riv2'):
        raise ValueError('Unknown pool placement')
    origin = struct.unpack_from('<3f', data, 180)
    pitch, yaw, roll = struct.unpack_from('<3f', data, 220)
    scale = struct.unpack_from('<3f', data, 236)
    distances = struct.unpack_from('<2f', data, 296)
    if (pitch or roll or not abs(yaw + math.pi / 2) < .001 or
            scale != (10, 10, 10) or distances != (190, 200)):
        raise ValueError('Unsupported pool placement')
    records = bytearray(struct.pack('<4sIII', b'XWTR', 1, 123, 2))
    vertices = bytearray()
    for key, strip in _pool_strips(parts[b'riv2']):
        first = len(vertices) // _VERTEX.size
        records.extend(struct.pack('<QII2f4sI', key, first, len(strip),
                                   *distances, b'riv2', 1))
        for pos, _, color, _ in strip:
            xyz = _place(pos, origin, yaw, scale[0])
            alpha = color >> 24
            if (not all(abs(v) < 512 for v in xyz) or
                    abs(xyz[1] - 24) >= .001 or not 32 <= alpha <= 128):
                raise ValueError('Invalid pool vertex')
            # The banks end at alpha 32. The outlet joins riv7 at Z 4.26.
            cover = 0. if alpha == 32 or pos[2] >= 4.26 else alpha / 255.
            vertices.extend(_VERTEX.pack(*xyz, cover))
    return bytes(records + vertices)


def build(game, out, number=ZONE):
    """Write a complete pack outside the game without replacing a folder."""
    if number not in NAMES:
        raise ValueError(f'Unsupported water zone {number}')
    game = game.resolve()
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    path = water.zone.resolve_zone_dat(game, number)
    if not path:
        raise ValueError(f'Cannot resolve zone {number}')
    raw = pathlib.Path(path).read_bytes()
    surface = extract(raw) if number == ZONE else extract_pool(raw)
    pack = dict(name=NAMES[number], priority=216, version=1,
                zones_dir='zones')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        result = pathlib.Path(folder) / 'pack'
        target = result / 'zones' / str(number)
        target.mkdir(parents=True)
        (target / 'water.bin').write_bytes(surface)
        (result / 'pack.json').write_text(json.dumps(pack, indent=2) + '\n',
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--zone', type=int, choices=NAMES, default=ZONE)
    args = parser.parse_args()
    try:
        build(args.game, args.out, args.zone)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
