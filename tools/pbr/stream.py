"""Build an optional Windurst Woods river pack from a local DAT.

Run python3 tools/pbr/stream.py --game GAME --out PACK.
Add PACK to FFXI_PBR_PACKS alongside the regular packs.
The game still draws its own tint and flowing texture.
"""

import argparse
import json
import pathlib
import struct
import tempfile

import water

ZONE = 241
_VERTEX = struct.Struct('<4f')
_LEVEL = 1.5

# Each entry pins the placement tag, client strip and placement data.
SURFACES = {
    b'04wc': (b'col3', 0xfd0dc635cb884a3e, 0x1ef34c38ef7c236d),
    b'07wc': (b'col2', 0xe087d924934f5307, 0x201a99733d4cdd6e),
}
# This reach slopes down from the falls, so it cannot reflect. The level
# river fades out where the two meet.
SLOPE = {b'10wc': (b'col1', 0x6daa98806feb5ee9, 0xb73dc68917ee0c83)}


def _parts(raw):
    stack = []
    parts = {}
    expected = {(0x2e, tag) for tag in SURFACES | SLOPE}
    expected |= {(5, v[0]) for v in (SURFACES | SLOPE).values()}
    for kind, tag, data in water.zone.mdl.walk_dat_chunks(raw):
        if kind == 1:
            stack.append(tag)
        elif kind == 0:
            if not stack:
                raise ValueError('Unexpected end of DAT directory')
            stack.pop()
        elif stack == [b't_wi', b'effe', b'rive'] and (kind, tag) in expected:
            if tag in parts:
                raise ValueError(f'Duplicate river part {tag!r}')
            parts[tag] = data
    if stack or len(parts) != len(expected):
        raise ValueError('Incomplete Windurst Woods river')
    return parts


def _strip(parts, tag, entry):
    """Yield world positions with the game's shoreline alpha."""
    place, mesh_hash, expected = entry
    data = parts[place]
    if water.zone.mdl.fnv1a(data) != expected or data[156:160] != tag:
        raise ValueError(f'Unknown river placement {place!r}')
    origin = struct.unpack_from('<3f', data, 164)
    if (struct.unpack_from('<3f', data, 196) != (0, 0, 0) or
            struct.unpack_from('<3f', data, 212) != (1, 1, 1)):
        raise ValueError(f'Unsupported river placement {place!r}')
    strip = water._strip(  # pylint: disable=protected-access
        tag, parts[tag], mesh_hash)
    for pos, _, color, _ in strip:
        yield tuple(o + v for o, v in zip(origin, pos)), color >> 24


def _key(pos):
    return tuple(round(v, 2) for v in pos)


def extract(raw):
    """Pack XWTR records followed by world-space XYZ and shoreline alpha."""
    parts = _parts(raw)
    joint = {_key(pos) for tag, entry in SLOPE.items()
             for pos, _ in _strip(parts, tag, entry)}
    records = bytearray(struct.pack('<4sIII', b'XWTR', 1, ZONE,
                                    len(SURFACES)))
    vertices = bytearray()
    for tag, entry in SURFACES.items():
        first = len(vertices) // _VERTEX.size
        for pos, alpha in _strip(parts, tag, entry):
            if (not all(abs(v) < 512 for v in pos) or
                    abs(pos[1] - _LEVEL) >= .001 or alpha > 127):
                raise ValueError(f'Invalid river vertex in {tag!r}')
            cover = 0. if _key(pos) in joint else alpha / 255.
            vertices.extend(_VERTEX.pack(*pos, cover))
        count = len(vertices) // _VERTEX.size - first
        # The client does not lift this river. The final flag says so.
        records.extend(struct.pack('<QII2f4sI', entry[1], first, count,
                                   0., 65536., tag, 1))
    return bytes(records + vertices)


def build(game, out):
    """Write a complete pack outside the game without replacing a folder."""
    game, out = game.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    path = water.zone.resolve_zone_dat(game, ZONE)
    if not path:
        raise ValueError(f'Cannot resolve zone {ZONE}')
    surface = extract(pathlib.Path(path).read_bytes())
    pack = dict(name='Windurst Woods river', priority=215, version=1,
                zones_dir='zones')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        result = pathlib.Path(folder) / 'pack'
        target = result / 'zones' / str(ZONE)
        target.mkdir(parents=True)
        (target / 'water.bin').write_bytes(surface)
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
