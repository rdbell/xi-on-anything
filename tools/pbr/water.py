"""Build an optional Windurst water pack from a local DAT.

Run python3 tools/pbr/water.py --game GAME --out PACK for Windurst Waters.
Pass --zone 239 and a separate output folder for Windurst Walls.
Add PACK to FFXI_PBR_PACKS alongside the regular zone pack.
"""

import argparse
import json
import pathlib
import struct
import tempfile

import pbr_zone_export as zone

ZONE = 238
NAMES = {238: 'Windurst Waters', 239: 'Windurst Walls'}
_ORIGINAL_LEVEL = 1
_VERTEX = struct.Struct('<4f')

# Match both the original client strip and its effect placement. Other
# zones use the same tags for different meshes and transforms.
SURFACES = {
    b'wt01': (0xdc94dec59766ebbf, 0x86d7c2f1a7503784),
    b'wt02': (0x7446fb48cb8d4054, 0xbcc028a03882d6d7),
    b'wt03': (0x6e42eb72e0fb136c, 0x70734276afdc8391),
    b'wt04': (0x423ef0c85c22153b, 0x2663ad642c2f9ef2),
    b'wt05': (0xe91ebe3ee4375608, 0xe86df45d08f9441e),
    b'wt06': (0x362ce69cfa8c4038, 0x725e254d3f69c1df),
    b'wt07': (0xcc47ef9b68c273db, 0x95358783e2dd21eb),
    b'wt08': (0xf5f363771d4500b3, 0x8a6fc5759e3ad754),
    b'wt09': (0x2ac66d3b50c72b67, 0xec950c1c912a7ba5),
    b'wt10': (0x2bab981c411844da, 0x4389931b53fd7cb8),
}
WALLS = {b'suim': (0x2dee8cc691f340c8, 0xa39ed724b996657c)}
WALLS_CURVE = 0xbdbb2a96a95b9759


def _parts(raw, number, placements):
    folder = b'suim' if number == 239 else b'mizu'
    directory = (b't_wi', b'effe', folder)
    expected = {(5, tag) for tag in placements.values()}
    expected.update((0x2e, tag) for tag in placements)
    if number == 239:
        expected.add((0x19, b'suit'))
    stack = []
    parts = {}
    for kind, tag, data in zone.mdl.walk_dat_chunks(raw):
        if kind == 1:
            stack.append(tag)
        elif kind == 0:
            if not stack:
                raise ValueError('Unexpected end of DAT directory')
            stack.pop()
        elif tuple(stack) == directory and (kind, tag) in expected:
            if tag in parts:
                raise ValueError(f'Duplicate water part {tag!r}')
            parts[tag] = data
    if stack or len(parts) != len(expected):
        raise ValueError(f'Incomplete {NAMES[number]} effects')
    if number == 239 and zone.mdl.fnv1a(parts[b'suit']) != WALLS_CURVE:
        raise ValueError('Unknown Windurst Walls tint curve')
    return parts


def _placement(tag, data, expected):
    walls = tag == b'suim'
    size, curve = (400, b'suit') if walls else (416, b'mztm')
    if (len(data) != size or zone.mdl.fnv1a(data) != expected or
            data[156:160] != tag or data[328:332] != curve):
        raise ValueError(f'Unknown water placement {tag!r}')
    origin = struct.unpack_from('<3f', data, 164)
    rotation = struct.unpack_from('<3f', data, 196)
    scale = struct.unpack_from('<3f', data, 212)
    if rotation != (0, 0, 0) or scale != (10, 10, 10):
        raise ValueError(f'Unsupported water placement {tag!r}')
    # The Walls generator has no distance command. Use the full XWTR range.
    if walls:
        if origin != (0, 0, 0):
            raise ValueError('Unexpected Windurst Walls origin')
        return origin, scale, (0., 65536.)
    distances = struct.unpack_from('<2f', data, 356)
    if not 0 < distances[0] < distances[1] < 1000:
        raise ValueError(f'Unsupported water placement {tag!r}')
    return origin, scale, distances


def _strip(tag, raw, mesh_hash):
    data = zone.decrypt_mmb(raw)
    model = zone.parse_mmb(data)
    if (not model or len(model['subs']) != 1 or data[4] != 1 or
            struct.unpack_from('<I', data, 32)[0] != 1):
        raise ValueError(f'Expected one static water strip for {tag!r}')
    sub = model['subs'][0]
    piece = struct.unpack_from('<I', data, 60)[0] or 64
    if (struct.unpack_from('<I', data, piece)[0] != 1 or sub['flags'] or
            sub['tex_key'] != ('', '') or sub['mesh_hash'] != mesh_hash):
        raise ValueError(f'Unknown water mesh {tag!r}')

    # parse_mmb validates the index range but drops degenerate triangles.
    # Preserve the original strip order to match the client's winding.
    end = piece + 32 + 20 + len(sub['verts']) * sub['stride']
    count = struct.unpack_from('<I', data, end)[0]
    indices = struct.unpack_from(f'<{count}H', data, end + 4)
    return (sub['verts'][i] for i in indices)


def extract(raw, number=ZONE):
    """Pack XWTR records followed by world-space XYZ and shoreline alpha."""
    if number not in NAMES:
        raise ValueError(f'Unsupported water zone {number}')
    walls = number == 239
    surfaces = WALLS if walls else SURFACES
    placements = {t: b'sui1' if walls else t.upper() for t in surfaces}
    parts = _parts(raw, number, placements)
    # The client only lifts tagged water. The Walls tint is untagged.
    flags = _ORIGINAL_LEVEL if walls else 0
    header = struct.pack('<4sIII', b'XWTR', 1, number, len(surfaces))
    records = bytearray(header)
    vertices = bytearray()
    for tag, (mesh_hash, expected) in surfaces.items():
        placement = parts[placements[tag]]
        origin, scale, distances = _placement(tag, placement, expected)
        first = len(vertices) // _VERTEX.size
        level = 2.5 if tag == b'wt09' else 0.
        for pos, _, color, _ in _strip(tag, parts[tag], mesh_hash):
            xyz = [o + s * v for o, s, v in zip(origin, scale, pos)]
            alpha = color >> 24
            valid = alpha in (0, 128) if walls else alpha <= 127
            if (not all(abs(v) < 512 for v in xyz) or
                    abs(xyz[1] - level) >= .001 or not valid):
                raise ValueError(f'Invalid water vertex in {tag!r}')
            vertices.extend(_VERTEX.pack(*xyz, alpha / 255.))
        count = len(vertices) // _VERTEX.size - first
        records.extend(struct.pack('<QII2f4sI', mesh_hash, first, count,
                                   *distances, tag, flags))
    return records + vertices


def build(game, out, number=ZONE):
    """Write a complete pack outside the game without replacing existing art."""
    game, out = game.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    path = zone.resolve_zone_dat(game, number)
    if not path:
        raise ValueError(f'Cannot resolve zone {number}')
    surface = extract(pathlib.Path(path).read_bytes(), number)
    pack = dict(name=f'{NAMES[number]} surfaces', priority=100, version=1,
                zones_dir='zones')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        result = pathlib.Path(folder) / 'pack'
        target = result / pack['zones_dir'] / str(number)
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
