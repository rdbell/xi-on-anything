"""Build optional packs for the Bastok Markets fountain from a local DAT.

Run python3 tools/pbr/basin.py --game GAME --out PACK for the water.
Run it again with --base PACK and a new output folder for the stone. Repeat
--base for overlays, highest priority first. The stone pack keeps the
original painted shade under the water. Each pack works on its own.
"""

import argparse
import json
import math
import pathlib
import struct
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import water  # pylint: disable=wrong-import-position

ZONE = 235
_FOLDER = (b't_ba', b'effe', b'funs')
_PLACE, _MODEL = b'fnmz', b'funm'
_PLACE_HASH = 0xe4de557f48ee7659
_MESH_HASH = 0x589843ad8a815aa8
# The game does not tag this tint as water, so it is never lifted.
_ORIGINAL_LEVEL = 1
_VERTEX = struct.Struct('<4f')

_TEXTURE = 0x846a0d5e2242f2c2
# Each mesh lists its strip flags and the red levels painted on it.
STONE = {
    0xcebefd5527eb8c35: (0x2000, 61, 61),
    0xc0cd8c5eecbb17d2: (0, 61, 128),
    0x8a5ecba0a44fd1ce: (0, 51, 128),
    0x1682438c2aaff0d8: (0, 61, 64),
}


def _parts(raw):
    # A second copy of the disc in another folder belongs to other effects.
    expected = {(5, _PLACE), (0x2e, _MODEL)}
    stack = []
    parts = {}
    for kind, tag, data in zone.mdl.walk_dat_chunks(raw):
        if kind == 1:
            stack.append(tag)
        elif kind == 0:
            if not stack:
                raise ValueError('Unexpected end of DAT directory')
            stack.pop()
        elif tuple(stack) == _FOLDER and (kind, tag) in expected:
            if tag in parts:
                raise ValueError(f'Duplicate fountain part {tag!r}')
            parts[tag] = data
    if stack or len(parts) != len(expected):
        raise ValueError('Incomplete fountain effects')
    return parts


def _placement(data):
    if (len(data) != 448 or zone.mdl.fnv1a(data) != _PLACE_HASH or
            data[188:192] != _MODEL):
        raise ValueError('Unknown fountain placement')
    origin = struct.unpack_from('<3f', data, 196)
    rotation = struct.unpack_from('<3f', data, 228)
    scale = struct.unpack_from('<3f', data, 244)
    distances = struct.unpack_from('<2f', data, 388)
    if (not abs(rotation[0] - math.pi / 2) <= .001 or
            rotation[1:] != (0, 0) or
            len(set(scale)) != 1 or not 0 < scale[0] < 10 or
            not 0 < distances[0] < distances[1] < 1000):
        raise ValueError('Unsupported fountain placement')
    return origin, scale[0], distances


def extract(raw):
    """Pack the disc as one XWTR strip in world space."""
    parts = _parts(raw)
    origin, scale, distances = _placement(parts[_PLACE])
    # pylint: disable-next=protected-access
    strip = water._strip(_MODEL, parts[_MODEL], _MESH_HASH)
    vertices = bytearray()
    for (x, y, z), _, color, _ in strip:
        alpha = color >> 24
        if not (abs(x) <= 5.001 and abs(y) <= 5.001 and abs(z) < .001 and
                alpha <= 128):
            raise ValueError('Invalid fountain vertex')
        # The client lays the upright disc flat with a quarter turn about X.
        pos = [o + scale * v for o, v in zip(origin, (x, -z, y))]
        vertices.extend(_VERTEX.pack(*pos, alpha / 255.))
    count = len(vertices) // _VERTEX.size
    header = struct.pack('<4sIII', b'XWTR', 1, ZONE, 1)
    record = struct.pack('<QII2f4sI', _MESH_HASH, 0, count, *distances,
                         _MODEL, _ORIGINAL_LEVEL)
    return header + record + vertices


def _verify_stone(path):
    _, models, textures, _ = zone.load_zone_dat(path)
    found = set()
    for model in models.values():
        for sub in model['subs']:
            key = sub['mesh_hash']
            if key not in STONE:
                continue
            red = [color >> 16 & 255 for _, _, color, _ in sub['verts']]
            texture = textures.get(sub['tex_key'])
            if (not texture or texture[:3] != (_TEXTURE, 512, 256) or
                    (sub['flags'], min(red), max(red)) != STONE[key]):
                raise ValueError(f'Unexpected paint on {key:016x}')
            found.add(key)
    if found != STONE.keys():
        raise ValueError('Missing fountain stone')


def _settings(bases, mesh):
    """Copy the recipe in use. A settings file replaces the one below it."""
    for base in bases:
        for name in (f'{_TEXTURE:016x}-{mesh:016x}', f'{_TEXTURE:016x}'):
            path = base / 'materials' / f'{name}.mat'
            if not path.is_file():
                continue
            lines = path.read_text('utf-8').splitlines()
            if any(line.startswith('painted_shade=') for line in lines):
                raise ValueError(f'Choose a base without the trial, not {base}')
            return '\n'.join([*lines, 'painted_shade=1', ''])
    raise ValueError(f'Missing fountain material for {mesh:016x}')


def _materials(path, bases, pack):
    _verify_stone(path)
    folder = pack / 'materials'
    folder.mkdir(parents=True)
    for mesh in STONE:
        (folder / f'{_TEXTURE:016x}-{mesh:016x}.mat').write_text(
            _settings(bases, mesh), encoding='utf-8')
    return dict(name='Bastok fountain stone', priority=215, version=1,
                materials_dir='materials')


def _water(path, pack):
    folder = pack / 'zones' / str(ZONE)
    folder.mkdir(parents=True)
    (folder / 'water.bin').write_bytes(extract(path.read_bytes()))
    return dict(name='Bastok fountain water', priority=215, version=1,
                zones_dir='zones')


def build(game, out, bases=()):
    """Write the water pack, or the stone pack when given base packs."""
    game = game.resolve()
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    path = zone.resolve_zone_dat(game, ZONE)
    if not path:
        raise ValueError('Cannot resolve Bastok Markets')
    path = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        pack = pathlib.Path(folder) / 'pack'
        info = _materials(path, bases, pack) if bases else _water(path, pack)
        (pack / 'pack.json').write_text(json.dumps(info, indent=2) + '\n',
                                        encoding='utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--base', type=pathlib.Path, action='append',
                        default=[], help='Build the stone from this pack.')
    args = parser.parse_args()
    try:
        build(args.game, args.out, args.base)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
