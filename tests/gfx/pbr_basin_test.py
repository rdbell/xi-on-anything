"""Check the Bastok fountain packs with synthetic effects and models."""

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import basin  # pylint: disable=wrong-import-position

_INDICES = (0, 1, 2, 1, 2, 0)
_CORNERS = [(-5, 0, 0, 0), (5, 0, 0, 67), (0, 5, 0, 128)]


def _chunk(kind, tag, data=b''):
    size = (len(data) + 15) // 16
    info = ((size + 1) << 7) | kind
    return struct.pack('<4sI8x', tag, info) + data.ljust(size * 16, b'\0')


def _archive(parts, folder=b'funs', extra=b''):
    start = b''.join(_chunk(1, d) for d in (b't_ba', b'effe'))
    inner = _chunk(1, folder) + b''.join(parts) + _chunk(0, b'end')
    return start + extra + inner + _chunk(0, b'end') * 2


def _placement(angle=1.5707, scale=2.):
    data = bytearray(448)
    data[188:192] = b'funm'
    struct.pack_into('<3f', data, 196, 10., -4., 6.)
    struct.pack_into('<3f', data, 228, angle, 0., 0.)
    struct.pack_into('<3f', data, 244, scale, scale, scale)
    struct.pack_into('<2f', data, 388, 70., 90.)
    return bytes(data)


def _model(corners):
    data = bytearray(96)
    data[4] = 1
    struct.pack_into('<I', data, 32, 1)
    struct.pack_into('<II', data, 60, 64, 1)
    data.extend(struct.pack('<16xHH', 3, 0))
    vertices = [struct.pack('<6fI2f', x, y, z, 0, 0, 1, a << 24, 0, 0)
                for x, y, z, a in corners]
    data.extend(b''.join(vertices))
    data.extend(struct.pack('<I6H', len(_INDICES), *_INDICES))
    strip = b''.join(vertices[i] for i in _INDICES)
    header = struct.pack('<II', 5, len(_INDICES) - 2)
    return bytes(data), basin.zone.mdl.fnv1a(header + strip)


class BasinWaterTest(unittest.TestCase):
    """Accept only the reviewed disc and its placement."""

    def _source(self, place=None, corners=None):
        place = place or _placement()
        model, key = _model(corners or _CORNERS)
        patch = mock.patch.multiple(
            basin, _PLACE_HASH=basin.zone.mdl.fnv1a(place), _MESH_HASH=key)
        patch.start()
        self.addCleanup(patch.stop)
        return [_chunk(5, b'fnmz', place), _chunk(0x2e, b'funm', model)], key

    def test_disc_lies_flat_at_the_original_level(self):
        parts, key = self._source()
        # The game keeps a second copy of the disc for another effect.
        other = _chunk(1, b'seaa') + b''.join(parts) + _chunk(0, b'end')
        blob = basin.extract(_archive(parts, extra=other))
        self.assertEqual(struct.unpack_from('<4sIII', blob),
                         (b'XWTR', 1, 235, 1))
        self.assertEqual(struct.unpack_from('<QII2f4sI', blob, 16),
                         (key, 0, 6, 70., 90., b'funm', 1))
        points = [(0, -4, 6, 0), (20, -4, 6, 67), (10, -4, 16, 128)]
        vertices = list(struct.iter_unpack('<4f', blob[48:]))
        self.assertEqual(len(vertices), len(_INDICES))
        for pos, index in zip(vertices, _INDICES):
            self.assertEqual(pos[:3], points[index][:3])
            self.assertAlmostEqual(pos[3], points[index][3] / 255.)

    def test_reject_incomplete_or_moved_parts(self):
        parts, _ = self._source()
        raw = _archive(parts)
        for bad in (_archive(parts[:1]), _archive(parts[1:]),
                    _archive(parts * 2), _archive(parts, b'seaa'),
                    raw[:-16], _chunk(0, b'end') + raw,
                    raw.replace(b't_ba', b't_wi')):
            with self.assertRaises(ValueError):
                basin.extract(bad)

    def test_reject_unreviewed_bytes(self):
        parts, _ = self._source()
        edited = _placement(scale=2.5)
        model, _ = _model([*_CORNERS[:2], (0, 5, 0, 127)])
        for bad in ([_chunk(5, b'fnmz', edited), parts[1]],
                    [parts[0], _chunk(0x2e, b'funm', model)]):
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                basin.extract(_archive(bad))

    def test_reject_unsupported_shapes(self):
        for place, corners in ((_placement(angle=1.5), None),
                               (_placement(angle=math.nan), None),
                               (_placement(scale=20.), None),
                               (None, [(0, 0, .1, 0), *_CORNERS[1:]]),
                               (None, [(0, 0, 0, 200), *_CORNERS[1:]])):
            with self.subTest(place=bool(place), corners=corners):
                parts, _ = self._source(place, corners)
                with self.assertRaises(ValueError):
                    basin.extract(_archive(parts))


class BasinPackTest(unittest.TestCase):
    """Keep the two packs separate and preserve the inputs."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.game = self.root / 'game'
        self.game.mkdir()
        self.out = self.root / 'pack'
        dat = self.game / 'zone.dat'
        dat.write_bytes(b'dat')
        self.stones = [
            dict(mesh_hash=key, flags=flags, tex_key='stone',
                 verts=[((), (), 0x80000000 | red << 16, ())
                        for red in (low, high)])
            for key, (flags, low, high) in basin.STONE.items()]
        self.textures = {'stone': (0x846a0d5e2242f2c2, 512, 256, b'')}
        models = {'fountain': {'subs': self.stones}}
        patch = mock.patch.multiple(
            basin.zone, resolve_zone_dat=mock.Mock(return_value=dat),
            load_zone_dat=mock.Mock(
                return_value=([], models, self.textures, [])))
        patch.start()
        self.addCleanup(patch.stop)
        self.bases = []
        for name, text in (('exact', 'normal_scale=0.5\n'),
                           ('shared', 'normal_scale=0.7\nwet_zone=0.65\n')):
            folder = self.root / name / 'materials'
            folder.mkdir(parents=True)
            stem = '846a0d5e2242f2c2'
            if name == 'exact':
                stem += '-8a5ecba0a44fd1ce'
            (folder / f'{stem}.mat').write_text(text, encoding='utf-8')
            self.bases.append(self.root / name)

    def test_water_pack_has_no_materials(self):
        with mock.patch.object(basin, 'extract', return_value=b'XWTR'):
            basin.build(self.game, self.out)
        files = {str(p.relative_to(self.out)) for p in self.out.rglob('*')
                 if p.is_file()}
        self.assertEqual(files, {'pack.json', 'zones/235/water.bin'})

    def test_stone_keeps_the_recipe_in_use(self):
        basin.build(self.game, self.out, self.bases)
        info = json.loads((self.out / 'pack.json').read_text('utf-8'))
        self.assertEqual(info['priority'], 215)
        folder = self.out / info['materials_dir']
        self.assertFalse((self.out / 'zones').exists())
        self.assertEqual({p.name for p in folder.iterdir()},
                         {f'846a0d5e2242f2c2-{key:016x}.mat'
                          for key in basin.STONE})
        for path in folder.iterdir():
            lines = path.read_text('utf-8').splitlines()
            expected = (['normal_scale=0.5'] if '8a5ecba0a44fd1ce' in path.name
                        else ['normal_scale=0.7', 'wet_zone=0.65'])
            self.assertEqual(lines, [*expected, 'painted_shade=1'])
        with self.assertRaisesRegex(ValueError, 'without the trial'):
            basin.build(self.game, self.root / 'again', [self.out])

    def test_reject_other_stone(self):
        for change in (dict(flags=1), dict(tex_key='other'),
                       dict(mesh_hash=7),
                       dict(verts=[((), (), 0x80808080, ())])):
            with self.subTest(change=change), mock.patch.dict(
                    self.stones[0], change):
                with self.assertRaises(ValueError):
                    basin.build(self.game, self.out, self.bases)
                self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, 'Missing fountain material'):
            basin.build(self.game, self.out, self.bases[:1])
        self.assertFalse(self.out.exists())

    def test_protect_inputs(self):
        self.out.mkdir()
        for out in (self.out, self.game / 'new'):
            with self.assertRaisesRegex(ValueError, 'new output'):
                basin.build(self.game, out)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
