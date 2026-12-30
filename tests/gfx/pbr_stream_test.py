"""Check the optional river pack with synthetic effect and model records."""

import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'pbr'))
import stream  # pylint: disable=wrong-import-position

_LEVEL = [(0, 1.5, 0, 11), (4, 1.5, 0, 50), (0, 1.5, 4, 11), (4, 1.5, 4, 50)]


def _fnv(data):
    return stream.water.zone.mdl.fnv1a(data)


def _chunk(kind, tag, data=b''):
    size = (len(data) + 15) // 16
    info = ((size + 1) << 7) | kind
    return struct.pack('<4sI8x', tag, info) + data.ljust(size * 16, b'\0')


def _archive(parts, folder=b'rive'):
    start = b''.join(_chunk(1, d) for d in (b't_wi', b'effe', folder))
    return start + b''.join(parts) + _chunk(0, b'end') * 3


def _placement(tag, z, scale=1.):
    data = bytearray(368)
    struct.pack_into('<4s4x3f', data, 156, tag, -20., 0., z)
    struct.pack_into('<3f', data, 212, scale, scale, scale)
    return data


def _model(points):
    data = bytearray(96)
    data[4] = 1
    struct.pack_into('<I', data, 32, 1)
    struct.pack_into('<II', data, 60, 64, 1)
    data.extend(struct.pack('<16xHH', len(points), 0))
    vertices = [struct.pack('<6fI2f', x, y, z, 0, -1, 0, a << 24, 0, 0)
                for x, y, z, a in points]
    data.extend(b''.join(vertices))
    count = len(points)
    data.extend(struct.pack(f'<I{count}H', count, *range(count)))
    header = struct.pack('<II', 5, count - 2)
    return data, _fnv(header + b''.join(vertices))


class StreamTest(unittest.TestCase):
    """Exercise the actual DAT walker, model decoder and pack writer."""

    def setUp(self):
        self.parts = {}
        self.tables = {'SURFACES': {}, 'SLOPE': {}}
        self.add('SURFACES', b'04wc', b'col3', 60., _LEVEL)
        self.add('SURFACES', b'07wc', b'col2', 100., _LEVEL)
        # The slope meets the far edge of 07wc at Z 104.
        self.add('SLOPE', b'10wc', b'col1', 140.,
                 [(0, 1.5, -36, 11), (4, 1.5, -36, 50), (0, .1, 0, 0)])
        profile = mock.patch.multiple(stream, **self.tables)
        profile.start()
        self.addCleanup(profile.stop)

    def add(self, table, tag, place, z, points, scale=1., yaw=0.):
        data = _placement(tag, z, scale)
        struct.pack_into('<f', data, 200, yaw)
        model, key = _model(points)
        self.parts[place] = _chunk(5, place, data)
        self.parts[tag] = _chunk(0x2e, tag, model)
        self.tables[table][tag] = (place, key, _fnv(data))

    def raw(self, *extra):
        return _archive([*self.parts.values(), *extra])

    def test_original_strips_and_faded_joint(self):
        blob = stream.extract(self.raw())
        self.assertEqual(struct.unpack_from('<4sIII', blob),
                         (b'XWTR', 1, 241, 2))
        for i, tag in enumerate((b'04wc', b'07wc')):
            record = struct.unpack_from('<QII2f4sI', blob, 16 + 32 * i)
            key = self.tables['SURFACES'][tag][1]
            self.assertEqual(record, (key, 4 * i, 4, 0., 65536., tag, 1))
        vertices = list(struct.iter_unpack('<4f', blob[80:]))
        self.assertEqual(len(vertices), 8)
        for i, vertex in enumerate(vertices):
            x, y, z, alpha = _LEVEL[i % 4]
            z += 60 if i < 4 else 100
            self.assertEqual(vertex[:3], (x - 20, y, z))
            self.assertAlmostEqual(vertex[3],
                                   0 if z == 104 else alpha / 255.)

    def test_lower_channel_and_rotated_ring(self):
        channel = [(x, 4., z, a) for x, _, z, a in _LEVEL]
        self.add('SURFACES', b'wthc', b'col4', -20, channel)
        ring = [(1, 3.12545, 0, 128), (0, 3.12545, 1, 70),
                (2, 3.12545, 1, 0)]
        inner = [(x, 2.3618, z, a) for x, _, z, a in ring]
        points = ring + [ring[-1], inner[0]] + inner
        angle = math.radians(20)
        self.add('SURFACES', b'rgco', b'rcol', -64, points, yaw=angle)
        blob = stream.extract(self.raw())
        self.assertEqual(struct.unpack_from('<4sIII', blob),
                         (b'XWTR', 1, 241, 4))
        vertices = list(struct.iter_unpack('<4f', blob[144:]))
        self.assertEqual(vertices[8][:3], (-20, 4, -20))
        x, y, z, alpha = vertices[12]
        self.assertAlmostEqual(x, -20 + math.cos(angle), places=5)
        self.assertAlmostEqual(y, 3.12545, places=5)
        self.assertAlmostEqual(z, -64 - math.sin(angle), places=5)
        self.assertAlmostEqual(alpha, 128 / 255.)
        self.assertAlmostEqual(vertices[-1][1], 2.3618, places=5)
        self.add('SURFACES', b'rgco', b'rcol', -64, points)
        with self.assertRaisesRegex(ValueError, 'placement'):
            stream.extract(self.raw())

    def test_other_effects_stay_out(self):
        blob = stream.extract(self.raw())
        others = []
        for tag in (b'04wt', b'07wt', b'10wt', b'wtha', b'ring', b'1tak',
                    b'2col', b'awan', b'ltri'):
            others.append(_chunk(0x2e, tag, _model(_LEVEL)[0]))
        self.assertEqual(stream.extract(self.raw(*others)), blob)
        for tag in (b'10wc', b'04wt', b'07wt'):
            self.assertNotIn(tag, blob)

    def test_incomplete_or_changed_source(self):
        raw = self.raw()
        bad = [_archive(self.parts.values(), b'mizu'), raw[:-1],
               _chunk(0, b'end') + raw, self.raw(self.parts[b'04wc'])]
        bad += [_archive([v for k, v in self.parts.items() if k != tag])
                for tag in self.parts]
        for tag, place in ((b'04wc', b'col3'), (b'10wc', b'col1')):
            moved = dict(self.parts)
            moved[place] = _chunk(5, place, _placement(tag, 61.))
            bent = dict(self.parts)
            bent[tag] = _chunk(0x2e, tag, _model(_LEVEL[:3])[0])
            bad += [_archive(moved.values()), _archive(bent.values())]
        for source in bad:
            with self.assertRaises(ValueError):
                stream.extract(source)

    def test_unsafe_surface(self):
        sloped = [*_LEVEL[:3], (4, 1.4, 4, 50)]
        opaque = [*_LEVEL[:3], (4, 1.5, 4, 128)]
        for points, scale in ((sloped, 1.), (opaque, 1.), (_LEVEL, 2.)):
            self.add('SURFACES', b'04wc', b'col3', 60., points, scale)
            with self.assertRaises(ValueError):
                stream.extract(self.raw())

    def test_pack(self):
        with tempfile.TemporaryDirectory() as root:
            game = pathlib.Path(root) / 'game'
            game.mkdir()
            dat = game / 'zone.dat'
            dat.write_bytes(self.raw())
            out = game.parent / 'pack'
            args = ['stream', '--game', str(game), '--out', str(out)]
            lookup = mock.patch.object(stream.water.zone, 'resolve_zone_dat',
                                       return_value=dat)
            with lookup as resolve, mock.patch.object(sys, 'argv', args):
                stream.main()
                resolve.assert_called_once_with(game.resolve(), 241)
                for path in (out, game / 'pack'):
                    with self.assertRaisesRegex(ValueError, 'new output'):
                        stream.build(game, path)
            files = sorted(p.relative_to(out) for p in out.rglob('*')
                           if p.is_file())
            self.assertEqual(files, [pathlib.Path('pack.json'),
                                     pathlib.Path('zones/241/water.bin')])
            pack = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual((pack['priority'], pack['zones_dir']),
                             (216, 'zones'))
            self.assertEqual((out / files[1]).read_bytes(),
                             stream.extract(dat.read_bytes()))


class PoolTest(unittest.TestCase):
    """Exercise the two strips without any game assets."""

    def setUp(self):
        self.place = bytearray(352)
        struct.pack_into('<4s4x3f', self.place, 172, b'riv2', 420, 24, 260)
        struct.pack_into('<f', self.place, 224, -math.pi / 2)
        struct.pack_into('<3f', self.place, 236, 10, 10, 10)
        struct.pack_into('<2f', self.place, 296, 190, 200)
        water = [(1, 0, 2, 128), (0, 0, 1, 128), (1, 0, 1, 128)]
        bank = [(1, 0, 1, 128), (2, 0, 2, 32), (1, 0, 4.39, 128)]
        self.model, first = _model(water)
        edge, second = _model(bank)
        struct.pack_into('<I', self.model, 64, 2)
        self.model[96:112] = edge[96:112] = b'effect  nami01  '
        struct.pack_into('<H', edge, 114, 0x8000)
        self.model.extend(b'\0\0' + edge[96:])
        self.keys = first, second
        profile = mock.patch.multiple(stream, _POOL_STRIPS=self.keys,
                                      _POOL_PLACE=_fnv(self.place))
        profile.start()
        self.addCleanup(profile.stop)

    def raw(self, folder=b'wate'):
        head = b''.join(_chunk(1, d) for d in (b'f_yu', b'effe', folder))
        return (head + _chunk(5, b'ra10', self.place) +
                _chunk(0x2e, b'riv2', self.model) +
                _chunk(0x2e, b'tak1', self.model) + _chunk(0, b'end') * 3)

    def test_pool_and_soft_bank(self):
        blob = stream.extract_pool(self.raw())
        self.assertEqual(struct.unpack_from('<4sIII', blob),
                         (b'XWTR', 1, 123, 2))
        for i, key in enumerate(self.keys):
            self.assertEqual(struct.unpack_from('<QII2f4sI', blob, 16 + 32 * i),
                             (key, 3 * i, 3, 190, 200, b'riv2', 1))
        vertices = list(struct.iter_unpack('<4f', blob[80:]))
        self.assertEqual(len(vertices), 6)
        self.assertEqual(vertices[0][:3], (400, 24, 270))
        self.assertAlmostEqual(vertices[0][3], 128 / 255.)
        self.assertEqual(vertices[2], vertices[3])
        self.assertEqual(vertices[4][3], 0)
        self.assertEqual(vertices[5][3], 0)

    def test_changed_pool(self):
        with self.assertRaises(ValueError):
            stream.extract_pool(self.raw(b'inla'))
        self.place[180] ^= 1
        with self.assertRaisesRegex(ValueError, 'placement'):
            stream.extract_pool(self.raw())
        self.place[180] ^= 1
        self.model[116] ^= 1
        with self.assertRaisesRegex(ValueError, 'pool'):
            stream.extract_pool(self.raw())


if __name__ == '__main__':
    unittest.main()
