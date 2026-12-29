"""Check the optional water pack with synthetic effect and model records."""

import json
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'pbr'))
import water  # pylint: disable=wrong-import-position

_INDICES = (2, 0, 1, 1, 2, 0)


def _chunk(kind, tag, data=b''):
    size = (len(data) + 15) // 16
    info = ((size + 1) << 7) | kind
    return struct.pack('<4sI8x', tag, info) + data.ljust(size * 16, b'\0')


def _archive(parts, folder=b'mizu'):
    start = b''.join(_chunk(1, d) for d in (b't_wi', b'effe', folder))
    return start + b''.join(parts) + _chunk(0, b'end') * 3


def _placement(tag, level):
    data = bytearray(416)
    struct.pack_into('<4s4x3f', data, 156, tag, 2., level, -3.)
    struct.pack_into('<3f', data, 212, 10., 10., 10.)
    struct.pack_into('<4s', data, 328, b'mztm')
    struct.pack_into('<2f', data, 356, 120., 150.)
    return data


def _model(alpha=127, height=0., inner=50):
    data = bytearray(96)
    data[4] = 1
    struct.pack_into('<I', data, 32, 1)
    struct.pack_into('<II', data, 60, 64, 1)
    data.extend(struct.pack('<16xHH', 3, 0))
    vertices = [struct.pack('<6fI2f', x, y, z, 0, -1, 0, a << 24, 0, 0)
                for x, y, z, a in [(0, 0, 0, 0), (1, height, 0, inner),
                                   (0, 0, 1, alpha)]]
    data.extend(b''.join(vertices))
    data.extend(struct.pack('<I6H', len(_INDICES), *_INDICES))
    strip = b''.join(vertices[i] for i in _INDICES)
    header = struct.pack('<II', 5, len(_INDICES) - 2)
    return data, water.zone.mdl.fnv1a(header + strip)


class WaterTest(unittest.TestCase):
    """Exercise the actual DAT walker, model decoder and pack writer."""

    def setUp(self):
        self.parts = []
        self.surfaces = {}
        for tag, level, alpha in [(b'wt01', 0., 127), (b'wt09', 2.5, 100)]:
            place = _placement(tag, level)
            model, key = _model(alpha)
            self.parts.extend([_chunk(5, tag.upper(), place),
                               _chunk(0x2e, tag, model)])
            self.surfaces[tag] = (key, water.zone.mdl.fnv1a(place))
        profile = mock.patch.object(water, 'SURFACES', self.surfaces)
        profile.start()
        self.addCleanup(profile.stop)

    def test_strip_order_placement_and_alpha(self):
        raw = self.parts[0] + _archive(reversed(self.parts))
        blob = water.extract(raw)
        self.assertEqual(len(blob), 16 + 64 + 12 * 16)
        self.assertEqual(struct.unpack_from('<4sIII', blob),
                         (b'XWTR', 1, 238, 2))
        for i, tag in enumerate((b'wt01', b'wt09')):
            key = self.surfaces[tag][0]
            record = struct.unpack_from('<QII2f4sI', blob, 16 + i * 32)
            self.assertEqual(record, (key, i * 6, 6, 120., 150., tag, 0))
            y = i * 2.5
            alpha = 127 if tag == b'wt01' else 100
            points = [(2, y, -3, 0), (12, y, -3, 50), (2, y, 7, alpha)]
            for j, index in enumerate(_INDICES):
                offset = 80 + 16 * (6 * i + j)
                pos = struct.unpack_from('<4f', blob, offset)
                self.assertEqual(pos[:3], points[index][:3])
                self.assertAlmostEqual(pos[3], points[index][3] / 255.)

    def test_incomplete_or_duplicate(self):
        raw = _archive(self.parts)
        for bad in (_archive(self.parts[:-1]), _archive(self.parts * 2),
                    raw.replace(b'mizu', b'pond'), raw[:-1],
                    raw.replace(b'WT01', b'WT02'), _chunk(0, b'end') + raw):
            with self.assertRaises(ValueError):
                water.extract(bad)

    def test_unreviewed_sources(self):
        for index, part in [(0, _chunk(5, b'WT01', _placement(b'wt01', 1.))),
                            (1, _chunk(0x2e, b'wt01', _model(100)[0])),
                            (1, _chunk(0x2e, b'wt01', bytes(64)))]:
            parts = self.parts.copy()
            parts[index] = part
            with self.assertRaises(ValueError):
                water.extract(_archive(parts))

    def test_bad_transform_or_distances(self):
        for offset, value in [(196, 1.), (212, 2.), (356, 160.),
                              (360, float('inf'))]:
            place = _placement(b'wt01', 0.)
            struct.pack_into('<f', place, offset, value)
            key = self.surfaces[b'wt01'][0]
            self.surfaces[b'wt01'] = (key, water.zone.mdl.fnv1a(place))
            self.parts[0] = _chunk(5, b'WT01', place)
            with self.assertRaisesRegex(ValueError, 'Unsupported water'):
                water.extract(_archive(self.parts))

    def test_bad_coverage_or_position(self):
        for model, key in (_model(128), _model(height=.25),
                           _model(height=float('nan'))):
            self.surfaces[b'wt01'] = (key, self.surfaces[b'wt01'][1])
            self.parts[1] = _chunk(0x2e, b'wt01', model)
            with self.assertRaisesRegex(ValueError, 'Invalid water vertex'):
                water.extract(_archive(self.parts))

    def test_pack(self):
        with tempfile.TemporaryDirectory() as root:
            game = pathlib.Path(root) / 'game'
            out = game.parent / 'result'
            with self.assertRaisesRegex(ValueError, 'Cannot resolve'):
                water.build(game, out)
            dat = game / 'ROM' / '0' / '1.DAT'
            dat.parent.mkdir(parents=True)
            fid = water.zone.zone_fid(238)
            (game / 'VTABLE.DAT').write_bytes(bytes(fid) + b'\1')
            (game / 'FTABLE.DAT').write_bytes(bytes(fid * 2) + b'\1\0')
            dat.write_bytes(_archive(self.parts[:-1]))
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                water.build(game, out)
            self.assertFalse(out.exists())
            dat.write_bytes(_archive(self.parts))
            water.build(game, out)
            manifest = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual(manifest['zones_dir'], 'zones')
            folder = out / 'zones' / '238'
            self.assertEqual(list(folder.iterdir()), [folder / 'water.bin'])
            self.assertEqual((folder / 'water.bin').read_bytes(),
                             water.extract(dat.read_bytes()))
            for path in (out, game / 'pack'):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    water.build(game, path)


class WallsTest(unittest.TestCase):
    """The Walls use a single unlifted strip with a separate placement tag."""

    def setUp(self):
        self.place = bytearray(400)
        self.place[156:160] = b'suim'
        struct.pack_into('<3f', self.place, 212, 10., 10., 10.)
        self.place[328:332] = b'suit'
        model, self.key = _model(128, inner=128)
        curve = struct.pack('<8f', 0., 0., .3, 1., .7, 1., 1., 0.)
        self.parts = [_chunk(5, b'sui1', self.place),
                      _chunk(0x2e, b'suim', model),
                      _chunk(0x19, b'suit', curve)]
        fingerprint = water.zone.mdl.fnv1a
        self.entry = {b'suim': (self.key, fingerprint(self.place))}
        profile = mock.patch.multiple(water, WALLS=self.entry,
                                      WALLS_CURVE=fingerprint(curve))
        profile.start()
        self.addCleanup(profile.stop)

    def test_cli_original_level(self):
        with tempfile.TemporaryDirectory() as root:
            game = pathlib.Path(root) / 'game'
            game.mkdir()
            path = game / 'walls.dat'
            path.write_bytes(_archive(self.parts, b'suim'))
            out = game.parent / 'pack'
            args = ['water', '--game', str(game), '--out', str(out),
                    '--zone', '239']
            lookup = mock.patch.object(water.zone, 'resolve_zone_dat',
                                       return_value=path)
            with mock.patch.object(sys, 'argv', args), lookup as resolve:
                water.main()
                resolve.assert_called_once_with(game.resolve(), 239)
            manifest = json.loads((out / 'pack.json').read_bytes())
            self.assertIn('Windurst Walls', manifest['name'])
            self.assertFalse((out / 'zones' / '238').exists())
            blob = (out / 'zones' / '239' / 'water.bin').read_bytes()
        self.assertEqual(struct.unpack_from('<4sIII', blob),
                         (b'XWTR', 1, 239, 1))
        self.assertEqual(struct.unpack_from('<QII2f4sI', blob, 16),
                         (self.key, 0, 6, 0., 65536., b'suim', 1))
        points = [(0, 0, 0), (10, 0, 0), (0, 0, 10)]
        vertices = list(struct.iter_unpack('<4f', blob[48:]))
        self.assertEqual(len(vertices), len(_INDICES))
        for pos, index in zip(vertices, _INDICES):
            self.assertEqual(pos[:3], points[index])
            self.assertAlmostEqual(pos[3], 128 / 255. if index else 0.)

    def test_wrong_zone_or_source(self):
        raw = _archive(self.parts, b'suim')
        bad_curve = _chunk(0x19, b'suit', bytes(32))
        for number in (94, 238, 240, 296):
            with self.assertRaises(ValueError):
                water.extract(raw, number)
        invalid = [
            _archive(self.parts),
            _archive(self.parts[:-1], b'suim'),
            _archive([*self.parts[:2], bad_curve], b'suim'),
            raw.replace(b'sui1', b'SUIM'),
            raw.replace(b't_wi', b'd_ct'),
            raw.replace(b'suit', b'mztm'),
            raw[:-1],
        ]
        for bad in invalid:
            with self.assertRaises(ValueError):
                water.extract(bad, 239)

    def test_unknown_height_or_alpha(self):
        place_hash = self.entry[b'suim'][1]
        struct.pack_into('<f', self.place, 168, 1.)
        self.entry[b'suim'] = (self.key, water.zone.mdl.fnv1a(self.place))
        bad = [_chunk(5, b'sui1', self.place), *self.parts[1:]]
        with self.assertRaisesRegex(ValueError, 'origin'):
            water.extract(_archive(bad, b'suim'), 239)
        model, key = _model(127, inner=128)
        self.entry[b'suim'] = (key, place_hash)
        self.parts[1] = _chunk(0x2e, b'suim', model)
        with self.assertRaisesRegex(ValueError, 'Invalid water vertex'):
            water.extract(_archive(self.parts, b'suim'), 239)


if __name__ == '__main__':
    unittest.main()
