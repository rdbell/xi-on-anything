"""Test the Windurst reed pack against a synthetic sloping channel."""

import hashlib
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'pbr'))
import reed_beds  # pylint: disable=wrong-import-position


def _model(name, texture, points, indices, moving=False):
    data = bytearray(96)
    data[4] = 2 if moving else 1
    struct.pack_into('<16sI', data, 16, name, 1)
    struct.pack_into('<II', data, 60, 64, 1)
    data.extend(struct.pack('<8s8sHH', b'model', texture, len(points), 0))
    fmt = '<3f12x3fI2f' if moving else '<6fI2f'
    for xyz in points:
        data.extend(struct.pack(fmt, *xyz, 0, -1, 0, 0x80808080, 0, 0))
    data.extend(struct.pack(f'<I{len(indices)}H', len(indices), *indices))
    return data


def _archive(texture, floor=2., lift=0.):
    layout = bytearray(32)
    struct.pack_into('<I', layout, 4, 2)
    for name, y in ((b'bed', 0.), (b'_win_k02h', lift)):
        label = bytes(x ^ 0x55 for x in name.ljust(16, b' '))
        layout.extend(struct.pack('<16s9f48x', label, 5, y, 9, 0, 0, 0,
                                  1, 1, 1))
    upper, lower = -3.69674, 1.3471
    plant = _model(b'_win_k02h', b'win_k02c',
                   [(0, upper, 0), (4, upper, 1), (0, lower, 0), (4, lower, 1),
                    (-4, upper, 1), (-4, lower, 1)],
                   (0, 1, 2, 1, 3, 2, 4, 0, 5, 0, 2, 5), True)
    # The bed rises by 0.1 world units per unit of X.
    bed = _model(b'bed', texture,
                 [(-5, floor - .5, -1), (-5, floor - .5, 2),
                  (5, floor + .5, -1), (5, floor + .5, 2)], (0, 1, 2, 3))
    chunks = [(0x1c, b'base', layout), (0x2e, b'leaf', plant),
              (0x2e, b'land', bed), (0x20, b'text', b'\0model   win_k02c')]
    raw = bytearray()
    digest = hashlib.sha256()
    for kind, tag, data in chunks:
        payload = data.ljust((len(data) + 15) // 16 * 16, b'\0')
        info = ((len(payload) // 16 + 1) << 7) | kind
        raw.extend(struct.pack('<4sI8x', tag, info) + payload)
        digest.update(struct.pack('<B4sI', kind, tag, len(payload)))
        digest.update(payload)
    return bytes(raw), (digest.hexdigest(), 1)


class ReedBedsTest(unittest.TestCase):
    """Use the real object table, mesh reader, surface fit and record layout."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = pathlib.Path(tmp.name)
        self.game = folder / 'game'
        self.out = folder / 'pack'
        self.rom = self.game / 'ROM' / '0'
        self.rom.mkdir(parents=True)
        (self.game / 'VTABLE.DAT').write_bytes(bytes(338) + b'\1\1')
        (self.game / 'FTABLE.DAT').write_bytes(bytes(676) + b'\1\0\2\0')
        self.raw, waters = _archive(b't_win00a')
        other, walls = _archive(b't_win00')
        (self.rom / '1.DAT').write_bytes(self.raw)
        (self.rom / '2.DAT').write_bytes(other)
        sources = mock.patch.object(reed_beds, 'SOURCES',
                                    {238: waters, 239: walls})
        sources.start()
        self.addCleanup(sources.stop)

    def test_pack(self):
        reed_beds.build(self.game, self.out)
        pack = json.loads((self.out / 'pack.json').read_text(encoding='utf-8'))
        for zone in (238, 239):
            path = self.out / pack['zones_dir'] / str(zone) / 'reeds.bin'
            blob = path.read_bytes()
            self.assertEqual(len(blob), 76)
            self.assertEqual(struct.unpack_from('<4sIII', blob),
                             (b'XRBD', 1, zone, 1))
            self.assertEqual(struct.unpack_from('<6f', blob, 16),
                             (1., 10., 5., 9., 9., 10.))
            # At each end one texel center clamps to the edge of the card.
            target = (.454, .553, .653, .753, .853, .953, 1.053, 1.153, 1.251)
            for delta, want in zip(struct.unpack_from('<9f', blob, 40), target):
                self.assertAlmostEqual(delta, want, places=5)

    def test_unknown_sources(self):
        for bad in (self.raw[:-1], self.raw.replace(b'win_k02c', b'win_k03c'),
                    self.raw.replace(b't_win00a', b't_win00b')):
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                reed_beds.extract(bad, 238)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            reed_beds.extract(self.raw, 239)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            reed_beds.extract(self.raw, 187)

    def test_unsupported_placements(self):
        cases = (_archive(b't_win00a', lift=.6), _archive(b'wrong'),
                 _archive(b't_win00a', floor=3.8))
        for raw, source in cases:
            with mock.patch.dict(reed_beds.SOURCES, {238: source}):
                with self.assertRaises(ValueError):
                    reed_beds.extract(raw, 238)

    def test_do_not_shorten_roots(self):
        raw, source = _archive(b't_win00a', floor=1.)
        with mock.patch.dict(reed_beds.SOURCES, {238: source}):
            blob = reed_beds.extract(raw, 238)
        deltas = struct.unpack_from('<9f', blob, 40)
        self.assertEqual(deltas[:6], (0.,) * 6)
        self.assertAlmostEqual(deltas[-1], .251)

    def test_highest_submerged_surface(self):
        anchors = [[(-4., 1.), (0., 0.), (4., 1.)]]
        floors = [((-9., y, -1.), (9., y, -1.), (0., y, 6.))
                  for y in (2.5, -2., 1.75, 3.)]
        heights = reed_beds.bed_heights(anchors, floors)
        self.assertEqual(heights, [[1.75] * 128])

    def test_no_partial_pack(self):
        (self.rom / '2.DAT').unlink()
        with self.assertRaisesRegex(ValueError, '239'):
            reed_beds.build(self.game, self.out)
        self.assertFalse(self.out.exists())

    def test_preserve_inputs(self):
        self.out.mkdir()
        for path in (self.out, self.game / 'nested'):
            with self.assertRaisesRegex(ValueError, 'new output'):
                reed_beds.build(self.game, path)


if __name__ == '__main__':
    unittest.main()
