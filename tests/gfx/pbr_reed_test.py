"""Check the wetland texture generator with a synthetic DXT3 card."""

import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    from pbr import reeds
else:
    reeds = None


def _blocks():
    # A thin stem with a side shoot, two roots, and a detached speck.
    ink = {(64, y) for y in range(6, 56)}
    ink.update((58 + i, 14 + i) for i in range(7))
    for i in range(7):
        ink.update(((64 + i, 56 + i), (64 - i, 56 + i)))
    ink.add((38, 23))
    blocks = bytearray()
    for y in range(0, 64, 4):
        for x in range(0, 128, 4):
            alpha = sum(8 << (4 * i) for i in range(16)
                        if (x + i % 4, y + i // 4) in ink)
            blocks.extend(struct.pack('<QHHI', alpha, 0x03e0, 0, 0))
    return blocks


def _archive(blocks):
    payload = bytearray(69)
    payload[1:17] = b'model   win_k02c'
    struct.pack_into('<ii', payload, 21, 128, 64)
    payload[57:61] = b'3TXD'
    payload.extend(blocks)
    count = (len(payload) + 15) // 16
    header = struct.pack('<4sI8x', b'card', ((count + 1) << 7) | 0x20)
    return header + payload.ljust(count * 16, b'\0')


@unittest.skipUnless(reeds, 'Requires NumPy')
class ReedTest(unittest.TestCase):
    """Check the local source, alpha contours and client pack layout."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.out = folder / 'pack'
        self.game = folder / 'game'
        self.dat = self.game / 'ROM' / '0' / '1.DAT'
        self.dat.parent.mkdir(parents=True)
        (self.game / 'VTABLE.DAT').write_bytes(bytes(338) + b'\1')
        (self.game / 'FTABLE.DAT').write_bytes(bytes(676) + b'\1\0')
        self.blocks = _blocks()
        self.dat.write_bytes(_archive(self.blocks))
        self.upload = reeds.zone.mdl.fnv1a(self.blocks)

    def test_reject_unknown_or_damaged_source(self):
        with self.assertRaisesRegex(ValueError, 'Unrecognized'):
            reeds.build(self.game, self.out)
        self.assertFalse(self.out.exists())
        raw = _archive(self.blocks)
        for bad in (raw[:-1], raw.replace(b'3TXD', b'1TXD'),
                    raw.replace(b'win_k02c', b'win_k04c'),
                    _archive(self.blocks[:-32])):
            self.dat.write_bytes(bad)
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                with mock.patch.object(reeds, 'UPLOAD', self.upload):
                    reeds.source(self.game)

    def test_missing_zone(self):
        self.dat.unlink()
        with self.assertRaisesRegex(ValueError, 'Windurst Waters'):
            reeds.source(self.game)

    def test_output_boundaries(self):
        self.out.mkdir()
        for path in (self.out, self.game / 'nested'):
            with self.subTest(path=path), self.assertRaisesRegex(
                    ValueError, 'new output'):
                reeds.build(self.game, path)

    def test_client_entry(self):
        with mock.patch.object(reeds, 'UPLOAD', self.upload):
            reeds.build(self.game, self.out)
        dds = self.out / f'{self.upload:016x}_128x64.dds'
        self.assertEqual(list(self.out.iterdir()), [dds])
        data = dds.read_bytes()
        self.assertEqual(data[84:88], b'DXT5')
        self.assertEqual(struct.unpack_from('<I', data, 28), (11,))
        expected = 128
        for level in range(11):
            cols = max(1, 256 >> level)
            rows = max(1, 128 >> level)
            expected += 16 * cols * rows
        self.assertEqual(len(data), expected)
        with Image.open(dds) as image:
            self.assertEqual(image.size, (1024, 512))
            alpha = image.getchannel('A')
            self.assertEqual(alpha.getextrema(), (0, 128))
            self.assertGreater(alpha.getpixel((516, 300)), 96)
            self.assertEqual(alpha.getpixel((308, 188)), 0)
            self.assertGreater(alpha.crop((464, 110, 490, 153)).getextrema()[1],
                               80)
            for x in (478, 546):
                tip = alpha.crop((x - 8, 472, x + 8, 490))
                self.assertGreater(tip.getextrema()[1], 64)
            red, green, blue, _ = image.getpixel((516, 300))
            self.assertGreater(green, max(red, blue) + 60)


if __name__ == '__main__':
    unittest.main()
