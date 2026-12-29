"""Check paving roughness against small BC7 fixtures without game files."""

import importlib.util
import json
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    from PIL import Image as pil_image
    from pbr import paving
else:
    pil_image = paving = None


def _block(low, high):
    # Set the shared low bits and palette indices to catch unwanted changes.
    word = 0xc0 | (low << 21) | (high << 28) | (3 << 63)
    return (word | (0x12345678 << 80)).to_bytes(16, 'little')


@unittest.skipUnless(paving, 'Requires NumPy and Pillow')
class PavingTest(unittest.TestCase):

    def test_shoulders_and_mips(self):
        normal = pil_image.new('RGB', (8, 4), (128, 128, 255))
        normal.paste((204, 128, 230), (4, 0, 8, 4))
        block = _block(80, 90)
        data = bytearray(148) + block * 5
        paving.roughen(data, normal)
        self.assertEqual(data, bytes(148) + block + _block(120, 120) +
                         _block(100, 105) * 3)

    def test_already_rough(self):
        normal = pil_image.new('RGB', (4, 4), (204, 128, 230))
        original = bytes(148) + _block(127, 121) * 3
        data = bytearray(original)
        paving.roughen(data, normal)
        self.assertEqual(data, original)

    def test_reject_other_modes_in_tail(self):
        normal = pil_image.new('RGB', (4, 4), (128, 128, 255))
        data = bytearray(148) + _block(80, 90) * 2 + bytes(16)
        with self.assertRaisesRegex(ValueError, 'mode 6'):
            paving.roughen(data, normal)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, out = root / 'base', root / 'out'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            for path in (base / 'overlay', base, root):
                with self.assertRaises(ValueError):
                    paving.build(base, path)
            key = '1480bf01110a7df4'
            params = folder / f'{key}.mat'
            params.write_bytes(b'keep_alpha=1\n')
            header = bytearray(148)
            header[:4] = b'DDS '
            struct.pack_into('<5I', header, 4, 124, 0x21007, 4, 4, 0)
            struct.pack_into('<I', header, 28, 3)
            struct.pack_into('<I4s', header, 80, 4, b'DX10')
            struct.pack_into('<5I', header, 128, 98, 3, 0, 1, 0)
            data = header + _block(80, 90) * 3
            for kind in ('albedo', 'normal', 'orm'):
                (folder / f'{key}_{kind}.dds').write_bytes(data)
            with mock.patch.object(paving, '_SIZE', (4, 4)):
                paving.build(base, out)
            info = json.loads((out / 'pack.json').read_text(encoding='utf-8'))
            target = out / info['materials_dir']
            for path in folder.iterdir():
                source = path.read_bytes()
                result = (target / path.name).read_bytes()
                if path.name.endswith('_orm.dds'):
                    self.assertEqual(source, data)
                    self.assertEqual(result, header + _block(120, 120) * 3)
                else:
                    self.assertEqual(source, result)


if __name__ == '__main__':
    unittest.main()
