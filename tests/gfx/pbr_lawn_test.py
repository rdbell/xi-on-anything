"""Check grass masking and mip selection without installed game files."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import lawn
    from pbr import steps
    from pbr import world_check
    import pbr_cook
else:
    np = pil_image = lawn = steps = world_check = pbr_cook = None


@unittest.skipUnless(lawn, 'Requires NumPy and Pillow')
class LawnTest(unittest.TestCase):

    def test_mixed_sheet(self):
        image = pil_image.new('RGBA', (256, 192), (92, 117, 64, 125))
        image.paste((164, 141, 112, 0), (0, 0, 96, 192))
        image.paste((91, 81, 66, 255), (0, 112, 256, 192))
        patch, mask, _ = lawn.surface(image, 11)
        source, out = np.asarray(image), np.asarray(patch)
        np.testing.assert_array_equal(source[mask == 0], out[mask == 0])
        np.testing.assert_array_equal(source[..., 3], out[..., 3])
        self.assertEqual(mask[:, :72].max(), 0)
        self.assertLess(mask[136:].max(), .001)
        self.assertEqual(mask[24:80, 136:228].min(), 1)
        self.assertGreater(out[24:80, 136:228, 1].std(), 9)
        np.testing.assert_allclose(out.mean((0, 1)), source.mean((0, 1)),
                                   atol=2)

    def test_repeatable(self):
        image = pil_image.new('RGB', (192, 256), (109, 125, 82))
        first = lawn.surface(image, 47)[0]
        second = lawn.surface(image, 47)[0]
        self.assertEqual(first.tobytes(), second.tobytes())
        other = lawn.surface(image, 49)[0]
        self.assertNotEqual(first.tobytes(), other.tobytes())

    def test_only_grass_blocks(self):
        size = (128, 64)
        w, h = size
        count = sum((w >> i) * (h >> i) for i in range(4))
        original = bytes([17]) * (148 + count + 96)
        fresh = bytes([42]) * len(original)
        mask = np.zeros((h, w), np.float32)
        mask[:, :64] = 1
        data = lawn.merge(original, fresh, mask, size)
        self.assertEqual(original[:148], data[:148])
        self.assertEqual(original[-96:], data[-96:])
        self.assertEqual(len(original), len(data))
        for row in range(16):
            start = 148 + row * 512
            self.assertEqual(data[start:start + 224], fresh[start:start + 224])
            end = start + 512
            self.assertEqual(data[end - 224:end], original[end - 224:end])

    def test_failed_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, out = root / 'base', root / 'out'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            key = next(iter(lawn.SHEETS))
            (folder / f'{key}.mat').write_text('keep_alpha=0\n',
                                               encoding='utf-8')
            for dest in (out, base, base / 'out'):
                with self.assertRaises(ValueError):
                    lawn.build(base, dest, None)
            self.assertEqual(list(root.iterdir()), [base])

    def test_cooked_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, out = root / 'base', root / 'out'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            key = '900e96f3b0da628c'
            params = 'keep_alpha=1\n'
            (folder / f'{key}.mat').write_text(params, encoding='utf-8')
            cooker = root / 'pbr_cook'
            self.assertTrue(pbr_cook.build_cooker(str(cooker)))
            size = (128, 256)
            for kind, color, skip in (('albedo', (88, 110, 67), 0),
                                      ('normal', (128, 128, 255), 1),
                                      ('orm', (235, 195, 0), 2)):
                image = pil_image.new('RGB', size, color)
                path = folder / f'{key}_{kind}.dds'
                steps.encode(cooker, image, kind, path, skip)
            with mock.patch.object(lawn, 'SHEETS', {key: size}):
                lawn.build(base, out, cooker)
            result = out / 'materials'
            text = (result / f'{key}.mat').read_text(encoding='utf-8')
            self.assertEqual(text, params)
            for kind, fmt, skip in (('albedo', 98, 0), ('normal', 83, 1),
                                    ('orm', 98, 2)):
                path = result / f'{key}_{kind}.dds'
                dims = tuple(n >> skip for n in size)
                world_check.check_map(path, dims, fmt)
                original = (folder / path.name).read_bytes()
                data = path.read_bytes()
                start = 148 + sum((dims[0] >> i) * (dims[1] >> i)
                                  for i in range(4))
                self.assertEqual(original[start:], data[start:])
                self.assertNotEqual(original, data)


if __name__ == '__main__':
    unittest.main()
