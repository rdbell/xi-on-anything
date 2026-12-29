"""Check ceramic charts and the color of reconstructed stone."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import vessels
else:
    vessels = np = pil_image = None


@unittest.skipUnless(vessels, 'Requires NumPy and Pillow')
class VesselsTest(unittest.TestCase):

    def test_maps(self):
        for recipe in (vessels.clay, lambda im: vessels.stone(im, 12)):
            color = (111, 108, 88)
            image = pil_image.new('RGB', (256, 192), color)
            maps = recipe(image)
            repeat = recipe(image)
            for name, result in maps.items():
                self.assertEqual(image.size, result.size)
                self.assertEqual(result.tobytes(), repeat[name].tobytes())
            albedo = np.asarray(maps['albedo'])
            np.testing.assert_allclose(albedo.mean((0, 1)), color, atol=5)
            normal = np.asarray(maps['normal']) / 127.5 - 1
            lengths = np.linalg.norm(normal, axis=2)
            np.testing.assert_allclose(lengths, 1, atol=.008)
            orm = np.asarray(maps['orm'])
            self.assertEqual(orm[:, :, 2].max(), 0)
            self.assertGreater(orm[:, :, 1].std(), 2)

    def test_painted_bands(self):
        image = pil_image.new('RGB', (256, 128), (100, 84, 70))
        image.paste((64, 76, 112), (0, 0, 128, 128))
        rough = np.asarray(vessels.clay(image)['orm'])[:, :, 1]
        self.assertLess(rough[:, :120].mean(), rough[:, 136:].mean() - 40)

    def test_padding(self):
        rng = np.random.default_rng(19)
        source = rng.integers(0, 256, (128, 256, 3), dtype=np.uint8)
        for left, right in ((8, 248), (0, 192), (0, 256)):
            image = pil_image.fromarray(source)
            vessels.stitch(image, left, right, 32, 96)
            pixels = np.asarray(image)
            np.testing.assert_array_equal(source[:32], pixels[:32])
            np.testing.assert_array_equal(source[96:], pixels[96:])
            np.testing.assert_array_equal(source[:, 64:128], pixels[:, 64:128])
            band = pixels[32:96]
            np.testing.assert_array_equal(band[:, left], band[:, right - 1])
            pad = np.arange(8)
            np.testing.assert_array_equal(band[:, left - 1 - pad],
                                          band[:, right - 1 - pad])
            np.testing.assert_array_equal(band[:, (right + pad) % 256],
                                          band[:, left + pad])

    def test_failed_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / 'base'
            out = root / 'pack'
            with self.assertRaises(ValueError):
                vessels.build(base, base / 'nested', None)
            with self.assertRaises(FileNotFoundError):
                vessels.build(base, out, None)
            self.assertFalse(out.exists())
            self.assertFalse(list(root.iterdir()))


if __name__ == '__main__':
    unittest.main()
