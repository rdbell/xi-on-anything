"""Check the two moving Ru'Lude trees and their shared cutout."""

import importlib.util
import io
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import jeuno_trees as trees
else:
    np = pil_image = trees = None

_SHEET = ('model', 'ju_w05c')
_KEY = 0xdabd017d6f7913db


def _models():
    models = {}
    for name, nv, nt in (('_ju_w06_h', 422, 278), ('_ju_w07_h', 243, 152)):
        sub = dict(tex_key=_SHEET, stride=48, mesh_hash=0, flags=0x2000,
                   verts=range(nv), tris=range(nt))
        models[name] = dict(subs=[sub])
    return models


def _sheet():
    pixels = np.empty((256, 256, 4), np.uint8)
    pixels[..., :3] = [77, 72, 63]
    pixels[128:, :, :3] = [65, 84, 49]
    y, x = np.indices((256, 256))
    pixels[..., 3] = np.where((x + y) % 2, 119, 136)
    pixels[(y >= 128) & (x < 224) & ((x + 3 * y) % 7 < 3)] = 0
    return pixels


def _levels(data):
    """Give Pillow one BC3 mip at a time to check the encoded alpha."""
    header = bytearray(data[:128])
    width, = struct.unpack_from('<I', header, 16)
    count, = struct.unpack_from('<I', header, 28)
    struct.pack_into('<I', header, 28, 1)
    start = 128
    for _ in range(count):
        size = width**2
        struct.pack_into('<III', header, 12, width, width, size)
        encoded = io.BytesIO(header + data[start:start + size])
        with pil_image.open(encoded) as mip:
            yield np.asarray(mip.getchannel('A'))
        width //= 2
        start += size


@unittest.skipUnless(trees, 'Requires NumPy and Pillow')
class JeunoTreesTest(unittest.TestCase):
    """Check the animated tree sheet before and after compression."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = pathlib.Path(work.name) / '243'
        self.folder.mkdir()
        self.pixels = _sheet()
        self.sheet = (_KEY, 256, 256, self.pixels.tobytes())

    def test_only_tree_panels_change(self):
        raw = pil_image.fromarray(self.pixels)
        painted = trees.paint(raw)
        self.assertEqual(painted.tobytes(), trees.paint(raw).tobytes())
        method = pil_image.Resampling.NEAREST
        original = np.asarray(raw.resize(painted.size, method))
        result = np.asarray(painted)
        np.testing.assert_array_equal(result[..., 3], original[..., 3])
        np.testing.assert_array_equal(result[:640, 512:], original[:640, 512:])
        np.testing.assert_array_equal(result[640:768, 896:],
                                      original[640:768, 896:])
        for panel in (np.s_[:512, :512], np.s_[768:, 896:],
                      np.s_[512:, :512], np.s_[640:, 512:896]):
            before, after = original[panel], result[panel]
            visible = before[..., 3] > 0
            self.assertGreater(np.std(after[visible, 1]), 4)
            self.assertFalse(np.array_equal(after[visible], before[visible]))

    def test_zone_file_and_alpha_at_each_distance(self):
        models = _models()
        hedge = dict(tex_key=_SHEET, mesh_hash=0xf44673d33f3bdcfd, stride=36)
        models['_ju_w05_h'] = dict(subs=[hedge])
        key = trees.write_zone(self.folder, models, {_SHEET: self.sheet})
        self.assertEqual(key, 'dabd017d6f7913db')
        file, = self.folder.iterdir()
        self.assertEqual(file.name, key + '.dds')
        data = file.read_bytes()
        self.assertEqual(data[84:88], b'DXT5')
        levels = list(_levels(data))
        self.assertEqual([len(a) for a in levels], [1024, 512, 256])
        for alpha in levels:
            scale = len(alpha) // 256
            expected = self.pixels[..., 3].repeat(scale, 0).repeat(scale, 1)
            np.testing.assert_array_equal(alpha > 64, expected > 64)
            if scale == 4:
                np.testing.assert_array_equal(alpha, expected)

    def test_reject_other_zones_and_atlases(self):
        for number in ('188', '297'):
            with self.assertRaises(ValueError):
                trees.write_zone(self.folder.with_name(number), _models(),
                                 {_SHEET: self.sheet})
        for textures in ({}, {_SHEET: (1, *self.sheet[1:])},
                         {_SHEET: (_KEY, 128, 256, self.sheet[3])}):
            with self.assertRaises(ValueError):
                trees.write_zone(self.folder, _models(), textures)
        self.assertFalse(list(self.folder.iterdir()))

    def test_reject_unfamiliar_draws(self):
        for name in _models():
            for change in (dict(stride=36), dict(flags=0), dict(mesh_hash=1),
                           dict(verts=[]), dict(tris=[]), dict(tex_key=None)):
                models = _models()
                models[name]['subs'][0].update(change)
                with self.assertRaisesRegex(ValueError, name):
                    trees.write_zone(self.folder, models, {_SHEET: self.sheet})
        self.assertFalse(list(self.folder.iterdir()))

    def test_reject_another_animated_user_of_the_sheet(self):
        models = _models()
        models['extra'] = models['_ju_w06_h']
        with self.assertRaisesRegex(ValueError, 'extra'):
            trees.write_zone(self.folder, models, {_SHEET: self.sheet})
        self.assertFalse(list(self.folder.iterdir()))


if __name__ == '__main__':
    unittest.main()
