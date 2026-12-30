"""Check the moving tree fern texture without using a game install."""

import io
import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
# pylint: disable-next=wrong-import-position
from pbr import yuhtunga_palms_tex as palms


def _levels(data):
    """Give each compressed mip its own header for Pillow."""
    header = bytearray(data[:128])
    offset = 128
    for index in range(12):
        height = 2048 >> index
        width = max(1, 1024 >> index)
        size = ((height + 3) // 4) * ((width + 3) // 4) * 16
        struct.pack_into('<II', header, 12, height, width)
        struct.pack_into('<I', header, 28, 1)
        with Image.open(io.BytesIO(header + data[offset:offset + size])) as im:
            yield np.asarray(im)
        offset += size
    if offset != len(data):
        raise ValueError('Unexpected mip chain size')


class TreeFernTest(unittest.TestCase):
    """Check the atlas boundaries and both paths through the loader."""

    @classmethod
    def setUpClass(cls):
        source = Image.new('RGBA', (128, 256))
        source.paste((90, 47, 28, 119), (0, 0, 128, 64))
        source.paste((74, 58, 33, 136), (110, 64, 113, 246))
        leaf = Image.new('RGBA', source.size, (39, 54, 25, 119))
        leaf.paste((81, 93, 45, 136), (0, 221, 113, 249))
        cls.sheet = palms.atlas(source, leaf)

    def test_bark_and_vine_stay_on_their_uvs(self):
        self.assertEqual(self.sheet.size, (1024, 2048))
        np.testing.assert_allclose(self.sheet.getpixel((928, 496)),
                                   (90, 47, 28, 238), atol=1)
        np.testing.assert_allclose(self.sheet.getpixel((892, 1400)),
                                   (74, 58, 33, 255), atol=1)
        alpha = np.asarray(self.sheet)[512:, :, 3]
        self.assertLess(alpha[:, 832:864].max(), 128)
        self.assertFalse(alpha[:10, :832].any())
        self.assertFalse(alpha[-48:, 848:].any())

    def test_leaflets_leave_gaps_on_both_sides_of_the_stem(self):
        mask = np.asarray(self.sheet)[512:, :832, 3] >= 128
        self.assertTrue(mask[25:].any(axis=1).all())
        self.assertLess(mask[-1].sum(), 28)
        for column in (380, 460):
            edges = np.flatnonzero(np.diff(mask[:, column]))
            widths = edges[1::2] - edges[::2]
            gaps = edges[2::2] - edges[1:-1:2]
            self.assertGreaterEqual(len(widths), 23)
            self.assertLessEqual(len(widths), 34)
            self.assertGreater(np.median(widths), 20)
            self.assertGreater(np.median(gaps), 8)

    def test_texture_only_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / 'pack'
            palms.write_pack(out, self.sheet)
            with self.assertRaises(FileExistsError):
                palms.write_pack(out, self.sheet)
            config = json.loads((out / 'pack.json').read_text(encoding='utf-8'))
            self.assertNotIn('zones_dir', config)
            self.assertFalse((out / 'zones').exists())
            self.assertFalse(list(out.rglob('*.glb')))
            folder = out / config['materials_dir']
            raw = (folder / '84fe4076572c0651_albedo.dds').read_bytes()
            upload = out / '8e7ceaea0fd6bb63_128x256.dds'
            self.assertEqual(raw, upload.read_bytes())
            self.assertEqual(raw[84:88], b'DXT5')
            self.assertEqual(struct.unpack_from('<II', raw, 12), (2048, 1024))
            self.assertEqual(struct.unpack_from('<I', raw, 28), (12,))
            settings = (folder / '84fe4076572c0651.mat').read_text('utf-8')
            self.assertIn('normal_scale=0\n', settings)
            with Image.open(folder / '84fe4076572c0651_orm.dds') as orm:
                self.assertAlmostEqual(orm.getpixel((0, 0))[1] / 255, .88,
                                       delta=.015)
            self._check_mips(raw)

    def _check_mips(self, raw):
        levels = list(_levels(raw))
        self.assertEqual(levels[-1].shape, (1, 1, 4))
        for image in levels[:8]:
            height, width = image.shape[:2]
            alpha = image[height // 4:, :round(width * 104 / 128), 3]
            self.assertAlmostEqual((alpha >= 128).mean(), .28, delta=.02)


if __name__ == '__main__':
    unittest.main()
