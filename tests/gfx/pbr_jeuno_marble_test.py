"""Check Ru'Lude marble shading and the zone-local output."""

import importlib.util
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import jeuno_marble
    from pbr import jeuno_paving
else:
    np = pil_image = jeuno_marble = jeuno_paving = None


@unittest.skipUnless(jeuno_marble, 'Requires NumPy and Pillow')
class JeunoMarbleTest(unittest.TestCase):
    """Inspect the nested borders and the pale field between them."""

    @classmethod
    def setUpClass(cls):
        guide = np.full((1024, 1024, 4), (175, 170, 165, 255), np.uint8)
        guide[110:146, 110:146, :3] = (135, 125, 110)
        guide[110:146, 110:146:2, :3] += 16
        guide[:, :, 3] = np.arange(1024, dtype=np.uint8)
        cls.guide = pil_image.fromarray(guide)
        maps = jeuno_paving.maps(jeuno_paving.GARDENS, cls.guide)
        cls.before = np.asarray(maps['albedo'], np.int16)
        cls.after = np.asarray(jeuno_marble.albedo(cls.guide), np.int16)

    def test_joints_follow_the_inlay(self):
        difference = self.before[:, :, :3] - self.after[:, :, :3]
        for axis in (0, 1):
            band = difference.swapaxes(0, axis)[106:116]
            for line in (20, 48, 96):
                joint = band[:, line - 1:line + 1].mean()
                face = band[:, line + 9:line + 12].mean()
                self.assertGreater(joint - face, 15)
                self.assertLess(abs(face), 4)

    def test_pale_faces_and_alpha(self):
        original = self.before[:, :, :3]
        rgb = self.after[:, :, :3]
        self.assertLess(abs(rgb.mean() - original.mean()), 3)
        highlights = original > 172
        self.assertTrue(highlights.any())
        self.assertTrue(np.all(rgb[highlights] < original[highlights]))
        np.testing.assert_array_equal(self.after[:, :, 3],
                                      self.guide.getchannel('A'))

    def test_fine_grain_stays_visible_but_softens(self):
        def contrast(image):
            patch = image[116:140, 116:140, :3]
            return patch[:, ::2].mean() - patch[:, 1::2].mean()

        before = contrast(self.before)
        after = contrast(self.after)
        self.assertGreater(after, .7 * before)
        self.assertLess(after, before)

    def test_only_the_gardens_get_the_local_sheet(self):
        key = 'a7c46cea72ba7a4f'
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            source = root / 'base' / 'materials' / f'{key}_albedo.dds'
            source.parent.mkdir(parents=True)
            self.guide.save(source, 'PNG')
            folder = root / 'zones' / '243'
            folder.mkdir(parents=True)
            with mock.patch.object(jeuno_marble.world_check, 'check_map'), \
                    mock.patch.object(jeuno_marble.steps, 'encode') as encode:
                for number in ('188', '297'):
                    with self.assertRaises(ValueError):
                        jeuno_marble.write_zone(folder.with_name(number),
                                                root / 'base', 'cook')
                result = jeuno_marble.write_zone(folder, root / 'base', 'cook')
            self.assertEqual(result, key)
            encode.assert_called_once_with('cook', mock.ANY, 'albedo',
                                           folder / f'{key}.dds')
            np.testing.assert_array_equal(encode.call_args.args[1], self.after)


if __name__ == '__main__':
    unittest.main()
