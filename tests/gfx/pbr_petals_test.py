"""Check jungle cutout colors, masks and pack scope without game data."""

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import petals  # pylint: disable=wrong-import-position


class PetalsTest(unittest.TestCase):
    """A shared sheet must not change unrelated models."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = pathlib.Path(temp.name)
        self.game = root / 'game'
        self.out = root / 'pack'
        self.sheet = Image.new('RGBA', (128, 256), (60, 80, 40, 119))
        for point in ((24, 36), (115, 216), (48, 160)):
            self.sheet.putpixel(point, (110, 80, 50, 136))
        self.sheet.putpixel((25, 36), (245, 90, 74, 0))

    def test_only_painted_regions_gain_contrast(self):
        result = petals.refine(self.sheet)
        self.assertEqual(result.getchannel('A'), self.sheet.getchannel('A'))
        for point in ((24, 36), (115, 216)):
            self.assertGreater(result.getpixel(point)[0], 110)
            self.assertLessEqual(result.getpixel(point)[0], 128)
        for point in ((25, 36), (48, 160), (30, 30)):
            self.assertEqual(result.getpixel(point), self.sheet.getpixel(point))

    def test_ignore_hidden_colors(self):
        first = petals.refine(self.sheet)
        self.sheet.putpixel((25, 36), (0, 0, 0, 0))
        second = petals.refine(self.sheet)
        self.assertEqual(first.getpixel((24, 36)), second.getpixel((24, 36)))

    def test_only_two_exact_pairs_with_native_masks(self):
        with mock.patch.object(petals.leaf_detail, 'sources',
                               return_value={petals.KEY: self.sheet}) as read:
            petals.build(self.game, self.out)
        self.assertEqual([p.number for call in read.call_args_list
                          for p in call.args[1]], [123, 123, 124, 124])
        info = json.loads((self.out / 'pack.json').read_text(encoding='utf-8'))
        self.assertEqual(info['priority'], 205)
        folder = self.out / 'materials'
        expected = set()
        for mesh in ('f9b6cb7eb629f34f', '6fc38c81f8bf1d6e'):
            key = '05baadae8854770b-' + mesh
            expected.update((key + '.mat', key + '_albedo.png'))
            settings = (folder / (key + '.mat')).read_text(encoding='utf-8')
            self.assertEqual(set(settings.splitlines()), {
                'source_cutout=1'})
            with Image.open(folder / (key + '_albedo.png')) as image:
                self.assertEqual(image.size, self.sheet.size)
                self.assertEqual(image.getchannel('A'),
                                 self.sheet.getchannel('A'))
        self.assertEqual({p.name for p in folder.iterdir()}, expected)

    def test_reject_mismatched_second_zone(self):
        other = self.sheet.copy()
        other.putpixel((20, 20), (0, 0, 0, 0))
        data = [{petals.KEY: image} for image in (self.sheet, other)]
        with mock.patch.object(petals.leaf_detail, 'sources', side_effect=data):
            with self.assertRaisesRegex(ValueError, 'differ'):
                petals.build(self.game, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_wrong_sheet_or_unsafe_output(self):
        for sheet in (self.sheet.convert('RGB'), self.sheet.resize((64, 128))):
            with self.assertRaises(ValueError):
                petals.refine(sheet)
        self.out.mkdir()
        for path in (self.out, self.game / 'pack'):
            with self.assertRaisesRegex(ValueError, 'new output'):
                petals.build(self.game, path)


if __name__ == '__main__':
    unittest.main()
