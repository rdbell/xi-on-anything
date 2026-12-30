"""Check Windurst Woods planting boundaries and pack isolation."""

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    from pbr import town_tufts as tufts
else:
    tufts = None


def _pixel(image, x, z):
    return image.getpixel((int(image.width / 2 + 2 * x),
                           int(image.height / 2 + 2 * z)))


@unittest.skipUnless(tufts, 'Requires NumPy')
class TownTuftsTest(unittest.TestCase):
    """Exercise the world-space mask on synthetic ground."""

    def setUp(self):
        self.lawn = Image.new('RGBA', (768, 768), (0, 87, 228, 186))
        self.image = tufts.mask(self.lawn)

    def test_roots_and_gaps(self):
        for x, z in ((62.75, -120.25), (63.25, -122.25), (13.25, -57.25),
                     (15.25, -53.25), (-18.75, -52.25), (-16.75, -50.25)):
            self.assertGreater(_pixel(self.image, x, z)[3], 180)
        for x, z in ((63.25, -124.25), (63.25, -116.25), (60.25, -120.25),
                     (12.75, -55.75), (-16.25, -50.25), (-9.25, 52.25)):
            self.assertEqual(_pixel(self.image, x, z)[3], 0)

    def test_height_and_falloff(self):
        root = _pixel(self.image, 62.75, -120.25)
        self.assertEqual(root[1:3], divmod(22500, 256))
        self.assertLess(_pixel(self.image, 62.25, -120.25)[3], root[3])
        self.assertEqual(_pixel(self.image, -16.25, -50.25)[1:3],
                         divmod(17000, 256))
        blank = Image.new('RGBA', self.lawn.size)
        self.assertEqual(_pixel(tufts.mask(blank), 62.75, -120.25)[3], 0)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp)
            game, pack = path / 'game', path / 'pack'
            with mock.patch.object(tufts.zone, 'resolve_zone_dat',
                                   return_value='woods') as resolve, \
                    mock.patch.object(tufts.zone, 'load_zone_dat',
                                      return_value=([], {}, {}, [])), \
                    mock.patch.object(tufts.city_grass, 'mask',
                                      return_value=self.lawn):
                tufts.build(game, pack)
            resolve.assert_called_once_with(str(game), 241)
            files = {p.relative_to(pack).as_posix() for p in pack.rglob('*')
                     if p.is_file()}
            self.assertEqual(files, {'pack.json', 'zones/241/zone.json',
                                     'zones/241/marsh.png'})
            config = pack / 'zones/241/zone.json'
            self.assertEqual(json.loads(config.read_text('utf-8')), {
                'terrain_y': 20, 'short_grass': True,
                'marsh_grass': ['d138df29b58c6e00']})
            info = json.loads((pack / 'pack.json').read_text('utf-8'))
            self.assertLess(info['priority'], 215)
            for forbidden in (pack, game / 'pack'):
                with self.assertRaises(ValueError):
                    tufts.build(game, forbidden)


if __name__ == '__main__':
    unittest.main()
