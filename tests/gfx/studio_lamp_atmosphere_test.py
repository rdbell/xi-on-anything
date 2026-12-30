"""Check lantern spill on matched 1080p town captures.

Set FFXI_STUDIO_LAMP_VIEWS to a Studio reference manifest with crownlamp,
night, woods and crownstreet. Set FFXI_PBR_PACKS to the town materials.
"""

import json
import os
import pathlib
import subprocess
import tempfile
import unittest

try:
    from PIL import Image
    from PIL import ImageChops
    from PIL import ImageStat
except ImportError:
    Image = None

ROOT = pathlib.Path(__file__).resolve().parents[2]
VIEWER = os.getenv('FFXI_STUDIO_VIEWER', ROOT / 'build/scene-studio')
VIEWS = os.getenv('FFXI_STUDIO_LAMP_VIEWS')


def _pair(name, lamps='1'):
    """Render the default and opt-in lamp response on the same scene."""
    with open(VIEWS, encoding='utf-8') as source:
        scene = json.load(source)[name]['path']
    env = dict(os.environ, FFXI_PBR_LAMPS=lamps, FFXI_PBR_SYNC='1',
               FFXI_PBR_LAMP_POOL='1')
    env.pop('FFXI_LAMP_ATMOSPHERE', None)
    with tempfile.TemporaryDirectory() as folder:
        def frame(label):
            path = pathlib.Path(folder) / f'{label}.png'
            subprocess.run([VIEWER, scene, path, '--frames=32'], env=env,
                           check=True, timeout=60)
            with Image.open(path) as image:
                return image.convert('RGB')

        before = frame('default')
        env['FFXI_LAMP_ATMOSPHERE'] = '1'
        return before, frame('enabled')


def _gain(pair, box):
    old, new = [ImageStat.Stat(image.crop(box)).mean for image in pair]
    return [b - a for a, b in zip(old, new)]


@unittest.skipUnless(Image and VIEWS and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow, FFXI_STUDIO_LAMP_VIEWS and town packs')
class LampAtmosphereTest(unittest.TestCase):
    """Keep warm light local to the lamps and off their glass."""

    def test_sconces(self):
        pair = _pair('crownlamp')
        self.assertEqual(pair[0].size, (1920, 1080))
        red, green, blue = _gain(pair, (480, 222, 542, 282))
        self.assertGreater(red, green + 8)
        self.assertGreater(green, blue + 6)
        paving = _gain(pair, (620, 812, 762, 853))[0]
        center = _gain(pair, (930, 823, 1100, 844))[0]
        self.assertGreater(paving, center + 4)
        self.assertLess(paving, 22)
        diff = ImageChops.difference(*pair)
        for box in ((510, 312, 541, 347), (880, 10, 1100, 110)):
            self.assertLessEqual(max(ImageStat.Stat(diff.crop(box)).mean), 1)

    def test_shop(self):
        pair = _pair('night')
        door = _gain(pair, (818, 350, 1115, 625))[0]
        paving = _gain(pair, (776, 705, 1150, 822))[0]
        self.assertGreater(door, paving + 6)
        self.assertLess(door, 40)
        self.assertGreater(paving, 2)

    def test_auction(self):
        pair = _pair('woods')
        pool = _gain(pair, (890, 730, 1130, 870))[0]
        edge = _gain(pair, (470, 730, 710, 870))[0]
        self.assertGreater(pool, edge + 2)
        diff = ImageChops.difference(*pair)
        for box in ((120, 226, 168, 275), (1014, 193, 1056, 248)):
            self.assertLessEqual(max(ImageStat.Stat(diff.crop(box)).mean), 1)

    def test_daylight_and_disabled_lamps(self):
        for name, lamps in (('crownstreet', '1'), ('crownlamp', '0')):
            with self.subTest(scene=name):
                diff = ImageChops.difference(*_pair(name, lamps))
                self.assertIsNone(diff.getbbox())


if __name__ == '__main__':
    unittest.main()
