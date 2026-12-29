"""Check daylight scatter with captured Metal scenes.

Set FFXI_STUDIO_FIELDS to the folder with Jugner at 11:56 and
FFXI_STUDIO_DAY to the Bastok Markets captures from capture.py.
"""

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
FIELDS = os.getenv('FFXI_STUDIO_FIELDS')
DAY = os.getenv('FFXI_STUDIO_DAY')


def render(folder, name, *args):
    """Compare the default with forest haze at the same settled pose."""
    scene = pathlib.Path(folder) / f'{name}.xiscene'
    env = dict(os.environ, FFXI_PBR_SYNC='1')
    env.pop('FFXI_FOREST_HAZE', None)
    with tempfile.TemporaryDirectory() as tmp:
        def frame(mode):
            path = pathlib.Path(tmp) / f'{mode}.png'
            subprocess.run([VIEWER, scene, path, '--frames=32', *args],
                           env=env, check=True, timeout=60)
            with Image.open(path) as image:
                return image.convert('RGB')

        before = frame('default')
        env['FFXI_FOREST_HAZE'] = '1'
        return before, frame('on')


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class ForestHazeTest(unittest.TestCase):
    """Keep scatter on distant trees and out of the city."""

    def assert_stable(self, before, after):
        diff = ImageChops.difference(before, after)
        self.assertLess(max(ImageStat.Stat(diff).mean), .01)

    @unittest.skipUnless(FIELDS, 'Set FFXI_STUDIO_FIELDS')
    def test_layers(self):
        before, after = render(FIELDS, 'jugner')
        width, height = before.size
        ridge = (.63 * width, .44 * height, .65 * width, .50 * height)
        grass = (.25 * width, .81 * height, .73 * width, .95 * height)
        old, new = [ImageStat.Stat(im.crop(ridge).convert('L')).mean[0]
                    for im in (before, after)]
        self.assertGreater(new - old, 2)
        self.assertLess(new - old, 10)
        self.assert_stable(before.crop(grass), after.crop(grass))

    @unittest.skipUnless(FIELDS, 'Set FFXI_STUDIO_FIELDS')
    def test_unlit_air(self):
        for flag in ('--fog=0', '--hour=17.1', '--hour=0'):
            with self.subTest(setting=flag):
                self.assert_stable(*render(FIELDS, 'jugner', flag))

    @unittest.skipUnless(DAY, 'Set FFXI_STUDIO_DAY')
    def test_city(self):
        for name in ('quay', 'street'):
            with self.subTest(view=name):
                self.assert_stable(*render(DAY, name))


if __name__ == '__main__':
    unittest.main()
