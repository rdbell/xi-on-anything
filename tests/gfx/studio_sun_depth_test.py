"""Check distance and sunlight in 1080p Metal captures.

Set FFXI_STUDIO_SUN_VIEWS to a Studio reference manifest and FFXI_PBR_PACKS
to the matching materials. FFXI_STUDIO_VIEWER overrides build/scene-studio.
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

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VIEWER = os.getenv('FFXI_STUDIO_VIEWER', _ROOT / 'build/scene-studio')
_VIEWS = os.getenv('FFXI_STUDIO_SUN_VIEWS')


def _frame(name, mode=None):
    with open(_VIEWS, encoding='utf-8') as source:
        scene = json.load(source)[name]['path']
    env = dict(os.environ, FFXI_PBR_SYNC='1')
    env.pop('FFXI_SUN_DEPTH', None)
    if mode is not None:
        env['FFXI_SUN_DEPTH'] = mode
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / 'view.png'
        subprocess.run([_VIEWER, scene, path, '--frames=32'], check=True,
                       env=env, timeout=90)
        with Image.open(path) as image:
            return image.convert('RGB')


@unittest.skipUnless(Image and _VIEWS and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow, local views and material packs')
class SunDepthTest(unittest.TestCase):
    """Check the horizon, nearby ground and moonlight separately."""

    def test_default_off(self):
        for name in ('canal', 'sunopen', 'moonopen'):
            with self.subTest(scene=name):
                diff = ImageChops.difference(_frame(name), _frame(name, '0'))
                self.assertIsNone(diff.getbbox())

    def test_moonlight(self):
        for name in ('night', 'crownlamp', 'moonopen', 'woods'):
            with self.subTest(scene=name):
                diff = ImageChops.difference(_frame(name), _frame(name, '1'))
                self.assertLess(max(ImageStat.Stat(diff).mean), .001)

    def test_distance(self):
        for name, box in (
                ('canal', (100, 240, 405, 364)),
                ('crownstreet', (1550, 288, 1900, 465)),
                ('channel', (940, 330, 1280, 492)),
                ('glade', (1170, 330, 1395, 450)),
                ('sunopen', (1240, 327, 1450, 440))):
            with self.subTest(scene=name):
                before, after = _frame(name), _frame(name, '1')
                self.assertEqual(before.size, (1920, 1080))
                old, new = [ImageStat.Stat(im.crop(box)).mean
                            for im in (before, after)]
                red, green, blue = [b - a for a, b in zip(old, new)]
                self.assertGreater(green, 1)
                self.assertLess(max(red, green, blue), 14)
                if name == 'canal':
                    self.assertGreater(red, blue + 2)
                elif name != 'glade':
                    self.assertGreater(blue, red + .5)
                diff = ImageChops.difference(before, after)
                ground = diff.crop((450, 905, 1430, 1080))
                self.assertLess(max(ImageStat.Stat(ground).mean), .2)


if __name__ == '__main__':
    unittest.main()
