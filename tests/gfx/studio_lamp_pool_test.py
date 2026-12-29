"""Check broad night lamps with local 1080p Metal captures and PBR packs.

Set FFXI_STUDIO_CITIES to the folder with the 20:56 auction, boardwalk
and Southern San d'Oria counter captures. Use FFXI_STUDIO_VIEWER to
override build/scene-studio.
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
CITIES = os.getenv('FFXI_STUDIO_CITIES')


def render(name):
    """Compare the default shader and the trial on the same capture."""
    scene = pathlib.Path(CITIES) / f'{name}.xiscene'
    env = dict(os.environ, FFXI_PBR_LAMPS='1', FFXI_PBR_SYNC='1')
    env.pop('FFXI_PBR_LAMP_POOL', None)
    with tempfile.TemporaryDirectory() as folder:
        def frame(mode):
            path = pathlib.Path(folder) / f'{mode}.png'
            subprocess.run([VIEWER, scene, path, '--frames=32'], env=env,
                           check=True, timeout=60)
            with Image.open(path) as image:
                return image.convert('RGB')

        before = frame('off')
        env['FFXI_PBR_LAMP_POOL'] = '1'
        return before, frame('on')


def red(image, x):
    """Sample the same strip of path under a lamp or shutter."""
    return ImageStat.Stat(image.crop((x, 730, x + 240, 870))).mean[0]


@unittest.skipUnless(Image and CITIES and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow, FFXI_STUDIO_CITIES and FFXI_PBR_PACKS')
class LampPoolTest(unittest.TestCase):
    """Limit spill between lamps while preserving the light below each one."""

    def test_auction(self):
        before, after = render('woods')
        self.assertEqual(before.size, (1920, 1080))
        diff = ImageChops.difference(before, after)
        for box in ((120, 226, 168, 275), (1014, 193, 1056, 248)):
            peak = max(hi for _, hi in diff.crop(box).getextrema())
            self.assertLessEqual(peak, 2)
            self.assertLessEqual(after.crop(box).histogram()[255],
                                 before.crop(box).histogram()[255])
        center = red(before, 890) - red(after, 890)
        self.assertLess(abs(center), 2)
        for x in (470, 1400):
            self.assertGreater(red(before, x) - red(after, x), center + 1)

    def test_short_lamps(self):
        for name in ('boardwalk', 'counter'):
            with self.subTest(scene=name):
                before, after = render(name)
                diff = ImageChops.difference(before, after)
                self.assertIsNone(diff.getbbox())


if __name__ == '__main__':
    unittest.main()
