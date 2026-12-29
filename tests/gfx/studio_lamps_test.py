"""Check Metal lamp response with local Bastok Markets captures and PBR packs.

Set FFXI_STUDIO_DAY to the --markets folder. Set FFXI_STUDIO_NIGHT to
market and street at 20:56 plus awning at -332.7,-10.02,-149.8,226.
Use FFXI_STUDIO_VIEWER to override build/scene-studio.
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
NIGHT = os.getenv('FFXI_STUDIO_NIGHT')
DAY = os.getenv('FFXI_STUDIO_DAY')


def render(folder, name):
    """Render the same frozen scene with the PBR lamp response off and on."""
    scene = pathlib.Path(folder) / f'{name}.xiscene'
    with tempfile.TemporaryDirectory() as tmp:
        def frame(mode):
            path = pathlib.Path(tmp) / f'{mode}.png'
            env = dict(os.environ, FFXI_PBR_LAMPS=mode, FFXI_PBR_SYNC='1')
            subprocess.run([VIEWER, scene, path, '--frames=32'], env=env,
                           check=True, timeout=60)
            with Image.open(path) as image:
                return image.convert('RGB')
        return frame('0'), frame('1')


def clipped(image):
    red, green, blue = image.split()
    peak = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    return sum(peak.histogram()[254:]) / (image.width * image.height)


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class StudioLampsTest(unittest.TestCase):
    """Check the pavement, sky, unlit street and daylight separately."""

    @unittest.skipUnless(NIGHT, 'Set FFXI_STUDIO_NIGHT')
    def test_pavement(self):
        for name in ('market', 'awning'):
            with self.subTest(view=name):
                before, after = render(NIGHT, name)
                width, height = before.size
                pool = (width * .42, height * .63, width * .63, height * .76)
                sky = (0, 0, width * .2, height * .13)
                old = ImageStat.Stat(before.crop(pool)).mean
                new = ImageStat.Stat(after.crop(pool)).mean
                red, green, blue = [b - a for a, b in zip(old, new)]
                self.assertGreater(red, green + 3)
                self.assertGreater(green, max(6, blue + 3))
                self.assertLess(red, 45)
                self.assertLess(clipped(after) - clipped(before), .0001)
                diff = ImageChops.difference(before, after)
                self.assertLess(max(ImageStat.Stat(diff.crop(sky)).mean), 1)

    @unittest.skipUnless(NIGHT, 'Set FFXI_STUDIO_NIGHT')
    def test_street(self):
        diff = ImageChops.difference(*render(NIGHT, 'street'))
        self.assertLess(max(ImageStat.Stat(diff).mean), .5)

    @unittest.skipUnless(DAY, 'Set FFXI_STUDIO_DAY')
    def test_daylight(self):
        for name in ('market', 'quay'):
            with self.subTest(view=name):
                diff = ImageChops.difference(*render(DAY, name))
                self.assertLess(max(ImageStat.Stat(diff).mean), .1)


if __name__ == '__main__':
    unittest.main()
