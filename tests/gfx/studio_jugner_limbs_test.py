"""Check Jugner's fir sprays and limbs with local 1080p captures and packs.

Set FFXI_STUDIO_FOREST to the folder with the jugner, grove, jungle and
canopy captures. Use FFXI_STUDIO_VIEWER to override build/scene-studio.
"""

import concurrent.futures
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
FOREST = os.getenv('FFXI_STUDIO_FOREST')
FLAG = 'FFXI_PBR_JUGNER_LIMBS'


def render(name, *options):
    """Return the same capture with the switch off and on."""
    scene = pathlib.Path(FOREST) / f'{name}.xiscene'
    with tempfile.TemporaryDirectory() as folder:
        def frame(value):
            path = pathlib.Path(folder) / f'{value}.png'
            env = dict(os.environ, FFXI_PBR_SYNC='1', **{FLAG: value})
            subprocess.run([VIEWER, scene, path, '--frames=32', *options],
                           env=env, check=True, timeout=60,
                           stdout=subprocess.DEVNULL)
            with Image.open(path) as image:
                return image.convert('RGB')

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            return tuple(pool.map(frame, '01'))


@unittest.skipUnless(Image and FOREST and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow, FFXI_STUDIO_FOREST and FFXI_PBR_PACKS')
class JugnerLimbsTest(unittest.TestCase):
    """Relight two parts of one sheet. Leave cutouts and neighbors alone."""

    def assert_same(self, images, box=None):
        before, after = (image.crop(box) for image in images)
        self.assertIsNone(ImageChops.difference(before, after).getbbox())

    def test_cutouts(self):
        for name in ('jugner', 'grove'):
            for mode in (3, 7):
                with self.subTest(scene=name, mode=mode):
                    self.assert_same(render(name, f'--debug={mode}'))

    def test_other_zones(self):
        for name in ('jungle', 'canopy'):
            with self.subTest(scene=name):
                self.assert_same(render(name))

    def test_grove(self):
        images = render('grove')
        self.assertEqual(images[0].size, (1920, 1080))
        # The near trunk, its moss and the lit path use other shading.
        for box in ((130, 420, 330, 840), (720, 540, 850, 660),
                    (400, 720, 1500, 1060)):
            with self.subTest(control=box):
                self.assert_same(images, box)
        red, green, blue = (
            b - a for a, b in zip(*(ImageStat.Stat(
                image.crop((960, 50, 1080, 90))).mean for image in images)))
        self.assertGreater(green, 3)
        self.assertGreater(min(red, green), blue)


if __name__ == '__main__':
    unittest.main()
