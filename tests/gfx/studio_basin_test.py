"""Check the Bastok fountain packs with local 1080p captures and PBR packs.

Set FFXI_STUDIO_PLAZA to the noon fountain scene and FFXI_STUDIO_RAIL to
the canal scene. FFXI_STUDIO_SUNSET and FFXI_STUDIO_NIGHT are the fountain
at 17:06 and 20:56. Set FFXI_BASIN_WATER and FFXI_BASIN_STONE to the packs
from tools/pbr/basin.py. FFXI_STUDIO_VIEWER overrides build/scene-studio.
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
PLAZA = os.getenv('FFXI_STUDIO_PLAZA')
RAIL = os.getenv('FFXI_STUDIO_RAIL')
SUNSET = os.getenv('FFXI_STUDIO_SUNSET')
NIGHT = os.getenv('FFXI_STUDIO_NIGHT')
WATER = os.getenv('FFXI_BASIN_WATER')
STONE = os.getenv('FFXI_BASIN_STONE')

_BED = (400, 850, 900, 1050)
_FOOT = (940, 745, 1100, 800)
_SHAFT = (970, 60, 1075, 500)
_SKYLINE = (0, 0, 1920, 500)


def render(scene, *trials):
    """Mount the trial packs above the inherited ones."""
    packs = [*trials, os.environ['FFXI_PBR_PACKS']]
    env = dict(os.environ, FFXI_PBR_PACKS=os.pathsep.join(packs),
               FFXI_PBR_SYNC='1')
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / 'frame.png'
        subprocess.run([VIEWER, scene, path, '--frames=32'], env=env,
                       check=True, timeout=90)
        with Image.open(path) as image:
            return image.convert('RGB')


def light(image, box):
    return ImageStat.Stat(image.crop(box).convert('L')).mean[0]


def spread(image, box):
    """Return the range between the 5th and 95th percentile."""
    levels = sorted(image.crop(box).convert('L').getdata())
    return levels[len(levels) * 95 // 100] - levels[len(levels) // 20]


@unittest.skipUnless(Image and STONE and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow, FFXI_PBR_PACKS and FFXI_BASIN_STONE')
class StudioBasinTest(unittest.TestCase):
    """Change the basin alone, with either pack or both."""

    @unittest.skipUnless(PLAZA and WATER,
                         'Set FFXI_STUDIO_PLAZA and FFXI_BASIN_WATER')
    def test_fountain(self):
        before = render(PLAZA)
        self.assertEqual(before.size, (1920, 1080))
        water, stone, both = [render(PLAZA, *packs) for packs in
                              ((WATER,), (STONE,), (WATER, STONE))]
        for after in (water, stone, both):
            diff = ImageChops.difference(before, after)
            for box in (_SKYLINE, _SHAFT):
                self.assertIsNone(diff.crop(box).getbbox())
        self.assertLess(light(stone, _BED), light(before, _BED) * .7)
        self.assertLess(light(both, _BED), light(water, _BED) * .85)
        # The column shows in the water. The painted stone alone is dry.
        side, mirror = (1560, 640, 1640, 760), (1680, 640, 1730, 760)
        self.assertGreater(light(both, mirror), light(both, side) + 6)
        self.assertLess(light(stone, mirror), light(stone, side) + 6)

    @unittest.skipUnless(SUNSET, 'Set FFXI_STUDIO_SUNSET')
    def test_sunset_shade_keeps_slabs(self):
        before, after = render(SUNSET), render(SUNSET, STONE)
        self.assertLess(light(after, _BED), light(before, _BED))
        self.assertGreater(spread(after, _BED), 20)

    @unittest.skipUnless(NIGHT, 'Set FFXI_STUDIO_NIGHT')
    def test_night_keeps_the_post_foot(self):
        before, after = render(NIGHT), render(NIGHT, STONE)
        self.assertLess(light(after, _BED), light(before, _BED))
        levels = sorted(after.crop(_FOOT).convert('L').getdata())
        self.assertGreaterEqual(levels[len(levels) // 4], 16)

    @unittest.skipUnless(RAIL and WATER,
                         'Set FFXI_STUDIO_RAIL and FFXI_BASIN_WATER')
    def test_canal_is_unchanged(self):
        diff = ImageChops.difference(render(RAIL), render(RAIL, WATER, STONE))
        self.assertIsNone(diff.getbbox())


if __name__ == '__main__':
    unittest.main()
