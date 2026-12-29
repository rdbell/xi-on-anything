"""Check low sun on Bastok walls with local 1080p Metal captures.

Set FFXI_STUDIO_STREET to the 17:06 Bastok Markets street capture,
FFXI_STUDIO_QUAY to the 11:56 quay and FFXI_STUDIO_JUGNER to the noon
Jugner Forest capture. FFXI_STUDIO_VIEWER overrides build/scene-studio.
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

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VIEWER = os.getenv('FFXI_STUDIO_VIEWER', _ROOT / 'build/scene-studio')
_SHOP = (1480, 330, 1540, 480)
_LANE = (700, 760, 1100, 1000)
_SKY = (900, 60, 1200, 200)
_DOOR = (1680, 420, 1740, 480)


def _pair(scene):
    with tempfile.TemporaryDirectory() as tmp:
        def render(mode):
            path = pathlib.Path(tmp) / f'{mode}.png'
            env = dict(os.environ, FFXI_PBR_SUN_WALL=mode, FFXI_PBR_SYNC='1')
            subprocess.run([_VIEWER, scene, path, '--frames=32'], env=env,
                           check=True, timeout=90)
            with Image.open(path) as image:
                return image.convert('RGB')

        return render('0'), render('1')


def _mean(image, box):
    return ImageStat.Stat(image.crop(box)).mean


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class StudioSunWallTest(unittest.TestCase):
    """Warm the shaded shops and leave everything else alone."""

    def _same(self, name):
        scene = os.getenv(name)
        if not scene:
            self.skipTest(f'Set {name}')
        before, after = _pair(scene)
        self.assertIsNone(ImageChops.difference(before, after).getbbox())

    def test_noon(self):
        self._same('FFXI_STUDIO_QUAY')

    def test_forest(self):
        self._same('FFXI_STUDIO_JUGNER')

    @unittest.skipUnless(os.getenv('FFXI_STUDIO_STREET'),
                         'Set FFXI_STUDIO_STREET')
    def test_street(self):
        before, after = _pair(os.environ['FFXI_STUDIO_STREET'])
        self.assertEqual(before.size, (1920, 1080))
        old, new = _mean(before, _SHOP), _mean(after, _SHOP)
        self.assertGreater(new[1], old[1] + 8)
        self.assertLess(new[1], old[1] + 30)
        self.assertGreater(new[0] - new[2], old[0] - old[2])
        for box in (_SKY, _DOOR, _LANE):
            with self.subTest(box=box):
                diff = ImageChops.difference(before, after).crop(box)
                self.assertLess(max(ImageStat.Stat(diff).mean), 1)


if __name__ == '__main__':
    unittest.main()
