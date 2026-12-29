"""Check paving color at low sun with local 1080p Metal captures.

Set FFXI_STUDIO_STREET to the 17:06 Bastok Markets street capture,
FFXI_STUDIO_QUAYGOLD to the 17:06 quay, FFXI_STUDIO_CANAL to the 16:35
canal, FFXI_STUDIO_QUAY to the 11:56 quay and FFXI_STUDIO_DUSK to the
17:26 Southern San d'Oria capture. FFXI_STUDIO_VIEWER overrides
build/scene-studio.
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
_LANE = ((1000, 760, 1640, 1080), (960, 580, 1400, 700))
_KEEP = {
    'low wall': (100, 780, 400, 1000),
    'shop': (1280, 390, 1430, 510),
    'door': (1680, 420, 1740, 480),
    'sky': (700, 60, 1300, 300),
}
# Shade on each side of the join between the two cobbles.
_JOINS = {
    'FFXI_STUDIO_QUAYGOLD': ((860, 660, 1020, 760), (700, 860, 1000, 960)),
    'FFXI_STUDIO_CANAL': ((0, 632, 120, 648), (260, 590, 420, 600)),
}


def _pair(scene):
    with tempfile.TemporaryDirectory() as tmp:
        def render(mode):
            path = pathlib.Path(tmp) / f'{mode}.png'
            env = dict(os.environ, FFXI_PBR_PAVING_TINT=mode,
                       FFXI_PBR_SYNC='1')
            subprocess.run([_VIEWER, scene, path, '--frames=32'], env=env,
                           check=True, timeout=90)
            with Image.open(path) as image:
                return image.convert('RGB')

        return render('0'), render('1')


def _violet(image, box):
    _, green, blue = ImageStat.Stat(image.crop(box)).mean
    return blue - green


def _luma(color):
    return sum(a * b for a, b in zip(color, (.2126, .7152, .0722)))


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class StudioPavingTintTest(unittest.TestCase):
    """Remove the violet cast from the street and keep its brightness."""

    def _same(self, name):
        scene = os.getenv(name)
        if not scene:
            self.skipTest(f'Set {name}')
        before, after = _pair(scene)
        self.assertIsNone(ImageChops.difference(before, after).getbbox())

    def test_noon(self):
        self._same('FFXI_STUDIO_QUAY')

    def test_other_city(self):
        self._same('FFXI_STUDIO_DUSK')

    def _join(self, name):
        scene = os.getenv(name)
        if not scene:
            self.skipTest(f'Set {name}')
        before, after = _pair(scene)
        self.assertEqual(before.size, (1920, 1080))
        old = [_violet(before, box) for box in _JOINS[name]]
        new = [_violet(after, box) for box in _JOINS[name]]
        for a, b in zip(old, new):
            self.assertLess(b, a - .5)
        self.assertLess(abs(new[0] - new[1]), 1.5)

    def test_quay_join(self):
        self._join('FFXI_STUDIO_QUAYGOLD')

    def test_canal_join(self):
        self._join('FFXI_STUDIO_CANAL')

    @unittest.skipUnless(os.getenv('FFXI_STUDIO_STREET'),
                         'Set FFXI_STUDIO_STREET')
    def test_street(self):
        before, after = _pair(os.environ['FFXI_STUDIO_STREET'])
        self.assertEqual(before.size, (1920, 1080))
        for box in _LANE:
            with self.subTest(box=box):
                old = ImageStat.Stat(before.crop(box)).mean
                new = ImageStat.Stat(after.crop(box)).mean
                self.assertGreater(old[2], old[1] + 2)
                self.assertLess(new[2], new[1] + .5)
                self.assertGreater(new[0], new[1])
                self.assertLess(abs(_luma(new) - _luma(old)), 1.5)
        for name, box in _KEEP.items():
            with self.subTest(name=name):
                diff = ImageChops.difference(before, after).crop(box)
                self.assertLess(max(ImageStat.Stat(diff).mean), .5)


if __name__ == '__main__':
    unittest.main()
