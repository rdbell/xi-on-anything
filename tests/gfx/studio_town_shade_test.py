"""Check low sun shade in two towns with local 1080p Metal captures.

Set FFXI_STUDIO_QUAYGOLD to the 17:06 Bastok Markets quay,
FFXI_STUDIO_STREET to the 17:06 street, FFXI_STUDIO_RIVER to the 17:06
Windurst Woods river, FFXI_STUDIO_QUAY to the 11:56 quay,
FFXI_STUDIO_TENT to the 11:55 Woods tent, FFXI_STUDIO_WOODS to the 20:56
Woods auction house and FFXI_STUDIO_DUSK to the 17:26 Southern San d'Oria
capture. FFXI_STUDIO_VIEWER overrides build/scene-studio.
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


def _render(scene, **flags):
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / 'frame.png'
        env = dict(os.environ, FFXI_PBR_SYNC='1', **flags)
        subprocess.run([_VIEWER, scene, path, '--frames=32'], env=env,
                       check=True, timeout=90)
        with Image.open(path) as image:
            return image.convert('RGB')


def _pair(scene):
    return [_render(scene, FFXI_PBR_TOWN_SHADE=mode) for mode in '01']


def _mean(image, box):
    return ImageStat.Stat(image.crop(box)).mean


def _luma(color):
    return sum(a * b for a, b in zip(color, (.2126, .7152, .0722)))


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class StudioTownShadeTest(unittest.TestCase):
    """Take the violet out of shade and keep its brightness."""

    def _scene(self, name):
        scene = os.getenv(name)
        if not scene:
            self.skipTest(f'Set {name}')
        return scene

    def _same(self, name):
        before, after = _pair(self._scene(name))
        self.assertIsNone(ImageChops.difference(before, after).getbbox())

    def _neutral(self, before, after, boxes):
        self.assertEqual(before.size, (1920, 1080))
        for box in boxes:
            with self.subTest(box=box):
                old, new = _mean(before, box), _mean(after, box)
                self.assertGreater(old[2], old[1] + 1)
                self.assertLess(new[2], new[1] + .5)
                self.assertGreater(new[0], new[1])
                self.assertLess(abs(_luma(new) - _luma(old)), 1.5)

    def _keep(self, before, after, boxes):
        diff = ImageChops.difference(before, after)
        for name, box in boxes.items():
            with self.subTest(name=name):
                self.assertIsNone(diff.crop(box).getbbox())

    def test_low_wall(self):
        before, after = _pair(self._scene('FFXI_STUDIO_QUAYGOLD'))
        top, face = (1600, 700, 1900, 730), (1560, 780, 1720, 860)
        self._neutral(before, after, (top, face))
        hue = [c[2] - c[1] for c in (_mean(after, top), _mean(after, face))]
        self.assertLess(abs(hue[0] - hue[1]), 1.5)
        self._keep(before, after, {'sky': (800, 60, 1200, 300),
                                   'leaves': (1500, 150, 1800, 300)})

    def test_street(self):
        before, after = _pair(self._scene('FFXI_STUDIO_STREET'))
        self._keep(before, after, {'green door': (1790, 515, 1860, 570),
                                   'door slats': (1790, 410, 1865, 470),
                                   'flowers': (760, 690, 880, 750)})
        shop = (1480, 330, 1540, 480)
        old, new = _mean(before, shop), _mean(after, shop)
        self.assertLess(abs(_luma(new) - _luma(old)), .5)
        self.assertGreater(new[0] - new[2], old[0] - old[2] - 1)

    def test_planks(self):
        before, after = _pair(self._scene('FFXI_STUDIO_RIVER'))
        self._neutral(before, after, ((1400, 985, 1900, 1070),))
        self._keep(before, after, {'water': (600, 760, 800, 900),
                                   'leaves': (1300, 330, 1500, 430)})

    def test_covers_paving(self):
        scene = self._scene('FFXI_STUDIO_QUAYGOLD')
        frames = [_render(scene, FFXI_PBR_TOWN_SHADE='1',
                          FFXI_PBR_PAVING_TINT=mode) for mode in '01']
        self.assertIsNone(ImageChops.difference(*frames).getbbox())

    def test_noon(self):
        self._same('FFXI_STUDIO_QUAY')

    def test_noon_woods(self):
        self._same('FFXI_STUDIO_TENT')

    def test_night_woods(self):
        self._same('FFXI_STUDIO_WOODS')

    def test_other_city(self):
        self._same('FFXI_STUDIO_DUSK')


if __name__ == '__main__':
    unittest.main()
