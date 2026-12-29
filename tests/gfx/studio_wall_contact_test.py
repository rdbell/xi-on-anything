"""Check wall contact against local 1080p Studio captures and PBR packs.

Set FFXI_STUDIO_TERRACE to the noon terrace scene. Set FFXI_STUDIO_MEADOW
and FFXI_STUDIO_CANOPY to the morning field scenes. Each is a .xiscene file.
"""

import os
import pathlib
import subprocess
import tempfile
import unittest

try:
    from PIL import Image
    from PIL import ImageChops
except ImportError:
    Image = None

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VIEWER = os.getenv('FFXI_STUDIO_VIEWER', _ROOT / 'build/scene-studio')


def _pair(scene):
    with tempfile.TemporaryDirectory() as tmp:
        def render(mode):
            path = pathlib.Path(tmp) / f'{mode}.png'
            env = dict(os.environ, FFXI_SHADOW_WALL_CONTACT=mode,
                       FFXI_PBR_SYNC='1')
            subprocess.run([_VIEWER, scene, path, '--frames=32'], env=env,
                           check=True, timeout=90)
            with Image.open(path) as image:
                return image.convert('RGB')

        return render('0'), render('1')


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class StudioWallContactTest(unittest.TestCase):
    """Keep the terrace in shade and leave field shadows alone."""

    def test_fields(self):
        for key in ('FFXI_STUDIO_MEADOW', 'FFXI_STUDIO_CANOPY'):
            with self.subTest(scene=key):
                if not os.getenv(key):
                    self.skipTest(f'Set {key}')
                before, after = _pair(os.environ[key])
                diff = ImageChops.difference(before, after)
                self.assertIsNone(diff.getbbox())

    @unittest.skipUnless(os.getenv('FFXI_STUDIO_TERRACE'),
                         'Set FFXI_STUDIO_TERRACE')
    def test_terrace(self):
        before, after = _pair(os.environ['FFXI_STUDIO_TERRACE'])
        self.assertEqual(before.size, (1920, 1080))
        for box in ((265, 470, 556, 520), (1172, 475, 1209, 517)):
            with self.subTest(box=box):
                old, new = [sum(im.crop(box).convert('L').histogram()[101:])
                            for im in (before, after)]
                self.assertGreater(old, 100)
                self.assertLess(new, 10)
        paving = (300, 618, 316, 624)
        self.assertEqual(before.crop(paving).tobytes(),
                         after.crop(paving).tobytes())


if __name__ == '__main__':
    unittest.main()
