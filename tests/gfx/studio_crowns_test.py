"""Check Windurst crown shading with local 1080p Metal captures and packs.

Set FFXI_STUDIO_CITIES to the folder with the 20:56 boardwalk and Southern
San d'Oria counter captures. Set FFXI_STUDIO_CHANNEL to the noon Windurst
Woods channel scene and FFXI_STUDIO_WATERS to the Windurst Waters shops scene.
Use FFXI_STUDIO_VIEWER to override build/scene-studio.
"""

import functools
import os
import pathlib
import plistlib
import struct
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


@functools.lru_cache(maxsize=None)
def _pair(scene, *options):
    """Render the same capture with the option off, then on."""
    env = dict(os.environ, FFXI_PBR_SYNC='1')
    with tempfile.TemporaryDirectory() as folder:
        def frame(mode):
            path = pathlib.Path(folder) / f'{mode}.png'
            subprocess.run([VIEWER, scene, path, '--frames=32', *options],
                           env=dict(env, FFXI_PBR_CROWNS=mode),
                           check=True, timeout=60)
            with Image.open(path) as image:
                return image.convert('RGB')

        return frame('0'), frame('1')


def _flip(scene, path, strength, sign):
    """Copy a capture with black light and a new shadow strength.

    Only the crowns still follow the light's direction.
    """
    with open(scene, 'rb') as source:
        data = plistlib.load(source)
    shadow = bytearray(data['shadow'])
    direction = struct.unpack_from('<3f', shadow, 12)
    struct.pack_into('<3f', shadow, 12, *(sign * x for x in direction))
    struct.pack_into('<f', shadow, 60, strength)
    data['shadow'] = bytes(shadow)
    instances = bytearray(data['instances'])
    for start in range(0, len(instances), 256):
        for color in (144, 176):
            struct.pack_into('<3f', instances, start + color, 0, 0, 0)
    data['instances'] = bytes(instances)
    with open(path, 'wb') as output:
        plistlib.dump(data, output, fmt=plistlib.FMT_BINARY)


def _light(image, box):
    """Average out single leaves to measure the broad light and dark."""
    size = (box[2] - box[0]) // 40, (box[3] - box[1]) // 40
    crop = image.crop(box).convert('L').resize(size, Image.Resampling.BOX)
    return ImageStat.Stat(crop)


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class CrownsTest(unittest.TestCase):
    """Layer the crowns and leave their outlines and other art alone."""

    def _same(self, before, after):
        self.assertIsNone(ImageChops.difference(before, after).getbbox())

    @unittest.skipUnless(CITIES, 'Set FFXI_STUDIO_CITIES')
    def test_night(self):
        scene = pathlib.Path(CITIES) / 'boardwalk.xiscene'
        before, after = _pair(scene)
        self.assertEqual(before.size, (1920, 1080))
        deck = (300, 700, 1400, 1060)
        self._same(before.crop(deck), after.crop(deck))
        crowns = (330, 0, 1500, 300)
        old, new = [_light(im, crowns) for im in (before, after)]
        self.assertGreater(new.stddev[0], old.stddev[0] * 1.15)
        self.assertLess(abs(new.mean[0] - old.mean[0]), 3)

    @unittest.skipUnless(os.getenv('FFXI_STUDIO_CHANNEL'),
                         'Set FFXI_STUDIO_CHANNEL')
    def test_noon(self):
        before, after = _pair(os.environ['FFXI_STUDIO_CHANNEL'])
        self.assertEqual(before.size, (1920, 1080))
        crown = (600, 20, 1240, 340)
        old, new = [_light(im, crown) for im in (before, after)]
        self.assertGreater(new.stddev[0], old.stddev[0] * 1.05)
        self.assertLess(abs(new.mean[0] - old.mean[0]), 8)

    @unittest.skipUnless(CITIES, 'Set FFXI_STUDIO_CITIES')
    def test_swap(self):
        """Shadow strength is zero when the sun and moon trade places."""
        source = pathlib.Path(CITIES) / 'boardwalk.xiscene'

        def moved(folder, strength):
            """Share of crown pixels that follow the light, off and on."""
            frames = []
            for sign in (1, -1):
                scene = pathlib.Path(folder) / f'{strength}{sign}.xiscene'
                _flip(source, scene, strength, sign)
                frames.append(_pair(scene))
            shares = []
            for first, second in zip(*frames):
                change = ImageChops.difference(first, second).convert('L')
                counts = change.crop((330, 0, 1500, 300)).histogram()
                shares.append(sum(counts[2:]) / sum(counts))
            return shares

        with tempfile.TemporaryDirectory() as folder:
            still = moved(folder, 0)
            full = moved(folder, 1)
        # A few pixels follow the light without the crowns.
        self.assertLess(max(still), .01)
        self.assertLess(full[0], .01)
        self.assertGreater(full[1], .05)

    @unittest.skipUnless(CITIES, 'Set FFXI_STUDIO_CITIES')
    def test_outlines(self):
        self._same(*_pair(pathlib.Path(CITIES) / 'boardwalk.xiscene',
                          '--debug=3'))

    def test_controls(self):
        scenes = [os.getenv('FFXI_STUDIO_WATERS')]
        if CITIES:
            scenes.append(pathlib.Path(CITIES) / 'counter.xiscene')
        for scene in filter(None, scenes):
            with self.subTest(scene=scene):
                self._same(*_pair(scene))


if __name__ == '__main__':
    unittest.main()
