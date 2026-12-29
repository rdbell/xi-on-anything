"""Check Metal water against frozen Scene Studio client views.

Use the local HD packs and set FFXI_STUDIO_VIEWER to the viewer under test.
Set FFXI_STUDIO_WATER and FFXI_STUDIO_COAST to the capture folders below.
Use sunshine and the original 16:9 camera. Save the sky and fixed draws.

Water views
  stilt       238   -8,-2.02,-8,132       11:56
  stilt-dusk  238   -8,-2.02,-8,132       17:06
  shops       238   -50,-2.52,-120,141    11:56
  channel     241   -16,2.98,-49,64       11:56

For the optional shoreline test set FFXI_STUDIO_SHORE to a folder of
views at -8,-2.02,-8,132 in zone 238. Name the 06:30 capture first,
11:56 noon, 18:35 blue and 21:26 moon. Set FFXI_STUDIO_WATER_PACK to
the water.py output. Keep it separate from FFXI_PBR_PACKS.

Set FFXI_STUDIO_WALLS to these Windurst Walls views and set
FFXI_STUDIO_WALLS_PACK to the water.py --zone 239 output.
  grove       239    82,-2.52,-108,128   11:56
  star-night  239   -86,-2.52,54,228     21:26

Coast views
  lock        235   -207,1.98,-159,104    17:06
  mhaura      249   8,-1.38,5,161         11:56
  mhaura-dusk 249   8,-1.38,5,240         17:06
  selbina     248   13,-2.58,-34,124      17:06

Set FFXI_STUDIO_PORTS to these views for the screen edge test.
  s-sea       248   17.5,-1.41,-57,80     17:06
  m-quay      249   -29,-4.02,15,22       17:06

Set FFXI_STUDIO_SOLAR to the folder with this 1920 by 1080 view.
  golden      248   17.5,-1.41,-57,128    17:06

Set FFXI_STUDIO_OVERCAST to these views captured with --weather clouds.
  s-day       248   17.5,-1.41,-57,128    11:56
  s-dusk      248   17.5,-1.41,-57,128    17:06
  s-night     248   17.5,-1.41,-57,128    21:06
  m-port      249   8,-1.38,5,161         11:56
"""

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
WATER = os.getenv('FFXI_STUDIO_WATER')
COAST = os.getenv('FFXI_STUDIO_COAST')
PORTS = os.getenv('FFXI_STUDIO_PORTS')
SOLAR = os.getenv('FFXI_STUDIO_SOLAR')
OVERCAST = os.getenv('FFXI_STUDIO_OVERCAST')
SHORE = os.getenv('FFXI_STUDIO_SHORE')
PACK = os.getenv('FFXI_STUDIO_WATER_PACK')
WALLS = os.getenv('FFXI_STUDIO_WALLS')
WALLS_PACK = os.getenv('FFXI_STUDIO_WALLS_PACK')


def frame(folder, name, *, water, ocean=False, pack=None):
    """Keep both water switches independent of the caller's environment."""
    scene = pathlib.Path(folder) / f'{name}.xiscene'
    env = dict(os.environ, FFXI_PBR_WATER=str(int(water)),
               FFXI_PBR_OCEAN=str(int(ocean)), FFXI_PBR_SYNC='1')
    if pack:
        env['FFXI_PBR_PACKS'] = pack + ':' + env['FFXI_PBR_PACKS']
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / 'frame.png'
        subprocess.run([VIEWER, scene, path, '--frames=32'], env=env,
                       check=True, timeout=60)
        with Image.open(path) as image:
            return image.convert('RGB')


def render(folder, name, pack=None):
    """Toggle the shoreline pack alone when comparing two water paths."""
    return (frame(folder, name, water=bool(pack)),
            frame(folder, name, water=True, pack=pack))


def region(image, box):
    """Scale a reference crop from the native 1920 by 1080 capture."""
    sx = image.width / 1920
    sy = image.height / 1080
    left, top, right, bottom = box
    return image.crop((left * sx, top * sy, right * sx, bottom * sy))


def mean(image, box):
    return ImageStat.Stat(region(image, box)).mean


def changed_fraction(diff):
    """Count pixels where any channel changed by more than four levels."""
    red, green, blue = diff.split()
    peak = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return sum(peak.histogram()[5:]) / (diff.width * diff.height)


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class StudioWaterTest(unittest.TestCase):
    """Only flat water should pick up the sky and nearby buildings."""

    @unittest.skipUnless(WALLS and WALLS_PACK, 'Set the Walls test paths')
    def test_walls(self):
        for view in ('grove', 'star-night'):
            with self.subTest(view=view):
                diff = ImageChops.difference(*render(WALLS, view, WALLS_PACK))
                self.assertLess(max(mean(diff, (0, 0, 1920, 330))), .01)
                self.assertGreater(min(mean(diff, (620, 630, 1400, 810))), 6)
                if view == 'grove':
                    # Lifting this surface spills onto the far bank.
                    bank = mean(diff, (1542, 592, 1564, 597))
                    self.assertLess(max(bank), 4)

    @unittest.skipUnless(SHORE and PACK, 'Set the shoreline test paths')
    def test_shoreline(self):
        for view in ('first', 'moon', 'blue', 'noon'):
            with self.subTest(view=view):
                diff = ImageChops.difference(*render(SHORE, view, PACK))
                surface = mean(diff, (420, 620, 1320, 830))
                if view == 'noon':
                    # The game already draws this surface in daylight.
                    self.assertLess(max(surface), .5)
                else:
                    self.assertGreater(min(surface), 3)
                self.assertLess(max(mean(diff, (0, 0, 1920, 330))), .01)
                self.assertLess(max(mean(diff, (0, 942, 1920, 1080))), .01)

    @unittest.skipUnless(WATER, 'Set FFXI_STUDIO_WATER')
    def test_boardwalk(self):
        for view in ('stilt', 'stilt-dusk'):
            with self.subTest(view=view):
                before, after = render(WATER, view)
                diff = ImageChops.difference(before, after)
                sky = (210, 0, 1700, 230)
                boards = (0, 960, 1920, 1080)
                self.assertIsNone(region(diff, sky).getbbox(), 'sky changed')
                self.assertIsNone(region(diff, boards).getbbox(),
                                  'foreground changed')
                if view == 'stilt':
                    canopy = (250, 565, 760, 700)
                    self.assertGreater(min(mean(diff, canopy)), 12)
                else:
                    sunset = (1080, 696, 1240, 792)
                    red, _, blue = mean(after, sunset)
                    self.assertGreater(red, blue + 15)
                    self.assertGreater(red, mean(before, sunset)[0] + 8)

    @unittest.skipUnless(WATER, 'Set FFXI_STUDIO_WATER')
    def test_shop_shade(self):
        diff = ImageChops.difference(*render(WATER, 'shops'))
        shade = (110, 590, 240, 610)
        open_water = (520, 570, 960, 710)
        self.assertLess(mean(diff, shade)[2], 12, 'blue sky under the hut')
        self.assertGreater(min(mean(diff, open_water)), 10)

    @unittest.skipUnless(COAST, 'Set FFXI_STUDIO_COAST')
    def test_lock(self):
        diff = ImageChops.difference(*render(COAST, 'lock'))
        gate = (985, 655, 1060, 746)
        edge = (0, 690, 45, 810)
        self.assertLess(mean(diff, gate)[0], 14, 'sky below the closed gate')
        self.assertLess(mean(diff, edge)[0], 10, 'bright screen edge')
        self.assertGreater(max(mean(diff, (645, 600, 1190, 730))), 1)

    @unittest.skipUnless(WATER, 'Set FFXI_STUDIO_WATER')
    def test_untagged_channel(self):
        diff = ImageChops.difference(*render(WATER, 'channel'))
        self.assertIsNone(diff.getbbox())

    @unittest.skipUnless(COAST, 'Set FFXI_STUDIO_COAST')
    def test_layered_ocean(self):
        before, water = render(COAST, 'mhaura')
        ocean = frame(COAST, 'mhaura', water=False, ocean=True)
        # Repeated Mhaura renders vary by up to 0.0031 levels per channel
        # on average. Also bound local changes that the mean could hide.
        for switch, result in [('water', water), ('ocean', ocean)]:
            with self.subTest(switch=switch):
                diff = ImageChops.difference(before, result)
                self.assertLess(max(ImageStat.Stat(diff).mean), .01)
                self.assertLess(changed_fraction(diff), .0002)

    @unittest.skipUnless(COAST, 'Set FFXI_STUDIO_COAST')
    def test_harbor_reflections(self):
        # Mhaura reflects the opposite wall. Selbina faces the open sky.
        views = [
            ('mhaura', (300, 620, 760, 800), (1560, 740, 1920, 1080)),
            ('mhaura-dusk', (750, 576, 1400, 720), (0, 900, 150, 1050)),
            ('selbina', (532, 688, 906, 918), (1620, 656, 1890, 820)),
        ]
        for name, surface, pier in views:
            with self.subTest(view=name):
                before = frame(COAST, name, water=True)
                after = frame(COAST, name, water=True, ocean=True)
                diff = ImageChops.difference(before, after)
                self.assertLess(max(mean(diff, (0, 0, 1920, 380))), .01)
                self.assertLess(max(mean(diff, pier)), .01)
                self.assertGreater(max(mean(diff, surface)), 1)
                self.assertGreater(changed_fraction(region(diff, surface)), .05)
                if name == 'mhaura':
                    # The reflected wall darkens the water to the left edge.
                    wall = (0, 560, 12, 834)
                    self.assertLess(mean(after, wall)[1],
                                    mean(before, wall)[1] - 24)

    @unittest.skipUnless(OVERCAST, 'Set FFXI_STUDIO_OVERCAST')
    def test_overcast_harbors(self):
        for view in ('s-day', 's-dusk', 's-night', 'm-port'):
            with self.subTest(view=view):
                before = frame(OVERCAST, view, water=True)
                after = frame(OVERCAST, view, water=True, ocean=True)
                diff = ImageChops.difference(before, after)
                # Using the offset cloud layer to light the town changes
                # the stone and timber above the waterline.
                self.assertLess(max(mean(diff, (0, 0, 1920, 480))), .02)
                sea = region(diff, (90, 560, 710, 740))
                self.assertGreater(changed_fraction(sea), .65)
                if view == 's-dusk':
                    # Overcast skies still supply a directional light.
                    sun = region(after, (830, 575, 1030, 740))
                    red = sun.getchannel('R').histogram()
                    bright = sum(red[180:])
                    self.assertLess(bright, sun.width * sun.height / 100)

    @unittest.skipUnless(SOLAR, 'Set FFXI_STUDIO_SOLAR')
    def test_sun_visibility(self):
        path = pathlib.Path(SOLAR) / 'golden.xiscene'
        scene = plistlib.loads(path.read_bytes())
        self.assertEqual(scene['weather'], 1)
        self.assertFalse(scene.get('depth16'))
        # Slide an opaque edge across the sun at (960, 331). Keep the
        # original sky, light and waves identical for all three frames.
        levels = []
        with tempfile.TemporaryDirectory() as tmp:
            for edge in (948, 960, 972):
                depth = bytearray(struct.pack('<f', 1.) * (1920 * 1080))
                for y in range(319, 344):
                    start = (1920 * y + 948) * 4
                    row = struct.pack('<f', .98) * (edge - 948)
                    depth[start:start + len(row)] = row
                scene['backdropDepth'] = bytes(depth)
                data = plistlib.dumps(scene, fmt=plistlib.FMT_BINARY)
                (pathlib.Path(tmp) / 'edge.xiscene').write_bytes(data)
                water = frame(tmp, 'edge', water=True, ocean=True)
                levels.append(mean(water, (830, 575, 1030, 740))[0])
        self.assertGreater(levels[0], levels[1] + 4)
        self.assertGreater(levels[1], levels[2] + 4)

    @unittest.skipUnless(PORTS, 'Set FFXI_STUDIO_PORTS')
    def test_harbor_edges(self):
        before = frame(PORTS, 's-sea', water=True)
        after = frame(PORTS, 's-sea', water=True, ocean=True)
        for x in (0, 1908):
            with self.subTest(x=x):
                sea = (x, 552, x + 12, 925)
                self.assertGreater(mean(after, sea)[0],
                                   mean(before, sea)[0] + 15,
                                   'sunset reflection cut off at the edge')

        before = frame(PORTS, 'm-quay', water=True)
        after = frame(PORTS, 'm-quay', water=True, ocean=True)
        shade = (1908, 595, 1920, 780)
        self.assertLess(mean(ImageChops.difference(before, after), shade)[0],
                        14, 'sunset leaking under the quay')


if __name__ == '__main__':
    unittest.main()
