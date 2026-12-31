"""Check Valkurm Dunes materials in 1080p Metal captures.

Set FFXI_STUDIO_VALKURM to the capture.py --valkurm folder and FFXI_PBR_PACKS
to the matching materials. FFXI_STUDIO_CAPE can point to a Cape Teriggan
beach capture. FFXI_STUDIO_VIEWER overrides build/scene-studio.
"""

import os
import pathlib
import plistlib
import subprocess
import tempfile
import unittest

try:
    from PIL import Image
    from PIL import ImageChops
    from PIL import ImageFilter
    from PIL import ImageStat
except ImportError:
    Image = None

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_VIEWER = os.getenv('FFXI_STUDIO_VIEWER', _ROOT / 'build/scene-studio')
_VALKURM = os.getenv('FFXI_STUDIO_VALKURM')
_CAPE = os.getenv('FFXI_STUDIO_CAPE')
_FLAG = 'FFXI_PBR_VALKURM'
_PALMS = os.getenv('FFXI_STUDIO_PALMS')
_PACK = os.getenv('FFXI_STUDIO_GROVE_PACK')
_DETAIL = os.getenv('FFXI_STUDIO_DETAIL_PACK')


def _render(scene, mode=None, debug=0, wind=None, pack=None, **settings):
    env = dict(os.environ, FFXI_PBR_SYNC='1', **settings)
    if pack:
        env['FFXI_PBR_PACKS'] += os.pathsep + pack
    env.pop(_FLAG, None)
    if mode is not None:
        env[_FLAG] = mode
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / 'frame.png'
        cmd = [_VIEWER, scene, path, '--frames=32', f'--debug={debug}']
        if wind is not None:
            cmd.append(f'--wind={wind}')
        subprocess.run(cmd, check=True, env=env, timeout=90,
                       stdout=subprocess.DEVNULL)
        with Image.open(path) as image:
            return image.convert('RGB')


def _sea(scene, mode='1', *, wind=1, ocean=True, water=True):
    return _render(scene, mode, wind=wind,
                   FFXI_PBR_SKY='1', FFXI_PBR_CLOUDS='1',
                   FFXI_PBR_OCEAN=str(int(ocean)),
                   FFXI_PBR_WATER=str(int(water)))


def _contrast(image):
    # Measure relief at play distance. Fine grain can shimmer in motion.
    gray = image.convert('L')
    blurred = gray.filter(ImageFilter.GaussianBlur(12))
    return ImageStat.Stat(ImageChops.difference(gray, blurred)).mean[0]


def _clipped(image):
    red, green, blue = image.split()
    peak = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    return sum(peak.histogram()[252:]) / (image.width * image.height)


def _brightness(image):
    return ImageStat.Stat(image.convert('L')).mean[0]


def _warmth(image):
    red, _, blue = ImageStat.Stat(image).mean
    return red - blue


@unittest.skipUnless(Image and os.getenv('FFXI_PBR_PACKS'),
                     'Requires Pillow and FFXI_PBR_PACKS')
class ValkurmTest(unittest.TestCase):
    """Keep the coast treatment local to Valkurm and off by default."""

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_default_off(self):
        scene = pathlib.Path(_VALKURM) / 'gate.xiscene'
        diff = ImageChops.difference(_render(scene), _render(scene, '0'))
        self.assertIsNone(diff.getbbox())

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_sand_and_sky(self):
        for name in ('gate', 'wreck', 'ridge'):
            with self.subTest(scene=name):
                scene = pathlib.Path(_VALKURM) / f'{name}.xiscene'
                before, after = [_render(scene, mode) for mode in '01']
                self.assertEqual(before.size, (1920, 1080))
                diff = ImageChops.difference(before, after)
                self.assertIsNone(diff.crop((0, 0, 1920, 150)).getbbox())
                sand = (220, 800, 1700, 1040)
                old, new = before.crop(sand), after.crop(sand)
                self.assertGreater(_contrast(new), _contrast(old) * 1.5)
                self.assertGreater(_brightness(new), _brightness(old) * .85)
                if name == 'wreck':
                    self.assertLess(_clipped(new), .05)
                    cliff = (1110, 323, 1718, 448)
                    self.assertGreater(_contrast(after.crop(cliff)),
                                       _contrast(before.crop(cliff)) * 1.05)

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_timber(self):
        for name, box in (('hull', (12, 240, 770, 885)),
                          ('stockade', (190, 415, 702, 650))):
            with self.subTest(scene=name):
                scene = pathlib.Path(_VALKURM) / f'{name}.xiscene'
                old, new = [_render(scene, mode).crop(box) for mode in '01']
                self.assertGreater(_warmth(new), _warmth(old) + 8)
                self.assertGreater(_contrast(new), _contrast(old) * .9)

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_surf(self):
        scene = pathlib.Path(_VALKURM) / 'shallows.xiscene'
        foam = (1010, 525, 1810, 760)
        dry = (30, 950, 600, 1070)
        before = _render(scene, '0', wind=1)
        start, end, hold = [_render(scene, '1', wind=t) for t in (1, 1.5, 1.5)]
        self.assertGreater(_contrast(start.crop(foam)),
                           _contrast(before.crop(foam)) * 1.5)
        motion = ImageChops.difference(start, end)
        self.assertGreater(min(ImageStat.Stat(motion.crop(foam)).mean), 1)
        self.assertIsNone(motion.crop(dry).getbbox())
        self.assertIsNone(ImageChops.difference(end, hold).crop(foam).getbbox())

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_breakers(self):
        scene = pathlib.Path(_VALKURM) / 'shallows.xiscene'
        coast = _sea(scene, ocean=False)
        start, end, hold = [_sea(scene, wind=t) for t in (1, 1.5, 1.5)]
        diff = ImageChops.difference(coast, start)
        motion = ImageChops.difference(start, end)
        still = ImageChops.difference(end, hold)
        # The coast alone already moves the foam near the tide line.
        sea = (900, 520, 1780, 606)
        foam = (1120, 665, 1810, 750)
        self.assertGreater(_contrast(start.crop(sea)),
                           _contrast(coast.crop(sea)) * 1.3)
        for name, box in (('sea', sea), ('foam', foam)):
            with self.subTest(region=name):
                change = ImageStat.Stat(diff.crop(box)).mean
                movement = ImageStat.Stat(motion.crop(box)).mean
                self.assertGreater(min(change), 10)
                self.assertGreater(min(movement), 6)
                self.assertIsNone(still.crop(box).getbbox())
        for box in ((0, 0, 1920, 480), (0, 940, 1920, 1080)):
            with self.subTest(box=box):
                self.assertIsNone(diff.crop(box).getbbox())
                self.assertIsNone(motion.crop(box).getbbox())

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_ocean_switches(self):
        scene = pathlib.Path(_VALKURM) / 'shallows.xiscene'
        coast = _sea(scene, ocean=False)
        disabled = _sea(scene, water=False)
        self.assertIsNone(ImageChops.difference(coast, disabled).getbbox())
        original = _sea(scene, '0', ocean=False)
        for mode in (None, '0'):
            with self.subTest(valkurm=mode):
                diff = ImageChops.difference(original, _sea(scene, mode))
                self.assertIsNone(diff.getbbox())

    @unittest.skipUnless(_VALKURM, 'Set FFXI_STUDIO_VALKURM')
    def test_ocean_needs_sky_and_tide(self):
        scene = pathlib.Path(_VALKURM) / 'shallows.xiscene'
        with scene.open('rb') as stream:
            frame = plistlib.load(stream)
        no_sky = frame.copy()
        del no_sky['skyMesh']
        # The tide strip has no texture. Keep the clouds and early draws.
        draws = frame['extra']
        before = frame.get('before', 0)
        textured = [d for d in draws[before:] if d['images'][0]]
        no_tide = dict(frame, extra=draws[:before] + textured)
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'beach.xiscene'
            for name, data in (('sky', no_sky), ('tide', no_tide)):
                with self.subTest(missing=name):
                    with path.open('wb') as stream:
                        plistlib.dump(data, stream, fmt=plistlib.FMT_BINARY)
                    coast = _sea(path, ocean=False)
                    diff = ImageChops.difference(coast, _sea(path))
                    self.assertIsNone(diff.getbbox())

    @unittest.skipUnless(_PALMS and _PACK, 'Set the palm views and grove pack')
    def test_palms(self):
        for name in ('grove', 'dynamis'):
            scene = pathlib.Path(_PALMS) / f'{name}.xiscene'
            with scene.open('rb') as stream:
                frame = plistlib.load(stream)
            draws = frame['extra'][:frame.get('before', 0)]
            sheets = {draw['images'][0] for draw in draws} - {0}
            self.assertIn(0x0702817f8bb2d53e,
                          {frame['textures'][i-1]['hash'] for i in sheets})
            coast = _render(scene, '1')
            grove = _render(scene, '1', pack=_PACK)
            diff = ImageChops.difference(coast, grove)
            if name == 'dynamis':
                self.assertLess(max(ImageStat.Stat(diff).mean), .001)
                continue
            canopy = diff.crop((560, 0, 1260, 330))
            self.assertGreater(_brightness(canopy), 6)
            sky = diff.crop((0, 0, 180, 205))
            self.assertLess(_brightness(sky), .01)
            # Ground cover must disappear before the distant dunes do.
            horizon = diff.crop((0, 333, 420, 462))
            self.assertLessEqual(max(x[1] for x in horizon.getextrema()), 8)
            off = ImageChops.difference(_render(scene),
                                        _render(scene, pack=_PACK))
            self.assertLess(_brightness(off), .001)

    @unittest.skipUnless(_VALKURM and _PALMS and _PACK and _DETAIL,
                         'Set both capture folders and both Valkurm packs')
    def test_detail_pack(self):
        views = ((_PALMS, 'bark', (360, 724, 1350, 960)),
                 (_VALKURM, 'hull', (12, 240, 770, 885)),
                 (_VALKURM, 'stockade', (190, 415, 702, 650)))
        for folder, name, box in views:
            with self.subTest(view=name):
                scene = pathlib.Path(folder) / f'{name}.xiscene'
                grove, detail = [_render(scene, '1', pack=p).crop(box)
                                 for p in (_PACK, _DETAIL)]
                if name == 'bark':
                    # Frond shadows reach the sand in front of the trees.
                    self.assertLess(_brightness(detail), _brightness(grove) - 8)
                else:
                    diff = ImageChops.difference(grove, detail)
                    self.assertGreater(_brightness(diff), 2)
                off = ImageChops.difference(_render(scene, '0', pack=_PACK),
                                            _render(scene, '0', pack=_DETAIL))
                self.assertLess(_brightness(off), .001)

    @unittest.skipUnless(_CAPE, 'Set FFXI_STUDIO_CAPE')
    def test_shared_sand(self):
        before, after = [_render(_CAPE, mode) for mode in '01']
        diff = ImageChops.difference(before, after)
        # Lighting varies slightly between identical renders.
        self.assertLess(max(ImageStat.Stat(diff).mean), .001)
        normals = [_render(_CAPE, mode, debug=1) for mode in '01']
        self.assertIsNone(ImageChops.difference(*normals).getbbox())


if __name__ == '__main__':
    unittest.main()
