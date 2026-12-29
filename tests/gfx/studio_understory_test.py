"""Check the steady light under Yuhtunga's canopy.

The first test needs only Metal and the objects from the gfxtest build.
For the others set FFXI_STUDIO_JUNGLE to a folder with the 11:05, 11:25,
12:35 and 12:55 captures: prehigh, higham, highpm and posthigh.
"""

import glob
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

try:
    from PIL import Image
    from PIL import ImageStat
except ImportError:
    Image = None

ROOT = pathlib.Path(__file__).resolve().parents[2]
VIEWER = os.getenv('FFXI_STUDIO_VIEWER', ROOT / 'build/scene-studio')
JUNGLE = os.getenv('FFXI_STUDIO_JUNGLE')
OBJECTS = [o for o in glob.glob(str(ROOT / 'build/gfxtest/*.o'))
           if not o.endswith('gfx_test.o')]


def _render(folder, name, mode):
    path = pathlib.Path(folder) / f'{name}-{mode}.png'
    env = dict(os.environ, FFXI_CANOPY_LIGHT=mode, FFXI_PBR_SYNC='1')
    subprocess.run([VIEWER, pathlib.Path(JUNGLE) / f'{name}.xiscene', path,
                    '--frames=32'], env=env, check=True, timeout=90,
                   stdout=subprocess.DEVNULL)
    with Image.open(path) as image:
        return image.convert('RGB')


class UnderstoryTest(unittest.TestCase):
    """Keep one light all day, with the characters' shadows on it."""

    @unittest.skipUnless(sys.platform == 'darwin' and OBJECTS,
                         'Run build_posix.py gfxtest first')
    def test_character(self):
        sys.path.insert(0, str(ROOT / 'tools'))
        import build_posix  # pylint: disable=import-outside-toplevel
        from pbr import pbr_model_export as models  # pylint: disable=import-outside-toplevel

        flags, libs = build_posix.sdl()
        with tempfile.TemporaryDirectory() as tmp:
            mats = pathlib.Path(tmp) / 'pack/materials'
            mats.mkdir(parents=True)
            key = models.hash_tex(1, 1, 21, struct.pack('<I', 0x200000ff))
            (mats / f'{key:016x}_albedo.png').write_bytes(
                models.encode_png_rgba(1, 1, bytes([64, 160, 64, 255])))
            (mats / f'{key:016x}.mat').write_text(
                'foliage=1\nkeep_alpha=1\n', encoding='ascii')
            binary = pathlib.Path(tmp) / 'understory_test'
            subprocess.run(
                [*build_posix.CC, *build_posix.CFLAGS, *flags, '-o', binary,
                 ROOT / 'tests/gfx/understory_test.c', *OBJECTS, *libs,
                 *build_posix.GFX_LIBS], check=True, cwd=ROOT)
            for mode in '01':
                with self.subTest(mode=mode):
                    subprocess.run([binary], check=True, timeout=60,
                                   env=dict(os.environ,
                                            FFXI_CANOPY_LIGHT=mode,
                                            FFXI_PBR_PACKS=str(mats.parent),
                                            FFXI_PBR_GLOBAL='0',
                                            FFXI_PBR_SYNC='1'))

    @unittest.skipUnless(Image and JUNGLE and os.getenv('FFXI_PBR_PACKS'),
                         'Set FFXI_STUDIO_JUNGLE and FFXI_PBR_PACKS')
    def test_hours(self):
        names = ('prehigh', 'higham', 'highpm', 'posthigh')
        with tempfile.TemporaryDirectory() as tmp:
            frames = {(n, m): _render(tmp, n, m)
                      for n in names for m in '01'}
        light = {k: ImageStat.Stat(f.convert('L')).mean[0]
                 for k, f in frames.items()}
        for name in ('prehigh', 'posthigh'):
            self.assertEqual(frames[name, '0'].tobytes(),
                             frames[name, '1'].tobytes())
        for a, b in (('prehigh', 'higham'), ('posthigh', 'highpm')):
            self.assertGreater(light[a, '0'] - light[b, '0'], 15)
            self.assertLess(abs(light[a, '1'] - light[b, '1']), 3)


if __name__ == '__main__':
    unittest.main()
