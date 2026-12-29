"""Check a character's light under Yuhtunga's canopy.

The area lookup needs only a C compiler. The light test needs Metal and the
objects from the gfxtest build.
"""

import glob
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
OBJECTS = [o for o in glob.glob(str(ROOT / 'build/gfxtest/*.o'))
           if not o.endswith('gfx_test.o')]


class ActorAreaTest(unittest.TestCase):
    """Find an actor's area in a small guest window."""

    def test_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = pathlib.Path(tmp) / 'actor_area_test'
            subprocess.run(
                [os.getenv('CC', 'cc'), '-std=c11', '-g', '-Wall', '-Werror',
                 '-fsanitize=address,undefined', '-Iruntime',
                 '-Iruntime/portable', '-Ihost', '-o', binary,
                 'tests/gfx/actor_area_test.c'], check=True, cwd=ROOT)
            subprocess.run([binary], check=True, timeout=60)


@unittest.skipUnless(sys.platform == 'darwin' and OBJECTS,
                     'Run build_posix.py gfxtest first')
class ActorLightTest(unittest.TestCase):
    """Draw a covered character at the captured hours."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'tools'))
        import build_posix  # pylint: disable=import-outside-toplevel
        from pbr import pbr_model_export as models  # pylint: disable=import-outside-toplevel

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.mats = pathlib.Path(tmp.name) / 'pack/materials'
        cls.mats.mkdir(parents=True)
        key = models.hash_tex(1, 1, 21, struct.pack('<I', 0xff818181))
        (cls.mats / f'{key:016x}_albedo.png').write_bytes(
            models.encode_png_rgba(1, 1, bytes([110, 110, 110, 255])))
        (cls.mats / f'{key:016x}.mat').write_text('rough=1\n',
                                                  encoding='ascii')
        cls.binary = pathlib.Path(tmp.name) / 'actor_light_test'
        flags, libs = build_posix.sdl()
        subprocess.run(
            [*build_posix.CC, *build_posix.CFLAGS, *flags, '-o', cls.binary,
             ROOT / 'tests/gfx/actor_light_test.c', *OBJECTS, *libs,
             *build_posix.GFX_LIBS], check=True, cwd=ROOT)

    def _run(self, mode):
        subprocess.run([self.binary], check=True, timeout=60,
                       env=dict(os.environ, FFXI_CANOPY_LIGHT=mode,
                                FFXI_PBR_PACKS=str(self.mats.parent),
                                FFXI_PBR_GLOBAL='0', FFXI_PBR_SYNC='1'))

    def test_off_keeps_old_light(self):
        self._run('0')

    def test_on_is_steady(self):
        self._run('1')


if __name__ == '__main__':
    unittest.main()
