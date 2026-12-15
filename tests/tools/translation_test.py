"""Test full translation reuse without a game installation."""

import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'recomp'))
import recomp  # pylint: disable=wrong-import-position


class TranslationTest(unittest.TestCase):
    """Exercise the command line with a small stand-in for code generation."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.out = self.root / 'out'
        self.args = ['recomp.py', '--all', '--out', str(self.out)]
        for option in ('image', 'meta', 'patches', 'retail'):
            path = self.root / option
            path.write_bytes(b'input')
            self.args.extend(['--' + option, str(path)])

    @staticmethod
    def emit(args, output):
        pathlib.Path(args.out).mkdir(exist_ok=True)
        output.write('funcs.h', 'header\n')
        output.write('funcs_000.c', 'chunk\n')
        with output.table() as table:
            table.write('table\n')

    def generated(self, *extra):
        """Whether this invocation ran the translator."""
        run = mock.Mock(side_effect=self.emit)
        with mock.patch.object(sys, 'argv', self.args + list(extra)), \
             mock.patch.object(recomp, 'translate', run):
            recomp.main()
            return run.called

    def test_hit_preserves_files(self):
        self.assertTrue(self.generated())
        times = {p: p.stat().st_mtime_ns for p in self.out.iterdir()}
        self.assertFalse(self.generated())
        self.assertEqual(times, {p: p.stat().st_mtime_ns for p in times})

    def test_switch_compilers(self):
        with mock.patch.dict(os.environ, XI_CC='zig cc', XI_CXX='zig c++',
                             XI_MARCH='native'):
            self.assertTrue(self.generated())
            self.assertFalse(self.generated())
            os.environ.update(XI_CC='clang', XI_CXX='clang++')
            del os.environ['XI_MARCH']
            self.assertFalse(self.generated())
            os.environ['XI_TRANSLATE_FAST'] = 'changed'
            self.assertTrue(self.generated())

    def test_input_bytes(self):
        self.assertTrue(self.generated())
        for name in ('image', 'meta', 'patches', 'retail'):
            with self.subTest(name=name):
                path = self.root / name
                old = path.stat()
                path.write_bytes(b'other')
                os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
                self.assertTrue(self.generated())
                self.assertFalse(self.generated())

    def test_configuration(self):
        self.assertTrue(self.generated())
        for option in ('--wraps', '--hooks', '--module', '--chunk'):
            self.args.extend([option, '2'])
            self.assertTrue(self.generated())
        with mock.patch.dict(os.environ, {'XI_RECOMP_X87CMP': 'changed'}):
            self.assertTrue(self.generated())
        self.assertTrue(self.generated())
        with mock.patch.object(recomp.pefile, '__version__', 'other'):
            self.assertTrue(self.generated())

    def test_translator_sources(self):
        folder = self.root / 'recomp'
        folder.mkdir()
        tools = self.root / 'tools'
        tools.mkdir()
        source = folder / 'recomp.py'
        helper = tools / 'unpack.py'
        helper.write_bytes(b'')
        with mock.patch.object(recomp, '__file__', str(source)):
            self.assertTrue(self.generated())
            for path in (source, folder / 'x86c.py', helper):
                path.write_bytes(b'changed')
                self.assertTrue(self.generated())

    def test_output_damage(self):
        self.assertTrue(self.generated())
        for path in list(self.out.iterdir()):
            with self.subTest(name=path.name):
                path.write_bytes(b'\xff')
                self.assertTrue(self.generated())
                path.unlink()
                self.assertTrue(self.generated())
        (self.out / 'funcs_001.c').write_bytes(b'leftover')
        self.assertTrue(self.generated())

    def test_failed_translation(self):
        with mock.patch.object(sys, 'argv', self.args), \
             mock.patch.object(recomp, 'translate', side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                recomp.main()
        self.assertTrue(self.generated())

    def test_explicit_runs(self):
        self.assertTrue(self.generated())
        self.assertTrue(self.generated('--stats'))
        self.assertTrue(self.generated('--stats'))
        self.args.remove('--all')
        self.assertTrue(self.generated('--functions', '10'))
        self.assertTrue(self.generated('--functions', '10'))


if __name__ == '__main__':
    unittest.main()
