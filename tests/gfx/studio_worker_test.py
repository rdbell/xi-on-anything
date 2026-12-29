"""Check isolated Studio setup without installing any packages."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from studio import worker  # pylint: disable=wrong-import-position


class WorkerTest(unittest.TestCase):
    """Use disposable tool files and record Git operations."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        shared = Path(tmp.name).resolve()
        self.root = shared / 'worker'
        for path in (shared, self.root):
            (path / 'tools').mkdir(parents=True)
            (path / 'tools/lint.py').touch()
            (path / 'tools/lint_requirements.txt').touch()
        self.patch = shared / 'baseline.patch'
        self.patch.write_bytes(b'baseline')
        self.digest = hashlib.sha256(self.patch.read_bytes()).hexdigest()
        tools = shared / 'build/lint'
        self.launcher = Path('build/lint/venv/bin/pylint')
        for name in ('pylint', 'clang-format'):
            path = tools / 'venv/bin' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'pinned')
            path.chmod(0o755)
        checks = tools / 'checks'
        checks.mkdir()
        (checks / 'checkpatch.pl').write_bytes(b'check')
        lint = mock.patch.multiple(
            worker.lint, ROOT=shared, TOOLS_DIR=tools, VENV_DIR=tools / 'venv',
            REQUIREMENTS=shared / 'tools/lint_requirements.txt',
            CHECKPATCH_DIR=checks,
            CHECKPATCH_FILES={'checkpatch.pl': hashlib.sha256(
                b'check').hexdigest()})
        lint.start()
        self.addCleanup(lint.stop)
        git = mock.patch.object(worker, '_git')
        self.git = git.start()
        self.addCleanup(git.stop)
        self.repo = [str(self.root).encode(), b'commit']

    def prepare(self):
        return worker.prepare(self.root, 'commit', self.patch, self.digest)

    def test_preserve_coordinator_and_wrong_checkout(self):
        with self.assertRaisesRegex(ValueError, 'isolated checkout'):
            worker.prepare(self.root.parent, 'commit')
        self.git.assert_not_called()
        self.git.side_effect = [b'/', *self.repo]
        with self.assertRaisesRegex(ValueError, 'isolated checkout'):
            self.prepare()
        with self.assertRaisesRegex(ValueError, 'commit'):
            worker.prepare(self.root, 'different')
        self.assertFalse((self.root / 'build').exists())

    def test_changed_inputs(self):
        self.git.side_effect = self.repo * 3
        self.patch.write_bytes(b'drift')
        with self.assertRaisesRegex(ValueError, 'patch changed'):
            self.prepare()
        (self.root.parent / 'build/lint/checks/checkpatch.pl').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'pinned lint'):
            self.prepare()
        (self.root / 'tools/lint.py').write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'tool inputs'):
            self.prepare()
        self.assertFalse((self.root / 'build').exists())

    def test_stage_once_and_preserve_private_tools(self):
        self.git.side_effect = [*self.repo, b'', b'', b'']
        self.prepare()
        self.git.assert_called_with(self.root, 'apply', '--index', '-',
                                    data=b'baseline')
        copy = self.root / self.launcher
        original = self.root.parent / self.launcher
        self.assertFalse(copy.samefile(original))
        self.assertEqual(copy.read_bytes(), original.read_bytes())
        self.git.side_effect = [*self.repo, b'dirty', b''] * 2
        self.assertIn('already staged', self.prepare())
        self.git.assert_called_with(self.root, 'apply', '--cached', '--reverse',
                                    '--check', '-', data=b'baseline')
        copy.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'different lint'):
            self.prepare()
        self.assertEqual(copy.read_bytes(), b'other')

    def test_dirty_checkout_without_staged_baseline(self):
        self.git.side_effect = [*self.repo, b'dirty', ValueError('conflict')]
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.prepare()
        self.assertFalse((self.root / 'build').exists())

    def test_crlf_status_needs_identical_raw_blob_and_mode(self):
        name = 'third_party/luajit/src/msvcbuild.bat'
        file = self.root / name
        file.parent.mkdir(parents=True)
        file.write_bytes(b'line\r\n')
        status = b' M ' + name.encode() + b'\0'
        index = b'100644 blob 0\t' + name.encode() + b'\0'
        self.git.side_effect = [*self.repo, status, b'blob', index]
        worker.prepare(self.root, 'commit')
        self.git.side_effect = [*self.repo, status, b'edit', index]
        with self.assertRaisesRegex(ValueError, 'existing changes'):
            worker.prepare(self.root, 'commit')
        file.chmod(0o755)
        self.git.side_effect = [*self.repo, status]
        with self.assertRaisesRegex(ValueError, 'existing changes'):
            worker.prepare(self.root, 'commit')


if __name__ == '__main__':
    unittest.main()
