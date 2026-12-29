"""Check the Studio snapshot handshake without a client or GPU."""

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from studio import capture  # pylint: disable=wrong-import-position


class StudioCaptureTest(unittest.TestCase):
    """Simulate the client's request removal and atomic frame save."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = pathlib.Path(tmp.name)
        self.request = self.folder / 'request'
        self.frame = self.folder / 'frame.xiscene'
        self.target = self.folder / 'dawn.xiscene'
        self.ctl = mock.Mock(return_value={'zone': {'id': 249}})
        self.elapsed = 0
        clock = mock.patch.object(capture, 'time')
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.clock.monotonic.side_effect = lambda: self.elapsed
        self.clock.sleep.side_effect = self.advance

    def advance(self, seconds):
        self.assertGreater(seconds, 0)
        self.elapsed += seconds
        self.assertLessEqual(self.elapsed, 30)

    def test_slow_save(self):
        partial = self.folder / 'temporary'

        def save(seconds):
            if not self.elapsed:
                self.request.unlink()
                partial.write_bytes(b'scene')
            self.advance(seconds)
            self.assertFalse(self.request.exists(), 'duplicate request')
            if self.elapsed >= 11.775:
                partial.rename(self.frame)

        self.clock.sleep.side_effect = save
        capture.capture(self.ctl, self.folder, 'dawn', 249)
        self.assertEqual(self.target.read_bytes(), b'scene')
        self.assertFalse(self.frame.exists())

    def check_timeout(self, state):
        message = f'dawn after 30s.*{state}.*client.log'
        with self.assertRaisesRegex(RuntimeError, message):
            capture.capture(self.ctl, self.folder, 'dawn', 249)
        self.assertEqual(self.elapsed, 30)
        self.assertEqual(self.request.exists(), state == 'pending')
        self.assertFalse(self.target.exists())

    def test_request_timeout(self):
        self.check_timeout('pending')

    def test_save_timeout(self):
        def wait(seconds):
            if self.elapsed >= 20 and self.request.exists():
                self.request.unlink()
            self.advance(seconds)

        self.clock.sleep.side_effect = wait
        self.check_timeout('accepted')

    def test_existing_files(self):
        for path in (self.request, self.frame, self.target):
            with self.subTest(path=path.name):
                path.write_bytes(b'previous')
                with self.assertRaises(FileExistsError):
                    capture.capture(self.ctl, self.folder, 'dawn', 249)
                self.assertEqual(path.read_bytes(), b'previous')
                self.ctl.assert_not_called()
                path.unlink()

    def test_late_frame_from_previous_request(self):
        self.clock.sleep.side_effect = lambda _: self.frame.write_bytes(b'old')
        with self.assertRaisesRegex(RuntimeError, 'before the request'):
            capture.capture(self.ctl, self.folder, 'dawn', 249)
        self.assertEqual(self.frame.read_bytes(), b'old')
        self.assertFalse(self.target.exists())


if __name__ == '__main__':
    unittest.main()
