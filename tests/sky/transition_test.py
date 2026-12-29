"""Check that the light stays dim while the sun and moon trade places.

Builds transition_test.c with the system compiler and runs it with easing
on and off. It needs no game data, GPU or client.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CC = os.getenv('CC') or shutil.which('clang') or shutil.which('cc')


@unittest.skipUnless(CC, 'Needs a C compiler')
class TransitionTest(unittest.TestCase):
    """Cover both swaps, normal hours, clock drift and test clocks."""

    def test_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = pathlib.Path(tmp) / 'transition_test'
            subprocess.run(
                [CC, '-std=c11', '-O1', '-Wall', '-Wno-unused-function',
                 '-o', binary, ROOT / 'tests/sky/transition_test.c', '-lm'],
                check=True, timeout=60)
            for ease in '01':
                with self.subTest(ease=ease):
                    run = subprocess.run(
                        [binary], env=dict(os.environ, FFXI_SKY_EASE=ease),
                        capture_output=True, text=True, timeout=60,
                        check=False)
                    self.assertEqual(run.returncode, 0,
                                     run.stdout + run.stderr)


if __name__ == '__main__':
    unittest.main()
