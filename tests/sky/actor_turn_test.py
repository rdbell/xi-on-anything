"""Check a canopy actor's light at sunrise and sunset.

Copies the character light code out of host/scene.c, builds it with
actor_turn_test.c and runs it with easing on and off. It needs no game data,
GPU or client.
"""

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CC = os.getenv('CC') or shutil.which('clang') or shutil.which('cc')
PARTS = (r'static float scene_day\(', r'static void night_grade\(',
         r'static uint32_t tfactor\(', r'static void state_light\(',
         r'static uint32_t g_mat_color\b', r'static float g_mat_f\b',
         r'static uint32_t char_state\(')


def light_code():
    """Returns the functions and variables a character's state needs."""
    source = (ROOT / 'host/scene.c').read_text(encoding='utf-8')
    found = []
    for part in PARTS:
        end = r'.*?^\}\n' if part.endswith(r'\(') else r'[^\n]*;\n'
        match = re.findall('^' + part + end, source, re.M | re.S)
        if len(match) != 1:
            raise ValueError(f'{len(match)} matches for {part}')
        found += match
    return '\n'.join(found)


@unittest.skipUnless(CC, 'Needs a C compiler')
class ActorTurnTest(unittest.TestCase):
    """Cover both swaps, unmarked actors and actors that share a frame."""

    def test_swap(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = pathlib.Path(tmp) / 'actor_state.inc'
            code.write_text(light_code(), encoding='utf-8')
            binary = pathlib.Path(tmp) / 'actor_turn_test'
            subprocess.run(
                [CC, '-std=gnu11', '-g', '-O1', '-Wall', '-Werror',
                 '-Wno-unused-function', '-fsanitize=address,undefined',
                 '-fno-sanitize-recover=undefined', '-Iruntime',
                 '-Iruntime/portable', '-Ihost',
                 f'-DACTOR_STATE_INC="{code}"', '-o', binary,
                 'tests/sky/actor_turn_test.c', '-lm'],
                check=True, cwd=ROOT, timeout=120)
            for ease in '01':
                with self.subTest(ease=ease):
                    run = subprocess.run(
                        [binary], env=dict(os.environ, FFXI_SKY_EASE=ease),
                        capture_output=True, text=True, timeout=120,
                        check=False)
                    print(run.stdout, end='')
                    self.assertEqual(run.returncode, 0,
                                     run.stdout + run.stderr)


if __name__ == '__main__':
    unittest.main()
