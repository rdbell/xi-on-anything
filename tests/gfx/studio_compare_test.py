"""Test paired Studio timing and image measurements without a GPU."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from studio import compare  # pylint: disable=wrong-import-position


class CompareTest(unittest.TestCase):
    """Run the batch loop with a deterministic viewer."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / 'report'
        self.profiles = dict(bare={'FFXI_PBR_PACKS': '',
                                   'FFXI_PBR_GEOMETRY': ''},
                             hd={'FFXI_PBR_PACKS': 'maps',
                                 'FFXI_PBR_GEOMETRY': 'geo'})
        self.calls = []
        self.extra = ''
        self.missing_gpu = False
        runner = mock.patch.object(subprocess, 'run', side_effect=self._render)
        runner.start()
        self.addCleanup(runner.stop)

    def _render(self, command, env, stdout, **_kwargs):
        bare = env['FFXI_PBR_PACKS'] == ''
        self.calls.append((command, env))
        i = len(self.calls)
        pixels = [0, 127] if bare else [4, 252]
        if i == 4:
            pixels = [2, 131]
        picture = Image.new('RGB', (2, 1))
        picture.putdata([(p, p, p) for p in pixels])
        picture.save(command[2])
        if not bare:
            stdout.write(b'PBR mounted 1 pack(s), 1 materials\n'
                         b'Metal zone 238, 2 geometry meshes\n')
        if '--benchmark=120' in command:
            stdout.write(f'Offscreen {i}.0 ms/frame over 120 frames\n'.encode())
            stdout.write(f'Metal allocated {i}.1 MB\n'.encode())
            if not self.missing_gpu or i != 4:
                stdout.write(f'GPU busy {i}.1 ms/frame over 120 buffers\n'
                             .encode())
        stdout.write(self.extra.encode())
        return subprocess.CompletedProcess(command, 0)

    def _run(self, **settings):
        return compare.run(Path('viewer'), Path('place.xiscene'),
                           self.profiles, self.out, **settings)

    def test_order_camera_and_environment(self):
        env = dict(FFXI_PBR_DIR='other', FFXI_PBR_PACKS='ambient',
                   FFXI_PBR_GEOMETRY='other', FFXI_PBR_DUMP='dump')
        self.profiles['new'] = {'FFXI_PBR_PACKS': 'trees'}
        with mock.patch.dict(os.environ, env):
            rows = self._run(camera=[4, 5, -6, 127, .2])
            self.assertEqual(os.environ['FFXI_PBR_DIR'], 'other')
        self.assertEqual(list(rows), ['bare', 'hd', 'new'])
        self.assertEqual([e['FFXI_PBR_PACKS'] for _, e in self.calls],
                         ['', 'maps', 'trees', 'trees', 'maps', ''])
        for cmd, e in self.calls:
            self.assertIn('--camera=4,5,-6,127,0.2', cmd)
            self.assertIn('--frames=32', cmd)
            self.assertNotIn('FFXI_PBR_DIR', e)
            self.assertNotIn('FFXI_PBR_DUMP', e)
        self.assertEqual(self.calls[0][1]['FFXI_PBR_GEOMETRY'], '')
        self.assertEqual(self.calls[2][1]['FFXI_PBR_GEOMETRY'], 'other')
        with (self.out / 'samples.csv').open(encoding='utf-8') as f:
            samples = list(csv.DictReader(f))
        self.assertEqual([row['profile'] for row in samples],
                         ['bare', 'hd', 'new', 'new', 'hd', 'bare'])
        self.assertTrue((self.out / 'new-2.log').exists())
        self.assertFalse((self.out / '.repeat.png').exists())

    def test_images_and_timings(self):
        rows = self._run(expected={'bare': dict(packs=0, geometry=0),
                                   'hd': dict(packs=1, geometry=2)})
        json.dumps(rows, allow_nan=False)
        self.assertAlmostEqual(rows['hd']['memory_mb'], 2.6)
        self.assertEqual(rows['bare']['mean_error'], 0)
        self.assertEqual(rows['bare']['repeat_error'], 3)
        self.assertEqual(rows['bare']['frame_ms'], 2.5)
        self.assertAlmostEqual(rows['bare']['gpu_ms'], 2.6)
        self.assertEqual(rows['hd']['brightness_delta'], 64.5)
        self.assertEqual(rows['hd']['black_delta_pp'], -50)
        self.assertEqual(rows['hd']['clipped_delta_pp'], 50)
        self.assertEqual(rows['hd']['over_8_percent'], 50)
        self.assertEqual(rows['hd']['mean_error'], 64.5)
        self.assertEqual(rows['hd']['repeat_error'], 0)
        with Image.open(self.out / 'hd-diff.png') as image:
            self.assertEqual(image.getpixel((0, 0)), (20, 20, 20))
            self.assertEqual(image.getpixel((1, 0)), (255, 255, 255))

    def test_missing_gpu_sample(self):
        self.missing_gpu = True
        rows = self._run()
        self.assertIsNone(rows['bare']['gpu_ms'])
        self.assertAlmostEqual(rows['hd']['gpu_ms'], 2.6)

    def test_screenshots_only(self):
        row = self._run(benchmark=0, repeat=1)['hd']
        self.assertIsNone(row['gpu_ms'])
        self.assertIsNone(row['frame_ms'])
        self.assertIsNone(row['repeat_error'])
        self.assertFalse(any(a.startswith('--benchmark') for a in
                             self.calls[0][0][3:]))

    def test_reject_bad_render(self):
        self.extra = '[recomp] gfx: invalid geometry in bad.xigeo'
        with self.assertRaisesRegex(RuntimeError, 'bare-1.log'):
            self._run()
        self.assertTrue((self.out / 'bare-1.log').exists())
        with self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(len(self.calls), 1)

    def test_wrong_geometry_count(self):
        with self.assertRaisesRegex(RuntimeError, 'Expected 3 geometry'):
            self._run(expected={'hd': {'geometry': 3}})

    def test_missing_timing(self):
        with self.assertRaisesRegex(RuntimeError, 'Incomplete benchmark'):
            self._run(benchmark=60)

    def test_invalid_settings(self):
        for settings in [dict(camera=[1, 2, 3, 4, 91]), dict(repeat=0),
                         dict(frames=True), dict(benchmark=-1),
                         dict(expected={'missing': {'packs': 2}})]:
            with self.assertRaises(ValueError):
                self._run(**settings)
        for name in ('../bare', 'HD', 'hd-diff'):
            self.profiles[name] = {}
            with self.assertRaises(ValueError):
                self._run()
            del self.profiles[name]
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
