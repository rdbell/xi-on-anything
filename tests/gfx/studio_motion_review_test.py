"""Check Studio route comparisons with synthetic RGB steps and no GPU."""

import contextlib
import csv
import io
import json
import os
import pathlib
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from studio import lights  # pylint: disable=wrong-import-position
from studio import motion  # pylint: disable=wrong-import-position
from studio import motion_review  # pylint: disable=wrong-import-position


class MotionReviewTest(unittest.TestCase):
    """Exercise the CLI with a pair of deterministic route renderers."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name).resolve()
        self.out = self.root / 'report'
        self.scene = self.root / 'zone.xiscene'
        self.scene.write_bytes(plistlib.dumps(dict(zone=80, placements=b'x')))
        self.route = self.root / 'views.csv'
        self.route.write_text('# strafe\n0,1,2,3,4\n\n1,1,2,3,4\n', 'utf-8')
        self.a = self.root / 'viewer'
        self.b = self.root / 'trial'
        self.a.write_bytes(b'A')
        self.b.write_bytes(b'B')
        self.args = [str(self.scene), '--route', str(self.route),
                     '--viewer', str(self.a), '--out', str(self.out),
                     '--frames', '4']
        self.viewers = ['--candidate-viewer', str(self.b)]
        self.pixels = {'a': [0, 255, 255], 'b': [255, 0, 0]}
        self.calls = []
        self.log = b''
        self.width = 1
        runner = mock.patch.object(subprocess, 'run', side_effect=self._render)
        runner.start()
        self.addCleanup(runner.stop)
        env = mock.patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def _render(self, command, env, stdout, **_kwargs):
        self.calls.append((command, env))
        folder = command[2]
        folder.mkdir()
        width = self.width if folder.name == 'b' else 1
        for i, value in enumerate(self.pixels[folder.name]):
            rgb = (value,) * 3 if isinstance(value, int) else value
            image = Image.new('RGB', (width, 1), rgb)
            image.save(folder / f'{i:04d}.png')
        if not self.log and env['FFXI_PBR_PACKS']:
            stdout.write(b'PBR mounted 1 pack(s)')
        stdout.write(self.log)
        return subprocess.CompletedProcess(command, 0)

    def _run(self, *options):
        with contextlib.redirect_stdout(io.StringIO()):
            return motion_review.main([*self.args, *options])

    def _reject(self, text, *options):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as error:
                self._run(*self.viewers, *options)
        self.assertEqual(error.exception.code, 2)
        self.assertIn(text, err.getvalue())

    def _rows(self):
        with (self.out / 'measurements.csv').open(encoding='utf-8') as stream:
            return list(csv.DictReader(stream))

    def test_opposite_steps_and_hold(self):
        self.assertEqual(self._run(*self.viewers, '--control'), 1)
        start, move, hold = self._rows()
        self.assertEqual(start['residual_mean'], '')
        self.assertEqual(move['step'], 'move')
        self.assertEqual(float(move['a_step_mean']), 255)
        self.assertEqual(float(move['b_step_mean']), 255)
        self.assertEqual(float(move['residual_mean']), 510)
        self.assertEqual(int(move['residual_peak']), 510)
        self.assertEqual(float(move['residual_over_8_percent']), 100)
        self.assertEqual(hold['step'], 'hold')
        self.assertEqual(float(hold['residual_mean']), 0)
        self.assertFalse((self.out / 'step/0000.png').exists())
        with Image.open(self.out / 'step/0001.png') as image:
            self.assertEqual(image.getpixel((0, 0)), 255)
        page = (self.out / 'index.html').read_text('utf-8')
        self.assertIn('control failed', page)
        self.assertIn('no motion compensation', page)
        report = json.loads((self.out / 'results.json').read_text('utf-8'))
        self.assertTrue(report['control_failed'])
        self.assertEqual(report['changed_frames'], [0, 1, 2])

    def test_matched_route_and_repeat(self):
        self.pixels['b'] = self.pixels['a']
        os.environ.update(FFXI_PBR_DUMP='dump', FFXI_FRAME_DUMP='frames')
        self.assertEqual(self._run(*self.viewers, '--control'), 0)
        self.assertEqual([c[0] for c, _ in self.calls], [self.a, self.b])
        route = self.out / 'route.csv'
        poses = route.read_text('utf-8').splitlines()
        self.assertEqual(len(poses), 3)
        self.assertEqual(poses[1], poses[2])
        for command, env in self.calls:
            self.assertEqual(command[3:], [f'--route={route}', '--frames=4'])
            self.assertNotIn('FFXI_PBR_DUMP', env)
            self.assertNotIn('FFXI_FRAME_DUMP', env)
        self.assertEqual(float(self._rows()[1]['residual_mean']), 0)
        self._reject('File exists')
        self.assertEqual(len(self.calls), 2)

    def test_profiles_and_fixed_offset(self):
        self.pixels = {'a': [0, 10, 11], 'b': [8, 18, 19]}
        self.route.write_text('1,2,3,4,5\n2,2,3,4,5\n2,2,3,4,5\n', 'utf-8')
        (self.root / 'geo').mkdir()
        profiles = self.root / 'profiles.json'
        specs = {'Base': dict(packs=[]), '<Trial>': dict(packs=[],
                                                        geometry='geo')}
        profiles.write_text(json.dumps(specs), 'utf-8')
        os.environ.update(FFXI_PBR_PACKS='ambient', FFXI_PBR_DIR='fallback')
        self.assertEqual(self._run('--profiles', str(profiles)), 0)
        for command, env in self.calls:
            self.assertEqual(command[0], self.a)
            self.assertNotIn('FFXI_PBR_DIR', env)
            self.assertEqual(env['FFXI_PBR_PACKS'], '')
        self.assertEqual(self.calls[1][1]['FFXI_PBR_GEOMETRY'],
                         str(self.root / 'geo'))
        page = (self.out / 'index.html').read_text('utf-8')
        self.assertIn('&lt;Trial&gt;', page)
        _, move, hold = self._rows()
        self.assertEqual(float(move['pair_mean']), 8)
        self.assertEqual(int(move['pair_pixels']), 1)
        self.assertEqual(int(move['pair_peak']), 8)
        self.assertEqual(float(move['pair_over_8_percent']), 0)
        self.assertEqual(float(move['residual_mean']), 0)
        self.assertEqual(float(hold['b_step_mean']), 1)

    def test_invalid_routes(self):
        for line in ('', '1,2,3,4', '1,2,3,4,91', 'nan,1,2,3,4'):
            self.route.write_text('1,2,3,4,5\n' + line, 'utf-8')
            self._reject('camera')
        self.assertFalse(self.calls)

    def test_one_channel_above_threshold(self):
        self.pixels = {'a': [0, 0, 0], 'b': [0, (0, 9, 0), (0, 9, 0)]}
        self.assertEqual(self._run(*self.viewers), 0)
        move = self._rows()[1]
        self.assertEqual(float(move['residual_mean']), 3)
        self.assertEqual(float(move['residual_over_8_percent']), 100)
        with Image.open(self.out / 'step/0001.png') as image:
            self.assertEqual(image.getpixel((0, 0)), 45)

    def test_client_archive(self):
        self.scene.write_bytes(plistlib.dumps(dict(zone=80)))
        self._reject('DAT preview')
        self.assertFalse(self.calls)

    def test_client_paths(self):
        view = (0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1)
        world = lights.WORLD.pack(*view, 1, *([0] * 31), 0, 0, 1920, 1080,
                                  0, 0, 0, 0, 0, 0, 0, 0)
        scene = dict(version=1, zone=80, world=world, time=15.)
        self.scene.write_bytes(plistlib.dumps(scene))
        for kind in ('pan', 'strafe', 'wind'):
            poses = motion.poses(scene, kind)
            self.assertEqual(len(poses), 11)
            self.assertEqual(len(set(poses)), 9)
            self.assertEqual(poses[0], poses[1])
            self.assertEqual(poses[-1], poses[-2])
        self.assertAlmostEqual(motion.poses(scene, 'strafe')[6][2], -.015)
        self.assertEqual(poses[5], (15.,))
        for clock in (0., 3600.):
            times = motion.poses(dict(scene, time=clock), 'wind')
            self.assertIn((clock,), times)
            self.assertTrue(all(0 <= t <= 3600 for t, in times))
            self.assertEqual(len(set(times)), 9)
        self.pixels = {'a': [0] * 11, 'b': [0] * 11}
        self.args = self.args[:1] + self.args[3:-2]
        self.assertEqual(self._run(*self.viewers, '--path', 'wind'), 0)
        self.assertIn('--wind-route=', self.calls[0][0][3])
        self.assertIn('--frames=32', self.calls[0][0])
        self.assertIn('Wind only', (self.out / 'index.html').read_text())

    def test_diagnostic_mismatch(self):
        self.assertEqual(self._run(*self.viewers, '--check', 'depth'), 1)
        self.assertEqual(self.calls[-1][0][-1], '--debug=3')
        info = json.loads((self.out / 'results.json').read_text())
        self.assertEqual(info['checks']['depth'], [0, 1, 2])
        self.assertFalse(info['control_failed'])

    def test_moving_steps_only(self):
        box = motion.regions(['tips=0,0,2,2'])['tips']
        a, b = motion.Sample(box), motion.Sample(box)
        for value in (0, 25, 0):
            a.add(np.full((2, 2, 3), 10))
            b.add(np.full((2, 2, 3), value))
        result = motion.summarize({'tips': (a, b)})['tips']
        self.assertEqual(result['b']['triples'], 1)
        self.assertEqual(result['b']['reversal_pct'], 100)
        self.assertIn('More brightness reversals', result['alerts'])
        with self.assertRaisesRegex(ValueError, 'outside'):
            b.add(np.zeros((1, 2, 3)))

    def test_pack_inherits_switches(self):
        pack = self.root / 'leaves'
        pack.mkdir()
        (pack / 'pack.json').write_text('{}')
        (pack / ('a' * 16 + '.mat')).write_text('foliage=1')
        os.environ['FFXI_PBR_TRUNKS'] = '1'
        self.assertEqual(self._run('--add-pack', str(pack)), 0)
        self.assertEqual(self.calls[0][1]['FFXI_PBR_PACKS'], '')
        self.assertEqual(self.calls[1][1]['FFXI_PBR_PACKS'], str(pack))
        self.assertEqual(self.calls[1][1]['FFXI_PBR_TRUNKS'], '1')

    def test_missing_image(self):
        self.pixels['b'].pop()
        self._reject('Unexpected route images')

    def test_size_mismatch(self):
        self.width = 2
        self._reject('dimensions differ')

    def test_log_failure(self):
        self.log = b'gfx: invalid geometry'
        self._reject('Render failed')
        self.assertEqual(len(self.calls), 1)

    def test_pack_count_mismatch(self):
        os.environ['FFXI_PBR_PACKS'] = os.pathsep.join(['first', 'second'])
        self.log = b'PBR mounted 1 pack(s)'
        self._reject('Expected 2 packs')


if __name__ == '__main__':
    unittest.main()
