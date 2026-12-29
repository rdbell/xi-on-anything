"""Check matched profiles, source masks and review signals without Metal."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import plistlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
try:
    from PIL import Image
    from studio import study
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'PIL'):
        raise
    study = None


def _metrics():
    return dict(mean_error=0., over_8_percent=0., brightness_delta=0.,
                black_delta_pp=0., clipped_delta_pp=0., repeat_error=0.,
                gpu_ms=1., frame_ms=1.2, geometry=0, packs=0)


@unittest.skipUnless(study, 'Requires NumPy and Pillow')
class StudyTest(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.scene = self.root / 'city.xiscene'
        self.scene.write_bytes(plistlib.dumps(dict(items=b'', zone=80)))
        self.views = self.root / 'views.json'
        self.view = dict(name='</script>', scene=self.scene.name,
                         control=True)
        self.views.write_text(json.dumps([self.view]), encoding='utf-8')
        self.profiles = self.root / 'profiles.json'
        data = dict(HD=dict(packs=[]), Trial=dict(packs=[]),
                    Reference=dict(packs=[]))
        self.profiles.write_text(json.dumps(data), encoding='utf-8')
        self.args = argparse.Namespace(
            profiles=self.profiles, viewer='studio', views=[self.views],
            out=self.root / 'result', reference=['Reference'], repeat=2,
            gpu=.5, benchmark=30, noise=.05, brightness=3, clipping=.5,
            frames=32, jobs=1)

    def test_report_and_reference(self):
        metrics = {k: _metrics() for k in ('HD', 'Trial', 'Reference')}
        metrics['Reference']['mean_error'] = 12
        with mock.patch.object(study.compare, 'run', return_value=metrics):
            self.assertFalse(study.run(self.args))
            with self.assertRaises(FileExistsError):
                study.run(self.args)
        out = self.args.out
        page = (out / 'index.html').read_text(encoding='utf-8')
        self.assertNotIn('/*RESULTS*/', page)
        self.assertIn(r'\u003c/script>', page)
        with (out / 'measurements.csv').open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r['profile'] for r in rows], list(metrics))
        self.assertFalse(any(r['alerts'] for r in rows))

    def test_controls_and_limits(self):
        row = dict(_metrics(), mean_error=.01, repeat_error=.2,
                   brightness_delta=-3.2, clipped_delta_pp=.51, gpu_ms=1.7)
        self.assertEqual(study.flags(self.args, self.view, _metrics(), row),
                         ['Control changed', 'Brightness shift',
                          'More clipped pixels', 'Repeat mismatch',
                          'GPU budget exceeded'])
        row = dict(_metrics(), gpu_ms=None)
        self.assertEqual(study.flags(self.args, {}, _metrics(), row),
                         ['Missing GPU timing'])

    def test_timing_requires_a_single_worker(self):
        self.args.jobs = 2
        with self.assertRaisesRegex(ValueError, 'one job'):
            study.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_parallel_report_order(self):
        self.args.jobs = 2
        self.args.benchmark = 0
        names = ['north', 'south', 'west']
        views = [dict(self.view, name=n) for n in names]
        self.views.write_text(json.dumps(views), encoding='utf-8')
        metrics = {k: _metrics() for k in ('HD', 'Trial', 'Reference')}
        with mock.patch.object(study.compare, 'run', return_value=metrics):
            self.assertFalse(study.run(self.args))
        report = self.args.out / 'results.json'
        rows = json.loads(report.read_text(encoding='utf-8'))['views']
        self.assertEqual([v['name'] for v in rows], names)
        self.assertEqual([v['folder'] for v in rows], ['000', '001', '002'])

    def test_require_matching_geometry(self):
        profiles = study.read_profiles(self.profiles)
        profiles['Trial']['FFXI_PBR_GEOMETRY'] = str(self.root)
        path = self.root / '80.xigeo'
        view = dict(geometry=True, mesh='1'.zfill(16), texture='2'.zfill(16))
        data = struct.pack('<8sIIQQI', b'XIGEO001', 80, 1, 1, 2, 1)
        path.write_bytes(data + bytes(108))
        expected = study.expected_counts(profiles, 80, view, {'Trial'})
        self.assertEqual(expected['Trial']['geometry'], 1)
        with self.assertRaisesRegex(ValueError, 'Missing target'):
            study.expected_counts(profiles, 80, dict(view, texture='0'),
                                  {'Trial'})
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'Invalid geometry'):
            study.expected_counts(profiles, 80, view, {'Trial'})

    def test_camera_must_match_client(self):
        self.view.update(camera=[0] * 5)
        self.views.write_text(json.dumps([self.view]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'original camera'):
            study.run(self.args)

    def test_reject_stale_scene(self):
        self.view.update(frame=0, digest='stale')
        self.views.write_text(json.dumps([self.view]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'scene changed'):
            study.run(self.args)

    def test_ignore_changes_outside_target(self):
        (self.root / 'ids').mkdir()
        pick = self.root / 'ids/0000.png'
        ids = Image.new('RGB', (3, 3))
        ids.putpixel((1, 1), (1, 0, 0))
        ids.save(pick)
        route = self.root / 'route.csv'
        route.write_text('0,0,0,0,0\n', encoding='utf-8')
        view = dict(camera=[0] * 5, frame=0, placement=4, mesh='a', texture='b',
                    id_digest=hashlib.sha256(pick.read_bytes()).hexdigest())
        mapping = {(4, 'a', 'b'): [1]}
        mask = study.survey_mask(self.scene, view, mapping)
        image = Image.new('RGB', (3, 3))
        image.save(self.root / 'HD.png')
        image.putpixel((0, 1), (255, 0, 0))
        image.putpixel((1, 1), (8, 0, 0))
        image.save(self.root / 'Trial.png')
        metrics = dict(HD=_metrics(), Trial=dict(_metrics(), mean_error=3))
        study.measure_target(mask, metrics, self.root)
        self.assertEqual(metrics['Trial']['target_percent'], 0)
        self.assertEqual(study.flags(self.args, view, *metrics.values()),
                         ['Little change on target'])
        image.putpixel((1, 1), (9, 0, 0))
        image.save(self.root / 'Trial.png')
        study.measure_target(mask, metrics, self.root)
        self.assertEqual(metrics['Trial']['target_percent'], 100)
        for change in (dict(camera=[1] * 5), dict(id_digest='bad')):
            with self.assertRaisesRegex(ValueError, 'Stale visibility'):
                study.survey_mask(self.scene, dict(view, **change), mapping)

    def test_hidden_client_draw(self):
        view = dict(mesh='a', texture='b')
        path = self.root / 'client'
        with mock.patch.object(study.survey, 'render_ids'):
            Image.new('RGB', (8, 8)).save(path.with_suffix('.png'))
            with self.assertRaisesRegex(ValueError, 'under 0.5%'):
                study.client_mask('viewer', self.scene, view,
                                   {(None, 'a', 'b'): [1]}, path)

    def test_profile_paths(self):
        (self.root / 'pack.json').write_text('{}', encoding='utf-8')
        data = dict(HD=dict(packs=[]), Trial=dict(packs=['.'], geometry='.'))
        self.profiles.write_text(json.dumps(data), encoding='utf-8')
        env = study.read_profiles(self.profiles)['Trial']
        self.assertEqual(env['FFXI_PBR_PACKS'], str(self.root.resolve()))
        self.assertEqual(env['FFXI_PBR_GEOMETRY'], str(self.root.resolve()))
        data['Trial']['settings'] = dict(WATER=2)
        self.profiles.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'toggle'):
            study.read_profiles(self.profiles)


if __name__ == '__main__':
    unittest.main()
