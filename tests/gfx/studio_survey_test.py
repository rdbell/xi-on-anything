"""Verify Studio survey selection with synthetic draw IDs and no GPU."""

import contextlib
import importlib.util
import io
import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    from studio import survey
    from studio import zone
else:
    survey = zone = None

_MESH = 'fedcba9876543210'
_TEXTURE = '0000000000000abc'


def _item(instance, tex=1, mesh=_MESH):
    return zone.ITEM.pack(1, tex, 0, 3, 4, instance, 0, bytes(16),
                          int(mesh, 16), *([0.] * 6))


def _scene():
    return dict(indices=[42, 117], textures=[{'hash': 0xabc}, {'hash': 1}],
                items=b''.join([_item(1), _item(0), _item(1, tex=2),
                                _item(1, mesh='2'), _item(1)]))


def _candidate(frame, framing='detail', coverage=12., center=True):
    return dict(frame=frame, framing=framing, center=center, coverage=coverage)


@unittest.skipUnless(survey, 'Requires NumPy')
class StudioSurveyTest(unittest.TestCase):

    def test_ids_follow_draw_order_and_original_indices(self):
        result = survey.draws(_scene())
        self.assertEqual(result, {
            (117, _MESH, _TEXTURE): [1, 5],
            (42, _MESH, _TEXTURE): [2],
            (117, _MESH, '0000000000000001'): [3],
            (117, '0000000000000002', _TEXTURE): [4],
        })

    def test_only_the_selected_placement_counts(self):
        draws = survey.draws(_scene())
        image = Image.new('RGB', (8, 4), (2, 0, 0))
        image.putpixel((4, 2), (5, 0, 0))
        image.putpixel((3, 2), (1, 0, 0))
        image.putpixel((4, 1), (3, 0, 0))
        result = survey.measure(image, draws[117, _MESH, _TEXTURE])
        self.assertTrue(result['center'])
        self.assertEqual(result['coverage'], 6.25)
        neighbor = survey.measure(image, draws[42, _MESH, _TEXTURE])
        self.assertFalse(neighbor['center'])
        self.assertEqual(neighbor['coverage'], 90.625)

    def test_all_three_id_bytes(self):
        image = Image.new('RGBA', (3, 3))
        image.putpixel((1, 1), (1, 2, 3, 255))
        image.putpixel((0, 0), (1, 2, 0, 255))
        image.putpixel((2, 2), (3, 2, 1, 255))
        result = survey.measure(image, [0x030201])
        self.assertTrue(result['center'])
        self.assertEqual(result['coverage'], 11.1111)

    def test_selection_preserves_rank_within_each_framing(self):
        first = _candidate(0, 'context')
        detail = _candidate(1)
        second = _candidate(2, coverage=60)
        wide = _candidate(3, 'context', coverage=30)
        rows = [first, detail, second, wide]
        self.assertEqual(survey.select(rows, 1), [detail])
        self.assertEqual(survey.select(rows, 2), [detail, first])
        self.assertEqual(survey.select(rows, 4), [detail, first, second, wide])
        self.assertEqual(survey.select([first, wide], 3), [first, wide])
        self.assertEqual(rows, [first, detail, second, wide])

    def test_reject_misses_and_extreme_coverage(self):
        misses = [_candidate(0, center=False), _candidate(1, coverage=.4999),
                  _candidate(2, 'context', coverage=75.0001),
                  _candidate(3, coverage=float('nan'))]
        self.assertEqual(survey.select(misses, 2), [])
        edges = [_candidate(4, coverage=.5), _candidate(5, 'context', 75)]
        self.assertEqual(survey.select(misses + edges, 3), edges)

    def test_reject_outdated_bake_before_scouting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with contextlib.closing(sqlite3.connect(root / 'db')) as db:
                db.executescript("""
                    CREATE TABLE zones(zone, digest);
                    INSERT INTO zones VALUES (230, 'changed');
                    CREATE TABLE instances(zone, placement, model, mesh,
                        texture, submesh, xmin, ymin, zmin, xmax, ymax, zmax);
                """)
            report = root / 'report.json'
            record = dict(zone=230, digest='0' * 64,
                          meshes=[dict(mesh=_MESH, texture=_TEXTURE)])
            report.write_text(json.dumps({'zones': [record]}), encoding='utf-8')
            args = ['survey.py', '--game', str(root / 'game'), '--db',
                    str(root / 'db'), '--out', str(root / 'out'),
                    '--report', str(report)]
            with mock.patch.object(sys, 'argv', args), mock.patch.object(
                    survey.scout, 'load_source') as load:
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), \
                        self.assertRaises(SystemExit) as error:
                    survey.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn('Outdated bake', stderr.getvalue())
                load.assert_not_called()
                self.assertFalse((root / 'out' / 'views.json').exists())

    def test_invalid_requests_never_launch_the_viewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            game = root / 'game'
            out = root / 'out'
            game.mkdir()
            args = ['survey.py', '--game', str(game), '--db', str(root / 'db')]
            report = root / 'report.json'
            report.write_text(json.dumps({'zones': []}), encoding='utf-8')
            for dest, extra in (
                    (game / 'out', ['--zone', '230', '--mesh', _MESH]),
                    (out, ['--zone', '230', '--picks', '0']),
                    (out, ['--zone', '230', '--limit', '1', '--picks', '2']),
                    (out, ['--report', str(report), '--texture', _TEXTURE]),
                    (out, ['--report', str(report)])):
                argv = args + ['--out', str(dest)] + extra
                with self.subTest(argv=argv), mock.patch.object(
                        sys, 'argv', argv), mock.patch.object(
                            survey.subprocess, 'run') as run:
                    with contextlib.redirect_stderr(io.StringIO()), \
                            self.assertRaises(SystemExit) as error:
                        survey.main()
                    self.assertEqual(error.exception.code, 2)
                    run.assert_not_called()
                    self.assertFalse((dest / 'views.json').exists())
            self.assertFalse((game / 'out').exists())


if __name__ == '__main__':
    unittest.main()
