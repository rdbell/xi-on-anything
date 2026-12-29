"""Check the local Command Center without installed game data or Metal."""

from concurrent import futures
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from studio import command  # pylint: disable=wrong-import-position
from studio import evidence  # pylint: disable=wrong-import-position
from studio import ledger  # pylint: disable=wrong-import-position


class CommandTest(unittest.TestCase):
    """Exercise the same SQLite transactions used by the CLI."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / 'state'
        self.db = ledger.connect(self.home)
        self.addCleanup(self.db.close)

    def _add(self, key='arch', scope='src/arch', needs=None):
        with self.db:
            ledger.add(self.db, key, 'Arch', 50, scope, 'No seams', needs)

    def _act(self, *args, **kwargs):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            return ledger.act(self.db, *args, **kwargs)

    def test_racing_claims(self):
        self._add()
        barrier = threading.Barrier(4)

        def race(owner):
            with contextlib.closing(ledger.connect(self.home)) as db:
                barrier.wait(timeout=5)
                try:
                    with db:
                        db.execute('BEGIN IMMEDIATE')
                        return ledger.act(db, 'claim', str(owner))
                except ValueError:
                    return None

        with futures.ThreadPoolExecutor(4) as pool:
            claims = list(pool.map(race, range(4)))
        self.assertEqual(claims.count('arch'), 1)

    def test_conflicts_and_review(self):
        self._add()
        self._add('cap', 'src/Arch/cap.c')
        self._add('qa', 'views', 'arch')
        self._act('claim', 'builder', 'arch')
        self._act('renew', 'builder', 'arch')
        with self.assertRaises(ValueError):
            self._act('claim', 'other')
        self._act('submit', 'builder', 'arch', 'view 6')
        with self.assertRaises(ValueError):
            self._act('claim', 'builder', review=True)
        self._act('claim', 'reviewer', review=True)
        with self.assertRaises(ValueError):
            self._act('claim', 'other', 'cap')
        self._act('return', 'reviewer', 'arch', 'Edge seam')
        self._act('claim', 'builder', 'arch')
        self._act('submit', 'builder', 'arch', 'view 7')
        self._act('claim', 'reviewer', review=True)
        self._act('approve', 'reviewer', 'arch', 'Matched')
        self.assertEqual(self._act('claim', 'other', 'qa'), 'qa')
        self.assertEqual(self._act('claim', 'third', 'cap'), 'cap')

    def test_expired_lease(self):
        self._add()
        with mock.patch.object(ledger.time, 'time', return_value=10):
            self._act('claim', 'first', minutes=1)
        self.assertEqual(ledger.queue(self.db, 70)[0]['expired'], 'first')
        with self.assertRaises(ValueError):
            self._act('submit', 'first', 'arch', 'Too late')
        self._act('claim', 'second')
        self._act('release', 'second', 'arch')
        self.assertEqual(self._act('claim', 'third'), 'arch')

    def test_seed_keeps_local_changes(self):
        ledger.seed(self.db)
        ledger.decide(self.db, 'props', 'artist', 'rejected', 'Clipping')
        self.db.commit()
        self._act('claim', 'a', 'forest')
        ledger.seed(self.db)
        data = command.snapshot(self.db)
        self.assertEqual(data['work']['props']['status'], 'rejected')
        self.assertEqual(data['tasks'][0]['owner'], 'a')
        self.assertEqual(len(data['decisions']), len(data['work']) + 1)

    def _study(self, title='one'):
        folder = self.root / 'build' / title
        folder.mkdir(parents=True)
        for profile in ('HD', 'Test'):
            (folder / f'{profile}.png').touch()
        view = dict(zone=187, name='Grove', folder='.', preview=True,
                    mesh='a', texture='b',
                    metrics=dict(HD=dict(gpu_ms=1, memory_mb=2),
                                 Test=dict(gpu_ms=2, memory_mb=4)),
                    alerts=dict(Test=['Brightness shift']))
        data = dict(profiles=['HD', 'Test', 'Ref'], reference=['Ref'],
                    benchmark=10, repeat=2, views=[view])
        (folder / 'results.json').write_text(json.dumps(data),
                                             encoding='utf-8')
        return folder

    def test_automatic_import(self):
        folder = self._study()
        with mock.patch.object(ledger, 'ROOT', self.root), mock.patch.object(
                ledger, 'HOME', self.home), mock.patch.dict(
                    os.environ, XIOA_REMASTER_EXPERIMENT=''):
            command.completed(folder)
            command.completed(folder)
        data = command.snapshot(self.db)
        self.assertEqual(len(data['views']), 1)
        self.assertEqual(data['views'][0]['memory'], [2, 4])
        self.assertTrue((self.home / 'index.html').is_file())
        self.assertTrue((self.home / 'assets.js').is_file())

    def test_repeated_alert_and_new_observation(self):
        for key in ('one', 'two'):
            evidence.study(self.db, self._study(key))
        issues = command.snapshot(self.db)['issues']
        self.assertEqual(len(issues), 1)
        issue = issues[0]
        self.assertEqual(issue['ids'], [0, 1])
        self.db.execute('INSERT INTO resolutions VALUES (?,?,?,?)',
                        (issue['id'], 'artist', 42, 'Checked in motion'))
        self.assertTrue(command.snapshot(self.db)['issues'][0]['resolution'])
        evidence.study(self.db, self._study('three'))
        self.assertFalse(command.snapshot(self.db)['issues'][0]['resolution'])

    def test_rejected_history_stays_out_of_inbox(self):
        folder = self._study()
        evidence.study(self.db, folder)
        ledger.decide(self.db, str(folder.resolve()), 'reviewer',
                      'rejected', 'Clipping')
        data = command.snapshot(self.db)
        self.assertFalse(data['issues'])
        self.assertEqual(len(data['views']), 1)

    def test_recipe_versions(self):
        row = dict(mesh='a', texture='b', output=8, exact=False)
        data = dict(recipe='props', zones=[dict(zone=1, meshes=[
            row, dict(name='jar', recipe='unreviewed rim')])])
        path = self.root / 'report.json'
        for version, expected in [(None, 'unversioned'), ('old', 'regenerate'),
                                  (ledger.version('props'), 'current')]:
            data['version'] = version
            path.write_text(json.dumps(data), encoding='utf-8')
            evidence.recipes(self.db, path)
            result = command.snapshot(self.db)
            self.assertEqual(len(result['skipped']), 1)
            recipe, = result['recipes']
            self.assertEqual(recipe['state'], expected)
            self.assertEqual(recipe['match'], 'shape')
            self.assertIsNone(recipe['placements'])

    def test_catalog_counts(self):
        path = self.root / 'catalog.db'
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.executescript("""
                PRAGMA user_version=1;
                CREATE TABLE zones(zone,status,digest);
                INSERT INTO zones VALUES(1,'ok','abc'),(2,'missing','');
                CREATE TABLE materials(texture,material,decision);
                INSERT INTO materials VALUES('b','stone','reviewed');
                CREATE TABLE textures(zone,texture);
                INSERT INTO textures VALUES(1,'b'),(1,'b'),(1,'c');
                CREATE TABLE instances(zone,mesh,texture,model,material,
                                       placement);
                INSERT INTO instances VALUES(1,'a','b','arch','stone',2),
                    (1,'a','b','arch','stone',2),(1,'a','b','arch','stone',3);
            """)
        original = path.read_bytes()
        evidence.catalog(self.db, path)
        self.db.commit()
        self.assertEqual(original, path.read_bytes())
        data = command.publish(self.db, self.home, True)
        self.assertEqual(data['zones'][0]['draws'], 3)
        self.assertEqual(data['zones'][0]['textures'], 2)
        self.assertEqual(data['zones'][0]['included'], 1)
        self.assertEqual(data['zones'][1]['status'], 'missing')
        row, = self.db.execute('SELECT placements FROM assets')
        self.assertEqual(row[0], 2)

    def test_snapshot_escapes_notes(self):
        self._add()
        self._act('claim', 'builder')
        self._act('submit', 'builder', 'arch', '</script><b>test</b>')
        command.publish(self.db, self.home)
        html = (self.home / 'index.html').read_text(encoding='utf-8')
        self.assertNotIn('</script><b>test', html)
        self.assertNotIn('/*DATA*/', html)


if __name__ == '__main__':
    unittest.main()
