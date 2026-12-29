"""Check tree pilot selection, geometry safety and publication."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    from studio import expand
else:
    expand = None


@unittest.skipUnless(expand, 'Requires NumPy and Pillow')
class ExpansionTest(unittest.TestCase):
    """Use a two-triangle stub for the generator tested in geometry_trees."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.db = base / 'catalog.db'
        self.out = base / 'trial'
        self.game = base / 'game'
        self.game.mkdir()
        self.dat = self.game / 'zone.dat'
        self.dat.write_bytes(b'forest')
        digest = hashlib.sha256(self.dat.read_bytes()).hexdigest()
        mesh, texture = expand.geometry_trees.PAIRS[230][0]
        db = sqlite3.connect(self.db)
        db.executescript("""
            CREATE TABLE zones (zone, digest, status);
            CREATE TABLE instances (
                zone, placement, model, submesh, mesh, texture, flags);
        """)
        db.execute("INSERT INTO zones VALUES (80, ?, 'ok')", (digest,))
        self.objects = [dict(index=i, name='tree') for i in (1, 4)]
        for obj in self.objects:
            args = obj['index'], f'{mesh:016x}', f'{texture:016x}'
            db.execute("INSERT INTO instances VALUES (80, ?, 'tree', "
                       '0, ?, ?, 0)', args)
        db.commit()
        db.close()
        verts = [((x, y, 0), (0, 0, 1), 0xffffffff, (x, y))
                 for x in (0, 1) for y in (0, -1)]
        self.part = dict(mesh_hash=mesh, tex_key='wood', flags=0, verts=verts,
                         tris=[(0, 1, 2), (2, 1, 3)])
        models = {'tree': {'subs': [self.part]}}
        self.textures = {'wood': (texture,)}
        source = (self.objects, models, self.textures, [])
        for method, result in (('resolve_zone_dat', self.dat),
                               ('load_zone_dat', source)):
            patch = mock.patch.object(expand.dat, method, return_value=result)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(expand.geometry_trees, 'generate',
                                  return_value=expand.geometry.triangles(
                                      self.part))
        self.generator = patch.start()
        self.addCleanup(patch.stop)

    def test_deduplicate_and_count(self):
        original = self.db.read_bytes()
        report = expand.build(self.game, self.db, [80, 80], self.out)
        self.assertEqual(report['placements'], 2)
        self.assertEqual(report['zones'][0]['entries'], 1)
        self.assertEqual(report['zones'][0]['meshes'][0]['placements'], 2)
        self.assertEqual(report, json.loads(
            (self.out / 'report.json').read_text(encoding='utf-8')))
        data = (self.out / '80.xigeo').read_bytes()
        self.assertEqual(struct.unpack_from('<8sII', data),
                         (b'XIGEO001', 80, 1))
        self.assertEqual(self.db.read_bytes(), original)
        self.assertEqual(self.generator.call_count, 1)

    def test_discover_skips_reviewed_zones_and_other_textures(self):
        db = sqlite3.connect(self.db)
        self.addCleanup(db.close)
        db.execute('INSERT INTO instances SELECT 230, placement, model, '
                   'submesh, mesh, texture, flags FROM instances')
        db.execute('INSERT INTO instances SELECT 81, placement, model, '
                   'submesh, mesh, ?, flags FROM instances', ('other',))
        db.commit()
        self.assertEqual(expand.discover(self.db), [80])

    def test_bad_source(self):
        self.dat.write_bytes(b'other forest')
        with self.assertRaisesRegex(ValueError, 'Stale catalog'):
            expand.build(self.game, self.db, [80], self.out)
        self.assertFalse(self.out.exists())

    def test_check_loaded_data(self):
        for change in (dict(flags=1), dict(mesh_hash=7), dict(tex_key='leaf')):
            with mock.patch.dict(self.part, change), self.assertRaisesRegex(
                    ValueError, 'Unexpected mesh'):
                expand.build(self.game, self.db, [80], self.out)
        self.objects.pop()
        with self.assertRaisesRegex(ValueError, 'Unexpected placements'):
            expand.build(self.game, self.db, [80], self.out)
        self.assertFalse(self.out.exists())

    def test_crack(self):
        self.generator.return_value[1, 1, 0] += .005
        with self.assertRaisesRegex(ValueError, 'Open tree join'):
            expand.build(self.game, self.db, [80], self.out)
        self.assertFalse(self.out.exists())

    def test_no_partial_result(self):
        with self.assertRaisesRegex(ValueError, 'No matching trees'):
            expand.build(self.game, self.db, [80, 81], self.out)
        self.assertFalse(self.out.exists())

    def test_output_protection(self):
        with self.assertRaisesRegex(ValueError, 'reviewed tree'):
            expand.build(self.game, self.db, [230], self.out)
        self.out.mkdir()
        for folder in (self.out, self.game / 'new'):
            with self.assertRaisesRegex(ValueError, 'outside the game'):
                expand.build(self.game, self.db, [80], folder)


if __name__ == '__main__':
    unittest.main()
