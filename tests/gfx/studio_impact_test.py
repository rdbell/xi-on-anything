"""Exercise Studio placement rankings on a synthetic catalog."""

import contextlib
import csv
import importlib.util
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('PIL'):
    from studio import impact
else:
    impact = None


_LEAF = 'fe09876543210001'
_WOOD = '0000000000000002'
_BARK = 'ffffffffffffffff'
_CROWN = '3333333333333333'


@unittest.skipUnless(impact, 'Requires Pillow')
class ImpactTest(unittest.TestCase):
    """Cover paired keys, repeated bindings, size and filter behavior."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / 'catalog.db'
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.execute("""CREATE TABLE instances (
                zone, placement, model, mesh, texture, material, finish,
                width, height, triangles, xmin, ymin, zmin, xmax, ymax, zmax)
            """)
            for zone, index, mesh, tex, span in [
                    (238, 7, _LEAF, _CROWN, 5), (238, 7, _LEAF, _CROWN, 5),
                    (99, 7, _LEAF, _CROWN, 9), (99, 7, _LEAF, _BARK, 8),
                    (238, 2, _WOOD, _BARK, 2), (238, 1, _WOOD, _BARK, 3),
                    (238, 3, '0' * 16, _BARK, 1)]:
                material = 'foliage' if tex == _CROWN else 'wood'
                conn.execute("""INSERT INTO instances VALUES (
                    ?, ?, 'tree', ?, ?, ?, '', 256, 128, 8,
                    0, 0, -1, 1, ?, 0)""",
                             (zone, index, mesh, tex, material, span))
            conn.commit()

    def test_distinct_placement_and_repeat_zones(self):
        rows = impact.rank(self.db)
        self.assertEqual([(r['mesh'], r['texture'], r['placements'])
                          for r in rows],
                         [(_LEAF, _CROWN, 2), (_WOOD, _BARK, 2),
                          (_LEAF, _BARK, 1)])
        self.assertEqual(rows[0]['zone_count'], 2)
        self.assertEqual(rows[0]['zones'], '99 238')
        self.assertEqual(rows[0]['mean_span'], 7)
        self.assertEqual(rows[0]['max_span'], 9)

    def test_filters_apply_before_limit(self):
        out = self.root / 'queue.csv'
        result = impact.rank(self.db, mesh=_LEAF.upper(), zones='238-239')
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['placements'], 1)
        self.assertEqual(result[0]['zones'], '238')
        with self.assertRaisesRegex(ValueError, 'No static pairs'):
            impact.report(self.db, out, limit=1, zones='238-239',
                          texture=_BARK, mesh=_LEAF)
        self.assertFalse(out.exists())

    def test_write_and_preserve(self):
        out = self.root / 'queue.csv'
        self.assertEqual(impact.report(self.db, out, limit=1, zones='238-239',
                                       texture=_BARK.upper(), material='Wood'),
                         1)
        with out.open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['mesh'], _WOOD)
        self.assertEqual(rows[0]['placements'], '2')
        self.assertEqual(rows[0]['zones'], '238')
        original = out.read_bytes()
        with self.assertRaisesRegex(ValueError, 'new output'):
            impact.report(self.db, out)
        self.assertEqual(out.read_bytes(), original)

    def test_bad_inputs(self):
        for options in (dict(mesh='bad'), dict(mesh='0' * 16),
                        dict(texture='*'), dict(zones='0-3'), dict(limit=0)):
            with self.assertRaises(ValueError):
                impact.rank(self.db, **options)
        missing = self.root / 'missing.db'
        with self.assertRaises(sqlite3.OperationalError):
            impact.rank(missing)
        self.assertFalse(missing.exists())


if __name__ == '__main__':
    unittest.main()
