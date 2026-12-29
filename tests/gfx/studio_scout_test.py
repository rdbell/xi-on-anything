"""Check automatic Studio camera selection without a client or GPU."""

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import pathlib
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    from studio import scout
else:
    scout = None

_MESH = 'abc0000000000001'
_TEXTURE = 'def0000000000002'
_OTHER = '0000000000000003'
_BOX = (-1, -2, -1, 1, 0, 1)


def _dat(alpha, mirrored=False):
    """A front-facing square at X=2 with cutout alpha."""
    sx = -1 if mirrored else 1
    world = [sx, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, -1, 0, 1]
    obj = dict(index=0, world=world, mode=1)
    points = [(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)]
    verts = [(p, None, None, (-.2, 1.2)) for p in points]
    sub = dict(tris=[(0, 1, 2), (2, 3, 0)], flags=0, verts=verts,
               tex_key='door')
    image = (int(_TEXTURE, 16), 2, 1, bytes([0] * 7 + [alpha]))
    return [obj], {'test': {'subs': [sub]}}, {'door': image}, []


@unittest.skipUnless(scout, 'Requires NumPy')
class StudioScoutTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.db = self.root / 'catalog.db'
        self.path = self.root / 'zone.dat'
        self.path.write_bytes(b'zone')
        self.conn = sqlite3.connect(self.db)
        self.addCleanup(self.conn.close)
        self.conn.executescript("""
            CREATE TABLE zones(zone, digest);
            CREATE TABLE instances(zone, placement, model, mesh, texture,
                submesh, xmin, ymin, zmin, xmax, ymax, zmax);
        """)
        self.conn.execute('INSERT INTO zones VALUES (?, ?)',
                          (230, hashlib.sha256(b'zone').hexdigest()))

    def place(self, number, box=_BOX, mesh=_MESH, texture=_TEXTURE):
        self.conn.execute('INSERT INTO instances VALUES '
                          '(?,?,?,?,?,?,?,?,?,?,?,?)',
                          (230, number, 'test', mesh, texture, 0, *box))
        self.conn.commit()

    def test_selection(self):
        self.place(0)
        self.place(1, (49, -2, -1, 51, 0, 1), texture=_OTHER)
        self.place(2, (99, -2, -1, 101, 0, 1), mesh=_OTHER)
        views = scout.views(self.db, 230, _MESH.upper(), limit=5)
        self.assertEqual(views, scout.views(self.db, 230, _MESH, limit=5))
        self.assertEqual({v['placement'] for v in views}, {0, 1})
        self.assertEqual({v['framing'] for v in views}, {'detail', 'context'})
        self.assertEqual(len({tuple(v['camera']) for v in views}), 5)
        matches = scout.views(self.db, 230, texture=_TEXTURE)
        self.assertEqual({v['placement'] for v in matches}, {0, 2})
        exact = scout.views(self.db, 230, _MESH, _TEXTURE)
        self.assertEqual({v['placement'] for v in exact}, {0})

    def test_center_ray(self):
        self.place(0, (-1, -14, 4, 1, -2, 6))
        for view in scout.views(self.db, 230, _MESH):
            x, y, z, h, pitch = view['camera']
            self.assertEqual(view['visibility'], 'bounds')
            self.assertGreater(view['score'], 0)
            aim = view['focus']
            dx, dy, dz = aim[0] - x, aim[1] - y, aim[2] - z
            yaw = math.tau * h / 256
            self.assertAlmostEqual(dx * math.sin(yaw) + dz * math.cos(yaw),
                                   0, places=4)
            self.assertGreater(dx * math.cos(yaw) - dz * math.sin(yaw), 0)
            self.assertAlmostEqual(math.tan(math.radians(pitch)),
                                   dy / math.hypot(dx, dz), places=4)

    def test_blocked(self):
        self.place(0)
        self.place(1, (-8, -8, -8, 8, 8, 8), mesh=_OTHER)
        with self.assertRaisesRegex(ValueError, 'No clear view'):
            scout.views(self.db, 230, _MESH)

    def test_triangle_visibility(self):
        self.place(0, (2, -2, -1, 2, 0, 1))
        for mirror in (False, True):
            with mock.patch.object(scout.dat, 'resolve_zone_dat',
                                   return_value=self.path), mock.patch.object(
                                       scout.dat, 'load_zone_dat',
                                       return_value=_dat(96, mirror)):
                views = scout.views(self.db, 230, _MESH, game=self.root)
                for view in views:
                    self.assertEqual(view['visibility'], 'triangles')
                    self.assertEqual(view['camera'][0] > 2, mirror)
        with mock.patch.object(scout.dat, 'resolve_zone_dat',
                               return_value=self.path), mock.patch.object(
                                   scout.dat, 'load_zone_dat',
                                   return_value=_dat(95)):
            with self.assertRaisesRegex(ValueError, 'No clear view'):
                scout.views(self.db, 230, _MESH, game=self.root)

    def test_cutout_obstruction(self):
        self.place(0, (2, -2, -1, 2, 0, 1))
        self.place(1, (1.9, -2, -1, 1.9, 0, 1), mesh=_OTHER)
        scene = _dat(255)
        obj = scene[0][0]
        obj['mode'] = 0
        wall = dict(obj, index=1, mode=1, world=obj['world'].copy())
        wall['world'][12] = 1.9
        scene[0].append(wall)
        with mock.patch.object(scout.dat, 'resolve_zone_dat',
                               return_value=self.path), mock.patch.object(
                                   scout.dat, 'load_zone_dat',
                                   return_value=scene):
            with self.assertRaisesRegex(ValueError, 'No clear view'):
                scout.views(self.db, 230, _MESH, game=self.root)
            scene[2]['door'] = _dat(0)[2]['door']
            self.assertTrue(scout.views(self.db, 230, _MESH, game=self.root))

    def test_changed_dat(self):
        self.place(0)
        self.path.write_bytes(b'changed')
        with mock.patch.object(scout.dat, 'resolve_zone_dat',
                               return_value=self.path):
            with self.assertRaisesRegex(ValueError, 'does not match'):
                scout.views(self.db, 230, _MESH, game=self.root)

    def test_route_reuses_decoded_zone(self):
        self.place(0, (2, -2, -1, 2, 0, 1))
        pairs = [(_MESH, None), (None, _TEXTURE)]
        scene = _dat(255)
        with mock.patch.object(scout.dat, 'resolve_zone_dat',
                               return_value=self.path), mock.patch.object(
                                   scout.dat, 'load_zone_dat',
                                   return_value=scene) as load:
            with self.assertRaisesRegex(ValueError, 'Outdated bake'):
                scout.routes(self.db, 230, pairs, self.root, 8, 'wrong')
            load.assert_not_called()
            groups, data = scout.routes(self.db, 230, pairs, self.root, 8)
            load.assert_called_once_with(self.path)
        self.assertIs(data, scene)
        self.assertEqual(groups[0], groups[1])

    def test_reject_bad_queries(self):
        self.place(0)
        for args in ({}, dict(mesh='bad'), dict(mesh=_OTHER),
                     dict(texture=_TEXTURE, limit=0)):
            with self.assertRaises(ValueError):
                scout.views(self.db, 230, **args)
        path = self.root / 'missing.db'
        with self.assertRaises(sqlite3.Error):
            scout.views(path, 230, _MESH)
        self.assertFalse(path.exists())

    def test_route(self):
        self.place(0)
        out = self.root / 'route'
        args = ['scout.py', '--db', str(self.db), '--zone', '230', '--mesh',
                _MESH, '--limit', '3', '--out', str(out)]
        with mock.patch.object(sys, 'argv', args), contextlib.redirect_stdout(
                io.StringIO()):
            scout.main()
        views = json.loads((out / 'views.json').read_text(encoding='utf-8'))
        with (out / 'route.csv').open(encoding='utf-8') as stream:
            cameras = [list(map(float, r)) for r in csv.reader(stream)]
        self.assertEqual(len(cameras), 3)
        self.assertEqual(cameras, [v['camera'] for v in views])
        with mock.patch.object(sys, 'argv', args), contextlib.redirect_stderr(
                io.StringIO()), self.assertRaises(SystemExit):
            scout.main()


if __name__ == '__main__':
    unittest.main()
