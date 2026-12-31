"""Check Bastok fittings, door clearance and the three-zone pack."""

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import bastok_cities as cities  # pylint: disable=wrong-import-position


# Exercise the same per-model recipes and placement checks as the bake.
# pylint: disable=protected-access
def _fixture(number, name):
    return next(row for row in cities._DISTRICTS[number] if row[0] == name)


def _local(number, name):
    f = cities.Fittings()
    _fixture(number, name)[3](f, dict(name=name, index=42))
    return f


def _source(number):
    """Build a tiny DAT stand-in with the surveyed hashes and indices."""
    objects = []
    models = {}
    for name, key in cities._SURFACES[number]:
        models[name] = dict(subs=[dict(mesh_hash=key)])
    for name, key, indices, _ in cities._DISTRICTS[number]:
        models[name] = dict(subs=[dict(mesh_hash=key)])
        for index in indices or [2000 + len(objects)]:
            objects.append(dict(index=index, name=name, pos=(1., 2., 3.),
                                rot=(0., .7, 0.), scale=(1., 1., 1.)))
    return objects, models, {}, None
# pylint: enable=protected-access


def _positions(mesh):
    return np.array([v[0] for v in mesh.verts], dtype=np.float32)


class BastokCitiesTest(unittest.TestCase):
    """Test the exported geometry without requiring a game install."""

    def test_all_faces_are_clockwise_and_wood_is_dark(self):
        image = Image.new('RGB', (16, 16))
        with mock.patch.object(cities, '_boards', return_value=image), \
             mock.patch.object(cities, '_albedo', return_value=image):
            for number in (234, 236, 237):
                parts = cities.district(number, _source(number), [])
                for part in parts:
                    with self.subTest(zone=number, finish=part['mat_name']):
                        self._check_faces(part)
                        if part['mat_name'] == 'oak':
                            shades = np.array([v[2][:3] for v in part['verts']])
                            self.assertGreaterEqual(shades.min(), .50)
                            self.assertLessEqual(shades.max(), .58)

    def _check_faces(self, part):
        vertices = part['verts']
        points = np.array([v[0] for v in vertices], dtype=np.float32)
        normals = np.array([v[1] for v in vertices])
        faces = np.array(part['tris'])
        a, b, c = points[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        self.assertTrue(((cross * normals[faces[:, 0]]).sum(1) < -1e-7).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)

    def test_mine_iron_stays_on_fixed_posts(self):
        for name in ('door2', 'door2-r'):
            f = _local(234, name)
            for mesh in (f.iron, f.brass):
                self.assertLess(_positions(mesh)[:, 0].max(), 0.)
            x, y, _ = _positions(f.wood).T
            self.assertTrue((x[y >= 5.05] < 0).all())
            self.assertLess(y[x > 1.1].max(), 3.967)

    def test_shop_and_workshop_leaves_stay_clear(self):
        for zone, name, axis, sign in ((236, 'door_shop', 0, 1),
                                       (237, 'kouboudoorl', 2, -1),
                                       (237, 'kouboudoorr', 2, 1)):
            f = _local(zone, name)
            for mesh in (f.iron, f.brass, f.wood):
                self.assertGreater((sign * _positions(mesh)[:, axis]).min(), 0)

    def test_tent_hem_clears_the_entry(self):
        x, y, z = _positions(_local(236, 'tent_b_m').cloth).T
        self.assertGreater(z[abs(x) < 2.5].min(), 1.8)
        self.assertLess(y.max(), -2.35)
        self.assertGreater(np.ptp(y), .35)

    def test_moorings_hug_the_water_side_of_the_deck(self):
        f = _local(236, 'sip_port_fen')
        for mesh in (f.iron, f.wood, f.brass):
            x, y, z = _positions(mesh).T
            self.assertGreater(x.min(), 1.3)
            self.assertLess(x.max(), 17.85)
            self.assertGreater(z.min(), 3.5)
            self.assertLess(z.max(), 4.1)
            self.assertLess(y.max(), 7.45)
        self.assertGreater(_positions(f.wood)[:, 1].max(), 7.36)

    def test_girders_follow_the_fixed_diagonal(self):
        f = _local(237, 'lift11')
        for mesh in (f.iron, f.brass):
            x, y, z = _positions(mesh).T
            self.assertLess(abs(z - .066).max(), .21)
            self.assertLess(abs(y - 1.536 * x + 1.057).max(), .26)

    def test_reject_unreviewed_geometry_and_placements(self):
        source = _source(236)
        source[1]['tent_b_h']['subs'][0]['mesh_hash'] = 0
        with self.assertRaisesRegex(ValueError, 'Unexpected mesh'):
            cities.district(236, source, [])
        source = _source(236)
        obj = next(o for o in source[0] if o['index'] == 463)
        obj['name'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Unexpected placement'):
            cities.district(236, source, [])

    def test_pack_is_local_and_complete(self):
        f = _local(234, 'cube')
        prim = f.wood.primitive('oak', Image.new('RGB', (8, 8)))
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            game, pack = root / 'game', root / 'pack'
            with mock.patch.object(cities.zone, 'resolve_zone_dat',
                                   return_value='local'), \
                 mock.patch.object(cities.zone, 'load_zone_dat'), \
                 mock.patch.object(cities, 'district', return_value=[prim]):
                cities.build(game, [], pack)
            config = json.loads((pack / 'pack.json').read_bytes())
            self.assertEqual(config['priority'], 225)
            self.assertFalse((pack / 'materials').exists())
            zones = list((pack / 'zones').iterdir())
            self.assertEqual({p.name for p in zones}, {'234', '236', '237'})
            for folder in zones:
                data = json.loads((folder / 'zone.json').read_bytes())
                entry, = data['meshes']
                self.assertEqual(entry['space'], 'ffxi')
                self.assertEqual((folder / entry['file']).read_bytes()[:4],
                                 b'glTF')
            for dest in (game / 'pack', pack, pack / 'child'):
                with self.assertRaises(ValueError):
                    cities.build(game, [pack], dest)

    def test_failed_bake_leaves_no_partial_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            with mock.patch.object(cities.zone, 'resolve_zone_dat',
                                   return_value=None):
                with self.assertRaisesRegex(ValueError, 'Cannot resolve'):
                    cities.build(root / 'game', [], root / 'pack')
            self.assertFalse((root / 'pack').exists())


if __name__ == '__main__':
    unittest.main()
