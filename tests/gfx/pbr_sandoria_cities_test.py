"""Check San d'Oria prop dimensions, planting lines and pack boundaries."""

import collections
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import sandoria_cities as city  # pylint: disable=wrong-import-position


def _parts(recipe, name, index=1):
    meshes = collections.defaultdict(bastok_arch.Mesh)
    recipe(meshes, dict(name=name, index=index))
    return meshes


class CitiesTest(unittest.TestCase):
    """Check local profiles before the client rotation and reflection."""

    def _points(self, mesh):
        points, normals, _, _ = map(np.array, zip(*mesh.verts))
        faces = np.array(mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        areas = np.cross(b - a, c - a)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((areas * normals[faces[:, 0]]).sum(1) < 0).all())
        return points

    def test_plaza_plants_clear_rims(self):
        for index in (616, 666, 668, 1197):
            parts = _parts(city.gardens.planter, 'uwa_kadan', index)
            for label in ('leaves', 'crimson', 'gold'):
                points = self._points(parts[label])
                self.assertLess(abs(points[:, 0]).max(), .703)
                self.assertLess(abs(points[:, 2]).max(), 2.301)
                if label == 'leaves':
                    self.assertAlmostEqual(points[:, 1].max(), -.37)
                else:
                    self.assertLess(points[:, 1].max(), -.5)

    def test_lawn_edges_leave_the_paving_clear(self):
        for name, index, sign in (('san02_chip01', 42, -1),
                                  ('san02_chip02', 41, 1)):
            plants = _parts(city.gardens.lawn, name, index)
            leaves = self._points(plants['leaves'])
            self.assertGreater((sign * leaves[:, 0]).min(), -12.)
            self.assertAlmostEqual(leaves[:, 1].max(), -.19)

    def test_terraces_follow_the_three_soil_planes(self):
        for index in (160, 207):
            parts = _parts(city.gardens.terraces, 'gurden', index)
            leaves = self._points(parts['leaves'])
            for x, y in ((.65, -3.09), (2, -2.49), (3.35, -1.89)):
                bed = leaves[abs(leaves[:, 0] - x) < .65]
                self.assertAlmostEqual(bed[:, 1].max(), y)
                self.assertGreater(bed[:, 2].min(), 2.602)
                self.assertLess(bed[:, 2].max(), 12.898)
            for color in ('crimson', 'lavender', 'rose'):
                self._points(parts[color])

    def test_cleats_leave_room_for_stacking(self):
        for name, height in (('box01', 1.567), ('box02', 1.3), ('box03', .365)):
            parts = _parts(city.port.crate, name)
            for mesh in parts.values():
                points = self._points(mesh)
                self.assertLess(points[:, 1].max(), 0)
                self.assertGreater(points[:, 1].min(), -height)
            for _, _, color, _ in parts['wood'].verts:
                self.assertTrue(.50 <= color[0] <= .58)

    def test_hoops_follow_the_staves(self):
        points = self._points(_parts(city.port.cask, 'talu01')['iron'])
        radius = np.linalg.norm(points[:, [0, 2]], axis=1)
        self.assertGreater(radius.min(), .48)
        self.assertLess(radius.max(), .556)
        self.assertLess(abs(abs(points[:, 1] + .646) - .388).max(), .055)

    def test_ornaments_have_consistent_winding(self):
        for recipe, name in ((city.fit.street_lamp, 'uwa_lamp'),
                             (city.fit.wall_lamp, 'uwa_light2'),
                             (city.fit.banner, 'flagpole_01'),
                             (city.port.booth, 'house_p1_m'),
                             (city.port.quay, 'side_l11')):
            for mesh in _parts(recipe, name).values():
                self._points(mesh)

    def test_unknown_mesh_and_placement_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected mesh'):
            city.geometry(231, [], {})
        sub = dict(mesh_hash=0x703e24648190f2e3)
        models = {'san02_chip01': dict(subs=[sub])}
        with self.assertRaisesRegex(ValueError, 'Unexpected placements'):
            city.geometry(231, [dict(name='uwa_isu', index=42)], models)

    @mock.patch.object(city.zone, 'resolve_zone_dat', return_value='test')
    @mock.patch.object(city.zone, 'load_zone_dat',
                       return_value=([], {}, {}, None))
    def test_pack_is_local_and_repeatable(self, unused_load, unused_resolve):
        def sample(unused_zone, unused_objects, unused_models):
            return _parts(city.fit.street_lamp, 'uwa_lamp')

        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            game = root / 'game'
            out = root / 'pack'
            with mock.patch.object(city, 'geometry', sample):
                city.build(game, out, [])
                city.build(game, root / 'copy', [])
            info = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual(info['priority'], 226)
            self.assertFalse((out / 'materials').exists())
            zones = out / 'zones'
            self.assertEqual(sorted(p.name for p in zones.iterdir()),
                             ['231', '232', '233'])
            for folder in zones.iterdir():
                manifest = json.loads((folder / 'zone.json').read_bytes())
                self.assertEqual(manifest, dict(meshes=[
                    dict(file='detail.glb', space='ffxi')]))
                detail = folder / 'detail.glb'
                copy = root / 'copy' / detail.relative_to(out)
                self.assertEqual(detail.read_bytes(), copy.read_bytes())
            for path in (game / 'pack', out, out / 'copy'):
                with self.assertRaises(ValueError):
                    city.build(game, path, [out])


if __name__ == '__main__':
    unittest.main()
