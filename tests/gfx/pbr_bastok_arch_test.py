"""Check the Bastok trim against small synthetic shops and walls."""

import collections
import json
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import bastok_arch as arch  # pylint: disable=wrong-import-position


class BastokArchTest(unittest.TestCase):
    """Check the geometry after the same float conversion as the GLB."""

    def setUp(self):
        self.mesh = arch.Mesh()

    def _check_solid(self):
        points = np.array([v[0] for v in self.mesh.verts], dtype=np.float32)
        normals = np.array([v[1] for v in self.mesh.verts])
        faces = np.array(self.mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        areas = np.cross(b - a, c - a)
        self.assertTrue((np.linalg.norm(areas, axis=1) > 1e-6).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((areas * normals[faces[:, 0]]).sum(1) < 0).all())
        _, ids = np.unique(points, axis=0, return_inverse=True)
        corners = ids.reshape(-1)[faces]
        edges = collections.Counter(zip(corners.flat,
                                        np.roll(corners, -1, axis=1).flat))
        self.assertEqual(max(edges.values()), 1)
        self.assertEqual(set(edges), {(j, i) for i, j in edges})
        return points

    def test_fold_catches_each_seam(self):
        seam = np.array([[-2., -4., 1.], [-2., -3.8, -1.],
                         [0., -3.7, -1.], [2., -3.8, -1.]])
        arch.hem(self.mesh, seam)
        points = self._check_solid()
        for anchor in seam:
            lip = points[abs(points[:, 1] - anchor[1] + .017) < 1e-5]
            self.assertLess(np.linalg.norm(lip - anchor, axis=1).min(), .05)
        self.assertLess(points[:, 1].max(), -3.4)
        self.assertGreater(points[:, 1].max(), -3.5)

    def test_cap_follows_rising_wall_around_corner(self):
        path = np.array([[0., 0., 0.], [3., 0., 0.], [3., -1., 3.]])
        arch.coping(self.mesh, path)
        points = self._check_solid()
        self.assertAlmostEqual(points[:, 1].max(), .07, places=5)
        self.assertLess(points[:, 1].min(), -1.06)
        self.assertLess(points[:, 0].max(), 3.24)

    def test_do_not_bridge_gaps(self):
        rows = np.zeros((2, 3, 9))
        rows[:, :, 0] = [[1, 2, 1], [3, 4, 3]]
        rows[:, 2, 1] = 1.
        paths = list(arch.ridges(rows, 'wall', 0.))
        self.assertEqual([p[:, 0].tolist() for p in paths], [[1, 2], [3, 4]])

    def test_leave_fountain_end_and_transparent_side_clear(self):
        rows = np.zeros((3, 3, 9))
        rows[:, :, 0] = [[-4, -3, -4], [1, 2, 1], [3, 4, 3]]
        rows[:2, :, 2] = -13
        rows[:, 2, 1] = 1.
        paths = list(arch.ridges(rows, 'ad_brig', 0.))
        self.assertEqual([p[:, 0].tolist() for p in paths], [[1, 2]])

    def test_crate_keeps_stacking_planes(self):
        arch.cleats(self.mesh, np.array([[-.4, -.575, -.57], [.4, 0., .57]]))
        points = self._check_solid()
        self.assertLess(points[:, 1].max(), 0.)
        self.assertGreater(points[:, 1].min(), -.575)
        self.assertAlmostEqual(points[:, 0].max(), .431, places=5)

    def test_client_rotation_overrides_cached_matrix(self):
        item = dict(pos=(10, 0, 7), rot=(0, math.pi / 2, 0), scale=(1, 1, 1),
                    world=np.eye(4).ravel())
        self.mesh.face(np.eye(3), [(0, 0)] * 3, False)
        self.mesh.place(item, 0)
        np.testing.assert_allclose(self.mesh.verts[0][0], [10, 0, 6])

    def test_zone_pack_has_no_material_or_water_overrides(self):
        arch.coping(self.mesh, np.array([[0., 0., 0.], [2., 0., 0.]]))
        prim = self.mesh.primitive('stone', Image.new('RGBA', (2, 2)))
        with tempfile.TemporaryDirectory() as folder:
            out = pathlib.Path(folder) / 'pack'
            arch.write_pack(out, [prim])
            self.assertEqual({str(p.relative_to(out)) for p in out.rglob('*')
                              if p.is_file()},
                             {'pack.json', 'zones/235/zone.json',
                              'zones/235/market.glb'})
            manifest = out / 'zones/235/zone.json'
            self.assertEqual(json.loads(manifest.read_text(encoding='utf-8')),
                             {'meshes': [{'file': 'market.glb',
                                          'space': 'ffxi'}]})
            with self.assertRaises(FileExistsError):
                arch.write_pack(out, [prim])


if __name__ == '__main__':
    unittest.main()
