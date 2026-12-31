"""Check local fittings against rotated, mirrored and original placements."""

import copy
import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import valkurm_craft as craft  # pylint: disable=wrong-import-position


def _placement(name, key):
    obj = dict(name=name, pos=(0., 0., 0.), rot=(0., 0., 0.),
               scale=(1., 1., 1.))
    return [obj], {name: {'subs': [{'mesh_hash': key}]}}, {}, []


def _attributes(mesh):
    return tuple(map(np.asarray, zip(*mesh['verts'])))


class ValkurmCraftTest(unittest.TestCase):
    """Keep the entrance clear and each fitting on its original landmark."""

    def check_mesh(self, mesh):
        points, normals, colors, uv = _attributes(mesh)
        for values in (points, normals, colors, uv):
            self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        indices = np.asarray(mesh['tris'])
        self.assertGreaterEqual(indices.min(), 0)
        self.assertLess(indices.max(), len(points))
        a, b, c = points[indices].transpose(1, 0, 2)
        facing = np.cross(b - a, c - a) * normals[indices].mean(1)
        self.assertTrue((facing.sum(1) < 0.).all())
        self.assertEqual(mesh['albedo_png'][:8], b'\x89PNG\r\n\x1a\n')

    def test_mirrored_return(self):
        source = _placement('guard_wall_c', 0x1647ef0c395ef926)
        plain, = craft.build(source)
        points = _attributes(plain)[0]
        obj, = source[0]
        obj.update(pos=(6., 4., -2.), rot=(0., np.pi / 2., 0.),
                   scale=(-1., 1., 1.))
        original = copy.deepcopy(source)
        placed, = craft.build(source)
        self.assertEqual(source, original)
        self.check_mesh(placed)
        np.testing.assert_allclose(_attributes(placed)[0],
                                   points[:, [2, 1, 0]] + obj['pos'])
        self.assertEqual(placed['albedo_png'], plain['albedo_png'])
        self.assertGreaterEqual(points[:, 0].min(), -4.1)
        self.assertGreaterEqual(points[:, 2].min(), -2.1)
        # The posts have a half-width of 10 cm. Allow 5 cm for rivet heads.
        inside = np.abs(points[:, ::2] - 2.) <= .15
        self.assertTrue(inside.any(axis=1).all())
        self.assertLessEqual(points[:, ::2].max(), 2.15)

    def test_gate_gap(self):
        source = _placement('ke_kabe', 0xa310640cfc4a2767)
        mesh, = craft.build(source)
        self.check_mesh(mesh)
        points = _attributes(mesh)[0]
        self.assertGreater(points[:, 0].min(), 2.9)

    def test_hull_bends(self):
        """The grain and grooves meet at both ends of each side."""
        for name, key in (('kobune01', 0x52cd07317279c73e),
                          ('kobune08', 0x6b820797a57a9465)):
            mesh, = craft.build(_placement(name, key))
            self.check_mesh(mesh)
            points, _, colors, uv = _attributes(mesh)
            faces = np.asarray(mesh['tris'])
            x, y = points[faces, :2].transpose(2, 0, 1)
            rows = np.column_stack((points, colors, uv))
            # The lower half of the sheet belongs to the hull planks.
            boards = (uv[faces, 1] > .5).all(axis=1)
            self.assertTrue(boards.any())
            for bend, eye in ((-3.041, -2.485), (2.986, 2.43)):
                with self.subTest(model=name, bend=bend):
                    seam = np.isclose(x, bend) & (y > .7)
                    edges = seam.sum(1) == 2
                    side = x.mean(1) > bend
                    halves = []
                    for mask in (edges & side, edges & ~side):
                        self.assertTrue(mask.any())
                        verts = faces[mask][seam[mask]]
                        halves.append(np.unique(rows[verts].round(6), axis=0))
                    self.assertLess(halves[0][:, 1].min(), .74)
                    self.assertGreater(halves[0][:, 1].max(), 1.82)
                    np.testing.assert_array_equal(*halves)

                    clear = ((x < eye - .22).all(1) | (x > eye + .22).all(1)
                             | (y < -.712).all(1) | (y > -.272).all(1))
                    self.assertTrue(clear[boards].all())

    def test_unknown_geometry(self):
        with self.assertRaisesRegex(ValueError, 'kobune01'):
            craft.build(_placement('kobune01', 0))
        with self.assertRaisesRegex(ValueError, 'landmarks'):
            craft.build(_placement('other', 0))

    @unittest.skipUnless(os.getenv('FFXI_GAME'), 'Set FFXI_GAME')
    def test_local_zone(self):
        dat = zone.resolve_zone_dat(os.environ['FFXI_GAME'], 103)
        source = zone.load_zone_dat(dat)
        mesh, = craft.build(source)
        self.check_mesh(mesh)
        points = _attributes(mesh)[0]
        # The gate, the outpost and the wreck are separated by open sand.
        occupied = np.zeros(len(points), dtype=bool)
        for x, z, radius in ((65, -81, 28), (130, 106, 25), (237, -151, 8)):
            nearby = np.linalg.norm(points[:, ::2] - (x, z), axis=1) < radius
            self.assertTrue(nearby.any())
            occupied |= nearby
        self.assertTrue(occupied.all())


if __name__ == '__main__':
    unittest.main()
