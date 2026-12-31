"""Check Valkurm's palm skirts, fallen leaves and native plant groups."""

import copy
import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import valkurm_beds  # pylint: disable=wrong-import-position
from pbr import valkurm_groves  # pylint: disable=wrong-import-position


def _stand(x=90., y=.15, z=-45., surface='ken_sn1'):
    """Set a tilted palm into sloping sand beside a small plant."""
    corners = [(u, .13 * u - .05 * v, v) for u in (-8, 8) for v in (-8, 8)]
    part = dict(tex_key=('model', surface), flags=0,
                tris=[(0, 1, 2), (2, 1, 3)],
                verts=[(pt,) for pt in corners])
    floor = dict(name='floor', pos=(x, y, z), rot=(0, 0, 0), scale=(1, 1, 1))
    palm = dict(name='_kin_w01d_m', index=2175, pos=(x, y + .17, z),
                rot=(.14, 1.2, .03), scale=(1, 1, 1))
    flower = dict(name='_kin_w10_m', index=2222, pos=(x - 3., y - .39, z))
    bark = bytes((80, 70, 55, 128)) * 128**2
    return ([floor, palm, flower], {'floor': {'subs': [part]}},
            {('model', 'kin_w02c'): (0, 128, 128, bark)}, None)


def _attributes(mesh):
    return tuple(np.asarray(a, dtype='f') for a in zip(*mesh['verts']))


class ValkurmGrovesTest(unittest.TestCase):
    """Test rooted geometry and the boundaries of each stand."""

    def check_mesh(self, mesh):
        points, normals, colors, uv = _attributes(mesh)
        self.assertTrue(mesh['double_sided'])
        self.assertTrue(mesh['albedo_png'].startswith(b'\x89PNG'))
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.,
                                   atol=1e-6)
        for values in (uv, colors):
            self.assertTrue(((values >= 0.) & (values <= 1.)).all())
        tris = np.asarray(mesh['tris'])
        self.assertGreaterEqual(tris.min(), 0)
        self.assertLess(tris.max(), len(points))
        a, b, c = points[tris].transpose(1, 0, 2)
        self.assertGreater(np.linalg.norm(np.cross(b - a, c - a),
                                          axis=1).min(), 0.)

    def test_repeatable(self):
        source = _stand()
        original = copy.deepcopy(source)
        mesh, = valkurm_groves.build(source)
        self.check_mesh(mesh)
        self.assertEqual(source, original)
        self.assertEqual(mesh, valkurm_groves.build(source)[0])

    def test_contact(self):
        # The oasis has no grass seed heads on the dry frond strip.
        source = _stand(x=162., z=151.)
        mesh, = valkurm_groves.build(source)
        points, _, _, uv = _attributes(mesh)
        floor = valkurm_beds.Beach(source)
        # The first two strips hold bark and dry fronds. Both end in sand.
        for low in (0., .2):
            mask = (uv[:, 0] > low) & (uv[:, 0] < low + .2)
            ends = points[mask & (uv[:, 1] > .95)]
            self.assertGreater(len(ends), 12)
            for x, y, z in ends:
                self.assertGreater(y, floor.height(x, z))
        stems = points[(uv[:, 0] > .6) & (uv[:, 0] < .8) & (uv[:, 1] < .05)]
        self.assertGreater(len(stems), 12)
        for x, y, z in stems:
            self.assertGreater(y, floor.height(x, z))

    def test_leaf_seams(self):
        mesh, = valkurm_groves.build(_stand(x=162., z=151.))
        _, _, _, uv = _attributes(mesh)
        tris = np.asarray(mesh['tris'])
        # Both halves share the same edge along the midrib.
        rib = np.isclose(uv[:, 0], .7)
        pairs = tris[rib[tris].sum(1) == 2]
        self.assertGreater(len(pairs), 12)
        edges = pairs[rib[pairs]].reshape(-1, 2)
        _, counts = np.unique(np.sort(edges, axis=1), axis=0,
                              return_counts=True)
        self.assertTrue((counts == 2).all())

    def test_fallen_joints(self):
        source = _stand(x=162., z=151.)
        mesh, = valkurm_groves.build(source)
        points, _, _, uv = _attributes(mesh)
        dry = (uv[:, 0] > .2) & (uv[:, 0] < .4)
        # The stand has one fallen frond. Follow it from the buried stem.
        tris = np.asarray(mesh['tris'])
        tris = tris[dry[tris].all(1)]
        ends = dry & (uv[:, 1] > .95)
        connected = dry & (uv[:, 1] < .05)
        self.assertEqual(connected.sum(), 3)
        while True:
            reached = np.unique(tris[connected[tris].any(1)])
            if connected[reached].all():
                break
            connected[reached] = True
        np.testing.assert_array_equal(connected, dry)
        floor = valkurm_beds.Beach(source)
        joints = dry & np.isclose(uv[:, 0], .3) & (uv[:, 1] > .05) & ~ends
        self.assertGreater(joints.sum(), 12)
        for x, y, z in points[joints]:
            self.assertLess(y, floor.height(x, z))

    def test_habitats(self):
        def tiles(x, z):
            mesh, = valkurm_groves.build(_stand(x=x, z=z))
            return set(np.floor(_attributes(mesh)[3][:, 0] * 5))

        self.assertIn(3, tiles(162., 151.))
        self.assertNotIn(3, tiles(495., 308.))
        self.assertIn(4, tiles(495., 308.))

    def test_waterlines(self):
        for x, y in ((90., 4.8), (-743., -3.2)):
            with self.subTest(x=x):
                with self.assertRaisesRegex(ValueError, 'dry ground'):
                    valkurm_groves.build(_stand(x=x, y=y))

    def test_road(self):
        with self.assertRaisesRegex(ValueError, 'dry ground'):
            valkurm_groves.build(_stand(surface='ken_rs1'))

    def test_buried_road(self):
        source = _stand()
        del source[0][1]
        self.assertTrue(valkurm_groves.build(source))
        parts = source[1]['floor']['subs']
        road = dict(parts[0], tex_key=('model', 'ken_rs1'))
        road['verts'] = [((x, y + .57, z),) for (x, y, z), in road['verts']]
        parts.append(road)
        with self.assertRaisesRegex(ValueError, 'dry ground'):
            valkurm_groves.build(source)

    @unittest.skipUnless(os.getenv('FFXI_GAME'), 'Set FFXI_GAME')
    def test_local_zone(self):
        dat = zone.resolve_zone_dat(os.environ['FFXI_GAME'], 103)
        mesh, = valkurm_groves.build(zone.load_zone_dat(dat))
        self.check_mesh(mesh)
        self.assertEqual(set(np.floor(_attributes(mesh)[3][:, 0] * 5)),
                         set(range(5)))


if __name__ == '__main__':
    unittest.main()
