"""Check Valkurm plants on a sloping beach and optional local game data."""

import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import valkurm_beds as beds  # pylint: disable=wrong-import-position


def _part(key, points, flags=0):
    return dict(tex_key=('model', key), flags=flags,
                verts=[(p,) for p in points], tris=[(0, 1, 2), (2, 1, 3)])


def _beach():
    """A fence ends just before a cell boundary near Selbina's gate."""
    slope = [(x, .2 * x, z) for x in (-6, 6) for z in (-5, 5)]
    overlay = [(x, y - 1, z) for x, y, z in slope]
    fence = [(-.1, y, z) for y in (-2, 0) for z in (-3, -1)]
    parts = [_part('ken_sn1', slope), _part('ken_sn1', overlay, 0x8000),
             _part('wood', fence)]
    models = {'beach': {'subs': parts}}
    objects = [dict(name='beach', pos=(48, 0, -88), rot=(0, 0, 0),
                    scale=(1, 1, 1)),
               dict(name='_kin_w01_m', pos=(48, 0, -88), index=1)]
    leaf = (0, 128, 256, bytes((73, 91, 58, 128)) * (128 * 256))
    textures = {('model', key): leaf for key in ('kin_w03c', 'kin_w07c')}
    return objects, models, textures, None


class ValkurmBedsTest(unittest.TestCase):
    """Reserve wet sand, paths and structures and validate the leaf mesh."""

    def test_roots(self):
        beach = beds.Beach(_beach())
        self.assertAlmostEqual(beach.height(50, -88), .4)
        x, y, z = beach.root(50, -88, 1.)
        self.assertGreater(y, beach.height(x, z))
        self.assertIsNone(beach.root(48.1, -90, 1.))
        self.assertIsNone(beach.root(48.1, -88, 1.))
        self.assertIsNone(beach.root(42.1, -90, 1.))

    def test_waterline(self):
        for x, sea in ((48, 4), (-730, -4)):
            with self.subTest(x=x):
                source = _beach()
                source[0][0]['pos'] = x, sea, 0
                beach = beds.Beach(source)
                self.assertIsNone(beach.root(x, 0, 1.))
                self.assertIsNotNone(beach.root(x - 5, 0, 1.))

    def test_road(self):
        source = _beach()
        source[1]['beach']['subs'][0]['tex_key'] = ('model', 'ken_rs1')
        self.assertIsNone(beds.Beach(source).root(50, -88, 1.))

    def test_rotated_fence(self):
        source = _beach()
        shore = source[0][0]
        shore['world'] = zone.make_trs_row(*shore['pos'], 0, 0, 0, 1, 1, 1)
        shore['rot'] = (0, np.pi / 2, 0)
        beach = beds.Beach(source)
        self.assertIsNone(beach.root(46, -88, 1.))
        self.assertIsNotNone(beach.root(48, -90, 1.))

    def check_mesh(self, mesh):
        self.assertTrue(mesh['double_sided'])
        points, normals, _, uvs = map(np.asarray, zip(*mesh['verts']))
        self.assertTrue(np.isfinite(points).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((uvs >= 0.) & (uvs <= 1.)).all())
        indices = np.asarray(mesh['tris'])
        self.assertGreaterEqual(indices.min(), 0)
        self.assertLess(indices.max(), len(points))
        a, b, c = points[indices].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        self.assertGreater(area.min(), 0.)

    def test_mesh(self):
        source = _beach()
        mesh, = beds.build(source)
        self.check_mesh(mesh)
        self.assertEqual(mesh, beds.build(source)[0])

    @unittest.skipUnless(os.getenv('FFXI_GAME'), 'Set FFXI_GAME')
    def test_local_zone(self):
        dat = zone.resolve_zone_dat(os.environ['FFXI_GAME'], 103)
        mesh, = beds.build(zone.load_zone_dat(dat))
        self.check_mesh(mesh)


if __name__ == '__main__':
    unittest.main()
