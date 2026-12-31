"""Check the tide line on a small sand shelf and optional local game data."""

import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import valkurm_beds  # pylint: disable=wrong-import-position
from pbr import valkurm_coast as coast  # pylint: disable=wrong-import-position


def _shelf(height=-4., material='ken_sn1'):
    verts = [((x, 0., z),) for x in (-8., 8.) for z in (-12., 12.)]
    part = dict(tex_key=('model', material), flags=0, verts=verts,
                tris=[(0, 1, 2), (2, 1, 3)])
    obj = dict(name='beach', pos=(-756., height, 154.), rot=(0, 0, 0),
               scale=(1, 1, 1))
    return [obj], {'beach': {'subs': [part]}}, {}, None


class CoastTest(unittest.TestCase):
    """Validate rooted, repeatable geometry and normals after GLB rounding."""

    def test_shelf(self):
        narrow = _shelf()
        narrow[0][0]['scale'] = (.04, 1., .04)
        for source in (_shelf(4.), _shelf(-3.9), narrow,
                       _shelf(material='ken_rs1')):
            with self.assertRaisesRegex(ValueError, 'No sand shelf'):
                coast.build(source)

    def check_shapes(self, meshes):
        self.assertEqual([m['mat_key'] for m in meshes],
                         ['shore_stone', 'driftwood', 'kelp', 'shells'])
        for mesh in meshes:
            with self.subTest(name=mesh['node_name']):
                verts = zip(*mesh['verts'])
                pos, normal, color, uv = [np.asarray(v, 'f') for v in verts]
                self.assertTrue(np.isfinite(pos).all())
                np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.,
                                           atol=1e-6)
                for field in (color, uv):
                    self.assertTrue(((0. <= field) & (field <= 1.)).all())
                faces = np.asarray(mesh['tris'])
                self.assertGreaterEqual(faces.min(), 0)
                self.assertLess(faces.max(), len(pos))
                a, b, c = pos[faces].transpose(1, 0, 2)
                area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
                self.assertGreater(area.min(), 0.)
                for name in ('albedo_png', 'normal_png'):
                    self.assertTrue(mesh[name].startswith(b'\x89PNG'))

    def test_repeatable(self):
        meshes = coast.build(_shelf())
        self.check_shapes(meshes)
        self.assertEqual(meshes, coast.build(_shelf()))

    @unittest.skipUnless(os.getenv('FFXI_GAME'), 'Set FFXI_GAME')
    def test_shores(self):
        path = zone.resolve_zone_dat(os.environ['FFXI_GAME'], 103)
        source = zone.load_zone_dat(path)
        beach = valkurm_beds.Beach(source)
        meshes = coast.build(source)
        self.check_shapes(meshes)
        for mesh in meshes:
            positions = np.asarray([p for p, _, _, _ in mesh['verts']], 'f')
            x, y, z = positions.T
            hidden = x < -700
            reaches = (-x[hidden] - 758., -z[(~hidden) & (x < 0)] - 118.,
                       -z[x > 0] - 158.)
            for reach in reaches:
                self.assertTrue(reach.size)
                self.assertGreater(reach.min(), -8.)
                self.assertLess(reach.max(), 11.)
            ground = [beach.height(px, pz) for px, _, pz in positions.tolist()]
            self.assertNotIn(None, ground)
            heights = np.asarray(ground) - y
            self.assertLess(heights.min(), 0.)
            self.assertGreater(heights.max(), 0.)


if __name__ == '__main__':
    unittest.main()
