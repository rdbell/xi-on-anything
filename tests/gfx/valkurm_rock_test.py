"""Check Valkurm cliff relief and the contact between drifts and sand."""

import os
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import valkurm_beds  # pylint: disable=wrong-import-position
from pbr import valkurm_rock as rock  # pylint: disable=wrong-import-position


def _wall(flags=0, key='kin_w01'):
    """The two triangles share a diagonal with different UVs."""
    points = [(-4., -4., 0.), (4., -4., 0.), (4., 4., 0.), (-4., 4., 0.)]
    vertices = [(points[k], (0., 0., 1.), 0, (i/6, .6))
                for i, k in enumerate((0, 1, 2, 0, 2, 3))]
    part = dict(tex_key=('model', key), flags=flags,
                verts=vertices, tris=[(0, 1, 2), (3, 4, 5)])
    obj = dict(name='ke_moa_st1_m', pos=(225., -6., -150.),
               rot=(0, 0, 0), scale=(1, 1, 1))
    texture = 0, 4, 4, bytes((150, 144, 133, 255)) * 16
    textures = {('model', 'kin_w01'): texture}
    return [obj], {obj['name']: {'subs': [part]}}, textures, None


class RockTest(unittest.TestCase):
    """Check the painted seams, placement and lighting normals."""

    def test_scope(self):
        inland = _wall()
        inland[0][0]['pos'] = (0, 0, 0)
        for source in (inland, _wall(0x8000), _wall(key='kin_fg01')):
            with self.assertRaisesRegex(ValueError, 'No exposed'):
                rock.build(source)

    def check_mesh(self, mesh):
        pos, normal, color, uv = [np.asarray(v, 'f') for v in zip(
            *mesh['verts'])]
        self.assertTrue(np.isfinite(pos).all())
        np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.,
                                   atol=1e-6)
        self.assertTrue(((0. <= color) & (color <= 1.)).all())
        self.assertTrue(np.isfinite(uv).all())
        faces = np.asarray(mesh['tris'])
        self.assertGreaterEqual(faces.min(), 0)
        self.assertLess(faces.max(), len(pos))
        a, b, c = pos[faces].transpose(1, 0, 2)
        self.assertGreater(np.linalg.norm(np.cross(b-a, c-a), axis=1).min(), 0.)
        return pos, faces

    def test_paint_seam(self):
        mesh, = rock.build(_wall())
        pos, _ = self.check_mesh(mesh)
        self.assertLess(pos[:, 2].min(), -150)
        self.assertGreater(pos[:, 2].max(), -149.9)
        seam = pos[np.isclose(pos[:, 0] - 225., pos[:, 1] + 6.)]
        unique, count = np.unique(seam, axis=0, return_counts=True)
        self.assertGreater(len(unique), 3)
        self.assertTrue((count == 2).all())
        self.assertEqual(mesh, rock.build(_wall())[0])

    def test_rotation(self):
        source = _wall()
        source[0][0]['rot'] = (0, np.pi / 2, 0)
        mesh, = rock.build(source)
        pos, _ = self.check_mesh(mesh)
        self.assertLess(pos[:, 0].min(), 225.)
        self.assertGreater(pos[:, 0].max(), 225.1)

    def test_steep_bank(self):
        source = _wall()
        source[0].append(dict(source[0][0], name='bank', pos=(147, -9, 133)))
        points = [((x, -.75*z, z),) for x in (-4, 4) for z in (-4, 4)]
        face = dict(tex_key=('model', 'ken_sn1'), flags=0,
                    verts=points, tris=[(0, 1, 2), (2, 1, 3)])
        source[1]['bank'] = dict(subs=[face])
        beach = valkurm_beds.Beach(source)
        self.assertIsNone(beach.height(147, 134))
        self.assertAlmostEqual(beach.height(147, 134, min_normal=.74), -9.75)
        self.assertIsNone(beach.height(147, 140, min_normal=.74))

        mesh, = rock.build(source)
        pos, faces = self.check_mesh(mesh)
        bank = pos[:, 2] > 0
        self.assertTrue(bank.any())
        rim = self.boundary(faces[bank[faces].all(1)])
        rise = -9 - .75 * (pos[:, 2] - 133) - pos[:, 1]
        self.assertLess(rise[rim].max(), 0.)
        self.assertGreater(rise[bank].max(), .05)

    @staticmethod
    def boundary(faces):
        edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, ::2]))
        pairs, counts = np.unique(np.sort(edges), axis=0, return_counts=True)
        return np.unique(pairs[counts == 1])

    @unittest.skipUnless(os.getenv('FFXI_GAME'), 'Set FFXI_GAME')
    def test_drift_edges(self):
        path = zone.resolve_zone_dat(os.environ['FFXI_GAME'], 103)
        source = zone.load_zone_dat(path)
        meshes = {mesh['mat_key']: mesh for mesh in rock.build(source)}
        self.check_mesh(meshes['limestone'])
        pos, faces = self.check_mesh(meshes['sand_drifts'])
        rim = self.boundary(faces)
        beach = valkurm_beds.Beach(source)
        ground = [beach.height(x, z) for x, _, z in pos.tolist()]
        self.assertNotIn(None, ground)
        rise = np.asarray(ground) - pos[:, 1]
        self.assertLess(rise[rim].max(), 0.)
        self.assertGreater(rise.max(), .05)


if __name__ == '__main__':
    unittest.main()
