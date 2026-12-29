"""Check box bevels without game data or a renderer."""

import importlib.util
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import geometry_bevel
else:
    np = None
    geometry_bevel = None


def _cube():
    """A hard-edged cube with distinct colors and UV tiles on each side."""
    rows = []
    for axis in range(3):
        for side in (-1, 1):
            index = len(rows)
            quad = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                point = np.roll([side, u * 2 - 1, v * 2 - 1], axis)
                quad.append([*point, 0, 0, 0, 0xff120034 + index * 256,
                             index + u, v])
            tri = np.array(quad, float)[[[0, 1, 2], [2, 3, 0]]]
            rows.append(tri[:, ::side])
    return np.concatenate(rows)


@unittest.skipUnless(np, 'Requires NumPy')
class GeometryBevelTest(unittest.TestCase):

    def test_closed_surface(self):
        for direction in (1, -1):
            result = geometry_bevel.bevel(_cube()[:, ::direction])
            self.assertEqual(result.shape, (108, 3, 9))
            p = result[:, :, :3]
            normals = result[:, :, 3:6]
            np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1)
            cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            self.assertTrue(np.all((cross * p[:, 0]).sum(1) * direction > 0))
            self.assertTrue(np.all((normals * p).sum(2) > 0))
            self.assertLess(np.max(np.linalg.norm(p, axis=2)), np.sqrt(3))
            np.testing.assert_allclose(np.ptp(p, axis=(0, 1)), 2)
            _, ids = np.unique(p.reshape(-1, 3), axis=0, return_inverse=True)
            edges = list(zip(ids.flat, np.roll(ids.reshape(-1, 3), 1, 1).flat))
            self.assertEqual(len(set(edges)), len(edges))
            self.assertEqual(set(edges), {(y, x) for x, y in edges})

    def test_colors_and_uvs(self):
        result = geometry_bevel.bevel(_cube())
        for i, face in enumerate(np.split(result, 6)):
            self.assertTrue(np.all(face[:, :, 6] == 0xff120034 + i * 256))
            self.assertAlmostEqual(face[:, :, 7].min(), i)
            self.assertAlmostEqual(face[:, :, 7].max(), i + 1)
            self.assertAlmostEqual(face[:, :, 8].min(), 0)
            self.assertAlmostEqual(face[:, :, 8].max(), 1)

    def test_rotated_and_shuffled(self):
        mesh = _cube()
        mesh[:, :, :3] = mesh[:, :, :3] @ np.array(
            [[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]]) + 42
        np.random.default_rng(1).shuffle(mesh)
        connector = mesh[:1, [0, 0, 2]]
        self.assertIsNotNone(geometry_bevel.bevel(np.vstack([connector, mesh])))

    def test_reject_unsafe(self):
        mesh = _cube()
        for radius in (-.5, 0, 1, np.nan):
            self.assertIsNone(geometry_bevel.bevel(mesh, radius=radius))
        self.assertIsNone(geometry_bevel.bevel(mesh[1:]))
        for column, value in ((0, .5), (2, np.nan), (6, .25), (8, 3)):
            changed = mesh.copy()
            changed[0, 0, column] = value
            self.assertIsNone(geometry_bevel.bevel(changed))
        mesh[0] = mesh[0, ::-1]
        self.assertIsNone(geometry_bevel.bevel(mesh))


if __name__ == '__main__':
    unittest.main()
