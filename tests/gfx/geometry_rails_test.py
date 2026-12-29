"""Check rail profiles, adjacent sections and the original UV boundaries."""

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import geometry_rails
else:
    geometry_rails = np = None


def _bridge(start):
    profile = [(.9, 0.), (1., -.95), (1.2, -1.), (1.4, -.95), (1.6, 0.)]
    rows = []
    for i, pair in enumerate(zip(profile, profile[1:])):
        normals = [(np.sign(x - 1.2), -1, 0) for x, _ in pair]
        quad = np.array([[x, y, z, *normals[k], 0x90807060, i + k, j]
                         for k, (x, y) in enumerate(pair)
                         for j, z in enumerate([start, start + 4])])
        rows.extend(quad[[[0, 2, 1], [1, 2, 3]]])
    return np.array(rows)


def _rod():
    ring = [(-.03, 0), (0, .03), (.03, 0), (0, -.03)]
    rows = []
    for i, pair in enumerate(zip(ring, ring[1:] + ring[:1])):
        quad = np.array([[x, y, z, x / .03, 0, z / .03, 0xff00ff01, j, k + i]
                         for k, (x, z) in enumerate(pair)
                         for j, y in enumerate([0., .75])])
        rows.extend(quad[[[0, 2, 1], [1, 2, 3]]])
    return np.array(rows)


def _boundary(faces):
    edges = Counter(tuple(sorted((tuple(a), tuple(b))))
                    for tri in faces[..., :3].astype(np.float32)
                    for a, b in zip(tri, np.roll(tri, 1, axis=0)))
    return np.array([key for key, count in edges.items() if count == 1])


@unittest.skipUnless(geometry_rails, 'Requires NumPy')
class RailsTest(unittest.TestCase):

    def test_stone(self):
        mesh, _ = geometry_rails.PAIRS[0]
        original = _bridge(0)
        result = geometry_rails.rails(original, mesh)
        self.assertTrue((result[..., 6] == 0x90807060).all())
        self.assertGreater(len(result), len(original))
        np.testing.assert_allclose(np.linalg.norm(result[..., 3:6], axis=2), 1)
        for bound in (np.min, np.max):
            np.testing.assert_allclose(bound(result[..., :3], axis=(0, 1)),
                                       bound(original[..., :3], axis=(0, 1)))
            np.testing.assert_allclose(bound(result[..., 7:], axis=(0, 1)),
                                       bound(original[..., 7:], axis=(0, 1)))
        self.assertGreater(len(np.unique(result[..., 0])), 10)

    def test_joint(self):
        a, b = geometry_rails.PAIRS[:2]
        first = geometry_rails.rails(_bridge(0), a[0])
        other = geometry_rails.rails(_bridge(4), b[0])
        boundary = _boundary(np.concatenate((first, other)))
        self.assertFalse(np.all(boundary[:, :, 2] == 4, axis=1).any())
        base = boundary[np.all(boundary[:, :, 1] == 0., axis=1)]
        self.assertEqual(len(base), 4)
        self.assertGreater(first[first[..., 2] == 4, 1].min(), -1.)

    def test_garden(self):
        mesh, _ = geometry_rails.PAIRS[2]
        result = geometry_rails.rails(_rod(), mesh)
        radius = np.linalg.norm(result[..., [0, 2]], axis=2)
        np.testing.assert_allclose(radius, .03)
        np.testing.assert_allclose(result[..., [3, 5]] * .03,
                                   result[..., [0, 2]])
        edges = _boundary(result)
        self.assertTrue((edges[:, 0, 1] == edges[:, 1, 1]).all())
        self.assertEqual(len(edges), 24)

    def test_reject(self):
        self.assertIsNone(geometry_rails.rails(_bridge(0), 0))
        mesh, _ = geometry_rails.PAIRS[0]
        self.assertIsNone(geometry_rails.rails(_bridge(0)[1:], mesh))
        mesh, _ = geometry_rails.PAIRS[2]
        self.assertIsNone(geometry_rails.rails(_rod()[:-1], mesh))


if __name__ == '__main__':
    unittest.main()
