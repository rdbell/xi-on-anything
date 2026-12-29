"""Check masonry geometry using a wall and a synthetic normal map."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import geometry_relief as geo
else:
    geo = np = None


def _wall():
    """A shared diagonal with an offset UV island and reversed normals."""
    wall = np.array([[0, 0, 0, 0, 0, -1, 0xff000000, 0, 0],
                     [1, 0, 0, 0, 0, -1, 0xff00ff00, 1, 0],
                     [0, 1, 0, 0, 0, -1, 0xff0000ff, 0, 1],
                     [1, 1, 0, 0, 0, -1, 0xffffffff, 1, 1]], dtype=float)
    result = wall[[[0, 1, 2], [2, 1, 3]]]
    result[1, :, 7:] += (1, -2)
    return result


@unittest.skipUnless(geo, 'Requires NumPy')
class ReliefTest(unittest.TestCase):
    """Ensure the mesh stays closed and keeps its original attributes."""

    def setUp(self):
        self.wall = _wall()
        self.height = np.tile(np.linspace(0, 1, 64), (32, 1))

    def test_surface(self):
        result = geo.relief(self.wall, self.height)
        self.assertGreater(len(result), 2)
        self.assertTrue(np.isfinite(result).all())
        a, b, c = np.moveaxis(result[:, :, :3], 1, 0)
        cross = np.cross(b - a, c - a)
        self.assertTrue((cross[:, 2] > 0).all())
        self.assertAlmostEqual(cross[:, 2].sum(), 2)
        points = result.reshape(-1, 9)
        x, y, z = points[:, :3].T
        self.assertGreater(z.max(), .01)
        self.assertLess(z.min(), -.01)
        self.assertLessEqual(np.abs(z).max(), .02)
        self.assertTrue((z * (.5 - x) >= 0).all())
        self.assertTrue((points[:, 5] < 0).all())
        lengths = np.linalg.norm(points[:, 3:6], axis=1)
        np.testing.assert_allclose(lengths, 1)
        boundary = (x == 0) | (y == 0) | (x == 1) | (y == 1) | (x + y == 1)
        self.assertTrue((z[boundary] == 0).all())
        self.assertTrue((points[boundary, 5] == -1).all())
        center = points[(x == .5) & (y == .5)]
        self.assertTrue((center[:, 6] == 0xff008080).all())
        self.assertEqual(set(map(tuple, center[:, 7:])),
                         {(.5, .5), (1.5, -1.5)})

    def test_reject(self):
        ground = self.wall.copy()
        ground[:, :, [1, 2]] = ground[:, :, [2, 1]]
        invalid = self.wall.copy()
        invalid[0, 0, 0] = np.nan
        bad_color = self.wall.copy()
        bad_color[0, 0, 6] = -1
        for mesh in (ground, invalid, bad_color, self.wall[:0],
                     self.wall[:, :, :8],
                     np.tile(self.wall, (321, 1, 1))):
            self.assertIsNone(geo.relief(mesh, self.height))
        for height in (np.ones((4, 4)), self.height * 2, np.array([[np.nan]])):
            self.assertIsNone(geo.relief(self.wall, height))

    def test_normal_map(self):
        y, x = np.indices((64, 128)) * (2 * np.pi / 64)
        rgb = np.zeros((64, 128, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.rint(128 + 30 * np.sin(x))
        rgb[:, :, 1] = np.rint(128 - 30 * np.sin(y))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'normal.png'
            Image.fromarray(rgb).save(path)
            height = geo.height_from_normal(path)
            self.assertEqual(height.shape, (64, 128))
            self.assertGreater(height[0, 0], .95)
            self.assertLess(height[32, 32], .05)
            self.assertAlmostEqual(height[0, 32], .5)
            Image.new('RGB', (8, 8), (128, 128, 0)).save(path)
            self.assertTrue((geo.height_from_normal(path) == .5).all())


if __name__ == '__main__':
    unittest.main()
