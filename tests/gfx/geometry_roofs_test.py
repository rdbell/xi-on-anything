"""Check the reconstructed eaves and the boundary between roof tiles."""

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_roofs
else:
    geometry_roofs = np = None


def _roof():
    rows = []
    for y, radius in enumerate([2., 3.25, 4.]):
        for i in range(9):
            a = i * np.pi * 2 / 9
            x, z = np.sin(a), np.cos(a)
            rows.append([radius * x, y, radius * z, x, -1, z, 0xff203040,
                         i / 9, y / 2])
    faces = []
    for start in (0, 9):
        for i in range(9):
            a, b = start + i, start + (i + 1) % 9
            faces.extend([[a, b, b + 9], [a, b + 9, a + 9]])
    return np.asarray(rows)[faces]


@unittest.skipUnless(geometry_roofs, 'Requires NumPy and Pillow')
class RoofTest(unittest.TestCase):

    def test_curve(self):
        source = _roof()
        mesh = geometry_roofs.PAIRS[0][0]
        result = geometry_roofs.roofs(source, mesh)
        self.assertEqual(len(result), 1296)
        low, high = (f(source[..., :3], axis=(0, 1)) for f in (np.min, np.max))
        self.assertTrue((result[..., :3] >= low - 1e-6).all())
        self.assertTrue((result[..., :3] <= high + 1e-6).all())
        self.assertTrue((result[..., 6] == 0xff203040).all())
        points = result[..., :3].astype(np.float32)
        edges = Counter(tuple(sorted((tuple(a), tuple(b))))
                        for tri in points
                        for a, b in zip(tri, np.roll(tri, 1, axis=0)))
        for (a, b), n in edges.items():
            if a[1] == b[1] and a[1] in (0, 2):
                self.assertEqual(n, 1)
            else:
                self.assertEqual(n, 2)

    def test_reject(self):
        rows = _roof()
        self.assertIsNone(geometry_roofs.roofs(rows, 0))
        self.assertIsNone(geometry_roofs.profile(rows[1:]))
        rows[0, 0, 2] += .04
        self.assertIsNone(geometry_roofs.profile(rows))


if __name__ == '__main__':
    unittest.main()
