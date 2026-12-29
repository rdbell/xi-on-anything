"""Check vault curvature and continuity on small synthetic meshes."""

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import geometry_arches
else:
    geometry_arches = np = None

_GATE = 0xed73e22f934e2727
_BRIDGE = 0x845bc6a522ee7ea2


def _vault(cx=0, cy=-4.05, radius=3.9, depth=1, sweep=26):
    """A pair of faces wrapping a vault with a diagonal UV seam."""
    rows = []
    for t in np.deg2rad([0, sweep]):
        x, y = np.sin(t), -np.cos(t)
        for z in (0, depth):
            rows.append([cx + radius * x, cy + radius * y, z, -x, -y, 0,
                         0xff0000ff if z else 0xff00ff00, x, z])
    faces = np.array(rows)[[[0, 1, 2], [2, 1, 3]]]
    faces[1, :, 7] += 2
    return faces


@unittest.skipUnless(np, 'Requires NumPy')
class ArchesTest(unittest.TestCase):

    def test_angles(self):
        for mesh, x, y, radius in [(_GATE, 0, -4.05, 3.9),
                                   (_BRIDGE, -11.567, -1, 3.7),
                                   (_BRIDGE, 12.433, -1, 5.1)]:
            with self.subTest(mesh=mesh, x=x):
                source = _vault(x, y, radius)
                faces = geometry_arches.arches(source, mesh)
                points = faces[..., :2] - (x, y)
                np.testing.assert_allclose(np.linalg.norm(points, axis=2),
                                           radius)
                self.assertGreater(len(faces), len(source))
                a, b, c = np.moveaxis(faces[..., :3], 1, 0)
                cross = np.cross(b - a, c - a)
                self.assertTrue((cross[:, 1] > 0).all())
                self.assertTrue((faces[..., 6] // 2**24 == 255).all())
                self.assertTrue((faces[..., 7].min(axis=1) < 1).any())
                self.assertTrue((faces[..., 7].min(axis=1) >= 2).any())

    def test_seam(self):
        faces = geometry_arches.arches(_vault(), _GATE)
        points = faces[..., :3].astype(np.float32)
        edges = Counter((tuple(a), tuple(b)) for tri in points
                        for a, b in zip(tri, np.roll(tri, 1, axis=0)))
        open_edges = [(a, b) for a, b in edges if not edges[b, a]]
        self.assertTrue(all(n == 1 for n in edges.values()))
        self.assertTrue(all(a[2] == b[2] or a[:2] == b[:2]
                            for a, b in open_edges))
        self.assertTrue(all(a[2] in (0, 1) for a, _ in open_edges))

    def test_wall(self):
        source = _vault()[:1]
        source[0, 1, :3] = [0, -9.5, 0]
        wall = geometry_arches.arches(source, _GATE)
        self.assertGreater(len(wall), 1)
        self.assertTrue(np.all(wall[:, :, 2] == 0))
        self.assertTrue(np.all(wall[:, :, 1].min(axis=1) == -9.5))

    def test_exit(self):
        source = _vault()
        source[..., 2] += 12.7
        faces = geometry_arches.arches(source, _GATE)
        edge = faces[faces[..., 2] == 13.7]
        a, b = source[1, 1:, :2]
        normal = [b[1] - a[1], a[0] - b[0]]
        self.assertGreater(len(edge), 2)
        np.testing.assert_allclose((edge[:, :2] - a) @ normal, 0, atol=1e-12)

    def test_tunnel(self):
        west = _vault(16.4, 2.2, 5.2, 4, -12)
        west[..., 2] -= 20
        east = west.copy()
        east[..., 0] = -4 - west[..., 0]
        east[..., 3] *= -1
        a = geometry_arches.arches(west, 0xaf4b73f8422defbe)
        b = geometry_arches.arches(east, 0xbaa419bd69be5198)
        np.testing.assert_allclose(a[..., 0] + b[..., 0], -4)
        np.testing.assert_allclose(a[..., 1:3], b[..., 1:3])
        rear = a[a[..., 2] == -20]
        front = a[a[..., 2] == -16]
        r = np.linalg.norm(rear[:, :2] - (16.4, 2.2), axis=1)
        self.assertLess(r.min(), 5.19)
        r = np.linalg.norm(front[:, :2] - (16.4, 2.2), axis=1)
        np.testing.assert_allclose(r, 5.2)

    def test_skip(self):
        source = _vault()
        self.assertIsNone(geometry_arches.arches(source, 1234))
        self.assertIsNone(geometry_arches.arches(_vault(radius=3), _GATE))
        source[0, 1, 0] = np.nan
        self.assertIsNone(geometry_arches.arches(source, _GATE))


if __name__ == '__main__':
    unittest.main()
