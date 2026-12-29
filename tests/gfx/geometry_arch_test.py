"""Check generated stone edges on a staircase and a door surround."""

from collections import Counter
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import geometry_arch
else:
    geometry_arch = None
    np = None

_SHOP = 0x3753288e05b05276


def _stairs():
    profile = [(0, 0), (-.2, 0), (-.2, 1), (-.4, 1), (-.4, 2)]
    faces = []
    for i in range(6):
        for start, end in zip(profile, profile[1:]):
            corners = [[i + u, y, z, 0, -1, 0, 0x80408000 + 200 * u, u, v]
                       for u in (0, 1)
                       for v, (y, z) in enumerate((start, end))]
            faces.extend(np.array(corners)[[[0, 1, 2], [2, 1, 3]]])
    return np.array(faces)


def _surround():
    faces = []
    for sign in (-1, 1, 0):
        if sign:
            start, end = -3, 0
            low, high = sign * 2, sign * 2.5
        else:
            start, end = -2, 2
            low, high = -2, -1.6
        profile = [(low, .15), (low, 0), (high, 0), (high, .15)]
        if sign:
            profile.append(profile[0])
        for a, b in zip(profile, profile[1:]):
            corners = []
            for span in (start, end):
                for width, depth in (a, b):
                    x, y = (width, span) if sign else (span, width)
                    corners.append([x, y, depth - .1 * y, 0, 0, -1,
                                    0x80808080, span, width])
            faces.extend(np.array(corners)[[[0, 1, 2], [2, 1, 3]]])
    return np.array(faces)


def _interior_openings(faces):
    points = faces[..., :3].astype(np.float32)
    edges = Counter(tuple(sorted((tuple(a), tuple(b))))
                    for tri in points
                    for a, b in zip(tri, np.roll(tri, 1, axis=0)))
    return [(a, b) for (a, b), count in edges.items()
            if count != 2 and not (a[0] == b[0] and a[0] in (0, 6))
            and not (a[1] == b[1] == 0 or a[2] == b[2] == 2)]


@unittest.skipUnless(geometry_arch, 'Requires NumPy')
class ArchitectureTest(unittest.TestCase):
    """Protect the original openings, face orientation and atlas seams."""

    def test_unknown(self):
        self.assertIsNone(geometry_arch.architecture(_stairs(), 1))
        self.assertIsNone(geometry_arch.architecture(_stairs()[:4], _SHOP))

    def test_surround(self):
        source = _surround()
        for mesh in (0xbd449d8085ba9c9c, 0x29f2aaeb6ba88d77):
            with self.subTest(mesh=mesh):
                faces = geometry_arch.architecture(source, mesh)
                self.assertGreater(len(faces), len(source))
                self.assertLess(len(faces), 256)
                # Original corners meet the adjoining stone at both ends.
                corners = set(map(tuple, source[..., :3].reshape(-1, 3)))
                result = set(map(tuple, faces[..., :3].reshape(-1, 3)))
                self.assertTrue(corners <= result)
                x, y, z = np.moveaxis(faces[..., :3], -1, 0)
                # The lintel slopes. Its V coordinate records source Y.
                base = np.where(abs(x) < 2, faces[..., 8], y)
                edge = np.isclose(z + .1 * base, .010544, atol=.00001)
                self.assertTrue(np.any(edge & (x > 2)))
                self.assertTrue(np.any(edge & (x < -2)))
                self.assertTrue(np.any(edge & (abs(x) < 2)))

    def test_trim_lighting(self):
        source = _surround()
        source[..., 3] = .05 * source[..., 7]
        source[..., 4] = .1 * source[..., 8]
        faces = geometry_arch.architecture(source, 0xbd449d8085ba9c9c)
        x, y, z = np.moveaxis(faces[..., :3], -1, 0)
        base = np.where(abs(x) < 2, faces[..., 8], y)
        depth = z + .1 * base
        broad = np.isclose(depth, 0)
        self.assertTrue(broad.any())
        np.testing.assert_allclose(faces[..., 3][broad],
                                   .05 * faces[..., 7][broad], atol=1e-9)
        np.testing.assert_allclose(faces[..., 4][broad],
                                   .1 * faces[..., 8][broad], atol=1e-9)
        np.testing.assert_allclose(faces[..., 5][broad], -1)
        edge = np.isclose(depth, .010544, atol=.00001)
        self.assertTrue(edge.any())
        self.assertTrue(np.all(faces[..., 5][edge] < -1))

    def test_profile(self):
        source = _stairs()
        faces = geometry_arch.architecture(source, _SHOP)
        self.assertGreater(len(faces), len(source))
        self.assertLess(len(faces), 2048)
        self.assertEqual(_interior_openings(faces), [])
        normals = faces[..., 3:6]
        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1)
        self.assertLessEqual(np.max(normals[..., 1:]), 1e-8)
        for step in (0, 1):
            height = -.2 * (step + 1)
            x, y, z = np.moveaxis(faces[..., :3], -1, 0)
            inset = (y - height) + (z - step)
            lip = (y >= height) & (z >= step)
            self.assertAlmostEqual(inset[lip].min(), .02109, places=4)
            joint = lip & (x == .25)
            self.assertAlmostEqual(inset[joint].min(), .03109, places=4)

    def test_attributes(self):
        faces = geometry_arch.architecture(_stairs(), _SHOP)
        self.assertTrue(np.all((faces[..., 7:] >= 0) & (faces[..., 7:] <= 1)))
        np.testing.assert_array_equal(faces[..., 6],
                                      0x80408000 + np.rint(faces[..., 7] * 200))


if __name__ == '__main__':
    unittest.main()
