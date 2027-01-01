"""Check the shared tower profiles and stone arches in Jeuno."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_jeuno_arch as arches
else:
    arches = geometry = np = None

_TOWER = 0x0ff861329d57a2c3
_BASE = 0xd43d96d18070318a
_WALL = 0x5cf7e8c2792dda28
_VAULT = 0x14b4d692b2f25112
_ARCADE = 0x8be5d80c93df8400


def _boundary(rows):
    points = rows[..., :3].astype(np.float32)
    edges = collections.Counter(
        (tuple(a), tuple(b)) for tri in points
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    reverse = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    return edges - reverse


def _tower():
    faces = []
    for i, levels in enumerate((3, 4, 4, 3)):
        for j in range(levels):
            corners = []
            for u in (0, 1):
                angle = np.deg2rad(10 * (i + u))
                x, z = np.cos(angle), np.sin(angle)
                color = 0xff00ff00 if u else 0xff0000ff
                for v in (0, 1):
                    y = -15 - 10 * (j + v)
                    corners.append([52 * x, y, 52 * z, x, 0, z, color, u, v])
            panel = np.array(corners)[[[0, 1, 2], [2, 1, 3]]]
            panel[1, :, 7] += 2
            faces.extend(panel)
    return np.array(faces)


def _fill(faces, count):
    """Give the synthetic opening a flat wall below the spring line."""
    for i in range(count - len(faces)):
        faces.append([[i + u, v, 0, 0, 0, 1, 0xff808080, u, v]
                      for u, v in ((0, 0), (1, 0), (1, 1))])
    return np.array(faces)


def _arch_point(x, angle, radius):
    y, z = -np.cos(angle), np.sin(angle)
    return [x, -6.2 + radius * y, radius * z, 0, -y, -z, 0xff808080, x, z]


def _lower():
    """The brick face shares both edges of the stone vault."""
    wall, vault = [], []
    depth = [-1.9, -1.5, 0, 1.5, 1.9]
    for sign in (-1, 1):
        angles = sign * np.deg2rad(np.linspace(5, 89, 7))
        for start, end in zip(angles, angles[1:]):
            for x, other in zip(depth, depth[1:]):
                a, b, c, d = [_arch_point(u, v, 3.5)
                              for v in (start, end) for u in (x, other)]
                vault.extend([[a, b, c], [c, b, d]])
            for x in (depth[0], depth[-1]):
                a = _arch_point(x, start, 3.5)
                b = _arch_point(x, end, 3.5)
                outer = _arch_point(x, start, 4.6)
                face = [[a, b, outer]]
                if start == angles[0]:
                    mid = _arch_point(x, start, 3.8)
                    face = [[a, b, mid], [mid, b, outer]]
                wall.extend(tri if x < 0 else tri[::-1] for tri in face)
    return _fill(wall, 166), _fill(vault, 144)


def _arcade():
    faces = []
    for center in (-8, 8):
        for radius in (2.2, 3.):
            points = [[center + np.sin(t) * radius / .6,
                       -8.08 - np.cos(t) * radius, 0, 0, 0, -1,
                       0xff808080, t, radius]
                      for t in np.linspace(-np.pi / 2, np.pi / 2, 11)]
            apex = [center, -8.08, 0, 0, 0, -1, 0xff808080, 0, 0]
            faces.extend([a, b, apex] for a, b in zip(points, points[1:]))
    return _fill(faces, 84)


@unittest.skipUnless(arches, 'Requires NumPy and Pillow')
class JeunoArchTest(unittest.TestCase):

    def test_recessed_joints(self):
        for mesh, size, count in ((0x57e5822320d09646, 18, 19),
                                  (0x8b22bc1eddacd216, 24, 6)):
            with self.subTest(mesh=mesh):
                source = np.zeros((size, 3, 9))
                corners = source.reshape(-1, 9)[:count]
                corners[:, 0] = np.where(np.arange(count) % 2, -2.901, 2.899)
                corners[:, 2] = -.499
                original = source.copy()
                result = arches.generate(source, mesh)
                np.testing.assert_array_equal(source, original)
                np.testing.assert_array_equal(source[..., 3:], result[..., 3:])
                delta = (result - source).reshape(-1, 9)
                np.testing.assert_allclose(delta[:count, 0],
                                           .003 * np.sign(corners[:, 0]))
                np.testing.assert_allclose(delta[:count, 2], -.002)
                self.assertFalse(delta[count:].any())
                corners[0, 2] += .01
                self.assertIsNone(arches.generate(source, mesh))

    def test_tower_seams(self):
        source = _tower()
        original = source.copy()
        result = arches.generate(source, _TOWER)
        np.testing.assert_array_equal(source, original)
        self.assertEqual(_boundary(result), _boundary(source))
        data = geometry.encode(source, result)
        self.assertEqual(len(data), 108 * len(result))
        self.assertTrue(np.all(np.ptp(result[..., 7], axis=1) <= 1))
        mid = result[result[..., 7] % 1 == .5]
        self.assertEqual(set(mid[:, 7]), {.5, 2.5})
        self.assertTrue((mid[:, 6] == 0xff008080).all())
        np.testing.assert_allclose(np.hypot(mid[:, 0], mid[:, 2]), 52)
        np.testing.assert_allclose(np.linalg.norm(result[..., 3:6], axis=2), 1)

    def test_tower_strip(self):
        panels = []
        for scale in (.9, 1., 1.1):
            band = _tower()
            band[..., [0, 2]] *= scale
            panels.extend(band)
        source = _fill(panels, 189)
        points = [[57, -13, -17], [56, -13, -17],
                  [57, -12, -18], [56, -12, -18]]
        uv = [(78, 39), (78, 39), (54, 52), (52, 54)]
        corners = np.array([[*p, 0, 1, 0, 0xff808080, u / 256, v / 256]
                            for p, (u, v) in zip(points, uv)])
        source[153:155] = corners[[[0, 1, 2], [1, 3, 2]]]
        original = source.copy()
        result = arches.generate(source, _BASE)
        np.testing.assert_array_equal(source, original)
        geometry.encode(source, result)
        self.assertEqual(_boundary(source), _boundary(result))
        fixed = result[(result[..., :3] == points[1]).all(axis=2)]
        np.testing.assert_array_equal(fixed[:, 7:] * 256, [[76, 41]] * 2)
        for i in (0, 2, 3):
            same = result[(result[..., :3] == points[i]).all(axis=2)]
            self.assertTrue((same[:, 7:] == corners[i, 7:]).all())
        source[154, 0, 7] += .01
        self.assertIsNone(arches.generate(source, _BASE))

    def test_lower_gate(self):
        wall, vault = _lower()
        face = arches.generate(wall, _WALL)
        inner = arches.generate(vault, _VAULT)
        for source, result in ((wall, face), (vault, inner)):
            self.assertGreater(len(result), len(source))
            geometry.encode(source, result)
        self.assertEqual(_boundary(np.concatenate((face, inner))),
                         _boundary(np.concatenate((wall, vault))))
        points = inner[inner[..., 1] < -6]
        radius = np.hypot(points[:, 1] + 6.2, points[:, 2])
        np.testing.assert_allclose(radius, 3.5, atol=.0001)

    def test_two_port_openings(self):
        source = _arcade()
        result = arches.generate(source, _ARCADE)
        geometry.encode(source, result)
        self.assertGreater(len(result), len(source))
        for sign in (-1, 1):
            ring = result[(result[..., 1] < -8) & (result[..., 0] * sign > 0)]
            radius = np.hypot((ring[:, 0] - 8 * sign) * .6, ring[:, 1] + 8.08)
            np.testing.assert_allclose(radius, ring[:, 8], atol=.0001)

    def test_port_gate_join(self):
        faces = []
        for i, (x, other) in enumerate(((0, 0), (1, 1), (2, 2), (4, 4),
                                        (4, 8), (8, 8))):
            a, b = np.deg2rad([10 + i, 25 + i])
            faces.append([_arch_point(x, a, 5), _arch_point(other, b, 5),
                          _arch_point(x, 0, 0)])
        source = _fill(faces, 113)
        source[:6, :, 1] -= 1.8
        result = arches.generate(source, 0x209cfcce8544cad5)
        geometry.encode(source, result)
        end = result[(result[..., 0] == 8).all(axis=1)]
        np.testing.assert_array_equal(end, source[5:6])
        mid = result[(result[..., 0] == 6) & (result[..., 1] < -8)]
        chord = 5 * np.cos(np.deg2rad(7.5))
        self.assertGreater(len(mid), 0)
        np.testing.assert_allclose(np.hypot(mid[:, 1] + 8, mid[:, 2]),
                                   (5 + chord) / 2)

    def test_rotated_tower_rings(self):
        faces = []
        for start in np.deg2rad(np.arange(10, 80, 15)):
            for sign in (1, -1):
                for x in range(4):
                    a, b, c, d = [
                        _arch_point(u, sign * t, 5)
                        for t in (start, start + np.deg2rad(15))
                        for u in (x, x + 1)]
                    faces.extend([[a, b, c], [c, b, d]])
        source = _fill(faces, 118)
        source[:80, :, 1] -= 1.8
        swap = [2, 1, 0, 5, 4, 3, 6, 7, 8]
        upper = arches.generate(source[..., swap], 0x1886e741a79e69e5)
        lower = arches.generate(source, 0xfb3a11ed95de3283)
        self.assertIsNotNone(lower)
        self.assertEqual(_boundary(source), _boundary(lower))
        np.testing.assert_allclose(upper[..., swap], lower)

    def test_invalid_profiles(self):
        rows = _tower()
        self.assertIsNone(arches.generate(rows, 0))
        for bad in (rows[1:], rows[..., :8], rows * 0):
            self.assertIsNone(arches.generate(bad, _TOWER))
        for field, value in ((0, np.nan), (6, 1.5), (6, -1), (6, 1 << 32)):
            bad = rows.copy()
            bad[0, 0, field] = value
            self.assertIsNone(arches.generate(bad, _TOWER))
        rows[0, 1, 0] += .01
        self.assertIsNone(arches.generate(rows, _TOWER))

    def test_bindings(self):
        self.assertEqual(set(arches.PAIRS), {244, 245, 246})
        for number, pairs in arches.PAIRS.items():
            self.assertIsInstance(pairs, tuple)
            self.assertIn((_TOWER, 0x0946e0099124f665), pairs)
            meshes = {mesh for mesh, _ in pairs}
            self.assertEqual(len(meshes), len(pairs))
            self.assertEqual(_ARCADE in meshes, number == 246)
            self.assertEqual({_WALL, _VAULT} <= meshes, number == 245)


if __name__ == '__main__':
    unittest.main()
