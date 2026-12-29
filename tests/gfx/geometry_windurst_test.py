"""Check shared Windurst vessel profiles and material seams."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_windurst as geo
else:
    geo = np = None


def _vessel(sides):
    angle = np.arange(sides) * 2 * np.pi / sides
    unit = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    profile = (.22, .23, .35, .38, .31, .21)
    rows = []
    for i in range(sides):
        a, b = unit[i], unit[(i + 1) % sides]
        strip = []
        for y, radius in enumerate(profile):
            strip.append([[x * radius, y, z * radius, x, 0, z, 0xff507090,
                           i * 2 + side, y] for side, (x, z) in
                          enumerate((a, b))])
        for (u, v), (s, t) in zip(strip, strip[1:]):
            rows.extend(((u, v, s), (v, t, s)))
        if sides == 10:
            u, v = strip[0]
            left, right = np.array([u, v])
            left[[0, 2]] *= .75
            right[[0, 2]] *= .75
            center = [0, .5, 0, 0, -1, 0, 0xff507090, i * 2 + .5, 0]
            rows.extend(((u, left, v), (left, right, v),
                         (left, center, right)))
    return np.array(rows)


def _boundary(rows):
    points = rows[..., :3].astype(np.float32)
    edges = collections.Counter(
        tuple(sorted((tuple(a), tuple(b))))
        for tri in points for a, b in zip(tri, np.roll(tri, 1, axis=0)))
    return collections.Counter(edges.values())


@unittest.skipUnless(geo, 'Requires NumPy and Pillow')
class WindurstTest(unittest.TestCase):

    def test_lid_grain_follows_one_plane(self):
        points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        rows = np.zeros((2, 3, 9))
        pos = points[[[0, 1, 2], [2, 3, 0]]]
        rows[..., [0, 2]] = pos
        rows[..., 7:9] = .25 + pos * .5
        bent = rows.copy()
        bent[0, 1, 0] += .1
        bent[..., 7:9] = 0
        self.assertTrue(geo.project_lid(rows, bent))
        expected = .25 + bent[..., [0, 2]] / [1.1, 1.] * .5
        np.testing.assert_allclose(bent[..., 7:9], expected)
        self.assertFalse(geo.project_lid(np.zeros_like(rows), bent))

    def test_districts(self):
        for index, sides in ((2, 10), (3, 12)):
            source = _vessel(sides)
            walls = geo.generate(source, geo.PAIRS[index][0])
            waters = geo.generate(source, geo.WATERS_PAIRS[index][0])
            np.testing.assert_array_equal(walls, waters)
            self.assertTrue((walls[..., 6] == 0xff507090).all())
            self.assertTrue((np.ptp(walls[..., 7], axis=1) <= 1.01).all())

    def test_lip_matches_jar(self):
        result = geo.generate(_vessel(10), geo.PAIRS[2][0])
        counts = _boundary(result)
        self.assertEqual(set(counts), {1, 2})
        self.assertEqual(counts[1], 30)

    def test_crock_profile(self):
        result = geo.generate(_vessel(12), geo.PAIRS[3][0])
        self.assertEqual(_boundary(result)[1], 72)
        band = result[np.isclose(result[..., 1], 4 / 3)]
        radius = np.linalg.norm(band[:, [0, 2]], axis=1)
        np.testing.assert_allclose(radius, .23 + .12 * 7 / 27)

    def test_malformed(self):
        rows = _vessel(12)
        key = geo.PAIRS[3][0]
        self.assertIsNone(geo.generate(rows, 0))
        self.assertIsNone(geo.generate(rows[:-1], key))
        for column, value in ((0, .11), (1, 8), (6, .1), (7, np.nan)):
            broken = rows.copy()
            broken[0, 0, column] = value
            self.assertIsNone(geo.generate(broken, key))


if __name__ == '__main__':
    unittest.main()
