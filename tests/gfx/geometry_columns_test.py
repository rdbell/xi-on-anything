"""Exercise circular reconstruction on synthetic rings with UV seams."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_columns as geo
else:
    geo = np = None

_BASE = 0x8a5ecba0a44fd1ce
_POST = 0xfbef536e12703332
_BARREL = 0xc0e395f5c5c707d0


def _tube(sides, top=-1.0):
    angle = np.arange(sides) * 2 * np.pi / sides
    points = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    result = []
    for i in range(sides):
        quad = []
        for side in (0, 1):
            x, z = points[(i + side) % sides]
            color = 0xff00ff00 if side else 0xff0000ff
            for end in (0, 1):
                quad.append([x, top + end, z, x, 0, z,
                             color, i * 2 + side, end])
        result.append(np.array(quad)[[[0, 1, 2], [2, 1, 3]]])
    return np.concatenate(result)


def _barrel():
    parts = [_tube(8, y) for y in (-4, -3, -2, -1)]
    lid = _tube(8, -4)
    inner = lid[..., 1] == -3
    lid[inner, :3] *= [.82, 1, .82]
    lid[inner, 1] = -3.99
    center = [0, -3.99, 0, 0, -1, 0, 0, .5, .5]
    caps = [[a, b, center] for _, b, a in lid[1::2]]
    source = np.concatenate([*parts, lid, np.array(caps)])
    source[..., 6] = 0xff808080
    return source


def _edges(rows):
    points = rows[..., :3].astype(np.float32)
    return collections.Counter(
        tuple(sorted((tuple(a), tuple(b))))
        for tri in points for a, b in zip(tri, np.roll(tri, 1, axis=0)))


@unittest.skipUnless(geo, 'Requires NumPy and Pillow')
class ColumnsTest(unittest.TestCase):

    def test_partial_ring(self):
        for sides in (6, 8, 10, 12):
            rows = _tube(sides)
            self.assertEqual(geo.rim_sides(rows), sides)
            parts = [geo.round_rim(section, sides)
                     for section in np.split(rows, 2)]
            joined = np.concatenate(parts)
            self.assertEqual(_edges(joined), _edges(geo.round_rim(rows, sides)))
            radius = np.linalg.norm(joined[..., [0, 2]], axis=-1)
            np.testing.assert_allclose(radius, 1, atol=.003)
        self.assertIsNone(geo.round_rim(_tube(6), 8))
        self.assertIsNone(geo.round_rim(_tube(6), 0))

    def test_rim(self):
        rows = _tube(8)
        result = geo.columns(rows, _BARREL)
        self.assertEqual(geo.rim_sides(rows), 8)
        self.assertLess(len(result), 8 * len(rows))
        rim = np.unique(result[result[..., 1] == -1][:, [0, 2]], axis=0)
        self.assertEqual(len(rim), 32)
        np.testing.assert_allclose(np.linalg.norm(rim, axis=1), 1, atol=.001)
        self.assertEqual(set(_edges(result).values()), {1, 2})
        self.assertEqual(sum(n == 1 for n in _edges(result).values()), 64)

    def test_charts(self):
        rows = _tube(8)
        result = geo.columns(rows, _BARREL)
        self.assertTrue((np.ptp(result[..., 7], axis=1) <= 1).all())
        mid = result[result[..., 7] == .5]
        self.assertGreater(len(mid), 0)
        self.assertTrue((mid[:, 6] == 0xff008080).all())
        a, b, c = result[..., :3].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        self.assertTrue(((cross * a).sum(axis=1) < 0).all())

    def test_shared_joint(self):
        post = geo.columns(_tube(6, -2), _POST)
        base = geo.columns(_tube(6), _BASE)
        join = np.concatenate([post, base]).astype(np.float32)
        edges = _edges(join)
        self.assertEqual(sum(n == 1 for n in edges.values()), 72)
        ring = np.unique(join[join[..., 1] == -1][:, [0, 2]], axis=0)
        self.assertEqual(len(ring), 36)
        np.testing.assert_allclose(np.linalg.norm(ring, axis=1), 3 / np.pi,
                                   atol=.003)

    def test_staves(self):
        source = _barrel()
        result = geo.columns(source, _BARREL)
        self.assertLess(len(result), 1500)
        ring = result[result[..., 1] == -3]
        radius = np.linalg.norm(ring[:, [0, 2]], axis=1)
        self.assertAlmostEqual(radius.max(), 1.009)
        self.assertTrue((result[..., 6] == 0xff808080).all())
        edges = _edges(result)
        self.assertEqual(sum(n == 1 for n in edges.values()), 32)
        self.assertTrue(all(a[1] == b[1] == 0
                            for (a, b), n in edges.items() if n == 1))
        source[0, 0, 6] = 0
        self.assertIsNone(geo.columns(source, _BARREL))

    def test_reject(self):
        rows = _tube(8)
        self.assertIsNone(geo.columns(rows, 1))
        self.assertIsNone(geo.columns(rows, _POST))
        self.assertIsNone(geo.columns(rows[2:], _BARREL))
        self.assertIsNone(geo.columns(rows[:0], _BARREL))
        rows[0, 0, 6] = -1
        self.assertIsNone(geo.columns(rows, _BARREL))
        rows[0, 0, 0] = np.nan
        self.assertIsNone(geo.columns(rows, _BARREL))


if __name__ == '__main__':
    unittest.main()
