"""Check that rounded tree trunks stay joined below the first fork."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_trees as geo
else:
    geometry = geo = np = None

_GARDEN = 0x565f61f5db846e6a
_TRIANGLE = 0xf3f51147c1821de9
_SQUARE = 0xb65fd1464b7787a6


def _tree(sides=6, levels=3, count=162):
    angle = np.arange(sides) * (2 * np.pi / sides)
    points = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    faces = []
    for i in range(sides):
        for band in range(levels - 1):
            quad = []
            for side in (0, 1):
                x, z = points[(i + side) % sides]
                color = 0xff00ff00 if side else 0xff0000ff
                for level in (band + 1, band):
                    r = 1 - .1 * level
                    quad.append([r * x, -level, r * z, x, 0, z, color,
                                 2 * i + side, level])
            faces.extend(np.array(quad)[[[0, 1, 2], [2, 1, 3]]])
    crown = np.repeat([faces[-1]], count - len(faces), axis=0)
    crown[..., 1] -= 2 + np.arange(len(crown))[:, None]
    return np.concatenate([faces, crown]), crown


def _edges(rows):
    points = rows[..., :3].astype(np.float32)
    return collections.Counter(
        tuple(sorted((tuple(a), tuple(b))))
        for tri in points for a, b in zip(tri, np.roll(tri, 1, axis=0)))


@unittest.skipUnless(geo, 'Requires NumPy and Pillow')
class TreesTest(unittest.TestCase):

    def test_reviewed_pairs(self):
        source, _ = _tree()
        for number, keys in geo.PAIRS.items():
            for mesh, texture in keys:
                key = (mesh, texture)
                self.assertEqual(geometry.classify(number, key, source),
                                 'trees')
                self.assertNotEqual(geometry.classify(235, key, source),
                                    'trees')
                wrong = (mesh, texture + 1)
                self.assertNotEqual(geometry.classify(number, wrong, source),
                                    'trees')

    def test_join(self):
        for mesh, sides, levels, count, steps in ((_GARDEN, 6, 3, 162, 6),
                                                  (_TRIANGLE, 3, 4, 54, 6),
                                                  (_SQUARE, 4, 3, 61, 5)):
            with self.subTest(sides=sides):
                source, crown = _tree(sides, levels, count)
                result = geo.generate(source, mesh)
                np.testing.assert_array_equal(result[:len(crown)], crown)
                trunk = result[len(crown):]
                edges = _edges(trunk)
                self.assertEqual(set(edges.values()), {1, 2})
                rim = [(a, b) for (a, b), n in edges.items() if n == 1]
                self.assertEqual(len(rim), sides * (steps + 1))
                self.assertTrue(all(a[1] == b[1] and a[1] in (0, 1 - levels)
                                    for a, b in rim))
                a, b, c = trunk[..., :3].transpose(1, 0, 2)
                cross = np.cross(b - a, c - a)
                normal = trunk[..., 3:6].mean(axis=1)
                self.assertTrue(((cross * normal).sum(axis=1) < 0).all())

    def test_float32_seams(self):
        source, crown = _tree(3, 4, 54)
        trunk = source[:-len(crown)]
        # Opposite sides of a seam can round to different float32 heights.
        height = np.float32([0, -2, -5.6, -10])
        trunk[..., 1] = height[-trunk[..., 1].astype(int)]
        source[-len(crown):, :, 1] -= 10
        result = geo.generate(source, _TRIANGLE)
        edges = _edges(result[len(crown):])
        self.assertEqual(sum(n == 1 for n in edges.values()), 21)

    def test_uv_charts(self):
        rows, _ = _tree()
        result = geo.generate(rows, _GARDEN)
        self.assertTrue((np.ptp(result[..., 7], axis=1) <= 1).all())
        middle = result[result[..., 7] == .5]
        self.assertGreater(len(middle), 0)
        self.assertTrue((middle[:, 6] == 0xff008080).all())

    def test_reject(self):
        rows, _ = _tree()
        self.assertIsNone(geo.generate(rows, 1))
        self.assertIsNone(geo.generate(rows[1:], _GARDEN))
        color = rows[0, 0, 6]
        rows[0, 0, 6] = 1.5
        self.assertIsNone(geo.generate(rows, _GARDEN))
        rows[0, 0, 6] = color
        rows[0] = rows[-1]
        self.assertIsNone(geo.generate(rows, _GARDEN))


if __name__ == '__main__':
    unittest.main()
