"""Check the Bastok bridge coping across corners and texture seams."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_coping
else:
    geometry = geometry_coping = np = None

_BRIDGE = 0xb9282d7f595f4d8a


def _wall(length=4):
    vertices = []
    for x in range(length):
        bend = max(0, x - 1) * .5
        for y, z in [(-10.984, -.2), (-10.944, 0), (-10.004, .1)]:
            color = 0xff00ff00 if z == 0 else 0xffff0000
            vertices.append([x, y, z + bend - 15, 0, -.6, .8, color, x, z])
    pair = np.array([[0, 3, 1], [1, 3, 4]])
    indices = np.concatenate([pair + 3 * i for i in range(length - 1)])
    rows = np.array(vertices)
    side = rows[indices + 1]
    side[..., 7] += 10
    return np.concatenate((rows[indices], side))


def _boundary(rows):
    points = rows[..., :3].astype(np.float32)
    edges = collections.Counter(
        (tuple(a), tuple(b)) for tri in points
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    reverse = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    return edges - reverse


@unittest.skipUnless(geometry_coping, 'Requires NumPy and Pillow')
class CopingTest(unittest.TestCase):

    def test_corner(self):
        source = _wall()
        faces = geometry_coping.generate(source, _BRIDGE)
        self.assertGreater(len(faces), len(source))
        self.assertEqual(_boundary(faces), _boundary(source))
        self.assertEqual(len(geometry.encode(source, faces)), 108 * len(faces))
        lip = faces[(faces[..., 7] % 10 == 1) & (faces[..., 8] == 0)]
        self.assertEqual(set(lip[:, 7]), {1, 11})
        self.assertEqual(len(np.unique(lip[:, :3], axis=0)), 1)
        self.assertAlmostEqual(lip[0, 1], -10.944 + .25 * (.085 * .94 - .016))
        self.assertAlmostEqual(lip[0, 2] + 15, .25 * (.085 * .1 - .08))
        half = faces[np.isclose(faces[..., 8], -.04)]
        self.assertEqual(set(half[:, 6]), {0xff33cc00})

    def test_preserves_other_faces_and_winding(self):
        source = _wall()
        extra = source[:1].copy()
        extra[..., 1] += 6
        source = np.concatenate((source, extra))
        faces = geometry_coping.generate(source, _BRIDGE)
        np.testing.assert_array_equal(faces[faces[..., 1].min(1) > -6], extra)
        a, b, c = np.moveaxis(faces[..., :3], 1, 0)
        self.assertTrue((np.cross(b - a, c - a) @ [0, -1, 1] > 0).all())
        reverse = geometry_coping.generate(source[::-1], _BRIDGE)
        self.assertEqual(set(map(tuple, faces.reshape(-1, 9))),
                         set(map(tuple, reverse.reshape(-1, 9))))

    def test_leaves_opposite_parapet_intact(self):
        street = _wall()
        other = street.copy()
        other[..., 2] += 12
        rows = np.concatenate((street, other))
        faces = geometry_coping.generate(rows, _BRIDGE)
        np.testing.assert_array_equal(faces[faces[..., 2].min(1) > -5], other)

    def test_declines_open_or_ambiguous_corner(self):
        rows = _wall(3)
        self.assertIsNone(geometry_coping.generate(rows, 0))
        self.assertIsNone(geometry_coping.generate(rows[2:], _BRIDGE))
        doubled = np.concatenate((rows, rows))
        self.assertIsNone(geometry_coping.generate(doubled, _BRIDGE))
        for column, value in [(1, np.nan), (6, -1), (6, 1.25), (6, 2**32)]:
            broken = rows.copy()
            broken[0, 0, column] = value
            self.assertIsNone(geometry_coping.generate(broken, _BRIDGE))


if __name__ == '__main__':
    unittest.main()
