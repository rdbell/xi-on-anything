"""Check that curved banana leaves keep their pairs, edges and stalks."""

import collections
import importlib.util
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_banana as geo
    from studio import study
else:
    np = geometry = geo = study = None

_U = (.0078125, .15625, .296875)
_V = (.00390625, .15234375, .31640625, .47265625, .62109375)


def _leaf(angle, side):
    """Build one side of a drooping leaf with a fold along its rib."""
    out = 11 - 10 * np.arange(5) / 4
    height = -14 - np.array([4.8, 4.5, 3.9, 2.2, 0])
    points = np.empty((5, 3, 3))
    for column, x in enumerate((-1.4, 0, 1.4)):
        points[:, column] = np.stack(
            [out, height + .6 * abs(x), np.full(5, x)], axis=1)
    points[..., 1] -= .02 * side
    slope = np.gradient(height, out)
    normal = np.stack([-slope, np.ones(5), np.zeros(5)], axis=1)
    normal *= -side / np.linalg.norm(normal, axis=1)[:, None]
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    grid = np.zeros((5, 3, 9))
    grid[..., :3] = points @ turn
    grid[..., 3:6] = (normal @ turn)[:, None]
    grid[..., 6] = 0xff408020
    grid[..., 7] = _U
    grid[..., 8] = np.array(_V)[:, None]
    rows = []
    for i in range(4):
        for j in range(2):
            quad = grid[i:i + 2, j:j + 2].reshape(4, 9)
            rows.extend(quad[[[0, 1, 2], [2, 1, 3]]])
    rows = np.array(rows)
    return rows if side > 0 else rows[:, ::-1]


def _tree():
    """Stand six leaf pairs on 252 plain triangles for the stem."""
    leaves = [_leaf(i * np.pi / 3, side) for i in range(6)
              for side in (1, -1)]
    stem = np.zeros((252, 3, 9))
    stem[..., 0] = [0, .5, 0]
    stem[..., 1] = -np.arange(252)[:, None] / 25 - [0, 0, .5]
    stem[..., 5] = 1
    stem[..., 6] = 0xffffffff
    stem[..., 7:] = .8
    rows = np.concatenate([*leaves[:11], stem, leaves[11]])
    # Packed colors do not fit a 32-bit float.
    color = rows[..., 6].copy()
    rows = rows.astype(np.float32).astype(float)
    rows[..., 6] = color
    return rows


def _leaves(rows):
    return rows[geo.leaf_mask(rows)].reshape(12, -1, 3, 9)


@unittest.skipUnless(geo, 'Requires NumPy and Pillow')
class BananaTest(unittest.TestCase):

    def setUp(self):
        self.rows = _tree()
        self.mesh = geo.PAIR[0]

    def test_counts(self):
        original = self.rows.copy()
        for steps in (2, 3, 4):
            result = geo.generate(self.rows, self.mesh, steps)
            self.assertEqual(len(result), 252 + 192 * steps**2)
            self.assertTrue(geometry.encode(self.rows, result))
        np.testing.assert_array_equal(self.rows, original)

    def test_fixed_points(self):
        result = geo.generate(self.rows, self.mesh)
        stem = self.rows[~geo.leaf_mask(self.rows)]
        np.testing.assert_array_equal(result[:252], stem)
        columns = [0, 1, 2, 6, 7, 8]
        kept = {tuple(v) for v in
                result.reshape(-1, 9)[:, columns].astype(np.float32)}
        for vertex in self.rows.reshape(-1, 9)[:, columns]:
            self.assertIn(tuple(vertex.astype(np.float32)), kept)

    def test_joined(self):
        for leaf in _leaves(geo.generate(self.rows, self.mesh)):
            points = leaf[..., :3].astype(np.float32)
            edges = collections.Counter(
                frozenset((tuple(a), tuple(b))) for tri in points
                for a, b in zip(tri, np.roll(tri, 1, axis=0)))
            self.assertEqual(set(edges.values()), {1, 2})
            self.assertEqual(sum(n == 1 for n in edges.values()), 12 * 2)

    def test_rib_is_smoother(self):
        def turn(leaf):
            rib = leaf.reshape(-1, 9)
            rib = rib[rib[:, 7] == _U[1]]
            _, first = np.unique(rib[:, 8], return_index=True)
            step = np.diff(rib[first, :3], axis=0)
            step /= np.linalg.norm(step, axis=1)[:, None]
            return np.arccos((step[1:] * step[:-1]).sum(axis=1)).max()

        result = _leaves(geo.generate(self.rows, self.mesh))
        for before, after in zip(_leaves(self.rows), result):
            self.assertLess(turn(after), .7 * turn(before))

    def test_pairs(self):
        result = _leaves(geo.generate(self.rows, self.mesh))
        for front, back in result.reshape(6, 2, -1, 9):
            order = [np.lexsort(np.round(x[:, 7:], 9).T) for x in
                     (front, back)]
            front, back = front[order[0]], back[order[1]]
            gap = ((front - back)[:, :3] * front[:, 3:6]).sum(axis=1)
            self.assertGreater(gap.min(), .015)
            self.assertLess(gap.max(), .05)
            np.testing.assert_allclose(front[:, 3:6], -back[:, 3:6],
                                       atol=1e-6)

    def test_facing(self):
        def side(rows):
            a, b, c = rows[..., :3].transpose(1, 0, 2)
            return np.sign((np.cross(b - a, c - a) *
                            rows[..., 3:6].mean(axis=1)).sum(axis=1))

        before = _leaves(self.rows)
        after = _leaves(geo.generate(self.rows, self.mesh))
        for source, leaf in zip(before, after):
            self.assertEqual(set(side(source)), set(side(leaf)))

    def test_reject(self):
        self.assertIsNone(geo.generate(self.rows, 1))
        self.assertIsNone(geo.generate(self.rows[1:], self.mesh))
        for column, value in ((0, np.nan), (6, .5), (0, 9.), (7, .1)):
            rows = self.rows.copy()
            rows[5, 1, column] = value
            self.assertIsNone(geo.generate(rows, self.mesh))
        rows = self.rows.copy()
        rows[0, 0, 3:6] *= -1
        self.assertIsNone(geo.generate(rows, self.mesh))

    def test_merge(self):
        blob = geometry.encode(self.rows,
                               geo.generate(self.rows, self.mesh))
        other = bytes(108)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            geometry.write_pack(root / 'base', geo.ZONE, {(5, 6): other})
            (root / 'base/235.xigeo').write_bytes(b'city')
            geo.merge(root / 'base', root / 'new', blob)
            self.assertEqual((root / 'new/235.xigeo').read_bytes(), b'city')
            found = study.entries(root / 'new/123.xigeo', geo.ZONE,
                                  payload=True)
            self.assertEqual(found, {(5, 6): other, geo.PAIR: blob})
            with self.assertRaises(ValueError):
                geo.merge(root / 'new', root / 'more', blob)
            self.assertFalse((root / 'more').exists())


if __name__ == '__main__':
    unittest.main()
