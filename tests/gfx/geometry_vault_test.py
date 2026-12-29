"""Check the exposed joints on a five-rib tunnel with a diagonal turn."""

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_arcade
    from pbr import geometry_vault
else:
    np = geometry = geometry_arcade = geometry_vault = None

_RIBS = 0xbbd427f835aae0e1


def _rib(z):
    # Each pair runs from the foot of the shoulder to the crown.
    points = []
    for depth, inset in ((z, 0), (z, .3), (z + 1, .3), (z + 1, 0)):
        points.extend([(1.49 - inset, -1.802, depth),
                       (0., -3.754 + inset, depth)])
    quads = [(0, 2, 1, 3), (2, 4, 3, 5), (4, 6, 5, 7)]
    for first, second in ((0, 2), (4, 6)):
        for y in (-1.201, .801, 1.001, 2.002):
            i = len(points)
            for index in (first, second):
                x, _, depth = points[index]
                points.append((x - (.1 if y == 1.001 else 0), y, depth))
            quads.append((i, i + 1, first, second))
            first, second = i, i + 1
    indices = np.array(quads)[:, [[0, 1, 2], [1, 3, 2]]]
    side = np.array(points)
    opposite = side.copy()
    opposite[:, 0] = -3.02 - opposite[:, 0]
    crown = np.stack((side[1:8:2], opposite[1:8:2]), axis=1).reshape(-1, 3)
    return np.concatenate((side[indices], opposite[indices][:, :, ::-1],
                           crown[indices[:3]])).reshape((-1, 3, 3))


def _ribs():
    parts = []
    for i, depth in enumerate((0, 5, -10, 10, 15)):
        rib = _rib(depth)
        if i < 2:
            x, z = rib[..., 0].copy(), rib[..., 2].copy()
            rib[..., 0] = (x + z) / np.sqrt(2) + 18.017
            rib[..., 2] = (z - x) / np.sqrt(2)
        else:
            rib[..., 0] += 24
        parts.append(rib)
    points = np.concatenate(parts)
    rows = np.zeros((*points.shape[:2], 9))
    rows[..., :3] = points
    rows[..., 4] = 1
    rows[..., 6] = 0xffaabbcc
    rows[..., 7] = np.arange(len(rows))[:, None]
    rows[..., 8] = [0, .5, 1]
    return rows


@unittest.skipUnless(geometry_vault, 'Requires NumPy and Pillow')
class VaultTest(unittest.TestCase):

    def test_backs(self):
        source = _ribs()
        original = source.copy()
        base = geometry_arcade.generate(source, _RIBS)
        trial = geometry_vault.generate(source, _RIBS)
        np.testing.assert_array_equal(original, source)
        self.assertTrue(geometry.encode(source, trial))
        np.testing.assert_array_equal(base[..., 3:], trial[..., 3:])
        delta = trial[..., :3] - base[..., :3]
        np.testing.assert_allclose(delta[..., 0], -delta[..., 2], atol=1e-12)
        self.assertTrue((delta[..., 1] == 0).all())
        self.assertGreaterEqual(delta[..., 0].min(), 0)
        self.assertAlmostEqual(delta[..., 0].max(), .025)
        moved = {}
        for p, q in zip(base.reshape(-1, 9), trial.reshape(-1, 9)):
            point = tuple(p[:3])
            self.assertEqual(moved.setdefault(point, tuple(q[:3])),
                             tuple(q[:3]))
        backs = [p for p, q in moved.items() if q[0] - p[0] > .02499]
        self.assertEqual(len(backs), 4 * 13)
        # X minus Z gives the position across the diagonal passage.
        for y, wall in ((-3.754, 18.059), (-1.802, 20.169), (2.002, 20.027)):
            level = [p for p in backs if p[1] == y]
            self.assertEqual(len(level), 4)
            for p in level:
                self.assertLess(p[0] - p[2], wall)
                q = moved[p]
                self.assertGreater(q[0] - q[2], wall)
        inner = base[..., 1] == -3.454
        np.testing.assert_array_equal(trial[inner], base[inner])

    def test_declines_incomplete_joint(self):
        rows = _ribs()
        self.assertIsNone(geometry_vault.generate(rows, 0))
        self.assertIsNone(geometry_vault.generate(rows[1:], _RIBS))
        duplicate = np.concatenate((rows, rows[6:7]))
        self.assertIsNone(geometry_vault.generate(duplicate, _RIBS))
        rows[6, 0, 0] += .1
        self.assertIsNone(geometry_vault.generate(rows, _RIBS))


if __name__ == '__main__':
    unittest.main()
