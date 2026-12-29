"""Check the Bastok curbs at UV seams, open ends and adjacent caps."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_curb
else:
    geometry = geometry_curb = np = None

_QUAY = 0xc95c80e5a9e9c2ea
_MARKET = 0x3293765d54b10290


def _strip(mesh, side=1):
    stations = (0, 4, 8, 12) if mesh == _QUAY else (-4, 0, 4)
    vertices = []
    for along in stations:
        for y, offset in ((-4.98, -.2), (-4.94, 0), (-4., .1)):
            if mesh == _QUAY:
                x, z = -12.42 + side * (.2 + offset), along
            else:
                x, z = along, -3.38 + offset
            color = 0xff640000 if offset else 0xff006400
            vertices.append([x, y, z, 0, -.6, .8, color, along, offset])
    pair = np.array([[0, 3, 1], [1, 3, 4]])
    ids = np.concatenate([pair + i * 3 for i in range(len(stations) - 1)])
    top = np.array(vertices)[ids]
    wall = np.array(vertices)[ids + 1]
    wall[..., 7] += 20
    return np.concatenate((top, wall))


def _boundary(rows):
    edges = collections.Counter(
        (tuple(a), tuple(b)) for tri in rows[..., :3].astype(np.float32)
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    reverse = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    return edges - reverse


def _cross(rows):
    a, b, c = np.moveaxis(rows[..., :3], 1, 0)
    return np.cross(b - a, c - a)


@unittest.skipUnless(geometry_curb, 'Requires NumPy and Pillow')
class CurbTest(unittest.TestCase):
    """Keep the bevel inside the original footprint."""

    def test_market_seam(self):
        rows = _strip(_MARKET)
        result = geometry_curb.generate(rows, _MARKET)
        self.assertEqual(_boundary(rows), _boundary(result))
        lip = result[(result[..., 7] % 20 == 0) & (result[..., 8] == 0)]
        self.assertEqual(set(lip[:, 7]), {0, 20})
        self.assertEqual(len(np.unique(lip[:, :3], axis=0)), 1)
        self.assertAlmostEqual(lip[0, 1], -4.94 + .25 * (.063 * .94 - .012))
        self.assertAlmostEqual(lip[0, 2], -3.38 + .25 * (.063 * .1 - .06))
        tangent = result[np.isclose(result[..., 8], -.06)]
        self.assertEqual(set(tangent[:, 6]), {0xff1e4600})

    def test_quay_winding_and_contacts(self):
        rows = np.concatenate((_strip(_QUAY), _strip(_QUAY, -1)))
        cap = rows[:2].copy()
        cap[..., 2] += 14
        rows = np.concatenate((rows, cap))
        rows[..., 6] = np.arange(len(rows))[:, None]
        for order in (rows, np.roll(rows, 1, axis=1), rows[:, ::-1]):
            result = geometry_curb.generate(order, _QUAY)
            self.assertGreater(len(result), len(rows))
            self.assertEqual(_boundary(order), _boundary(result))
            self.assertEqual(len(geometry.encode(order, result)),
                             108 * len(result))
            source = result[:, 0, 6].astype(int)
            normal = _cross(order)[source]
            self.assertTrue(((_cross(result) * normal).sum(1) > 0).all())
            np.testing.assert_array_equal(result[source >= len(rows) - 2],
                                          order[-2:])

    def test_declines_incomplete_or_ambiguous_runs(self):
        rows = _strip(_MARKET)
        self.assertIsNone(geometry_curb.generate(rows, 0))
        self.assertIsNone(geometry_curb.generate(_strip(_QUAY), _QUAY))
        for bad in (rows[2:], np.concatenate((rows, rows)), rows[..., :8]):
            self.assertIsNone(geometry_curb.generate(bad, _MARKET))
        for column, value in ((1, np.nan), (6, -1), (6, 1.5), (6, 2**32)):
            broken = rows.copy()
            broken[0, 0, column] = value
            self.assertIsNone(geometry_curb.generate(broken, _MARKET))


if __name__ == '__main__':
    unittest.main()
