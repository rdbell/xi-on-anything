"""Check the stall cloth at its supports, seams and forward canopy."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_stallcloth
else:
    geometry = geometry_stallcloth = np = None

_OUTSIDE = 0xcdb7cea015fbf66e
_STRIPS = 0x99847cd3e0f32f63

# Height and depth of the ridge, two folds, the eave and the hem.
_SLOPE = ((-4.3, -1.05), (-3.33, -1.55), (-2.35, -2.2), (-1.42, -3.26),
          (-.55, -3.26))

_CAP = (-4.29, -.15)


def _sheet(columns, rows=_SLOPE):
    """Build a front slope, two triangles per cell."""
    vertices = np.array([
        [x, y, z, 0, -.6, -.8, 0xff000000 + i, x, i]
        for i, (y, z) in enumerate(rows) for x in columns], dtype=float)
    width = len(columns)
    start = (np.arange(len(rows) - 1)[:, None] * width
             + np.arange(width - 1)).reshape(-1, 1, 1)
    pair = np.array([[0, 1, width], [1, width + 1, width]])
    return vertices[(start + pair).reshape(-1, 3)]


def _source(mesh):
    """Fill the reviewed counts with a separate panel below the roof."""
    total, roof = {_OUTSIDE: (102, 90), _STRIPS: (24, 24)}[mesh]
    if mesh == _STRIPS:
        cloth = _sheet((-1.87, -1.7, -1.6, -1.46))
    else:
        cloth = _sheet(np.linspace(-2.486, -.852, 10), (_CAP, *_SLOPE))
    panel = np.tile(cloth[:1], (total - roof, 1, 1))
    panel[..., 1] = [0, 0, 1]
    panel[..., 0] += np.arange(total - roof)[:, None] * 2
    return np.concatenate((panel, cloth))


def _boundary(rows):
    edges = collections.Counter(
        (tuple(a), tuple(b)) for tri in rows[..., :3].astype(np.float32)
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    reverse = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    return edges - reverse


def _cross(rows):
    a, b, c = np.moveaxis(rows[..., :3], 1, 0)
    return np.cross(b - a, c - a)


@unittest.skipUnless(geometry_stallcloth, 'Requires NumPy and Pillow')
class StallClothTest(unittest.TestCase):
    """Keep the cloth on its supports and its shells together."""

    def test_keeps_rows_colors_and_winding(self):
        rows = _source(_STRIPS)
        for order in (rows, np.roll(rows, 1, axis=1), rows[:, ::-1]):
            result = geometry_stallcloth.generate(order, _STRIPS)
            self.assertEqual(len(result), 24 * 64)
            self.assertEqual(len(geometry.encode(order, result)),
                             108 * len(result))
            facing = np.sign(_cross(order)[0, 1])
            self.assertTrue((_cross(result)[:, 1] * facing >= -1e-9).all())
            points = {tuple(p) for p in result[..., :3].reshape(-1, 3)}
            fixed = order[(order[..., 1] < -4) | (order[..., 1] > -1.5)]
            self.assertTrue({tuple(p) for p in fixed[:, :3]} <= points)

    def test_sags_only_between_supports(self):
        rows = _source(_OUTSIDE)
        result = geometry_stallcloth.generate(rows, _OUTSIDE)
        np.testing.assert_array_equal(result[:12], rows[:12])
        cloth = result[12:].reshape(-1, 9)
        row = cloth[abs(cloth[:, 8] - 3) < 1e-9]
        depth = {round(x, 3): y + 2.35 for x, y in row[:, [7, 1]]}
        self.assertAlmostEqual(depth[-2.486], 0)
        middle = max(depth, key=depth.get)
        self.assertAlmostEqual(middle, -1.669, delta=.03)
        self.assertTrue(.06 < depth[middle] < .11)
        eave = cloth[cloth[:, 8] >= 4]
        height = np.interp(eave[:, 8], (4, 5), (-1.42, -.55))
        np.testing.assert_allclose(eave[:, 1], height, atol=1e-9)

    def test_strips_meet_the_outside(self):
        whole = _sheet((-1.87, -1.7, -1.6, -1.46))
        beside = _sheet((-2.486, -2.3, -2.1, -1.87))
        seams = []
        for part in (whole, beside):
            points = geometry_stallcloth.generate(part, _STRIPS).reshape(-1, 9)
            seam = points[abs(points[:, 7] + 1.87) < 1e-9, :3]
            seams.append({tuple(p) for p in seam.round(9)})
        self.assertEqual(len(seams[0]), 33)
        self.assertEqual(seams[0], seams[1])

    def test_smooths_the_fold(self):
        rows = _source(_STRIPS)
        result = geometry_stallcloth.generate(rows, _STRIPS).reshape(-1, 9)

        def turn(points):
            edge = np.unique(points[abs(points[:, 7] + 1.87) < 1e-9][
                :, [8, 1, 2]].round(9), axis=0)
            edge = edge[edge[:, 0] <= 3]
            step = np.diff(edge[:, 1:], axis=0)
            angle = np.arctan2(step[:, 1], step[:, 0])
            return abs(np.diff(angle)).max()

        self.assertLess(turn(result), .4 * turn(rows.reshape(-1, 9)))

    def test_boundary_length_is_stable(self):
        rows = _source(_STRIPS)
        result = geometry_stallcloth.generate(rows, _STRIPS)

        def length(edges):
            return sum(n * np.linalg.norm(np.subtract(a, b))
                       for (a, b), n in edges.items())

        self.assertAlmostEqual(length(_boundary(result)),
                               length(_boundary(rows)), delta=.15)

    def test_declines_other_sources(self):
        rows = _source(_STRIPS)
        self.assertIsNone(geometry_stallcloth.generate(rows, 0))
        self.assertIsNone(geometry_stallcloth.generate(rows, _OUTSIDE))
        for bad in (rows[1:], rows[..., :8]):
            self.assertIsNone(geometry_stallcloth.generate(bad, _STRIPS))
        for column, value in ((1, np.nan), (6, -1), (6, 1.5), (6, 2**32)):
            broken = rows.copy()
            broken[0, 0, column] = value
            self.assertIsNone(geometry_stallcloth.generate(broken, _STRIPS))
        low = rows.copy()
        low[..., 1] += 3
        self.assertIsNone(geometry_stallcloth.generate(low, _STRIPS))


if __name__ == '__main__':
    unittest.main()
