"""Check the Bastok pot across the lid, painted seams and feet."""

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_market_pot
else:
    geometry_market_pot = np = None

_MESH = 0x0b5eb44b81ebe597


def _pot():
    """Build a closed stack with separate paint charts on adjacent sides."""
    levels = [-1.12, -1.09, -1.08, -1.06, -1., -.951, -.747, -.549, -.301]
    radii = [.186, .295, .258, .364, .365, .329, .387, .387, .326]
    angles = (np.arange(8) + .5) * np.pi / 4
    rings = np.zeros((17, 8, 9))
    rings[..., 1] = np.r_[levels, np.linspace(-.25, 0, 8)][:, None]
    rings[..., 3] = np.cos(angles)
    rings[..., 5] = np.sin(angles)
    toes = np.repeat(np.arange(4) * np.pi / 2, 2) + np.tile([-.1, .1], 4)
    rings[9:, :, 3] = np.cos(toes)
    rings[9:, :, 5] = np.sin(toes)
    rings[..., 6] = 0xff408000
    rings[..., 8] = np.arange(17)[:, None] / 16
    radius = np.r_[radii, np.linspace(.28, .4, 8)]
    rings[..., [0, 2]] = rings[..., [3, 5]] * radius[:, None, None]
    parts = []
    for i in range(8):
        side = rings[:, [i, (i + 1) % 8]].copy()
        side[..., 7] = [2 * i, 2 * i + 1]
        corners = np.concatenate((side[:-1], side[1:]), axis=1)
        parts.extend(corners[:, [[0, 1, 2], [2, 1, 3]]])
        for end in (0, -1):
            cap = side[end, [1, 0, 0]]
            cap[2, [0, 2]] = 0
            parts.append(cap[None] if end == 0 else cap[None, ::-1])
    return np.concatenate(parts).astype(np.float32).astype(float)


@unittest.skipUnless(geometry_market_pot, 'Requires NumPy and Pillow')
class MarketPotTest(unittest.TestCase):

    def test_profile_and_paint(self):
        rows = _pot()
        result = geometry_market_pot.generate(rows, _MESH)
        np.testing.assert_array_equal(rows, _pot())
        self.assertTrue((np.ptp(result[..., 7], axis=1) <= 1).all())
        self.assertEqual(set(result[..., 6].flat), {0xff408000})
        points = result[..., :3].astype(np.float32)
        edges = {(tuple(a), tuple(b)) for tri in points
                 for a, b in zip(tri, np.roll(tri, 1, axis=0))}
        self.assertEqual(len(edges), 3 * len(result))
        self.assertTrue(all((b, a) in edges for a, b in edges))
        band = points[np.isclose(points[..., 1], -.648)]
        self.assertEqual(len(np.unique(band, axis=0)), 32)
        radius = np.hypot(band[:, 0], band[:, 2])
        self.assertLess(np.ptp(radius), .00001)
        self.assertGreater(radius.min(), .387 * np.sqrt(np.sinc(.25)))

    def test_feet(self):
        rows = _pot()
        result = geometry_market_pot.generate(rows, _MESH)
        feet = rows[rows[..., 1].min(axis=1) > -.3]
        np.testing.assert_array_equal(result[-len(feet):], feet)

    def test_decline(self):
        rows = _pot()
        self.assertIsNone(geometry_market_pot.generate(rows, 0))
        self.assertIsNone(geometry_market_pot.generate(rows[:-1], _MESH))
        for index, value in [(0, np.nan), (1, -.5), (6, .5)]:
            broken = rows.copy()
            broken[0, 0, index] = value
            self.assertIsNone(geometry_market_pot.generate(broken, _MESH))
        rows[-1] = rows[-2]
        self.assertIsNone(geometry_market_pot.generate(rows, _MESH))


if __name__ == '__main__':
    unittest.main()
