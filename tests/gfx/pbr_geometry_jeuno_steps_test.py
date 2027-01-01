"""Check Jeuno stair profiles, stone curb joins and separate UV charts."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_jeuno_steps as steps
else:
    geometry = steps = np = None

_WAY = 0x6ee2c3224eb24a3b
_PORT = 0xa1dbd878ecc70f0e
_LANDING = 0x32da2aeb8b94b6e3


def _stairs(count):
    faces = []
    for i in range(count):
        y, z = -.25 * (i + 1), .5 * i
        for front in (False, True):
            corners = []
            for v in (0, 1):
                for u in (0, 1):
                    color = 0x80406080 + u * 0x280000 + v * 0x002800
                    corners.append([4 * u, y + .25 * v * front,
                                    z + .5 * v * (not front), 0, -.7, -.7,
                                    color, u + 10 * front, v])
            panel = np.array(corners)[[[0, 1, 2], [2, 1, 3]]]
            faces.extend(panel if front else panel[:, ::-1])
    return np.array(faces)


def _strip(start, count, height):
    corners = []
    for i in range(count + 1):
        for end in (0, 1):
            corners.append([start + i, -height * end, .1 * end,
                            0, -.8, -.6, 0x80808080, i, end])
    pair = np.array([[0, 1, 2], [2, 1, 3]])
    return np.array(corners)[np.vstack([pair + 2 * i for i in range(count)])]


def _boundary(rows):
    points = rows[..., :3].astype(np.float32)
    edges = collections.Counter(
        (tuple(a), tuple(b)) for tri in points
        for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    reverse = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    return edges - reverse


@unittest.skipUnless(steps, 'Requires NumPy and Pillow')
class JeunoStepsTest(unittest.TestCase):

    def test_roundover(self):
        rows = _stairs(3)
        original = rows.copy()
        result = steps.generate(rows, _WAY)
        np.testing.assert_array_equal(rows, original)
        self.assertGreater(len(result), len(rows))
        self.assertEqual(len(geometry.encode(rows, result)), 108 * len(result))
        self.assertEqual(_boundary(rows), _boundary(result))
        a, b, c = np.moveaxis(result[..., :3], 1, 0)
        normal = np.cross(c - a, b - a)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        front = result[..., 7].min(1) >= 10
        self.assertTrue((normal[front, 2] < -.7).all())
        self.assertTrue((normal[~front, 1] < -.7).all())
        self.assertGreater(len(np.unique(np.round(normal[:, 1], 2))), 5)
        np.testing.assert_allclose(np.linalg.norm(result[..., 3:6], axis=2), 1)

    def test_atlas_seams(self):
        rows = _stairs(4)
        result = steps.generate(rows[::-1], _LANDING)
        self.assertEqual(_boundary(rows), _boundary(result))
        lip = result[(result[..., 8] == 0) & (result[..., 0] > 0)
                     & (result[..., 0] < 4)]
        self.assertGreater(len(lip), 0)
        self.assertTrue((lip[:, 2] % .5 < .02).all())
        self.assertTrue((lip[:, 2] % .5 > .005).all())
        for x in np.unique(lip[:, 0].round(5)):
            side = lip[np.isclose(lip[:, 0], x)]
            self.assertEqual(len(np.unique(side[:, 7].round(5))), 2)
            color = 0x80406080 + round(x * 10) * 0x10000
            self.assertEqual(set(side[:, 6]), {color})
        self.assertTrue((np.ptp(result[..., 7], axis=1) <= 1).all())

    def test_joined_panels(self):
        left = _stairs(2)
        right = left.copy()
        right[..., 0] += 4
        right[..., 7] += 20
        rows = np.concatenate((left, right))
        result = steps.generate(rows, _LANDING)
        self.assertEqual(_boundary(rows), _boundary(result))
        seam = result[(result[..., 0] == 4) & (result[..., 8] == 0)]
        self.assertTrue((seam[:, 2] % .5 > .005).all())
        self.assertEqual(set(seam[:, 7]), {1, 11, 20, 30})
        self.assertEqual(len(np.unique(seam[:, :3], axis=0)), 2)

    def test_curb(self):
        flat = _strip(80, 92, 0)
        rows = np.concatenate((_stairs(24), _strip(10, 20, .1),
                               _strip(40, 20, .1), flat))
        result = steps.generate(rows, _PORT)
        self.assertEqual(_boundary(rows), _boundary(result))
        self.assertEqual(len(geometry.encode(rows, result)), 108 * len(result))
        np.testing.assert_array_equal(result[result[..., 0].min(1) >= 80], flat)
        rim = result[(result[..., 0] >= 10) & (result[..., 0] < 80)]
        self.assertTrue((rim[:, 1] >= -.1).all())
        self.assertGreater(len(np.unique(rim[:, 1].round(4))), 4)
        self.assertGreater((-rim[:, 1] - rim[:, 2]).max(), .03)
        broken = rows.copy()
        broken[100, 0, 0] += .01
        self.assertIsNone(steps.generate(broken, _PORT))

    def test_declines_unfamiliar_profiles(self):
        rows = _stairs(3)
        for invalid in (rows[1:], rows[..., :8], rows[:, ::-1], rows * 0):
            self.assertIsNone(steps.generate(invalid, _WAY))
        self.assertIsNone(steps.generate(rows, _LANDING))
        self.assertIsNone(steps.generate(rows, 0))
        for field, value in ((0, .1), (2, np.nan), (6, -1), (6, 2**32),
                             (6, 1.5), (8, np.inf)):
            broken = rows.copy()
            broken[0, 0, field] = value
            self.assertIsNone(steps.generate(broken, _WAY))
        rows[1] = rows[0]
        self.assertIsNone(steps.generate(rows, _WAY))

    def test_reviewed_pairs(self):
        self.assertEqual(set(steps.PAIRS), {244, 245, 246})
        self.assertEqual(set(steps.PAIRS[246]), {
            (_PORT, 0x33539e3636f8943f),
            (0x0e95d63c9ff63a8a, 0x33539e3636f8943f),
            (_LANDING, 0x7de178ad1f05318d),
        })
        doors = {0x7309ceb488623001, 0x43351a3cd3c8a46c, 0x5d2351577f873ce2,
                 0xbedd2ee507a3da8a, 0x7f9d56c0c08058e8}
        for pairs in steps.PAIRS.values():
            self.assertIsInstance(pairs, tuple)
            self.assertTrue(doors.isdisjoint(mesh for mesh, _ in pairs))


if __name__ == '__main__':
    unittest.main()
