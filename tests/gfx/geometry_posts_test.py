"""Check the Windurst posts, their painted seams and the untouched arch."""

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_posts
else:
    geometry_posts = np = None

_SHORT = 0xa6e0bd94525d20ef
_GATE = 0xf324d53adeedd722


def _post(center):
    angles = np.arange(6) * np.pi / 3
    ring = np.zeros((6, 9))
    ring[:, 3] = np.cos(angles)
    ring[:, 5] = np.sin(angles)
    ring[:, 0] = center + .225 * ring[:, 3]
    ring[:, 2] = .000003 + .225 * ring[:, 5]
    ring[:, 6] = 0xffff0000
    parts = []
    for low, high in ((0, -1.95), (-1.95, -4.05)):
        for i in range(6):
            quad = ring[[i, i, (i + 1) % 6, (i + 1) % 6]]
            quad[:, 1] = [low, high, low, high]
            quad[2:, 6] = 0xff00ff00
            quad[:, 7] = [2 * i] * 2 + [2 * i + 1] * 2
            quad[:, 8] = [1, 0, 1, 0]
            parts.append(quad[[[0, 1, 2], [1, 3, 2]]])
    ring[:, 1] = -4.05
    ring[:, 3:6] = [0, -1, 0]
    parts.append(ring[[[4, 2, 5], [2, 1, 5], [5, 1, 0], [2, 4, 3]]])
    return np.concatenate(parts)


def _pair():
    return np.concatenate([_post(-2.5), _post(2.5)])


@unittest.skipUnless(geometry_posts, 'Requires NumPy and Pillow')
class PostsTest(unittest.TestCase):

    def test_profile_and_paint(self):
        rows = _pair()
        result = geometry_posts.generate(rows, _SHORT)
        np.testing.assert_array_equal(rows, _pair())
        radius = np.hypot(abs(result[..., 0]) - 2.5, result[..., 2] - .000003)
        np.testing.assert_allclose(radius, .225 * 3 / np.pi, atol=.0005)
        self.assertTrue((np.ptp(result[..., 7], axis=1) <= 1).all())
        mid = result[result[..., 7] == .5]
        self.assertGreater(len(mid), 0)
        self.assertEqual(set(mid[:, 6]), {0xff808000})

    def test_only_bottoms_are_open(self):
        result = geometry_posts.generate(_pair(), _SHORT)
        points = result[..., :3].astype(np.float32)
        edges = {(tuple(a), tuple(b)) for tri in points
                 for a, b in zip(tri, np.roll(tri, 1, axis=0))}
        self.assertEqual(len(edges), 3 * len(result))
        boundary = [(a, b) for a, b in edges if (b, a) not in edges]
        self.assertEqual(len(boundary), 72)
        self.assertTrue(all(a[1] == b[1] == 0 for a, b in boundary))

    def test_arch(self):
        arch = np.tile(_pair()[:1], (120, 1, 1))
        arch[..., 0] += 2.5
        source = np.concatenate([arch, _pair()])
        result = geometry_posts.generate(source, _GATE)
        np.testing.assert_array_equal(result[:len(arch)], arch)
        self.assertIsNone(geometry_posts.generate(source, _SHORT))

    def test_decline(self):
        rows = _pair()
        self.assertIsNone(geometry_posts.generate(rows, 0))
        self.assertIsNone(geometry_posts.generate(rows[:-1], _SHORT))
        for index, value in [(0, -2), (1, -.5), (2, np.nan), (6, -.5)]:
            broken = rows.copy()
            broken[0, 0, index] = value
            self.assertIsNone(geometry_posts.generate(broken, _SHORT))
        rows[-1] = rows[-2]
        self.assertIsNone(geometry_posts.generate(rows, _SHORT))


if __name__ == '__main__':
    unittest.main()
