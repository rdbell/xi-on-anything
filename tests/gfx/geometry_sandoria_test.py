"""Check joints between separate materials on Southern San d'Oria props."""

import collections
import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_sandoria as geo
else:
    geo = np = None


def _ring(y, radius):
    angle = (np.arange(8) - .5) * np.pi / 4
    return np.array([[radius * np.cos(t), y, radius * np.sin(t),
                      np.cos(t), 0, np.sin(t), 0xff221100, i / 8, -y]
                     for i, t in enumerate(angle)])


def _bands(*rings):
    faces = []
    for a, b in zip(rings, rings[1:]):
        for i in range(8):
            faces.extend([[a[i - 1], a[i], b[i - 1]],
                          [b[i - 1], a[i], b[i]]])
    return np.asarray(faces)


def _cask():
    top = _ring(-1.16, .327)
    bottom = _ring(-.04, .327)
    lids = np.asarray([[ring[0], ring[i], ring[i + 1]]
                       for ring in (top, bottom[::-1]) for i in range(1, 7)])
    body = _bands(top, _ring(-1.2, .371), _ring(-.8, .488), _ring(-.4, .488),
                  _ring(0, .371), bottom)
    return lids, body


def _edges(rows):
    points = rows[..., :3].astype(np.float32)
    return collections.Counter(
        tuple(sorted((tuple(a), tuple(b))))
        for tri in points for a, b in zip(tri, np.roll(tri, 1, axis=0)))


@unittest.skipUnless(geo, 'Requires NumPy and Pillow')
class SandoriaTest(unittest.TestCase):

    def test_barrel_closure(self):
        lids, body = _cask()
        top = geo.generate(lids, geo.PAIRS[2][0])
        sides = geo.generate(body, geo.PAIRS[3][0])
        points = np.concatenate((top, sides))
        self.assertEqual(set(_edges(points).values()), {2})
        self.assertTrue(np.all(points[..., 6] == 0xff221100))
        radius = np.linalg.norm(points[..., [0, 2]], axis=-1)
        self.assertAlmostEqual(radius.max(), .472)
        self.assertTrue(np.all(points[..., 1] >= -1.2))
        self.assertTrue(np.all(points[..., 1] <= 0))

    def test_barrel_order(self):
        _, body = _cask()
        mesh = geo.PAIRS[3][0]
        revision = geo.generate(body[::-1], mesh)
        self.assertEqual(_edges(revision), _edges(geo.generate(body, mesh)))

    def test_planter_joint(self):
        inner = _ring(-.6, .877)
        center = [0, -.6, 0, 0, -1, 0, 0xff221100, .5, .5]
        soil = np.asarray([[inner[i - 1], inner[i], center] for i in range(8)])
        stone = _bands(inner, _ring(-.7, .974), _ring(-.7, 1.1),
                       _ring(-.487, 1.1), _ring(-.3, 1), _ring(0, 1))
        fill = geo.generate(soil, geo.PAIRS[0][0])
        rim = geo.generate(stone, geo.PAIRS[1][0])
        edges = _edges(np.concatenate((fill, rim)))
        self.assertEqual(set(edges.values()), {1, 2})
        self.assertEqual(sum(n == 1 for n in edges.values()), 32)
        self.assertTrue(all(a[1] == b[1] == 0
                            for (a, b), n in edges.items() if n == 1))

    def test_reject(self):
        _, body = _cask()
        mesh = geo.PAIRS[3][0]
        self.assertIsNone(geo.generate(body, 0))
        self.assertIsNone(geo.generate(body[:-1], mesh))
        body[16] = body[18]
        self.assertIsNone(geo.generate(body, mesh))
        body[0, 0, 6] = -1
        self.assertIsNone(geo.generate(body, mesh))


if __name__ == '__main__':
    unittest.main()
