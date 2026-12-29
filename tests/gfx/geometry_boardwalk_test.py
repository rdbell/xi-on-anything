"""Check the Windurst rail profile, paint and shading."""

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry_boardwalk
else:
    geometry_boardwalk = np = None

_BEND = 0xf971ccc752bdd430
_DECK = 0x01252bf79b1ae630


def _bridge(count, supports):
    ring = np.zeros((3, 9))
    ring[:, :2] = [[-.1, -3.35], [.1, -3.35], [0, -3.15]]
    ring[:, 3:5] = [[-np.sqrt(.75), -.5], [np.sqrt(.75), -.5], [0, 1]]
    ring[:, 6] = 0x80505050
    parts = []
    for i in range(3):
        panel = ring[[i, i, (i + 1) % 3, (i + 1) % 3]]
        panel[:, 2] = [0, 4, 0, 4]
        panel[:, 7] = .5625 + (i + np.array([0, 0, 1, 1])) / 16
        panel[:, 8] = [0, .5, 0, .5]
        parts.append(panel[[[0, 1, 2], [1, 3, 2]]])
    rails = np.tile(np.concatenate(parts), (count, 1, 1))
    rails[..., 2] += np.repeat(np.arange(count) * 4, 6)[:, None]
    poles = np.tile(rails[:1], (supports, 1, 1))
    poles[..., 1] += 1
    return np.concatenate([poles, rails])


@unittest.skipUnless(geometry_boardwalk, 'Requires NumPy and Pillow')
class BoardwalkTest(unittest.TestCase):

    def test_profile(self):
        for mesh, count, poles in ((_BEND, 16, 272), (_DECK, 17, 238)):
            source = _bridge(count, poles)
            result = geometry_boardwalk.generate(source, mesh)
            np.testing.assert_array_equal(source, _bridge(count, poles))
            np.testing.assert_array_equal(result[:poles], source[:poles])
            faces = result[poles:].reshape(-1, 7, 3, 9)
            self.assertEqual(len(faces), count * 6)
            self.assertTrue(np.all(faces[..., 6] == 0x80505050))
            for original, split in zip(source[poles:], faces):
                a, b, c = original[:, :3]
                normal = np.cross(b - a, c - a)
                x, y, z = split[:, :, :3].transpose(1, 0, 2)
                areas = np.cross(y - x, z - x)
                self.assertTrue(np.all(areas @ normal > 0))
                np.testing.assert_allclose(areas.sum(axis=0), normal,
                                           atol=1e-12)
                np.testing.assert_allclose((split[..., :3] - a) @ normal, 0,
                                           atol=1e-12)

    def test_even_turn_and_seam(self):
        rows = _bridge(16, 272)
        result = geometry_boardwalk.generate(rows, _BEND)[272:]
        panel = result[:14].reshape(-1, 9)
        strip = np.unique(panel[panel[:, 2] == 0], axis=0)
        np.testing.assert_allclose(strip[:, 7], np.linspace(.5625, .625, 5))
        np.testing.assert_allclose(strip[:, 8], 0)
        normals = strip[:, 3:6]
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
        dots = (normals[:-1] * normals[1:]).sum(axis=1)
        np.testing.assert_allclose(dots, np.cos(np.pi / 6))
        other = result[42:56].reshape(-1, 9)
        np.testing.assert_array_equal(np.unique(panel[panel[:, 2] == 4, :6],
                                                axis=0),
                                      np.unique(other[other[:, 2] == 4, :6],
                                                axis=0))

    def test_decline(self):
        source = _bridge(16, 272)
        for rows, mesh in ((source, 0), (source, _DECK), (source[:-1], _BEND)):
            self.assertIsNone(geometry_boardwalk.generate(rows, mesh))
        for column, value in ((0, 10), (1, 0), (3, np.nan), (6, 1), (7, 0)):
            rows = source.copy()
            rows[-1, 0, column] = value
            self.assertIsNone(geometry_boardwalk.generate(rows, _BEND))


if __name__ == '__main__':
    unittest.main()
