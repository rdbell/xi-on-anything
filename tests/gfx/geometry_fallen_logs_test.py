"""Check the bark shell on Jugner logs, its fixed parts and allowlist."""

import collections
import importlib.util
import pathlib
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_fallen_logs as logs
else:
    np = geometry = logs = None

MESH = 0xbabfc64dfd0f9241
SIDES = 5


def _ring(i, z):
    angle = np.pi / 2 + 2 * np.pi * (i % SIDES) / SIDES
    return [.5 * np.cos(angle), .5 * np.sin(angle), z]


def _row(points, uvs):
    normal = np.cross(np.subtract(points[2], points[0]),
                      np.subtract(points[1], points[0]))
    normal /= np.linalg.norm(normal)
    return [[*p, *normal, 0xff808080, *uv] for p, uv in zip(points, uvs)]


def _log():
    """Build a flat-topped log with cut ends, split into its two parts."""
    bark, ends = [], []
    for i in range(SIDES):
        for z in range(-3, 3):
            a, b = _ring(i, z), _ring(i + 1, z)
            c, d = _ring(i, z + 1), _ring(i + 1, z + 1)
            u, v = .5 + i / 20, z + 3
            bark.append(_row([a, b, c], [[u, v], [u + .05, v], [u, v + 1]]))
            bark.append(_row([b, d, c], [[u + .05, v], [u + .05, v + 1],
                                         [u, v + 1]]))
        for z in (-3, 3):
            rim = [_ring(i, z), _ring(i + 1, z)]
            if z < 0:
                rim.reverse()
            ends.append(_row([[0, 0, z], *rim],
                             [[.3, .5], [.32, .45], [.28, .45]]))
    own = np.array(ends + bark[:14])
    stub = np.array(bark[:16])
    stub[..., 0] += 4
    return own, np.concatenate([np.array(bark[14:]), stub])


def _edges(rows):
    points = rows[..., :3].astype(np.float32)
    return collections.Counter(
        frozenset((tuple(a), tuple(b)))
        for tri in points for a, b in zip(tri, np.roll(tri, 1, axis=0)))


@unittest.skipUnless(logs, 'Requires NumPy and Pillow')
class FallenLogsTest(unittest.TestCase):

    def setUp(self):
        self.own, self.other = _log()
        self.mesh = {MESH: (len(self.own), 1, len(self.other))}
        patch = mock.patch.object(logs, 'LOGS', self.mesh)
        patch.start()
        self.addCleanup(patch.stop)

    def _build(self):
        return logs.generate(self.own, self.other, MESH)

    def test_round(self):
        before = self.own.copy(), self.other.copy()
        source, faces = self._build()
        np.testing.assert_array_equal(self.own, before[0])
        np.testing.assert_array_equal(self.other, before[1])
        self.assertEqual(len(source), 10 + 60)
        self.assertEqual(len(faces), 9 * len(source))
        self.assertTrue(geometry.encode(source, faces, .06))
        middle = faces[(abs(faces[..., 2]) < 2.01).all(axis=1)]
        low = middle[middle[..., 1] > .1]
        self.assertGreater(np.hypot(low[:, 0], low[:, 1]).min(), .45)

    def test_closed(self):
        _, faces = self._build()
        self.assertEqual(set(_edges(faces).values()), {2})

    def test_cut_ends(self):
        source, faces = self._build()
        flat = logs._split(source)  # pylint: disable=protected-access
        ends = faces[-9 * 10:]
        np.testing.assert_allclose(abs(ends[..., 2]), 3)
        np.testing.assert_allclose(ends, flat[-9 * 10:], atol=1e-6)

    def test_low_top(self):
        _, faces = self._build()
        top = self.own[..., 1].min()
        self.assertGreaterEqual(faces[..., 1].min(), top - .0201)

    def test_bark_kept(self):
        source, faces = self._build()
        flat = logs._split(source)  # pylint: disable=protected-access
        np.testing.assert_array_equal(faces[..., 3:], flat[..., 3:])
        kept = {tuple(v) for v in faces.reshape(-1, 9)[:, :3].round(6) + 0.}
        for vertex in source.reshape(-1, 9)[:, :3].round(6) + 0.:
            self.assertIn(tuple(vertex), kept)

    def test_stub_left_alone(self):
        source, faces = self._build()
        self.assertLess(source[..., 0].max(), 1)
        self.assertLess(faces[..., 0].max(), 1)

    def test_reject(self):
        self.assertIsNone(logs.generate(self.own, self.other, 1))
        self.assertIsNone(logs.generate(self.own[1:], self.other, MESH))
        self.assertIsNone(logs.generate(self.own, self.other[1:], MESH))
        self.assertIsNone(logs.generate(self.own, None, MESH))
        self.own[3, 1, 0] = np.nan
        self.assertIsNone(self._build())

    def test_pack(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            base = root / 'base'
            base.mkdir()
            (base / '235.xigeo').write_bytes(b'city')
            args = ['', '--game', 'x', '--base', str(base), '--out']
            parts = {MESH: self.own, 1: self.other}
            with mock.patch.object(logs, '_source', return_value=parts):
                with mock.patch('sys.argv', [*args, str(root / 'new')]):
                    logs.main()
                self.assertEqual((root / 'new/235.xigeo').read_bytes(),
                                 b'city')
                data = (root / 'new/104.xigeo').read_bytes()
                self.assertEqual(struct.unpack('<8sIIQQI', data[:36]),
                                 (b'XIGEO001', 104, 1, MESH, logs.TEXTURE,
                                  70 * 9))
                again = [*args[:4], str(root / 'new'), '--out',
                         str(root / 'more')]
                with mock.patch('sys.argv', again):
                    with self.assertRaises(SystemExit):
                        logs.main()


@unittest.skipUnless(logs, 'Requires NumPy and Pillow')
class AllowlistTest(unittest.TestCase):

    def test_pairs(self):
        self.assertEqual(logs.PAIRS, (
            (0x496782c66f7e8edc, 0xc8c89b7359fb867d),
            (0xbabfc64dfd0f9241, 0xc8c89b7359fb867d)))


if __name__ == '__main__':
    unittest.main()
