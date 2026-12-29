"""Check that rounded jungle trunks stay joined and keep their fixed rims."""

import collections
import importlib.util
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_roundwood as geo
else:
    np = geometry = geo = None


def _trunk(sides=8, levels=17):
    """Build an open tube with a separate UV chart on every side."""
    rows = []
    for i in range(sides):
        for level in range(levels - 1):
            quad = []
            for side in (0, 1):
                angle = 2 * np.pi * ((i + side) % sides) / sides
                x, z = np.sin(angle), np.cos(angle)
                color = 0xff00ff00 if side else 0xff0000ff
                for y in (level + 1, level):
                    quad.append([4 * x, -y, 4 * z, x, 0, z, color,
                                 2 * i + side, y])
            rows.extend(np.array(quad)[[[0, 1, 2], [2, 1, 3]]])
    return np.array(rows)


def _edges(rows):
    points = rows[..., :3].astype(np.float32)
    return collections.Counter(
        frozenset((tuple(a), tuple(b)))
        for tri in points for a, b in zip(tri, np.roll(tri, 1, axis=0)))


@unittest.skipUnless(geo, 'Requires NumPy and Pillow')
class RoundwoodTest(unittest.TestCase):

    def setUp(self):
        self.rows = _trunk()
        self.mesh = geo.PAIR[0]

    def test_round(self):
        original = self.rows.copy()
        result = geo.generate(self.rows, self.mesh)
        np.testing.assert_array_equal(self.rows, original)
        self.assertEqual(result.shape, (256 * 9, 3, 9))
        self.assertTrue(geometry.encode(self.rows, result))
        radius = np.hypot(result[..., 0], result[..., 2])
        middle = (result[..., 1] < -.99) & (result[..., 1] > -15.01)
        self.assertGreater(radius[middle].min(), 3.95)
        self.assertLess(radius.max(), 4.01)

    def test_joined(self):
        # Rotation makes the shared edges round differently on each side.
        turn = np.array([[.8, .36, -.48], [0, .8, .6], [.6, -.48, .64]])
        for part in (slice(0, 3), slice(3, 6)):
            self.rows[..., part] = self.rows[..., part] @ turn
        points = {}
        for vertex in self.rows.reshape(-1, 9):
            key = tuple(vertex[:3].round(6))
            vertex[:6] = points.setdefault(key, vertex[:6].copy())
        edges = _edges(geo.generate(self.rows, self.mesh))
        self.assertEqual(set(edges.values()), {1, 2})
        self.assertEqual(sum(n == 1 for n in edges.values()), 2 * 8 * 3)

    def test_fixed_rims(self):
        result = geo.generate(self.rows, self.mesh).reshape(-1, 9)
        for y in (0, -16):
            rim = result[result[:, 1] == y]
            angle = np.arctan2(rim[:, 0], rim[:, 2])
            offset = (angle + np.pi / 8) % (np.pi / 4) - np.pi / 8
            facet = 4 * np.cos(np.pi / 8) / np.cos(np.pi / 8 - abs(offset))
            np.testing.assert_allclose(np.hypot(rim[:, 0], rim[:, 2]), facet)

    def test_source_vertices(self):
        result = geo.generate(self.rows, self.mesh)
        kept = {tuple(v) for v in result.reshape(-1, 9).round(9)}
        for vertex in self.rows.reshape(-1, 9).round(9):
            self.assertIn(tuple(vertex), kept)

    def test_uv_charts(self):
        result = geo.generate(self.rows, self.mesh)
        self.assertTrue((np.ptp(result[..., 7], axis=1) < .34).all())
        third = result[abs(result[..., 7] % 1 - 1 / 3) < 1e-9]
        self.assertGreater(len(third), 0)
        self.assertTrue(np.isin(third[:, 6], (0xff0055aa, 0xff00aa55)).all())

    def test_facing(self):
        result = geo.generate(self.rows, self.mesh)
        a, b, c = result[..., :3].transpose(1, 0, 2)
        side = (np.cross(b - a, c - a) * result[:, 0, 3:6]).sum(axis=1)
        a, b, c = self.rows[0, :, :3]
        source = np.cross(b - a, c - a) @ self.rows[0, 0, 3:6]
        self.assertTrue((side * source > 0).all())

    def test_reject(self):
        self.assertIsNone(geo.generate(self.rows, 1))
        self.assertIsNone(geo.generate(self.rows[1:], self.mesh))
        for column, value in ((0, np.nan), (3, 4.), (6, 1.5)):
            rows = self.rows.copy()
            rows[5, 1, column] = value
            self.assertIsNone(geo.generate(rows, self.mesh))
        split = self.rows.copy()
        split[0, 0, 3:6] = 0, 1, 0
        self.assertIsNone(geo.generate(split, self.mesh))
        twin = self.rows.copy()
        twin[0] = twin[1]
        self.assertIsNone(geo.generate(twin, self.mesh))

    def test_pack(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            base = root / 'base'
            base.mkdir()
            (base / '235.xigeo').write_bytes(b'city')
            args = ['', '--game', 'x', '--base', str(base), '--out']
            # pylint: disable=protected-access
            with mock.patch.object(geo, '_source', return_value=self.rows):
                with mock.patch('sys.argv', [*args, str(root / 'new')]):
                    geo.main()
                self.assertEqual((root / 'new/235.xigeo').read_bytes(),
                                 b'city')
                size = (root / 'new/123.xigeo').stat().st_size
                self.assertEqual(size, 16 + 20 + 256 * 9 * 108)
                again = [*args[:4], str(root / 'new'), '--out',
                         str(root / 'more')]
                with mock.patch('sys.argv', again):
                    with self.assertRaises(SystemExit):
                        geo.main()


if __name__ == '__main__':
    unittest.main()
