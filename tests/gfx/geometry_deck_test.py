"""Check the Windurst deck gaps, plank ends and preserved paint."""

import importlib.util
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import geometry
    from pbr import geometry_deck
else:
    geometry = geometry_deck = np = None

_MESH = 0x210d8d2706baad49
_TOP = -5.25


def _quad(corners, uvs, normal):
    rows = np.zeros((4, 9))
    rows[:, :3] = corners
    rows[:, 3:6] = normal
    rows[:, 6] = 0x80808080
    rows[:, 7:] = uvs
    return rows[[[0, 1, 2], [0, 2, 3]]]


def _span(z, low, high):
    """Build one 4 m panel, two top quads and a rim on each side."""
    a, b = z, z + 4
    parts = []
    for x, u in ((-3, .02), (0, .25)):
        parts.append(_quad([[x, _TOP, a], [x + 3, _TOP, a],
                            [x + 3, _TOP, b], [x, _TOP, b]],
                           [[u, low], [u + .23, low], [u + .23, high],
                            [u, high]], [0, -1, 0]))
    for x, u, v, ends in ((-3, .02, 0, (a, b)), (3, .48, .5, (b, a))):
        paint = (low, high) if ends[0] == a else (high, low)
        parts.append(_quad([[x, _TOP, ends[0]], [x, _TOP, ends[1]],
                            [x, _TOP + .25, ends[1]],
                            [x, _TOP + .25, ends[0]]],
                           [[u, paint[0]], [u, paint[1]], [v, paint[1]],
                            [v, paint[0]]], [np.sign(x), 0, 0]))
    return np.concatenate(parts)


def _deck(middle=(127 / 256, 16 / 256)):
    """Mirror one joint and leave the other out of step."""
    rows = np.concatenate([_span(0, 16 / 256, 127 / 256), _span(4, *middle),
                           _span(8, 93.5 / 256, 16 / 256)])
    rows[..., :3] = rows[..., :3].astype(np.float32)
    return rows


def _leaks(faces):
    """List open edges above the bottom rim."""
    edges = geometry_deck._open_edges(faces)  # pylint: disable=protected-access
    return {e for e in edges if min(e[0][1], e[1][1]) < _TOP + .2495}


@unittest.skipUnless(geometry_deck, 'Requires NumPy and Pillow')
class DeckTest(unittest.TestCase):

    def setUp(self):
        self.source = _deck()
        self.result = geometry_deck.generate(self.source, _MESH)

    def test_gaps_follow_the_paint(self):
        points = self.result.reshape(-1, 9)
        inside = points[abs(points[:, 0]) < 2.9]
        deep = inside[inside[:, 1] > _TOP + .03]
        centers = np.array([12.15, 23.9, 35.5, 47.15, 58.5, 69.55, 81.5,
                            93.5, 104.65, 115.55, 126.9]) / 256
        gap = abs(deep[:, 8:9] - centers).min(axis=1)
        self.assertGreater(len(deep), 0)
        self.assertLess(gap.max(), .3 / 256)
        tops = inside[abs(inside[:, 1] - _TOP) < 1e-6]
        self.assertGreater(len(tops), 0)
        self.assertGreaterEqual(points[:, 1].min(), _TOP)

    def test_paint_and_bounds(self):
        geometry.encode(self.source, self.result)
        color = self.result[..., 6]
        cut = color != 0x80808080
        self.assertTrue(np.all(color[cut] // (1 << 24) != 128))
        level = (abs(self.result[..., 4]) > .3) & ~cut
        np.testing.assert_allclose(self.result[level][:, 1], _TOP, atol=1e-6)
        # Every point on the deck keeps the UV painted below it.
        flat = self.result[(self.result[..., 4] < -.3).all(axis=1)]
        points = flat.reshape(-1, 9)
        span = points[(points[:, 2] > .01) & (points[:, 2] < 3.99)]
        np.testing.assert_allclose(
            span[:, 8], (16 + span[:, 2] / 4 * 111) / 256, atol=1e-6)

    def test_watertight(self):
        # Points along an open end can split it. The end itself must stay.
        def ends(faces):
            return {(a[2], b[2]) for a, b in _leaks(faces)}
        self.assertEqual(ends(self.source), {(0, 0), (12, 12)})
        self.assertEqual(ends(self.result), ends(self.source))

    def test_flatten_restores_the_deck(self):
        flat = geometry_deck.flatten(self.result)
        self.assertTrue(np.all(flat[..., 6] == 0x80808080))
        # Gap floors, slopes and plank ends all return to the deck or rim.
        drop = flat[..., 1] - _TOP
        inside = abs(flat[..., 0]) < 2.999
        self.assertLess(abs(drop[inside]).max(), 1e-6)
        up = (self.result[..., 4] < -.3).all(axis=1)
        np.testing.assert_allclose(flat[up][..., 3:6] - [0, -1, 0], 0,
                                   atol=1e-6)
        rim = abs(flat[..., 0]) > 2.999
        self.assertLess(drop[rim].max(), .25 + 1e-6)
        self.assertGreater(drop[rim].min(), -1e-6)

    def test_plank_ends_round_into_the_deck(self):
        z = self.result[..., 2]
        ends = np.ptp(z, axis=1) < 1e-6
        ends &= (abs(self.result[..., 0]) < 2.999).any(axis=1)
        ends &= np.isin(z[:, 0], (4, 8))
        walls = self.result[ends].reshape(-1, 9)
        self.assertGreater(len(walls), 0)
        high = walls[:, 1] < _TOP + 1e-6
        np.testing.assert_allclose(walls[high][:, 3:6] - [0, -1, 0], 0,
                                   atol=1e-6)
        self.assertGreater(abs(walls[~high][:, 5]).min(), .99)
        flat = geometry_deck.flatten(self.result)[ends]
        np.testing.assert_allclose(flat[..., 3:6] - [0, -1, 0], 0, atol=1e-6)

    def test_flatten_keeps_an_edge_normal(self):
        rows = self.source.copy()
        edge = (rows[..., 4] == -1) & (rows[..., 0] == 3)
        rows[edge, 3:6] = [.6, -.8, 0]
        flat = geometry_deck.flatten(geometry_deck.generate(rows, _MESH))
        up = (flat[..., 4] < -.3).all(axis=1)
        at = up[:, None] & (abs(flat[..., 0] - 3) < 1e-6)
        self.assertLess(abs(flat[at][:, 3:6] - [.6, -.8, 0]).max(), .005)

    def test_fade_stays_watertight(self):
        # The shader moves each vertex by its own distance to the camera.
        shared = {}
        for point in self.result.reshape(-1, 9):
            alpha = point[6] // (1 << 24)
            self.assertEqual(shared.setdefault(tuple(point[:3]), alpha),
                             alpha)

    def test_only_gaps_along_a_wall_are_short(self):
        # The gaps meet at z 4. At z 8 half a gap runs into a plank.
        points = self.result.reshape(-1, 9)
        alpha = points[:, 6] // (1 << 24)
        self.assertGreater((alpha < 128).sum(), 0)
        self.assertLess(abs(points[alpha < 128][:, 2] - 8).max(), .05)
        joint = abs(points[:, 2] - 8) < 1e-6
        self.assertFalse((joint & (alpha > 128)).any())

    def test_faces_keep_their_side(self):
        a, b, c = np.moveaxis(self.result[..., :3], 1, 0)
        out = -np.cross(b - a, c - a)
        source = self.source[0]
        sign = np.sign(-np.cross(source[1, :3] - source[0, :3],
                                 source[2, :3] - source[0, :3])[1])
        level = abs(out[:, 1]) > .5 * np.linalg.norm(out, axis=1)
        self.assertTrue(np.all(np.sign(out[level, 1]) == sign))

    def test_rim_out_of_step_stays_whole(self):
        rows = _deck()
        rim = (abs(rows[..., 0] - 3) < 1e-6).all(axis=1)
        first = np.flatnonzero(rim)[:2]
        rows[first, :, 8] = np.where(rows[first, :, 8] < .2, .1, .4)
        result = geometry_deck.generate(rows, _MESH)
        self.assertEqual({(a[2], b[2]) for a, b in _leaks(result)},
                         {(0, 0), (12, 12)})
        side = result[(abs(result[..., 0] - 3) < 1e-6).all(axis=1) &
                      (result[..., 2] < 4.001).all(axis=1)]
        rim_top = side[abs(side[..., 1] - _TOP) < 1e-6]
        self.assertAlmostEqual(np.ptp(rim_top[:, 2]), 4)

    def test_decline(self):
        for rows, mesh in ((self.source, 0), (self.source[:-1], _MESH)):
            self.assertIsNone(geometry_deck.generate(rows, mesh))
        for column, value in ((0, np.nan), (1, -5.1), (6, 1), (7, .8),
                              (8, .7)):
            rows = self.source.copy()
            rows[3, 1, column] = value
            self.assertIsNone(geometry_deck.generate(rows, _MESH))


if __name__ == '__main__':
    unittest.main()
