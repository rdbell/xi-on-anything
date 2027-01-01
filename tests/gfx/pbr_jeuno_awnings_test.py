"""Check the sail panels, bindings and mirrored Port Jeuno arcades."""

import io
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_awnings as sails  # pylint: disable=wrong-import-position


def _panel(key, sheet):
    """Give the two halves of a sewn panel distinct texture coordinates."""
    a = (-9., -3.159, 1.592)
    b = (-9., -1.751, 2.299)
    c = (-8., -1.951, 2.174)
    d = (-8., -3.06, 1.596)
    points = [a, b, c, a, c, d]
    uv = [(.25, .28), (.25, .5), (.125, .5), (.5, .28), (.375, .5),
          (.375, .28)]
    verts = [(p, (0., -1., 0.), 0, tex) for p, tex in zip(points, uv)]
    return dict(mesh_hash=key, tex_key=('model', sheet), flags=0x2000,
                verts=verts, tris=[(0, 1, 2), (3, 4, 5)])


def _source():
    subs = [_panel(0x94ba0a9ca38d399b, 'c'), _panel(0x49760fb957123aff, 'i'),
            _panel(0x45c29e135bcb123b, 'e'), _panel(0x518974989b89db29, 's')]
    items = [dict(name='tento', pos=(-42., -.1, 8.), scale=(1., 1., 1.),
                  rot=(0., 0., 0.)),
             dict(name='tento', pos=(-32., -.1, -8.), scale=(-1., 1., 1.),
                  rot=(0., 0., 0.)),
             dict(name='sign', pos=(88., 77., 66.))]
    raw = bytes(range(256)) * 1024
    textures = {('model', n): (0, 256, 256, raw) for n in ('c', 'i')}
    return items, {'tento': dict(subs=subs)}, textures


class AwningsTest(unittest.TestCase):
    """Use the actual fabric and bracket builders with small source strips."""

    def test_no_crack_at_uv_join(self):
        part = sails.cloth(_panel(0, 'i'))
        points, normals, colors, uv = map(np.array, zip(*part.verts))
        self.assertEqual(len(part.tris), 72)
        self.assertGreater(np.ptp(colors[:, 0]), .1)
        self.assertEqual(np.count_nonzero(uv[:, 0] <= .25), 28)
        self.assertEqual(np.count_nonzero(uv[:, 0] >= .375), 28)
        shared = 0
        for p in np.unique(points, axis=0):
            match = np.flatnonzero(np.all(points == p, axis=1))
            if len(match) == 2:
                i, j = match
                self.assertAlmostEqual(abs(uv[i, 0] - uv[j, 0]), .25)
                np.testing.assert_allclose(normals[i], normals[j])
                np.testing.assert_array_equal(colors[i], colors[j])
                shared += 1
        self.assertEqual(shared, 7)

    def test_two_mirrored_fits(self):
        parts = sails.awnings(*_source())
        self.assertEqual(len(parts), 3)
        for part in parts:
            self.assertTrue(part['double_sided'])
            points, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            left, right = np.split(points, 2)
            np.testing.assert_allclose(left[:, 0] + right[:, 0], -74.)
            np.testing.assert_allclose(left[:, 1:], right[:, 1:] + [0., 16.])
            faces = np.array(part['tris'])
            a, b, c = uv[faces].transpose(1, 0, 2)
            area = np.linalg.det(np.stack((b - a, c - a), axis=1))
            self.assertGreater(abs(area).min(), 1e-8)
            a, b, c = points.astype('f')[faces].transpose(1, 0, 2)
            dot = (np.cross(b - a, c - a) * normals[faces[:, 0]]).sum(1)
            self.assertLess(dot.max(), -1e-6)
        for part in parts[:2]:
            with Image.open(io.BytesIO(part['albedo_png'])) as image:
                source = np.tile(np.arange(256), 1024)
                source = source.reshape(256, 256, 4)[:, :, :3]
                np.testing.assert_array_equal(image.convert('RGB'), source)

    def test_bindings_stay_inside_anchors(self):
        points = np.array([p for p, _, _, _ in sails.fittings().verts])
        self.assertLess(abs(points[:, 2]).max(), 2.63)
        self.assertGreater(points[:, 0].min(), -12.57)
        self.assertLess(points[:, 0].max(), 13.05)
        self.assertLess(points[:, 1].max(), -.11)
        self.assertGreater(points[:, 1].min(), -4.15)

    def test_four_scallops_share_one_strip_of_cloth(self):
        points, _, _, uv = map(np.array, zip(*sails.fittings().verts))
        x, y, z = points.T
        # The first bay between the end rib and the next spar has no post.
        bay = (x > -8.94) & (x < -5.06) & (z > 0)
        edge = bay & (uv[:, 1] == uv[bay, 1].max())
        order = x[edge].argsort()
        hem = y[edge][order]
        u = uv[edge, 0][order]
        self.assertTrue((np.diff(u) > 0).all())
        self.assertGreater(np.ptp(u), .9)
        self.assertGreater(z[edge].min(), 2.37)
        self.assertLess(hem.max(), -1.49)
        drops = (hem[1:-1] > hem[:-2]) & (hem[1:-1] > hem[2:])
        self.assertEqual(np.count_nonzero(drops), 4)

    def test_two_gold_lines_on_blue_cloth(self):
        binding = sails.awnings(*_source())[-1]
        with Image.open(io.BytesIO(binding['albedo_png'])) as image:
            # The third swatch holds the hem. Skip the cord at its top.
            rows = np.array(image).mean(axis=1)
            blue = rows[image.height // 2:3 * image.height // 4]
            trim = blue[len(blue) // 8:]
        gold = trim[:, 0] > trim[:, 2] + 25
        self.assertGreater(trim[0, 2], trim[0, 0])
        self.assertEqual(np.count_nonzero(~gold[:-1] & gold[1:]), 2)

    def test_brace_arms_meet_at_the_post(self):
        points = np.array([p for p, _, _, _ in sails.fittings().verts])
        for x in (-3., 5.):
            for z in (-2.3, 2.3):
                joint = abs(points - [x, -1.23, z]).max(axis=1) < .05
                self.assertTrue(joint.any())
                np.testing.assert_allclose(points[joint, 0], x)

    def test_refuse_unmatched_frames(self):
        objects, models, textures = _source()
        with self.assertRaisesRegex(ValueError, 'No Port'):
            sails.awnings([], models, textures)
        with self.assertRaisesRegex(ValueError, 'canvas'):
            sails.awnings(objects, models, {})
        for change in [dict(flags=0), dict(mesh_hash=0),
                       dict(tex_key=('model', 'other'))]:
            objects, models, textures = _source()
            models['tento']['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, 'arcade mesh'):
                sails.awnings(objects, models, textures)


if __name__ == '__main__':
    unittest.main()
