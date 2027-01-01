"""Check the placement and scale of Ru'Lude foliage sprays."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_topiary as shrubs  # pylint: disable=wrong-import-position


def _source():
    """Stand one clipped face in front of a shorter inner shell."""
    models = {}
    key = ('model', 'ju_w05c')
    texture = (0xdabd017d6f7913db, 256, 256, bytes([97, 112, 66, 119]) * 65536)
    for name, digest in [('_ju_w05_h', 0xf44673d33f3bdcfd),
                         ('_ju_w05b_h', 0x15d7b91a81ceb266),
                         ('_ju_w05c_h', 0x6919d534715504df),
                         ('_ju_w05d_h', 0x6b0b498137273e55)]:
        points = [(-.5, -.553, .25), (.5, -.553, .25), (.5, -.052, .25),
                  (-.5, -.457, .2), (.5, -.457, .2), (.5, 0, .2)]
        verts = [(p, (0, 0, 1), 0, (0, 0)) for p in points]
        sub = dict(tex_key=key, flags=0x2000, mesh_hash=digest,
                   verts=verts, tris=[(0, 1, 2), (3, 4, 5)])
        models[name] = dict(subs=[sub])
    for name, count in (('_ju_w06_h', 422), ('_ju_w07_h', 243)):
        bark = ((.4, -2., .3), (0, 0, 1), 0, (.25, .25))
        sub = dict(tex_key=key, flags=0x2000, mesh_hash=0, stride=48,
                   verts=[bark] * count)
        models[name] = dict(subs=[sub])
    return models, {key: texture}


def _item(name, seed=4):
    return dict(name=name, index=seed, pos=(0., 0., 0.),
                rot=(0., 0., 0.), scale=(1., 1., 1.))


def _points(part):
    return np.array([p for p, _, _, _ in part['verts']])


class TopiaryTest(unittest.TestCase):
    """Check both hedge shells and exclude moving trees."""

    def test_hedge_anchors_and_tips(self):
        for name in ('_ju_w05_h', '_ju_w05b_h', '_ju_w05c_h', '_ju_w05d_h'):
            part, = shrubs.topiary([_item(name)], *_source())
            points = _points(part)
            roots = points[::3]
            np.testing.assert_allclose(roots[:, 2], .224)
            self.assertLess(abs(roots[:, 0]).max(), .5)
            self.assertGreater(np.ptp(roots[:, 1]), .18)
            self.assertGreater(points[:, 2].max(), .34)
            self.assertLess(points[:, 2].max(), .4)
            self.assertLess(points[:, 1].min(), -.553)
            self.assertGreater(points[:, 1].min(), -.71)

    def test_culled_trees_leave_no_sprays(self):
        hedge = _item('_ju_w05_h')
        trees = [_item('_ju_w06_h'), _item('_ju_w07_h')]
        plain, = shrubs.topiary([hedge], *_source())
        mixed, = shrubs.topiary([hedge, *trees], *_source())
        np.testing.assert_array_equal(_points(mixed), _points(plain))

    def test_bevels_fill_the_corners_without_moving_straight_sprays(self):
        hedge = _item('_ju_w05b_h')
        models, textures = _source()
        plain, = shrubs.topiary([hedge], models, textures)
        sub = models[hedge['name']]['subs'][0]
        for p in [(.57, -.553, .18), (.53, -.53, .22), (.53, -.27, .22)]:
            sub['verts'].append((p, (0, 0, 1), 0, (0, 0)))
        sub['tris'].insert(0, (1, 6, 8))
        inner, = shrubs.topiary([hedge], models, textures)
        np.testing.assert_array_equal(_points(inner), _points(plain))
        sub['tris'].insert(0, (1, 6, 7))
        filled, = shrubs.topiary([hedge], models, textures)
        cut = len(plain['verts'])
        points = _points(filled)
        np.testing.assert_array_equal(points[:cut], _points(plain))
        roots = np.unique(points[cut::3], axis=0)
        self.assertEqual(len(roots), 5)
        self.assertTrue(((roots[:, 0] > .47) & (roots[:, 0] < .57)).all())
        self.assertTrue(((roots[:, 2] > .15) & (roots[:, 2] < .25)).all())

    def test_mirrored_placement(self):
        hedge = _item('_ju_w05d_h')
        hedge.update(pos=(8., -1., 9.), scale=(-1., 1., 1.),
                     rot=(0., math.pi / 2, 0.))
        part, = shrubs.topiary([hedge, _item('_ju_w031_h')], *_source())
        self.assertTrue(part['double_sided'])
        points, normals, _, uv = map(np.array, zip(*part['verts']))
        self.assertLess(abs(points[:, 0] - 8.).max(), .4)
        self.assertGreater(np.ptp(points[:, 2]), .8)
        self.assertTrue(((uv > 0.) & (uv < 1.)).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        tris = np.array(part['tris'])
        a, b, c = points.astype(np.float32)[tris].transpose(1, 0, 2)
        dot = (np.cross(b - a, c - a) * normals[tris[:, 0]]).sum(1)
        self.assertTrue((dot < -1e-6).all())

    def test_placement_seed_is_stable(self):
        def grow(seed):
            part, = shrubs.topiary([_item('_ju_w05b_h', seed)], *_source())
            return _points(part)

        np.testing.assert_array_equal(grow(25), grow(25))
        self.assertFalse(np.array_equal(grow(25), grow(26)))

    def test_reject_unrelated_or_changed_sources(self):
        objects = [_item('_ju_w05_h')]
        with self.assertRaises(ValueError):
            shrubs.topiary([_item('_ju_w031_h')], *_source())
        with self.assertRaises(ValueError):
            shrubs.topiary(objects, _source()[0], {})
        for name, change in [('_ju_w05_h', dict(mesh_hash=0)),
                             ('_ju_w05b_h', dict(flags=0))]:
            models, textures = _source()
            models[name]['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, name):
                shrubs.topiary(objects, models, textures)


if __name__ == '__main__':
    unittest.main()
