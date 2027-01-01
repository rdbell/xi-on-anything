"""Check Lower Jeuno's banner anchors and clearance around the artwork."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_banners  # pylint: disable=wrong-import-position


def _source():
    items = [dict(name='hata', index=603, pos=(0., 0., 0.), rot=(0., 0., 0.),
                  scale=(1., 1., 1.)), dict(name='k_shop')]
    subs = [dict(mesh_hash=0xbff80e96fa84fb00, flags=0,
                 tex_key=('model', 'stone01')),
            dict(mesh_hash=0xd0ff8e107ba095c0, flags=0,
                 tex_key=('model', 'door'))]
    textures = {('model', 'door'): (0x85b8dbbec5a66f58, 128, 256, b''),
                ('model', 'stone01'): (0x881ff7957ae6fb8c, 256, 256, b'')}
    return items, {'hata': dict(subs=subs)}, textures


class BannersTest(unittest.TestCase):
    """Use the surveyed local silhouette without loading a game install."""

    def test_fork_and_side_clearance(self):
        trim, bronze = jeuno_banners.banners(*_source())
        self.assertLess(trim['metallic'], bronze['metallic'])
        self.assertGreater(trim['roughness'], bronze['roughness'])
        points = np.array([v[0] for v in trim['verts']])
        self.assertGreater(points[:, 1].max(), 3.13)
        self.assertLess(points[:, 1].max(), 3.25)
        self.assertLess(abs(points[:, 0]).max(), .13)
        # Each face must follow one side or one slope of the fork.
        faces = points[np.array(trim['tris'])]
        y, z = faces[:, :, 1], faces[:, :, 2]
        near = np.all(abs(z + .9961) < .068, axis=1)
        far = np.all(abs(z + 2.328) < .068, axis=1)
        slope = 2.513 + abs(z + 1.6621) * .6196 / .666
        fork = np.all(abs(y - slope) < .093, axis=1)
        self.assertTrue((near | far | fork).all())
        self.assertTrue(near.any() and far.any() and fork.any())
        metal = np.array([v[0] for v in bronze['verts']])
        z = metal[np.array(bronze['tris']), 2]
        self.assertTrue(((z.min(1) > -1.04) | (z.max(1) < -2.29)).all())

    def test_placement_and_winding(self):
        objects, models, textures = _source()
        objects.append(dict(name='hata', index=606, pos=(-41., -3., -77.),
                            rot=(0., math.pi / 2, 0.), scale=(-1., 1., 1.)))
        for part in jeuno_banners.banners(objects, models, textures):
            points, normals, _, uv = map(np.array, zip(*part['verts']))
            local, placed = np.split(points, 2)
            np.testing.assert_allclose(placed, local[:, [2, 1, 0]] +
                                       [-41., -3., -77.])
            self.assertTrue(((uv >= 0.) & (uv <= 1.)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(part['tris'])
            s, t = np.diff(uv.astype('f')[faces], axis=1).transpose(1, 0, 2)
            area = s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]
            self.assertGreater(abs(area).min(), 1e-7)
            a, b, c = points.astype('f')[faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            dots = np.einsum('ij,ikj->ik', cross, normals[faces])
            self.assertLess(dots.max(), -1e-6)

    def test_skip_distant_outlines(self):
        objects, models, textures = _source()
        single = jeuno_banners.banners(objects, models, textures)
        items = [dict(objects[0], index=i) for i in range(601, 607)]
        parts = jeuno_banners.banners(items, models, textures)
        for first, group in zip(single, parts):
            self.assertEqual(3 * len(first['tris']), len(group['tris']))
        with self.assertRaisesRegex(ValueError, 'No Lower Jeuno'):
            jeuno_banners.banners(items[:2] + items[3:4], models, textures)

    def test_unmatched_sources(self):
        objects, models, textures = _source()
        with self.assertRaisesRegex(ValueError, 'No Lower Jeuno'):
            jeuno_banners.banners(objects[1:], models, textures)
        for index in range(2):
            for change in (dict(mesh_hash=0), dict(flags=1),
                           dict(tex_key=('model', 'mark_01'))):
                objects, models, textures = _source()
                models['hata']['subs'][index].update(change)
                with self.assertRaisesRegex(ValueError, 'banner source'):
                    jeuno_banners.banners(objects, models, textures)
        objects, models, textures = _source()
        textures['model', 'door'] = (0, 128, 256, b'')
        with self.assertRaisesRegex(ValueError, 'banner source'):
            jeuno_banners.banners(objects, models, textures)
        models['hata']['subs'].pop()
        with self.assertRaisesRegex(ValueError, 'banner mesh count'):
            jeuno_banners.banners(objects, models, textures)


if __name__ == '__main__':
    unittest.main()
