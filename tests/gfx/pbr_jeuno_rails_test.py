"""Check Upper Jeuno's rope sockets, stair rails and parapet fittings."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_rails as rails  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _source(*names):
    models = {}
    for name, survey in rails._SURVEY.items():
        models[name] = dict(subs=[dict(tex_key=('model', sheet), mesh_hash=key,
                                      flags=0) for sheet, key in survey])
    objects = [dict(name=name, pos=(0., 0., 0.), rot=(0., 0., 0.),
                    scale=(1., 1., 1.)) for name in names]
    stone = (0, 32, 64, bytes([107, 104, 91, 255]) * 32 * 64)
    return objects, models, {('model', 'stone_bl'): stone}


def _positions(part):
    return np.array([v[0] for v in part['verts']])


class JeunoRailsTest(unittest.TestCase):
    """Check the packed vertices against the original anchor positions."""

    def test_rope_stays_clear_between_sockets(self):
        source = _source('saku')
        source[0].extend(dict(name=n) for n in ('lamp', 'gete02', 'kn_zak'))
        stone, iron, brass = rails.rails(*source)
        for part in (stone, iron, brass):
            x, y, z = _positions(part).T
            self.assertTrue(((x < -1.29) | (x > 1.49)).all())
            self.assertLess(np.abs(z).max(), .21)
            self.assertGreater(y.min(), -1.65)
            self.assertLess(y.max(), 0.)
        for anchor, sign in [(-1.4593, 1), (1.6589, -1)]:
            pos = _positions(brass)
            ferrule = pos[(abs(pos[:, 0] - anchor) < .2) &
                          (abs(pos[:, 2]) < .09)]
            x, y, z = ferrule.mean(0)
            self.assertAlmostEqual(y, -1.27 + sign * .52 * (x - anchor), 2)
            self.assertAlmostEqual(z, -.0015)
            self.assertGreater(sign * (x - anchor), .09)

    def test_handrails_follow_stair_pitch(self):
        source = _source('way08', 'way13')
        stone, iron, _ = rails.rails(*source)
        points = _positions(iron)
        for center in (-9.25, -4.75):
            side = points[abs(points[:, 0] - center) < .25]
            _, y, z = side.T
            self.assertLess(z.min(), -22.7)
            self.assertGreater(z.max(), -7.5)
            # In way08 the coping drops two units every four along -Z.
            depth = y + .5 * (z + 7.5)
            self.assertGreater(depth.min(), -.31)
            self.assertLess(depth.max(), .16)
            for station in [-7.73, -11., -15., -19., -22.41]:
                foot = depth[abs(z - station) < .16]
                self.assertGreater(foot.max(), .05)
                self.assertLess(foot.min(), -.2)
            coping = _positions(stone)
            _, y, z = coping[abs(coping[:, 0] - center) < .3].T
            self.assertLess(z.min(), -22.7)
            self.assertGreater(z.max(), -7.5)
            self.assertLess(np.abs(y + .5 * (z + 7.5)).max(), .08)

    def test_mirrored_placements_and_clockwise_faces(self):
        objects, models, textures = _source(*rails._SURVEY)
        local = rails.rails(objects, models, textures)
        for item in objects:
            item.update(pos=(18., -1., 137.), rot=(0., math.pi / 2, 0.),
                        scale=(.93, .95, -1.))
        placed = rails.rails(objects, models, textures)
        for original, part in zip(local, placed):
            pos, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            x, y, z = _positions(original).T
            expected = np.column_stack((18 - z, .95 * y - 1, 137 - .93 * x))
            np.testing.assert_allclose(pos, expected, atol=1e-8)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(part['tris'])
            a, b, c = pos.astype('f')[faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            dots = np.einsum('ij,ikj->ik', cross, normals[faces])
            self.assertTrue((dots < -1e-6).all())

    def test_unreviewed_models(self):
        for name in rails._SURVEY:
            for change in (dict(flags=1), dict(mesh_hash=0),
                           dict(tex_key=('model', 'lamp'))):
                source = _source('saku')
                source[1][name]['subs'][0].update(change)
                with self.assertRaisesRegex(ValueError, name):
                    rails.rails(*source)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            rails.rails(*_source('lamp'))


if __name__ == '__main__':
    unittest.main()
