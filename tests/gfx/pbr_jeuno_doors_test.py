"""Check Jeuno's door swings, stair profiles and placement transforms."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_doors  # pylint: disable=wrong-import-position

_SURVEY = {
    244: {
        'h_syoku0': ('stairs', 0x43351a3cd3c8a46c),
        'h_minka0': ('stairs', 0x7309ceb488623001),
        'h_shop0': ('stairs', 0x5d2351577f873ce2),
        'h_kusuri0': ('stairs', 0xbedd2ee507a3da8a),
    },
    245: {
        'iriguti': ('stone02', 0x9ccbe2d340fe184d),
        'syoukou': ('kaidan', 0x7f9d56c0c08058e8),
        'block03': ('door', 0x28c98d1084182739),
    },
}


def _fixture(number, name=None):
    objects, models = [], {}
    for key, (sheet, digest) in _SURVEY[number].items():
        sub = dict(tex_key=('model', sheet), mesh_hash=digest, flags=0)
        models[key] = dict(subs=[sub])
        if name is None or name == key:
            objects.append(dict(name=key, pos=(0., 0., 0.), rot=(0., 0., 0.),
                                scale=(1., 1., 1.)))
    if number == 244:
        source = ('doors', 0x82a2cf9ff4be9740, 256, 128)
    else:
        source = ('door', 0x85b8dbbec5a66f58, 128, 256)
    sheet, digest, w, h = source
    pixels = bytes([84, 67, 51, 112]) * w * h
    return objects, models, {('model', sheet): (digest, w, h, pixels)}


def _triangles(number, name):
    parts = jeuno_doors.doors(number, *_fixture(number, name))
    return np.concatenate([np.array([v[0] for v in part['verts']])[
        np.array(part['tris'])] for part in parts])


class JeunoDoorsTest(unittest.TestCase):
    """Exercise the local openings before the exporter converts coordinates."""

    def test_upper_clearance_and_step_heights(self):
        for name, x0, y0, z0, axis, start, count, rise in (
                ('h_syoku0', 0., -1., -6.4, -1, 3.097, 4, .25),
                ('h_minka0', 0., -1., -6.5, -1, 2., 4, .25),
                ('h_shop0', -10.2, -.5, 0., -2, 1.5, 3, 1 / 6),
                ('h_kusuri0', 8., -.5, 0., 2, 2., 2, .25)):
            with self.subTest(name=name):
                faces = _triangles(244, name) - [x0, y0, z0]
                x, y, z = faces.transpose(2, 0, 1)
                if abs(axis) == 2:
                    x, z = z, x
                z = np.sign(axis) * z
                outside = (x.max(1) < -1.3) | (x.min(1) > 1.3)
                self.assertTrue((outside | (z.min(1) > 1.24) |
                                 (y.max(1) < -3.1)).all())
                landing = ~outside & (z.max(1) < start - .5)
                self.assertFalse((landing & (y.max(1) > -.1)).any())
                for i in range(count):
                    nose = start + .5 * i
                    top = (z > nose) & (z < nose + .04)
                    self.assertTrue(top.any())
                    self.assertAlmostEqual(y[top].min(), rise * i, delta=.015)

    def test_lower_swing_and_decoration(self):
        x, y, _ = _triangles(245, 'syoukou').transpose(2, 0, 1)
        for center in (-8., 8.):
            outside = (x.max(1) < center - 1.57) | (x.min(1) > center + 1.57)
            self.assertTrue((outside | (y.min(1) > -1.) |
                             (y.max(1) < -4.)).all())
        self.assertLess(y.min(), -4.6)
        x, y, _ = _triangles(245, 'block03').transpose(2, 0, 1)
        self.assertGreater(y.min(), -3.2)
        panel = (y.min(1) < -.2) & (y.max(1) > -2.95)
        self.assertGreater(abs(x[panel] - 31.995).min(), 1.)

    def test_shop_posts_and_lintel_use_broad_grain(self):
        wood = jeuno_doors.doors(245, *_fixture(245, 'block03'))[0]
        _, normals, _, uv = map(np.array, zip(*wood['verts']))
        faces = np.asarray(wood['tris'])
        fronts = faces[normals[faces[:, 0], 2] < -.99]
        self.assertEqual(len(fronts), 6)
        width, length = np.ptp(uv[fronts], axis=1).T
        np.testing.assert_allclose(width, .16)
        np.testing.assert_allclose(length, .96)

    def test_recess_keeps_circular_paving_clear(self):
        objects, models, textures = _fixture(245)

        def counts(group):
            parts = jeuno_doors.doors(245, group, models, textures)
            return [len(p['tris']) for p in parts]

        plain = [o for o in objects if o['name'] != 'iriguti']
        self.assertEqual(counts(objects), counts(plain))

    def test_winding_and_uvs_after_reflection(self):
        for number in _SURVEY:
            objects, models, textures = _fixture(number)
            for obj in objects:
                obj.update(pos=(42., -.2, 79.), rot=(math.pi, 5.236, math.pi),
                           scale=(-1., 1., .85))
            objects.append(dict(name='door01'))
            parts = jeuno_doors.doors(number, objects, models, textures)
            self.assertEqual(len(parts), 3)
            for part in parts:
                xyz, normals, color, uv = map(np.array, zip(*part['verts']))
                self.assertTrue(((color >= 0) & (color <= 1)).all())
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
                indices = np.asarray(part['tris'])
                a, b, c = xyz.astype('f')[indices].transpose(1, 0, 2)
                cross = np.cross(b - a, c - a)
                dots = (cross * normals[indices[:, 0]]).sum(axis=1)
                self.assertTrue((dots < -1e-6).all())
                a, b, c = uv.astype('f')[indices].transpose(1, 0, 2)
                du, dv = (b - a).T
                eu, ev = (c - a).T
                self.assertTrue((abs(du * ev - dv * eu) > 1e-8).all())

    def test_missing_or_mismatched_sources(self):
        for change in (dict(flags=4096), dict(mesh_hash=0),
                       dict(tex_key=('model', 'doors'))):
            objects, models, textures = _fixture(244)
            models['h_syoku0']['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, 'h_syoku0'):
                jeuno_doors.doors(244, objects, models, textures)
        objects, models, textures = _fixture(245)
        with self.assertRaisesRegex(ValueError, 'texture'):
            jeuno_doors.doors(245, objects, models, {})
        with self.assertRaisesRegex(ValueError, 'placements'):
            jeuno_doors.doors(245, [dict(name='door02')], models, textures)


if __name__ == '__main__':
    unittest.main()
