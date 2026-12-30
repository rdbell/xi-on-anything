"""Check the fit of Jeuno's shop frames around their painted openings."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_signs  # pylint: disable=wrong-import-position


def _source(number, name):
    sheet, height = ('kanban', 128) if number == 244 else ('l', 256)
    key = jeuno_signs._SHOPS[number][name]  # pylint: disable=protected-access
    item = dict(name=name, pos=(0., 0., 0.), scale=(1., 1., 1.),
                rot=(0., 0., 0.))
    sub = dict(mesh_hash=key, tex_key=('model', sheet), flags=0)
    pixels = bytes([80, 63, 42, 128]) * 128 * height
    return [item], {name: dict(subs=[sub])}, {
        ('model', sheet): (0, 128, height, pixels)}


class JeunoSignsTest(unittest.TestCase):
    """Exercise both faces of the hanging boards."""

    def test_emblem_clearance(self):
        for number in (244, 246):
            for name, y, z, height, width, span in (
                    ('k_choko', .1495, -1.5, .348, .354, .745),
                    ('k_zakka', .036, -1.4, .351, .351, .828)):
                parts = jeuno_signs.signs(number, *_source(number, name))
                self.assertEqual(len(parts), 2)
                for part in parts:
                    xyz = np.array([p for p, *_ in part['verts']])
                    self.assertLessEqual(abs(xyz[:, 2] - z).max(), span)
                    self.assertAlmostEqual(xyz[:, 0].min(), -xyz[:, 0].max())
                    # Each triangle must lie beyond one side of the opening.
                    faces = xyz[np.array(part['tris'])]
                    dy, dz = faces[:, :, 1] - y, faces[:, :, 2] - z
                    clear = ((dy.min(1) > height) | (dy.max(1) < -height) |
                             (dz.min(1) > width) | (dz.max(1) < -width))
                    self.assertTrue(clear.all(),
                                    (number, name, part['mat_key']))

    def test_mirror_and_scale(self):
        objects, models, textures = _source(246, 'k_choko1')
        objects[0].update(pos=(42., -5., 6.), scale=(-.65, .65, .65),
                          rot=(0., math.pi / 2, 0.))
        objects.extend([dict(name='lamp2'), dict(name='hiyoke')])
        for part in jeuno_signs.signs(246, objects, models, textures):
            xyz, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv >= 0.) & (uv <= 1.)).all())
            self.assertAlmostEqual(xyz[:, 2].mean(), 6.)
            self.assertAlmostEqual(xyz[:, 0].mean(), 42. - 1.5 * .65)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(part['tris'])
            a, b, c = xyz.astype('f')[faces].transpose(1, 0, 2)
            dots = np.sum(np.cross(b - a, c - a) * normals[faces[:, 0]], axis=1)
            self.assertTrue((dots < -1e-6).all())

    def test_unreviewed_draws(self):
        for change in (dict(mesh_hash=0), dict(flags=32768),
                       dict(tex_key=('model', 'sin_1'))):
            objects, models, textures = _source(244, 'k_buki')
            models['k_buki']['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, 'k_buki'):
                jeuno_signs.signs(244, objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'No shop signs'):
            jeuno_signs.signs(246, [dict(name='gaitou01')], {}, {})


if __name__ == '__main__':
    unittest.main()
