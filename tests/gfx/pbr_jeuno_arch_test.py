"""Check Jeuno's arch clearances, source bindings and placement transforms."""

import io
import math
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_arch  # pylint: disable=wrong-import-position

_BINDINGS = {
    244: {
        'h_syoku': 0xbdf0f34574c75155,
        'h_syoku0': 0x322e51f33f621096,
        'h_minka0': 0x683581764239ac09,
        'h_shop': 0xbf4378c9e09b5746,
        'gete_a2': 0x7a273e68bce2f6ad,
    },
    245: {
        'hasira01': 0x3074941772276d42,
        'hasira00': 0xa788a551c08b859b,
        'gete01': 0x5cf7e8c2792dda28,
    },
    246: {'wall02': 0x95bfa354d1eed8c5},
}


def _models(number):
    return {name: dict(subs=[dict(mesh_hash=key)])
            for name, key in _BINDINGS[number].items()}


def _item(name):
    return dict(name=name, pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1))


def _points(number, name):
    part, = jeuno_arch.architecture(number, [_item(name)], _models(number))
    return np.array([v[0] for v in part['verts']])


def _edge_lengths(points):
    edges = points - np.roll(points, 1, axis=1)
    return np.linalg.norm(edges, axis=2)


class JeunoArchTest(unittest.TestCase):
    """Use the surveyed opening sizes in the local frame of each facade."""

    def test_inn_window_and_door_clearances(self):
        part, = jeuno_arch.architecture(244, [_item('h_syoku')], _models(244))
        xyz = np.array([v[0] for v in part['verts']])
        faces = xyz[np.array(part['tris'])]
        jambs = faces[(faces[:, :, 2].max(1) < -7) &
                      (faces[:, :, 1].max(1) > -4.2) &
                      (faces[:, :, 1].min(1) < -2.4)]
        offset = jambs[:, :, 0] + 5.252
        self.assertTrue(((offset.min(1) > .49) | (offset.max(1) < -.49)).all())
        for sign in (-1, 1):
            side = jambs[(sign * offset).min(1) > .49]
            self.assertGreater(np.ptp(side[:, :, 1]), 1.8)
            self.assertLess(np.ptp(side[:, :, 1], axis=1).max(), .65)
        self.assertLess(xyz[:, 2].min(), -7.35)
        for name in ('h_syoku0', 'h_minka0'):
            x, y, _ = _points(244, name).T
            self.assertGreater(abs(x[y > -4.1]).min(), 1.2)

    def test_gate_preserves_emblem_and_walkway(self):
        x, y, z = _points(245, 'gete01').T
        crown = (y < -9.8) & (y > -10.75)
        self.assertTrue(crown.any())
        self.assertGreater(abs(z[crown]).min(), .4)
        self.assertGreater(abs(z[y > -6.2]).min(), 3.8)
        self.assertGreater(x.max(), 2.)
        self.assertLess(x.min(), -2.)

    def test_port_arch_pairs(self):
        x, y, z = _points(246, 'wall02').T
        jambs = abs(x[y > -8.])
        self.assertGreater(jambs.max(), 12.)
        self.assertLess(jambs.min(), 4.)
        self.assertGreater(abs(jambs - 8.).min(), 3.75)
        self.assertLess(z.min(), 0.)
        self.assertGreater(z.max(), 0.)

    def test_uv_area_on_sides_and_ends(self):
        for number, bindings in _BINDINGS.items():
            for name in bindings:
                with self.subTest(zone=number, model=name):
                    part, = jeuno_arch.architecture(
                        number, [_item(name)], _models(number))
                    xyz, _, _, uv = map(np.array, zip(*part['verts']))
                    triangles = np.array(part['tris'])
                    tex = uv.astype(np.float32)[triangles]
                    a, b, c = tex.transpose(1, 0, 2)
                    du, dv = (b - a).T
                    eu, ev = (c - a).T
                    self.assertGreater(abs(du * ev - dv * eu).min(), 1e-8)

                    size = _edge_lengths(xyz[triangles])
                    density = _edge_lengths(tex) / size
                    self.assertGreater(density.min(), .5)
                    self.assertLess(density.max(), 1.)

    def test_limestone_maps(self):
        part, = jeuno_arch.architecture(246, [_item('wall02')], _models(246))

        def pixels(key):
            with Image.open(io.BytesIO(part[key])) as image:
                return np.array(image.convert('RGB'), dtype=float)

        color = pixels('albedo_png')
        normal = pixels('normal_png')
        orm = pixels('orm_png')
        self.assertEqual(color.shape, normal.shape)
        self.assertEqual(color.shape, orm.shape)
        self.assertGreater(np.ptp(color[:, :, 0] - color[:, :, 2]), 10)
        self.assertGreater(normal[:, :, :2].std(), 2)
        self.assertGreater(normal[:, :, 2].min(), 200)
        self.assertGreater(orm[:, :, 1].min(), 150)
        self.assertFalse(orm[:, :, 2].any())

    def test_arcade_returns_and_round_shafts(self):
        part, = jeuno_arch.architecture(
            245, [_item('hasira00')], _models(245))
        xyz, normals, _, _ = map(np.array, zip(*part['verts']))
        x, y, z = xyz.T
        for sign in (-1, 1):
            ends = z[(sign * x > .95) & (y > -.5)]
            self.assertLess(ends.min(), -.8)
            self.assertGreater(ends.max(), .65)
            body = (x * sign > .7) & (y < -1) & (y > -3) & (z < -.7)
            radial = xyz[body] - [.8 * sign, 0, -.7]
            radial[:, 1] = 0
            radial /= np.linalg.norm(radial, axis=1, keepdims=True)
            straight = abs(normals[body, 1]) < .01
            self.assertGreater(straight.sum(), 10)
            np.testing.assert_allclose(normals[body][straight],
                                       radial[straight], atol=1e-6)

    def test_mirrored_placement_and_winding(self):
        for number, bindings in _BINDINGS.items():
            objects = [_item(name) for name in bindings]
            for obj in objects:
                obj.update(scale=(-1, 1, .85), rot=(0, math.pi / 2, 0),
                           pos=(35, 0, -76))
            part, = jeuno_arch.architecture(number, objects, _models(number))
            xyz, normals, color, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((color >= 0) & (color <= 1)).all())
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            self.assertLess(abs(xyz[:, 0] - 35).max(), 10)
            self.assertLess(abs(xyz[:, 2] + 76).max(), 14)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            indices = np.array(part['tris'])
            a, b, c = xyz.astype(np.float32)[indices].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            dot = (cross * normals[indices[:, 0]]).sum(axis=1)
            self.assertTrue((dot < -1e-6).all())

    def test_reject_mismatched_source_and_missing_placements(self):
        models = _models(246)
        with self.assertRaisesRegex(ValueError, 'placements'):
            jeuno_arch.architecture(246, [_item('saku3')], models)
        models['wall02']['subs'][0]['mesh_hash'] = 0
        with self.assertRaisesRegex(ValueError, 'wall02'):
            jeuno_arch.architecture(246, [_item('wall02')], models)


if __name__ == '__main__':
    unittest.main()
