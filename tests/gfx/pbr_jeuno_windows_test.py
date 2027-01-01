"""Check Jeuno's sash placement and the clearance around luminous panes."""

import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_windows  # pylint: disable=wrong-import-position


def _item(name):
    return dict(name=name, pos=(0., 0., 0.), rot=(0., 0., 0.), scale=(1, 1, 1))


def _district(name, key, tips):
    """Keep the crown vertices and texture coordinates used for placement."""
    lower = name == 'syoukou'
    number = 245 if lower else 244
    sheet = ('model', 'stone01' if lower else 'komono_1')
    texture = 0x881ff7957ae6fb8c if lower else 0x45a5bd990ff636bf
    uv = (115 / 256, 33 / 256) if lower else (144 / 256, 1 / 256)
    verts = [(point, normal, 0, uv) for point, normal in tips]
    sub = dict(mesh_hash=key, tex_key=sheet, flags=0, verts=verts)
    models = {name: dict(subs=[sub])}
    pixels = bytes((92, 80, 68, 0)) * 256 * 256
    textures = {sheet: (texture, 256, 256, pixels)}
    return number, [_item(name)], models, textures


def _porch():
    tip = (5.2517, -4.5879, -7.1), (0., -.23, -.92)
    return _district('h_syoku0', 0x322e51f33f621096, [tip])


def _lower():
    front = [((x - .002, -4.298, 8.499), (0., .73, .69))
             for x in (-4., -2., 0., 2., 4.)]
    sides = [((11.5 * sign - .001, -4.298, z), (.69 * sign, .73, 0.))
             for sign in (-1, 1) for z in (-7., 5.)]
    return _district('syoukou', 0xcb50e4127743e442, front + sides)


def _positions(part):
    return np.array([vertex[0] for vertex in part['verts']])


class JeunoWindowsTest(unittest.TestCase):
    """Check the original window layouts on street and side walls."""

    def test_glass_covers_painted_arch_inside_sash(self):
        wood, glass = jeuno_windows.windows(*_porch())
        x, y, z = (_positions(wood) - [5.2517, -4.5879, -7.1]).T
        self.assertLess(abs(x).max(), .5)
        self.assertGreater(y.min(), 0.)
        self.assertLess(y.max(), 2.288)
        self.assertGreater(y.max(), 2.2)
        self.assertGreater(z.max(), -.1)
        self.assertLess(z.min(), -.17)
        pane = _positions(glass) - [5.2517, -4.5879, -7.1]
        self.assertTrue((pane[:, 2] < -.1).all())
        self.assertGreater(pane[:, 2].min(), z.min())
        self.assertLess(glass['roughness'], wood['roughness'])
        # The old painted arc sits below the head of the timber sash.
        crown = pane[pane[:, 1] < .13]
        self.assertLess(crown[:, 0].min(), -.14)
        self.assertGreater(crown[:, 0].max(), .14)

    def test_shop_glass_stays_behind_light_and_below_dormers(self):
        tips = [((x, -4.5879, sign * 6.5), (0., -.28, sign * .91))
                for sign in (-1, 1) for x in (-7.5, 0., 7.5)]
        tips += [((10.9, -4.5879, z), (.92, -.23, 0.))
                 for z in (-4.8044, 4.8044)]
        tips.append(((0., -9., -6.), (0., -.4, -.58)))
        source = _district('h_shop', 0xbf4378c9e09b5746, tips)
        source[1].extend(map(_item, ['shoplt', 'door_shp', 'lamp']))
        wood, glass = jeuno_windows.windows(*source)
        self.assertGreater(_positions(wood)[:, 1].min(), -4.59)
        x, _, z = _positions(glass).T
        self.assertTrue(((x > 11.) | (abs(z) > 6.6)).all())
        self.assertLess(x.max(), 11.00459)
        self.assertLess(z.max(), 6.60367)
        self.assertGreater(z.min(), -6.60517)
        for point, normal in tips[:-1]:
            if normal[0]:
                visible = (x > 11.) & (abs(z - point[2]) < .45)
            else:
                visible = (z * point[2] > 0) & (abs(x - point[0]) < .45)
            self.assertTrue(visible.any())

    def test_lower_normals_stay_horizontal_on_all_three_walls(self):
        source = _lower()
        source[1].extend(map(_item, ['iriguti', 'mado', 'door01']))
        _, glass = jeuno_windows.windows(*source)
        points, normals, _, _ = map(np.array, zip(*glass['verts']))
        np.testing.assert_allclose(normals[:, 1], 0., atol=1e-6)
        for axis, sign, count in ((0, -1, 2), (0, 1, 2), (2, 1, 5)):
            mask = normals[:, axis] * sign > .99
            self.assertEqual(mask.sum(), count * len(points) // 9)
            expected = 8.499 if axis == 2 else 11.5 * sign - .001
            gap = (points[mask, axis] - expected) * sign
            self.assertGreater(gap.min(), .001)
            self.assertLess(gap.max(), .01)
        self.assertGreater(points[:, 1].min(), -4.298)
        self.assertLess(points[:, 1].max(), -3.)

    def test_mirror_transform_winding_and_texture_area(self):
        for source in (_porch(), _lower()):
            source[1][0].update(pos=(72., 1., -98.), scale=(-1., 1., .8),
                                rot=(0., math.pi / 2, 0.))
            for part in jeuno_windows.windows(*source):
                xyz, normals, colors, uv = map(np.array, zip(*part['verts']))
                if source[0] == 244:
                    self.assertLess(abs(xyz[:, 0] - 66.24).max(), .1)
                    self.assertLess(abs(xyz[:, 2] + 92.7483).max(), .5)
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                self.assertTrue(((colors >= 0) & (colors <= 1)).all())
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
                faces = np.array(part['tris'])
                a, b, c = xyz.astype('f')[faces].transpose(1, 0, 2)
                cross = np.cross(b - a, c - a)
                dot = (cross * normals[faces[:, 0]]).sum(axis=1)
                self.assertTrue((dot < -1e-6).all())
                a, b, c = uv.astype('f')[faces].transpose(1, 0, 2)
                du, dv = (b - a).T
                eu, ev = (c - a).T
                self.assertGreater(abs(du * ev - dv * eu).min(), 1e-8)

    def test_reject_unmatched_sources(self):
        number, objects, models, textures = _porch()
        with self.assertRaisesRegex(ValueError, 'placements'):
            jeuno_windows.windows(number, [_item('door_ins')], models,
                                  textures)
        with self.assertRaisesRegex(ValueError, 'district'):
            jeuno_windows.windows(246, objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'komono_1'):
            jeuno_windows.windows(number, objects, models, {})
        sub = models['h_syoku0']['subs'][0]
        sub['verts'].clear()
        with self.assertRaisesRegex(ValueError, 'count'):
            jeuno_windows.windows(number, objects, models, textures)
        for change in (dict(flags=0x8000), dict(mesh_hash=1),
                       dict(tex_key=('model', 'komono_2'))):
            with self.subTest(change=change):
                source = _porch()
                source[2]['h_syoku0']['subs'][0].update(change)
                with self.assertRaisesRegex(ValueError, 'mesh h_syoku0'):
                    jeuno_windows.windows(*source)


if __name__ == '__main__':
    unittest.main()
