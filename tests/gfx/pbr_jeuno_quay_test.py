"""Check Port Jeuno's seawall, terminal openings and bronze fittings."""

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_quay  # pylint: disable=wrong-import-position


def _edge(key, sheet, front, rise=0.):
    """The roof starts on the far side of the terminal opening."""
    verts, tris = [], []
    spans = [(-8., -4.), (-4., 0.)] if rise else [(-20., -16.), (16., 20.)]
    for start, end in spans:
        base = len(verts)
        points = [(start, -1.2, front), (end, -1.2, front),
                  (end, -1.2 - rise, front - .5), (end, 0., front)]
        verts.extend((p, (0., -1., 0.), 0, (0., 0.)) for p in points)
        tris.extend([(base, base + 1, base + 2), (base + 1, base, base + 3)])
    return dict(mesh_hash=key, flags=0, tex_key=('model', sheet),
                verts=verts, tris=tris)


def _source():
    walls = {'way01': 0x4e02e1821541444e, 'way04': 0x9f2a2f6f2699dd6d,
             'way05': 0x0e14bb57733d6587, 'way06': 0x82b899fea00dfea0}
    models = {name: dict(subs=[_edge(key, 'a', -12.)])
              for name, key in walls.items()}
    models['gawa01'] = dict(subs=[
        _edge(0x6b65b5380f79b8d5, 'a', 10.006),
        _edge(0x9fa48b36e91d89bc, 'm', 10.506, .30),
        dict(mesh_hash=0xd49165c4605fb73a, flags=0, tex_key=('model', 'r')),
        dict(mesh_hash=0x6a7e4ed78807214c, flags=0, tex_key=('model', 's'))])
    models['saku3'] = dict(subs=[dict(mesh_hash=0xd588ca3f7d3e6849,
                                      flags=0, tex_key=('model', 'e'))])
    models['tokei'] = dict(subs=[
        dict(mesh_hash=0x3c13bd13cf23bf7d, flags=0, tex_key=('model', 'j')),
        dict(mesh_hash=0xeebebec0653fb7a6, flags=0, tex_key=('model', 'm'))])
    objects = [dict(name='gawa01', pos=(x, 0., -22.), rot=(0., 0., 0.),
                    scale=(sign, 1., 1.)) for x, sign in [(-69., 1), (-5., -1)]]
    objects.extend([dict(name='saku3', pos=(-93., 0., -12.),
                         rot=(0., 0., 0.), scale=(1., 1., 1.)),
                    dict(name='tokei', pos=(-37., 0., -32.),
                         rot=(0., 0., 0.), scale=(1., 1., 1.)),
                    dict(name='gaitou01'), dict(name='saku')])
    pixels = bytes([116, 114, 105, 255]) * (256 * 128)
    return objects, models, {('model', 'm'): (0xba4785bf70f1d3ff,
                                              256, 128, pixels)}


class QuayTest(unittest.TestCase):
    """Exercise both handed placements through the zone export interface."""

    def test_entrances_and_mirrors(self):
        stone, _ = jeuno_quay.quay(*_source())
        points = np.array([v[0] for v in stone['verts']])
        left, right = np.split(points, 2)
        np.testing.assert_allclose(left[:, 0] + right[:, 0], -74.)
        np.testing.assert_allclose(left[:, 1:], right[:, 1:])
        triangles = points[np.array(stone['tris'])]
        low = triangles[triangles[:, :, 1].max(1) > -3.]
        for offset, sign in [(-69., 1), (-5., -1)]:
            x = (low[:, :, 0] - offset) * sign
            self.assertTrue(((x.max(1) < -16.) | (x.min(1) >= -8.)).all())
        self.assertGreater(points[:, 1].min(), -11.4)
        self.assertLess(points[:, 1].min(), -11.2)
        self.assertLess(points[:, 1].max(), 0.)
        self.assertGreater(points[:, 1].max(), -.01)

    def test_post_dimensions(self):
        _, bronze = jeuno_quay.quay(*_source())
        local = np.array([v[0] for v in bronze['verts']]) + [93., 0., 12.]
        local = local[abs(local[:, 0]) < 1.]
        self.assertLessEqual(abs(local[:, 0]).max(), .361)
        self.assertLess(abs(local[:, 2]).max(), .4)
        self.assertGreater(local[:, 1].min(), -1.65)
        self.assertLess(local[:, 1].min(), -1.6)
        self.assertLess(local[:, 1].max(), 0.)
        ring = local[(local[:, 1] > -.50) & (local[:, 1] < -.32)]
        self.assertGreater(np.ptp(ring[:, 0]), .26)
        self.assertGreater(ring[:, 2].min(), .301)

    def test_clock_dial_and_wings(self):
        _, bronze = jeuno_quay.quay(*_source())
        local = np.array([v[0] for v in bronze['verts']]) + [37., 12., 32.]
        clock = local[local[:, 2] < 6.]
        bezel = clock[clock[:, 2] > 5.]
        radius = np.linalg.norm(bezel[:, :2], axis=1)
        self.assertGreater(radius.min(), 1.01)
        self.assertLess(radius.max(), 1.45)
        self.assertAlmostEqual(clock[:, 0].min(), -clock[:, 0].max())
        self.assertGreater(np.ptp(clock[:, 0]), 10.)
        self.assertGreater(clock[:, 1].min(), -6.)

    def test_scrollwork_and_roof_cuts(self):
        """An exposed end picks up the light below the ramp at night."""
        _, bronze = jeuno_quay.quay(*_source())
        points, normals, _, _ = map(np.array, zip(*bronze['verts']))
        for x, sign in [(-69., 1), (-5., -1)]:
            local = (points - [x, 0., -22.]) * [sign, 1., 1.]
            on_roof = ((local[:, 0] >= -8.) & (local[:, 0] < 4.) &
                       (local[:, 2] > 2.) & (local[:, 2] < 9.6))
            border = local[on_roof]
            self.assertGreater(border[:, 2].min(), 9.4)
            height = -border[:, 1] + .5 * np.maximum(border[:, 0] + 5., 0.)
            self.assertTrue(((height < 4.3) | (height > 5.2)).all())
            downhill = normals @ [2. * sign, 1., 0.] > 2.22
            ends = local[on_roof & downhill]
            self.assertGreater(len(ends), 0)
            self.assertTrue((ends[:, 1] > -1.5).all())

    def test_exported_faces(self):
        for part in jeuno_quay.quay(*_source()):
            points, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(part['tris'])
            tex = uv.astype('f')[faces]
            area = np.linalg.det(tex[:, 1:] - tex[:, :1])
            self.assertGreater(abs(area).min(), 1e-8)
            a, b, c = points.astype('f')[faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            dots = np.einsum('ij,ikj->ik', cross, normals[faces])
            self.assertLess(dots.max(), -1e-6)

    def test_reject_other_sources(self):
        for name, idx in [('way01', 0), ('gawa01', 1), ('gawa01', 2),
                          ('gawa01', 3), ('saku3', 0), ('tokei', 0),
                          ('tokei', 1)]:
            objects, models, textures = _source()
            models[name]['subs'][idx]['mesh_hash'] = 0
            with self.assertRaisesRegex(ValueError, name):
                jeuno_quay.quay(objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'limestone'):
            jeuno_quay.quay(*_source()[:2], {})

    def test_missing_posts(self):
        objects, models, textures = _source()
        objects = [item for item in objects if item['name'] != 'saku3']
        with self.assertRaisesRegex(ValueError, 'posts'):
            jeuno_quay.quay(objects, models, textures)


if __name__ == '__main__':
    unittest.main()
