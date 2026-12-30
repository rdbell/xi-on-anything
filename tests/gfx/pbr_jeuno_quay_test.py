"""Check Port Jeuno's seawall, terminal openings and bronze fittings."""

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_quay  # pylint: disable=wrong-import-position


def _edge(key, sheet, front, rise=0.):
    """Two stretches of coping flank an open passage."""
    verts, tris = [], []
    for start, end in [(-8., -3.), (2., 6.)]:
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
        _edge(0x9fa48b36e91d89bc, 'm', 10.506, .30)])
    models['saku3'] = dict(subs=[dict(mesh_hash=0xd588ca3f7d3e6849,
                                      flags=0, tex_key=('model', 'e'))])
    objects = [dict(name='gawa01', pos=(x, 0., -22.), rot=(0., 0., 0.),
                    scale=(sign, 1., 1.)) for x, sign in [(-69., 1), (-5., -1)]]
    objects.extend([dict(name='saku3', pos=(-93., 0., -12.),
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
        for offset, sign in [(-69., 1), (-5., -1)]:
            x = (triangles[:, :, 0] - offset) * sign
            self.assertTrue(((x.max(1) < -3.) | (x.min(1) > 2.)).all())
        self.assertGreater(points[:, 1].min(), -1.58)
        self.assertLess(points[:, 1].max(), -1.)

    def test_post_dimensions(self):
        _, bronze = jeuno_quay.quay(*_source())
        local = np.array([v[0] for v in bronze['verts']]) + [93., 0., 12.]
        self.assertLessEqual(abs(local[:, 0]).max(), .361)
        self.assertLess(abs(local[:, 2]).max(), .4)
        self.assertGreater(local[:, 1].min(), -1.65)
        self.assertLess(local[:, 1].min(), -1.6)
        self.assertLess(local[:, 1].max(), -.7)

    def test_exported_faces(self):
        for part in jeuno_quay.quay(*_source()):
            points, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(part['tris'])
            a, b, c = points.astype('f')[faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            dots = np.einsum('ij,ikj->ik', cross, normals[faces])
            self.assertLess(dots.max(), -1e-6)

    def test_reject_other_sources(self):
        for name in ('way01', 'gawa01', 'saku3'):
            objects, models, textures = _source()
            models[name]['subs'][-1]['mesh_hash'] = 0
            with self.assertRaisesRegex(ValueError, name):
                jeuno_quay.quay(objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'limestone'):
            jeuno_quay.quay(*_source()[:2], {})


if __name__ == '__main__':
    unittest.main()
