"""Check East Ronfaure's plant beds, gate fittings and zone pack."""

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import forest_beds as beds  # pylint: disable=wrong-import-position
from pbr import jugner_detail as detail  # pylint: disable=wrong-import-position
from pbr import ronfaure_east as east  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _item(name, x, y, z):
    world = np.eye(4)
    world[3, :3] = x, y, z
    return {'name': name, 'world': world.ravel()}


def _source(slope=.1):
    points = [(x, slope * x, z) for x in (-500, 500) for z in (-500, 500)]
    key = ('model', 'ron_wf')
    bank = {'tex_key': key, 'flags': 0, 'tris': [(0, 1, 2), (1, 2, 3)],
            'verts': [(p, (0, -1, 0), 0, (0, 0)) for p in points]}
    objects = [_item('field', 0, 0, 0), _item('guard_wall_s', 80, -60, 240),
               _item('guard_wall_s', -95, 0, 11),
               _item('san_light01', 96, -65, 274),
               _item('san_light01', -10, -55, 130),
               _item('kaws_a3_m', 260, -40, 60)]
    sheet = (1, 2, 2, bytes([80, 94, 58, 255]) * 4)
    textures = {key: sheet, ('model', 'guard_p'): sheet,
                ('model', 'ron_jim0'): sheet}
    return objects, {'field': {'subs': [bank]}}, textures, None


class MeadowTest(unittest.TestCase):
    """Check placement on sloping ground and at the edge of a trail."""

    def test_fans_follow_ground_without_changing_the_source(self):
        source = _source()
        ground = east._terrain(source, (0, 0), 10)
        self.assertEqual(source[2]['model', 'ron_wf'][0], 1)
        mesh = detail.Mesh()
        east._grass(mesh, ground, [(0, 0, 2)], np.random.default_rng(6), 8, .4)
        self.assertEqual(len(mesh.tris), 64)
        points = np.array([v[0] for v in mesh.verts]).reshape((-1, 3, 2, 3))
        depth = points[..., 1] - .1 * points[..., 0]
        np.testing.assert_allclose(depth[:, 0], .04)
        self.assertTrue((depth[:, -1] < 0).all())
        uv = np.array([v[3] for v in mesh.verts])
        self.assertTrue(((uv > .5) & (uv < 1)).all())

    def test_skip_cliffs_and_occupied_cells(self):
        for slope in (0., 2.):
            ground = east._terrain(_source(slope), (0, 0), 10)
            if not slope:
                ground.blocked.add((0, 0))
            for solid in (False, True):
                mesh = detail.Mesh()
                east._grass(mesh, ground, [(.2, .2, .1)],
                            np.random.default_rng(6), 4, .4, solid=solid)
                self.assertFalse(mesh.verts)

    def test_gate_ignores_distant_fences_and_lamps(self):
        parts = {p['mat_name']: p for p in east._gate(_source())}
        for name in ('oak', 'iron', 'plinth', 'crimson', 'braid'):
            points = np.array([v[0] for v in parts[name]['verts']])
            self.assertTrue((points[:, 0] > 70).all())
            self.assertTrue((points[:, 2] > 230).all())
        for _, _, color, _ in parts['oak']['verts']:
            self.assertTrue(.50 <= color[0] <= .58)

    def test_matte_plants_without_walk_through_boulders_or_logs(self):
        pixels = bytes([76, 124, 90, 255]) * 512**2
        textures = {beds.LEAVES: (beds.LEAVES, 512, 512, pixels)}
        parts = east.build(_source(), textures)
        self.assertEqual({p['mat_name'] for p in parts}, {
            'understory', 'woodland', 'stems', 'cream', 'buttercup',
            'violet', 'oak', 'plinth', 'iron', 'crimson', 'braid'})
        # Without trunk collision, only lily pads use the upper three
        # quarters of the woodland sheet. Bark lies to their right.
        wood = next(p for p in parts if p['mat_name'] == 'woodland')
        for point, _, _, (u, v) in wood['verts']:
            if v < .75:
                self.assertTrue(.14 < u < .23 and .25 < v < .35)
                self.assertLess(abs(point[0] - 260), 4)
                self.assertLess(abs(point[2] - 60), 10)
        self.assertLess(sum(len(p['tris']) for p in parts), 38000)
        for part in parts:
            self.assertTrue(part['tris'])
            self.assertEqual(part['metallic'], 0.)
            self.assertGreater(part['roughness'], .9)
            self.assertNotIn('normal_png', part)
            normals = np.array([v[1] for v in part['verts']])
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)


if __name__ == '__main__':
    unittest.main()
