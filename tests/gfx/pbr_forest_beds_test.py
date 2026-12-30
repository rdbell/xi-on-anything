"""Check Jugner's plant beds on a small made-up hill."""

from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import forest_beds  # pylint: disable=wrong-import-position


def _model(points, tris, key):
    verts = [(p, (0, -1, 0), 0, (0, 0)) for p in points]
    return {'subs': [{'tex_key': key, 'flags': 0, 'verts': verts,
                      'tris': tris}]}


def _source():
    """Fold the ground along x = 0 and stand a post at x = 6."""
    hill = [(-20, 4, -20), (0, 0, -20), (20, 4, -20),
            (-20, 4, 20), (0, 0, 20), (20, 4, 20)]
    faces = [(0, 1, 3), (1, 4, 3), (1, 2, 4), (2, 5, 4)]
    post = [(6, 1.2, 0), (6.2, 1.2, 0), (6, -4, 0)]
    models = {'hill': _model(hill, faces, 'ground'),
              'post': _model(post, [(0, 1, 2)], 'bark')}
    world = np.eye(4).ravel().tolist()
    objects = [{'name': name, 'world': world} for name in models]
    textures = {'ground': (forest_beds.GROUND, 1, 1, b''),
                'bark': (forest_beds.LEAVES, 1, 1, b'')}
    return objects, models, textures, None


class ForestBedsTest(unittest.TestCase):
    """Keep the beds on the ground and off the props."""

    def setUp(self):
        self.ground = forest_beds.Terrain(_source(), (0, 0), 15)

    def test_height(self):
        y, level = self.ground.height([0, 5, 99], [1, 1, 1])
        np.testing.assert_allclose(y[:2], [0, 1], atol=1e-6)
        self.assertEqual(y[2], np.inf)
        self.assertAlmostEqual(level[1], 1 / np.hypot(1, .2))

    def test_buried_triangles_are_left_out(self):
        # pylint: disable-next=protected-access
        mesh = forest_beds._Mesh()
        x, z = np.meshgrid([0., 1, 2], [0., 1])
        points = np.stack([x, np.where(x < 2, 1., -1), z], -1)
        normals = np.broadcast_to([0., -1, 0], points.shape)
        mesh.add(points, normals, x, z, np.zeros(6))
        self.assertEqual(len(mesh.tris), 2)
        self.assertEqual({v[0][0] for v in mesh.verts}, {1., 2.})
        for tri in mesh.tris:
            self.assertLess(min(mesh.verts[i][0][1] for i in tri), 0)

    def test_every_kept_triangle_shows(self):
        # pylint: disable-next=protected-access
        mesh = forest_beds._Mesh()
        # pylint: disable-next=protected-access
        total = forest_beds._grow(mesh, self.ground,
                                  np.random.default_rng(1), 12)
        self.assertGreater(total, 0)
        points = np.array([v[0] for v in mesh.verts])
        soil, _ = self.ground.height(points[:, 0], points[:, 2])
        above = points[:, 1] < soil
        self.assertTrue(above[np.array(mesh.tris)].any(1).all())

    def test_plants_avoid_props(self):
        self.assertFalse(self.ground.clear(6.1, 0))
        self.assertTrue(self.ground.clear(-6, 0))

    def test_native_fern_reserves_its_crown(self):
        source = _source()
        objects, models, _, _ = source
        world = np.eye(4)
        world[3, 0] = -6
        objects.append({'name': '_jag_w14_h', 'world': world.ravel()})
        models['_jag_w14_h'] = _model(
            [(0, 1.2, 0), (2, .5, 0), (2, .5, .3)], [(0, 1, 2)], 'bark')
        full = forest_beds.Terrain(source, (0, 0), 15)
        mixed = forest_beds.Terrain(source, (0, 0), 15, mix_ferns=True)
        self.assertFalse(full.clear(-4, 0))
        self.assertTrue(mixed.clear(-4, 0))
        self.assertFalse(mixed.clear(-6, 0))
        self.assertFalse(mixed.clear(6, 0))

    def test_clumps_check_each_root(self):
        sites = [(-6, 0), (6, 0), (9, -6), (30, 0)]
        self.assertGreater(forest_beds.trail(9, -6), .9)
        with mock.patch.object(forest_beds, '_plant') as plant:
            # pylint: disable-next=protected-access
            total = forest_beds._grow(None, self.ground,
                                      np.random.default_rng(2), 12, sites)
        self.assertGreater(total, 0)
        self.assertEqual(total, plant.call_count)
        for call in plant.call_args_list:
            x, y, z = call.args[2]
            self.assertTrue(self.ground.clear(x, z))
            self.assertLessEqual(forest_beds.trail(x, z), .15)
            self.assertAlmostEqual(y, .2 * abs(x) + .05)

    def test_clumps_skip_steep_ground(self):
        source = _source()
        world = np.eye(4)
        world[1, 1] = 5
        source[0][0]['world'] = world.ravel()
        steep = forest_beds.Terrain(source, (0, 0), 15)
        # pylint: disable-next=protected-access
        total = forest_beds._grow(forest_beds._Mesh(), steep,
                                  np.random.default_rng(2), 12, [(-6, 0)])
        self.assertEqual(total, 0)

    def test_leaf_starts_at_its_root(self):
        root = np.array([1., 2, 3])
        # pylint: disable-next=protected-access
        points, normals, _, v = forest_beds._leaf(
            root, .7, 1, .4, .9, .5, (0, 0, .5, 1))
        np.testing.assert_allclose(points[0].mean(0)[[0, 2]], root[[0, 2]])
        self.assertEqual(points.shape, (4, 2, 3))
        self.assertEqual(v[0, 0], 1)
        self.assertTrue((normals[..., 1] < 0).all())

    def test_beds_stay_off_trails(self):
        x, z = np.meshgrid(np.linspace(300, 400, 200),
                           np.linspace(150, 250, 200))
        trail, bed = forest_beds.trail(x, z), forest_beds.bed(x, z)
        self.assertGreater(trail.max(), .99)
        self.assertGreater(bed.max(), .99)
        self.assertLess(bed[trail > .9].max(), .11)

    def test_grass_changes_only_near_the_areas(self):
        source = Image.new('RGBA', (3072, 3072), (1, 2, 3, 200))
        result = np.asarray(forest_beds.grass(source))
        self.assertTrue((result[..., :3] == [1, 2, 3]).all())
        changed = result[..., 3] != 200
        self.assertTrue(changed.any())
        rows, cols = np.nonzero(changed)
        x, z = (cols + .5) / 2 - 768, (rows + .5) / 2 - 768
        away = np.min([np.hypot(x - a, z - b)
                       for a, b in forest_beds.AREAS.values()], axis=0)
        self.assertLess(away.max(), forest_beds.RADIUS)


if __name__ == '__main__':
    unittest.main()
