"""Check the Yuhtunga planting rules on a sloping bank and a trunk."""

import json
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import jungle_beds as jungle  # pylint: disable=wrong-import-position


def _part(name, points, faces, flags=0):
    return {'tex_key': ('model', name), 'flags': flags,
            'verts': [(p, (0, -1, 0), 0, (0, 0)) for p in points],
            'tris': faces}


def _bank():
    """The right edge is steep. A rotated root hangs above the left."""
    points = [(-10, -2, -10), (4, .8, -10), (7, 5, -10),
              (-10, -2, 10), (4, .8, 10), (7, 5, 10)]
    hill = _part('yuka', points, [(0, 1, 3), (3, 1, 4)])
    slope = _part('kusa', points, [(1, 2, 4), (4, 2, 5)])
    overlay = _part('yuka', points, hill['tris'], 0x8000)
    root = _part('kabe_ki', [(0, 0, 0), (2, -1, 0), (2, -2, 0)], [(0, 1, 2)])
    models = {'floor': {'subs': [hill, slope, overlay]},
              'trunk': {'subs': [root]}}
    objects = [dict(name='floor', pos=(0, 0, 0), rot=(0, 0, 0)),
               dict(name='trunk', pos=(-4, -.8, 0), rot=(0, math.pi / 2, 0)),
               dict(name='yu_w19_h', pos=(2, .4, 4), rot=(0, 0, 0))]
    for obj in objects:
        obj.update(scale=(1, 1, 1), world=np.eye(4).ravel().tolist())
    textures = {p['tex_key']: (i, 1, 1, b'')
                for i, p in enumerate((hill, slope, root))}
    return jungle.terrain((objects, models, textures, None),
                          [(-6, -6, 2), (6, 6, 2)])


class JungleBedsTest(unittest.TestCase):
    """Cover soil contact, clearance, local leaf art and pack priority."""

    def setUp(self):
        self.bank = _bank()

    def test_crown_is_buried_on_a_slope(self):
        root = jungle.root_at(self.bank, (2, 0), 1.)
        np.testing.assert_allclose(root, [2, .47, 0])
        points, normals, u, v = jungle.blade(root, .5, 1., .6, 0, .3)
        self.assertEqual(points.shape, (4, 2, 3))
        np.testing.assert_allclose(points[0].mean(0), root)
        soil, _ = self.bank.height(points[..., 0], points[..., 2])
        buried = points[..., 1] > soil.reshape(u.shape)
        self.assertTrue(buried[0].all())
        self.assertFalse(buried[1].any())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1)
        self.assertTrue((v[0] == 1).all())
        self.assertTrue((v[-1] == 0).all())
        self.assertLess(points[-2, 1, 1], points[-1, 1, 1])

    def test_clearing_strip_keeps_the_arch_and_buried_stem(self):
        root = jungle.root_at(self.bank, (2, 0), 1.)
        points, normals, u, v = jungle.blade(
            root, .5, 1., .65, 0, .3, sparse=True)
        self.assertEqual(points.shape, (3, 2, 3))
        np.testing.assert_allclose(points[0].mean(0), root)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1)
        self.assertTrue((u[:, 0] < u[:, 1]).all())
        self.assertTrue((np.diff(v, axis=0) < 0).all())
        self.assertLess(points[1, :, 1].mean(), points[2, :, 1].mean())

    def test_palm_shelf_uses_only_the_walkable_layer(self):
        shelf = [(400, 21, 240), (408, 21, 240), (400, 21, 248)]
        cliff = [(400, 17, 240), (408, 17, 240), (400, 17, 248)]
        pool = [(400, 24, 240), (408, 24, 240), (408, 24, 248)]
        textures = {('model', 'kusa'): (1, 1, 1, b'')}
        source = ([], {}, textures, [shelf, cliff, pool])
        groups = [(402, 242, 2)]
        bank = jungle.terrain(source, groups, palms=True)
        np.testing.assert_allclose(jungle.root_at(bank, (402, 242), 1.),
                                   [402, 21.07, 242])
        self.assertIsNone(jungle.root_at(bank, (407, 245), 1.))
        mesh, count = jungle.grow(bank, [(395, 238), (395, 250)], groups,
                                  np.random.default_rng(127), palms=True)
        self.assertGreater(count, 1)
        self.assertLessEqual(len(mesh.tris), 7 * 4 * count)
        stems = [p for p, _, _, uv in mesh.verts if uv[1] == 1.]
        self.assertTrue(stems)
        self.assertTrue(all(y > 21 for _, y, _ in stems))

    def test_steep_ground_edges_and_props_are_reserved(self):
        for point in ((5, 0), (3.9, 0), (0, 9.9), (-4, -.5), (3, 4)):
            with self.subTest(point=point):
                self.assertIsNone(jungle.root_at(self.bank, point, 1.))

    def test_blade_cannot_cross_a_rotated_root(self):
        blade = np.array([[-4.3, -1.9, -1.5], [-3.8, -1.9, -1.5]])
        self.assertTrue(self.bank.crosses_prop(blade))
        self.assertFalse(self.bank.crosses_prop(blade + [0, 0, 4]))

    def test_trail_stays_clear_through_a_bend(self):
        trail = [(-1, -7), (-1, 0), (1, 7)]
        groups = [(0, 0, 3), (-4, 4, 1.6)]
        mesh, count = jungle.grow(self.bank, trail, groups,
                                  np.random.default_rng(123))
        self.assertGreater(count, 0)
        points = np.array([p for p, _, _, _ in mesh.verts])
        for x, _, z in points:
            self.assertGreater(jungle.trail_distance([x, z], trail), 1.)
        soil, _ = self.bank.height(points[:, 0], points[:, 2])
        visible = points[:, 1] < soil
        self.assertTrue(visible[np.array(mesh.tris)].any(1).all())

    def test_atlas_uses_the_local_alpha_masks(self):
        data = np.zeros((256, 128, 4), dtype=np.uint8)
        data[:, 10:32] = (65, 95, 47, 128)
        fern = (1, 128, 256, data.tobytes())
        data[:, 10:32] = (0, 0, 0, 0)
        data[:, 24:40] = (65, 95, 47, 128)
        palm = (2, 128, 256, data.tobytes())
        atlas = jungle.leaf_sheet({('model', 'yu_w17c'): fern,
                                   ('model', 'yu_w02c'): palm})
        a = np.asarray(atlas)[256, :, 3]
        self.assertGreater(a[100], 128)
        self.assertGreater(a[620], 128)
        self.assertGreater(a[950], 128)
        self.assertEqual(a[850], 0)
        self.assertEqual(a[410], 0)

    def test_pack_preserves_grass_and_adds_only_zone_123(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp) / 'terrain'
            folder = base / 'zones/123'
            folder.mkdir(parents=True)
            config = {'terrain_y': 30., 'marsh_grass': ['ed87449e9573b67d']}
            (folder / 'zone.json').write_text(json.dumps(config),
                                              encoding='utf-8')
            Image.new('RGBA', (2, 2), (1, 2, 3, 4)).save(folder / 'marsh.png')
            pack = pathlib.Path(tmp) / 'pack'
            jungle.write_pack(base, pack, [])
            manifest = json.loads((pack / 'pack.json').read_text('utf-8'))
            self.assertGreater(manifest['priority'], 215)
            zone = pack / 'zones/123'
            self.assertEqual(set((pack / 'zones').iterdir()), {zone})
            self.assertEqual({p.name for p in zone.iterdir()},
                             {'zone.json', 'beds.glb', 'marsh.png'})
            self.assertEqual((zone / 'marsh.png').read_bytes(),
                             (folder / 'marsh.png').read_bytes())
            copied = json.loads((zone / 'zone.json').read_text('utf-8'))
            self.assertEqual(copied.pop('meshes'),
                             [{'file': 'beds.glb', 'space': 'ffxi'}])
            self.assertEqual(copied, config)
            (folder / 'existing.glb').touch()
            with self.assertRaises(ValueError):
                jungle.write_pack(base, pack / 'other', [])


if __name__ == '__main__':
    unittest.main()
