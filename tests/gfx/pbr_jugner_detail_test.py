"""Check Jugner's woodland mesh on a sloping pond bank."""

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import forest_beds  # pylint: disable=wrong-import-position
from pbr import jugner_detail as detail  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _source(slope=.2):
    points = [(x, slope * x, z) for x in (-10, 10) for z in (-10, 10)]
    verts = [(p, (0, -1, 0), 0, (0, 0)) for p in points]
    bank = {'tex_key': 'bank', 'verts': verts, 'flags': 0,
            'tris': [(0, 1, 2), (1, 2, 3)]}
    world = np.eye(4)
    tree = np.diag([.9, 1., .9, 1.])
    tree[3, :3] = [1.2, .24, -2.1]
    objects = [{'name': 'shore', 'world': world.ravel()},
               {'name': '_jag_w02_m', 'world': tree.ravel()}]
    sheets = {'bank': detail._BANK, 'plants': forest_beds.LEAVES,
              'rock': detail._STONE}
    textures = {k: (v, 1, 1, bytes([64, 82, 31, 255]))
                for k, v in sheets.items()}
    return objects, {'shore': {'subs': [bank]}}, textures, None


class WoodlandTest(unittest.TestCase):
    """Check the buried margins and the exposed geometry."""

    def setUp(self):
        self.source = _source()
        self.ground = detail._ground(self.source, (0, 0))
        self.rng = np.random.default_rng(12)
        self.mesh = detail.Mesh()

    def test_bank_is_read_only(self):
        y, _ = self.ground.height([2., -5.], [0., 1.])
        np.testing.assert_allclose(y, [.4, -1.])
        self.assertEqual(self.source[2]['bank'][0], detail._BANK)
        with self.assertRaisesRegex(ValueError, 'Missing ground'):
            detail._soil(self.ground, np.array([11., 0.]))

    def test_root_starts_inside_trunk_and_ends_below_soil(self):
        tree, = detail._trunks(self.source[0])
        np.testing.assert_allclose(tree[0], [1.2, -2.1])
        self.assertAlmostEqual(tree[1], .9)
        mesh = mock.Mock()
        detail._roots(mesh, self.ground, tree, self.rng, 0.)
        count = 0
        for call in mesh.strip.call_args_list:
            flat, y = call.args[:2]
            depth = y - .2 * flat[..., 0]
            self.assertTrue((depth[:, [0, -1]] > 0).all())
            self.assertTrue((depth[-1] > 0).all())
            if len(flat) == 7:
                count += 1
                self.assertLess(np.linalg.norm(flat[0, 2] - tree[0]), tree[1])
                self.assertLess(depth[0, 2], -1.)
        self.assertEqual(count, 7)

    def test_every_blade_starts_in_soil(self):
        mesh = mock.Mock()
        detail._tuft(mesh, self.ground, (1, 2), .8, self.rng)
        self.assertGreater(mesh.strip.call_count, 10)
        for call in mesh.strip.call_args_list:
            flat, y = call.args[:2]
            depth = y - .2 * flat[..., 0]
            self.assertTrue((depth[0] > 0).all())
            self.assertTrue((depth[-1] < 0).all())

    def test_cap_meets_stem(self):
        mesh = mock.Mock()
        detail._mushroom(mesh, self.ground, (2, 0), .4, self.rng)
        stem, cap = mesh.strip.call_args_list
        flat, y = stem.args[:2]
        self.assertTrue((y[0] > .2 * flat[0, :, 0]).all())
        np.testing.assert_array_equal(flat[-1], cap.args[0][0])
        np.testing.assert_array_equal(y[-1], cap.args[1][0])

    def test_stone_faces_are_flat_and_skirt_is_buried(self):
        detail._stone(self.mesh, self.ground, (1, 1), .6, self.rng)
        points = np.array([v[0] for v in self.mesh.verts])
        depth = points[:, 1] - .2 * points[:, 0]
        self.assertGreater(depth.max(), 0)
        self.assertLess(depth.min(), 0)
        normals = np.array([v[1] for v in self.mesh.verts])
        for face in self.mesh.tris:
            a, b, c = points[face]
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal)
            for index in face:
                np.testing.assert_allclose(normals[index], normal)

    def test_skip_steep_rock_faces(self):
        cliff = detail._ground(_source(2.), (0, 0))
        detail._stone(self.mesh, cliff, (1, 1), .6, self.rng)
        self.assertFalse(self.mesh.tris)

    def test_only_jugner_gets_an_extra_mesh(self):
        stand = detail.Stand((0, 0), trees=((1, -2),), stones=((-4, 0, 1),),
                             branches=((-1, 2, 1, 2),))
        with mock.patch.object(detail, '_STANDS', (stand,)):
            prims = detail.build(self.source)
        for part in prims:
            self.assertGreater(len(part['tris']), 0)
            self.assertEqual(part['metallic'], 0.)
            self.assertGreater(part['roughness'], .9)
            self.assertNotIn('normal_png', part)
            normals = np.array([v[1] for v in part['verts']])
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = root / 'beds/zones/104'
            base.mkdir(parents=True)
            config = {'meshes': [{'file': 'beds.glb', 'space': 'ffxi'}],
                      'terrain_y': 10., 'marsh_grass': ['grass']}
            (base / 'zone.json').write_text(json.dumps(config), encoding='utf8')
            (base / 'beds.glb').write_bytes(b'ferns')
            (base / 'marsh.png').write_bytes(b'grass')
            out = root / 'pack'
            detail.write_pack(root / 'beds', out, prims)
            zone = out / 'zones/104'
            self.assertEqual(list((out / 'zones').iterdir()), [zone])
            self.assertEqual((zone / 'beds.glb').read_bytes(), b'ferns')
            self.assertEqual((zone / 'marsh.png').read_bytes(), b'grass')
            self.assertEqual((zone / 'woodland.glb').read_bytes()[:4], b'glTF')
            actual = json.loads((zone / 'zone.json').read_text(encoding='utf8'))
            self.assertEqual(actual['meshes'].pop()['file'], 'woodland.glb')
            self.assertEqual(actual, config)
            with self.assertRaises(FileExistsError):
                detail.write_pack(root / 'beds', out, prims)


if __name__ == '__main__':
    unittest.main()
