"""Check Jugner's understory against sloping ground and bark."""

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
from pbr import jugner_detail  # pylint: disable=wrong-import-position
from pbr import jugner_wilds as wilds  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _slope():
    points = [(x, .2 * x, z) for x in (-5, 5) for z in (-5, 5)]
    sub = {'verts': [(p,) for p in points], 'flags': 0, 'tex_key': 'grass',
           'tris': [(0, 1, 2), (1, 2, 3)]}
    objects = [{'name': 'hill', 'world': np.eye(4).ravel()}]
    source = (objects, {'hill': {'subs': [sub]}},
              {'grass': (forest_beds.GROUND,)}, None)
    return forest_beds.Terrain(source, (0, 0), 6)


class WildsTest(unittest.TestCase):
    """Check joins on each kind of support and the additive zone pack."""

    def setUp(self):
        self.ground = _slope()
        self.rng = np.random.default_rng(104)
        self.mesh = jugner_detail.Mesh()

    def test_skip_partial_footprint_and_missing_ground(self):
        np.testing.assert_allclose(wilds._root(self.ground, 2, 0), [2, .4, 0])
        self.assertIsNone(wilds._root(self.ground, 4.99, 0))
        self.assertIsNone(wilds._root(self.ground, 8, 0))

    def test_roots_and_both_ends_of_each_arch_are_buried(self):
        with mock.patch.object(wilds, '_stalk') as stalk:
            wilds._patch(self.mesh, self.ground, (0, 0, 1.), self.rng)
        arches = 0
        for call in stalk.call_args_list:
            _, spine, radius = call.args
            depth = spine[:, 1] - .2 * spine[:, 0]
            self.assertGreater(depth[0], .2 * radius)
            self.assertLess(depth.min(), 0)
            if len(spine) > 2:
                self.assertGreater(depth[-1], .2 * radius)
                arches += 1
        self.assertGreater(arches, 0)
        self.assertGreater(stalk.call_count, arches)

    def test_deadfall_ends_and_edges_follow_ground(self):
        with mock.patch.object(wilds, '_dress'):
            wilds._fallen(self.mesh, self.ground, (-3, 1), (3, 2), self.rng)
        xyz = np.array([v[0] for v in self.mesh.verts])
        depth = (xyz[:, 1] - .2 * xyz[:, 0]).reshape(-1, 4)
        self.assertTrue((depth[[0, -1]] > 0).all())
        self.assertTrue((depth[:, [0, -1]] > 0).all())
        self.assertTrue((depth[1:-1, 1:3] < 0).all())
        with self.assertRaisesRegex(ValueError, 'Missing ground'):
            wilds._fallen(self.mesh, self.ground, (1, 0), (8, 0), self.rng)

    def test_warped_bark_uses_the_mesh_diagonal(self):
        panel = np.array([[[0., 0, 0], [0, 1, 0]],
                          [[1., 0, 0], [1, 1, 1]]])
        for along, down, height in ((.2, .3, 0), (.7, .3, 0), (.8, .8, .6)):
            np.testing.assert_allclose(wilds._surface(panel, along, down),
                                       [along, down, height])

    def test_bracket_and_knot_straddle_bark(self):
        panel = np.array([[[2., 0, 0], [2, .4, 0]],
                          [[0., 0, 0], [0, .4, 0]]])
        along, out = np.array([-1., 0, 0]), np.array([0., 0, 1])
        with mock.patch.object(wilds, '_drape'):
            wilds._moss(self.mesh, panel, .5, along, out, .2, self.rng)
        knot = len(self.mesh.verts)
        wilds._bracket(self.mesh, panel[0, 0], along, out, .2, self.rng)
        depth = np.array([v[0][2] for v in self.mesh.verts])
        for part in (depth[:knot], depth[knot:]):
            self.assertLess(part.min(), 0)
            self.assertGreater(part.max(), 0)
        normals = np.array([v[1] for v in self.mesh.verts])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)

    def test_fringe_only_grows_from_opaque_edges(self):
        tex = np.array([[1., 1], [127, 1], [1, 63]])
        mask = np.zeros((512, 512))
        self.assertFalse(list(wilds._anchors(tex, mask, False, self.rng)))
        mask[::2] = 128
        mask[1::4] = 128
        mask[4::8] = 0
        weights = list(wilds._anchors(tex, mask, False, self.rng))
        self.assertTrue(weights)
        for row in weights:
            self.assertAlmostEqual(sum(row), 1.)
            self.assertTrue((row >= 0).all())
            u, v = (row @ tex).astype(int)
            self.assertGreater(mask[v, u], 60)
            self.assertLess(mask[v + 4, u], 60)

    def test_pack_preserves_the_woodland_zone(self):
        wilds._sprig(self.mesh, np.zeros(3), 0., .5, 1, self.rng)
        prim = self.mesh.primitive('wilds', None)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = root / 'old/zones/104'
            base.mkdir(parents=True)
            files = ('beds.glb', 'woodland.glb', 'marsh.png')
            for name in files:
                (base / name).write_bytes(name.encode())
            config = {'terrain_y': 10., 'marsh_grass': ['grass'],
                      'meshes': [{'file': f, 'space': 'ffxi'}
                                 for f in files[:2]]}
            (base / 'zone.json').write_text(json.dumps(config), encoding='utf8')
            out = root / 'new'
            wilds.write_pack(root / 'old', out, [prim])
            folder = out / 'zones/104'
            self.assertEqual(list((out / 'zones').iterdir()), [folder])
            for name in files:
                self.assertEqual((folder / name).read_bytes(), name.encode())
            pack = json.loads((out / 'pack.json').read_text(encoding='utf8'))
            self.assertGreater(pack['priority'], 217)
            text = (folder / 'zone.json').read_text(encoding='utf8')
            zone = json.loads(text)
            self.assertEqual(zone['meshes'].pop(),
                             {'file': 'wilds.glb', 'space': 'ffxi'})
            self.assertEqual(zone, config)
            self.assertEqual((folder / 'wilds.glb').read_bytes()[:4], b'glTF')
            with self.assertRaises(FileExistsError):
                wilds.write_pack(root / 'old', out, [prim])


if __name__ == '__main__':
    unittest.main()
