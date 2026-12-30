"""Check Jugner's pond margins, bark attachments and mushroom bases."""

import json
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import forest_beds  # pylint: disable=wrong-import-position
from pbr import jugner_detail  # pylint: disable=wrong-import-position
from pbr import jugner_polish as polish  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _slope():
    points = [(x, .2 * x, z) for x in (-5, 5) for z in (-5, 5)]
    sub = {'verts': [(p,) for p in points], 'flags': 0, 'tex_key': 'grass',
           'tris': [(0, 1, 2), (1, 2, 3)]}
    objects = [{'name': 'hill', 'world': np.eye(4).ravel()}]
    source = (objects, {'hill': {'subs': [sub]}},
              {'grass': (forest_beds.GROUND,)}, None)
    return forest_beds.Terrain(source, (0, 0), 6)


class PolishTest(unittest.TestCase):
    """Use a sloping bank and a vertical bark panel as supports."""

    def setUp(self):
        self.ground = _slope()
        self.rng = np.random.default_rng(104)
        self.mesh = jugner_detail.Mesh()

    def _points(self):
        return np.array([v[0] for v in self.mesh.verts])

    def test_pad_has_a_notch_and_upturned_rim(self):
        polish._pad(self.mesh, np.zeros(3), .4, self.rng)
        points = self._points()
        self.assertAlmostEqual(points[:, 1].max(), 0.)
        self.assertLess(points[:, 1].min(), -.01)
        a, b, c = points[self.mesh.tris].transpose(1, 0, 2)
        area = -np.cross(b - a, c - a)[:, 1] / 2
        self.assertTrue((area > 0).all())
        self.assertLess(area.sum(), math.pi * .4**2)
        rim = points[np.linalg.norm(points, axis=1) > .35]
        self.assertGreater(np.linalg.norm(rim[0] - rim[-1]), .1)

    def test_lilies_keep_clear_of_the_bank_each_other_and_wood(self):
        sites = []
        wood = np.array([[.9, 0.]])
        for x in (-3., .5, 1., 8.):
            polish._lilies(self.mesh, self.ground, 0., (x, 0.), sites, wood,
                           self.rng)
        self.assertTrue(sites)
        for i, (pos, radius) in enumerate(sites):
            self.assertGreater(pos[0], radius)
            self.assertGreater(math.dist(pos, wood[0]), radius + .22)
            for other, size in sites[:i]:
                self.assertGreaterEqual(math.dist(other, pos), radius + size)
        self.assertLess(self._points()[:, 1].max(), 0.)
        self.assertLess(self._points()[:, 1].min(), -.06)

    def test_driftwood_crosses_the_waterline(self):
        polish._driftwood(self.mesh, (0, 0), (3, 1), 10., self.rng)
        y = self._points()[:, 1]
        self.assertLess(y.min(), 9.8)
        self.assertGreater(y.max(), 10.2)

    def test_leaning_stem_meets_the_slope_away_from_its_origin(self):
        points = np.array([[0., 1., -.1], [0., 1., .1],
                           [2., -1., -.1], [2., -1., .1]])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        foot = polish._foot(self.ground, points, faces)
        self.assertAlmostEqual(foot[0], 1 / 1.2)
        self.assertAlmostEqual(foot[1], .2 * foot[0])
        with self.assertRaisesRegex(ValueError, 'Missing mushroom'):
            polish._foot(self.ground, points + [0, 2, 0], faces)

    def test_collar_and_chips_sink_into_the_slope(self):
        polish._chip(self.mesh, self.ground, (0., 0.), .5, .37, self.rng)
        points = self._points()
        depth = points[:, 1] - .2 * points[:, 0]
        self.assertTrue((depth[:2] > 0).all())
        self.assertTrue((depth[-2:] < 0).all())
        polish._collar(self.mesh, self.ground, (1., 0.), .4, self.rng)
        ring = self._points()[len(points):len(points) + 30]
        depth = ring[:, 1] - .2 * ring[:, 0]
        self.assertTrue((depth[:15] > 0).all())
        self.assertTrue((depth[15:] < 0).all())
        with self.assertRaisesRegex(ValueError, 'Missing ground'):
            polish._collar(self.mesh, self.ground, (5., 0.), .4, self.rng)

    def test_fern_and_lichen_straddle_bark(self):
        face = np.array([[0., 0., 0.], [0., 2., 0.], [1., 0., 0.]])
        polish._colony(self.mesh, face, self.rng, True)
        points = self._points()
        uv = np.array([v[3] for v in self.mesh.verts])
        for part in (points[uv[:, 0] > .75], points[uv[:, 0] < .25]):
            self.assertLess(part[:, 2].min(), 0.)
            self.assertGreater(part[:, 2].max(), 0.)
        normals = np.array([v[1] for v in self.mesh.verts])
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)

    def test_pack_keeps_the_wilds_assets_and_appends_one_matte_mesh(self):
        polish._pad(self.mesh, np.zeros(3), .4, self.rng)
        prim = self.mesh.primitive('polish', None)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = root / 'old/zones/104'
            base.mkdir(parents=True)
            files = ('beds.glb', 'woodland.glb', 'wilds.glb', 'marsh.png')
            for name in files:
                (base / name).write_bytes(name.encode())
            config = {'terrain_y': 10., 'marsh_grass': ['grass'],
                      'meshes': [{'file': f, 'space': 'ffxi'}
                                 for f in files[:3]]}
            (base / 'zone.json').write_text(json.dumps(config), encoding='utf8')
            out = root / 'new'
            polish.write_pack(root / 'old', out, [prim])
            folder = out / 'zones/104'
            self.assertEqual(list((out / 'zones').iterdir()), [folder])
            for name in files:
                self.assertEqual((folder / name).read_bytes(), name.encode())
            pack = json.loads((out / 'pack.json').read_text(encoding='utf8'))
            self.assertEqual(pack['priority'], 220)
            zone = json.loads((folder / 'zone.json').read_text(encoding='utf8'))
            self.assertEqual(zone['meshes'].pop(),
                             {'file': 'polish.glb', 'space': 'ffxi'})
            self.assertEqual(zone, config)
            data = (folder / 'polish.glb').read_bytes()
            self.assertEqual(data[:4], b'glTF')
            length = int.from_bytes(data[12:16], 'little')
            material = json.loads(data[20:20 + length])['materials'][0]
            self.assertNotIn('normalTexture', material)
            pbr = material['pbrMetallicRoughness']
            self.assertGreaterEqual(pbr['roughnessFactor'], .95)
            self.assertEqual(pbr['metallicFactor'], 0.)
            with self.assertRaises(FileExistsError):
                polish.write_pack(root / 'old', out, [prim])


if __name__ == '__main__':
    unittest.main()
