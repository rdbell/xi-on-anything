"""Check Bastok street details against the original fixture clearances."""

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import bastok_life as life  # pylint: disable=wrong-import-position


class BastokLifeTest(unittest.TestCase):
    """Check the mesh coordinates and the mounted zone manifest."""

    def setUp(self):
        self.iron = bastok_arch.Mesh()
        self.wood = bastok_arch.Mesh()

    def _check(self, mesh):
        points = np.array([v[0] for v in mesh.verts], dtype=np.float32)
        normals = np.array([v[1] for v in mesh.verts])
        faces = np.array(mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        self.assertTrue(((cross * normals[faces[:, 0]]).sum(1) < -1e-6).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        if mesh is self.wood:
            for _, _, color, _ in mesh.verts:
                self.assertTrue(.50 <= min(color[:3]) <= max(color[:3]) <= .56)
        return points

    def test_trailing_leaves_repeat_per_placement(self):
        plants = [bastok_arch.Mesh() for _ in range(3)]
        for mesh, seed in zip(plants, [798, 798, 889]):
            life.planter(mesh, seed)
        first, repeat, other = map(self._check, plants)
        np.testing.assert_array_equal(first, repeat)
        self.assertFalse(np.array_equal(first, other))
        radius = np.linalg.norm(first[:, [0, 2]], axis=1)
        self.assertTrue(((radius > .64) & (first[:, 1] > -.5)).any())
        self.assertLess(radius.max(), .85)
        self.assertGreater(first[:, 1].min(), -1.)
        self.assertLess(first[:, 1].max(), -.2)

    def test_lamp_stays_clear_of_lantern(self):
        life.lamp(self.iron)
        points = self._check(self.iron)
        self.assertGreater(points[:, 2].min(), -.85)
        self.assertLess(points[:, 1].max(), -.94)

    def test_arch_leaves_crest_and_passage_clear(self):
        life.arch(self.iron)
        points = self._check(self.iron)
        self.assertLess(points[:, 0].max(), -2.6)
        opening = points[points[:, 0] > -4.75]
        self.assertLess(opening[:, 1].max(), -4.7)

    def test_raised_bands_follow_rounded_staves(self):
        life.barrel(self.iron, self.wood)
        points = self._check(self.iron)
        for height in (.3765, 1.12):
            band = points[abs(points[:, 1] + height) < .051]
            radius = np.linalg.norm(band[:, [0, 2]], axis=1)
            self.assertLess(radius.min(), .606)
            self.assertGreater(radius.max(), .633)
        lip = self._check(self.wood)
        self.assertLess(lip[:, 1].min(), -1.506)
        self.assertGreater(lip[:, 1].max(), -1.49)

    def test_frame_and_eyes_leave_both_emblems_open(self):
        life.hanging(self.wood, self.iron)
        for mesh in (self.wood, self.iron):
            points = self._check(mesh)
            panel = points[:, 1:] + [3.2495, 8.1585]
            faces = panel[np.array(mesh.tris)]
            outside = np.all(faces > .394, axis=1) | np.all(faces < -.394,
                                                             axis=1)
            self.assertTrue(outside.any(axis=1).all())

    def test_sloping_frame_clears_lettering(self):
        life.sandwich_board(self.wood)
        points = self._check(self.wood)
        slope = (abs(points[:, 0] - .002) - .268) * .292
        along = slope + (points[:, 1] + .9865) * .956
        self.assertTrue(((abs(points[:, 2] - .018) > .444) |
                         (abs(along) > .448)).all())

    def test_unreviewed_fixture_rejected(self):
        obj = dict(name='bas_light_m', index=663)
        models = {'bas_light_m': {'subs': [dict(mesh_hash=0)]}}
        with self.assertRaisesRegex(ValueError, 'Unexpected mesh'):
            life.build(([obj], models, {}, None), [])

    def test_pack_retains_original_and_mounts_both_meshes(self):
        life.barrel(self.iron, self.wood)
        plants = bastok_arch.Mesh()
        life.planter(plants, 798)
        image = Image.new('RGB', (4, 4))
        prims = [mesh.primitive(name, image) for name, mesh in
                 [('plants', plants), ('iron', self.iron), ('wood', self.wood)]]
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            base, out = root / 'base', root / 'pack'
            source = base / 'zones/235'
            source.mkdir(parents=True)
            (source / 'market.glb').write_bytes(b'original trim')
            (source / 'zone.json').write_bytes(
                b'{"meshes":[{"file":"market.glb", "space":"ffxi"}]}\n')
            life.write_pack(base, out, prims)
            for file in source.iterdir():
                copy = out / 'zones/235' / file.name
                self.assertEqual(copy.read_bytes(), file.read_bytes())
            pack = json.loads((out / 'pack.json').read_bytes())
            self.assertGreater(pack['priority'], 217)
            active = out / pack['zones_dir'] / '235'
            self.assertEqual((active / 'market.glb').read_bytes(),
                             b'original trim')
            config = json.loads((active / 'zone.json').read_bytes())
            self.assertEqual(set(config), {'meshes'})
            self.assertEqual([m['file'] for m in config['meshes']],
                             ['market.glb', 'street.glb'])
            self.assertTrue((active / 'street.glb').read_bytes().startswith(
                b'glTF'))
            with self.assertRaises(FileExistsError):
                life.write_pack(base, out, prims)


if __name__ == '__main__':
    unittest.main()
