"""Check Bastok flue profiles, door clearance and the combined zone pack."""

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
from pbr import bastok_polish as polish  # pylint: disable=wrong-import-position


class BastokPolishTest(unittest.TestCase):
    """Check the geometry in the same precision as the exported vertices."""

    def _check(self, mesh):
        points = np.array([v[0] for v in mesh.verts], dtype=np.float32)
        normals = np.array([v[1] for v in mesh.verts])
        faces = np.array(mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        self.assertTrue(((cross * normals[faces[:, 0]]).sum(1) < -1e-6).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        return points

    def test_bands_grip_both_ends_of_each_taper(self):
        for name, lip, top, bottom, length in (
                ('shop_b', (7.4511, -17.1878, -.0041), .404, .544, 2.392),
                ('big_pipe', (.0148, -54.1667, .0526), 1.542, 1.84, 11.261),
                ('shp_prt1_m', (15.8656, -12.5302, 0.), .564, .656, 4.184)):
            with self.subTest(name=name):
                mesh = bastok_arch.Mesh()
                polish.chimney(mesh, name)
                points = self._check(mesh) - lip
                radius = np.linalg.norm(points[:, [0, 2]], axis=1)
                y = points[:, 1]
                self.assertLess(y.min(), -top)
                self.assertLess(y.max(), length)
                for t in (.023, .958):
                    band = radius[abs(y / length - t) < .04]
                    surface = top + (bottom - top) * t
                    self.assertLess(band.min(), surface)
                    self.assertGreater(band.max(), surface + .08 * top)

    def test_fittings_leave_each_door_leaf_clear(self):
        for louvred, height in ((False, 1.399), (True, 1.6)):
            iron, brass, wood = [bastok_arch.Mesh() for _ in range(3)]
            polish.jamb(iron, brass, wood, louvred)
            for mesh in (iron, brass, wood):
                points = self._check(mesh)
                faces = points[np.array(mesh.tris)]
                outside = (faces[:, :, 0] >= 0).all(1)
                above = (faces[:, :, 1] <= -height + .0001).all(1)
                self.assertTrue((outside | above).all())
            ring = np.array([v[0] for v in brass.verts])
            self.assertTrue((ring[:, 2] < (-.226 if louvred else -.051)).all())
            self._check_wood(wood)

    def _check_wood(self, mesh):
        colors = np.array([v[2][:3] for v in mesh.verts])
        self.assertTrue(((colors >= .50) & (colors <= .55)).all())

    def test_shutters_stay_on_the_two_sloping_faces(self):
        wood = bastok_arch.Mesh()
        polish.shutters(wood)
        x, y, z = self._check(wood).T
        self._check_wood(wood)
        self.assertTrue(((y < -3.45) & (y > -4.3)).all())
        self.assertTrue((abs(z) > 4.35).all())
        self.assertTrue(((x < 8.8) | (x > 11.65)).all())
        self.assertEqual((z > 0).sum(), (z < 0).sum())

    def test_blades_repeat_and_meet_the_joint(self):
        plants = [bastok_arch.Mesh() for _ in range(3)]
        for mesh, seed in zip(plants, (235, 235, 236)):
            polish.tuft(mesh, (-203.56, 2.012, -140.25), seed, .29)
        first, repeat, other = map(self._check, plants)
        np.testing.assert_array_equal(first, repeat)
        self.assertFalse(np.array_equal(first, other))
        self.assertGreater(first[:, 1].min(), 1.62)
        self.assertAlmostEqual(first[:, 1].max(), 2.012, places=5)
        self.assertLess(first[:, 0].max(), -203.2)

    def test_unreviewed_flue_rejected(self):
        models = {'shp_prt1_m': {'subs': [dict(mesh_hash=0)]}}
        with self.assertRaisesRegex(ValueError, 'Unexpected mesh'):
            polish.build(([], models, {}, None), [])

    def test_pack_keeps_both_source_manifests_and_meshes(self):
        meshes = [bastok_arch.Mesh() for _ in range(4)]
        polish.jamb(*meshes[:3], louvred=False)
        polish.tuft(meshes[3], (0., 0., 0.), 235, .2)
        image = Image.new('RGB', (4, 4))
        prims = [m.primitive(str(i), image) for i, m in enumerate(meshes)]
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            base, out = root / 'base', root / 'out'
            entries = [dict(file='market.glb', space='ffxi'),
                       dict(file='street.glb', space='ffxi', double_sided=True)]
            for name, count in (('zones', 1), ('combined', 2)):
                source = base / name / '235'
                source.mkdir(parents=True)
                data = json.dumps(dict(meshes=entries[:count]), indent=4)
                (source / 'zone.json').write_bytes(data.encode())
                for entry in entries[:count]:
                    (source / entry['file']).write_bytes(entry['file'].encode())
            polish.write_pack(base, out, prims)
            for file in base.glob('*/235/*'):
                copy = out / file.relative_to(base)
                self.assertEqual(copy.read_bytes(), file.read_bytes())
            pack = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual(pack['priority'], 220)
            active = out / pack['zones_dir'] / '235'
            for entry in entries:
                file = active / entry['file']
                self.assertEqual(file.read_bytes(), entry['file'].encode())
            config = json.loads((active / 'zone.json').read_bytes())
            entries.append(dict(file='fittings.glb', space='ffxi',
                                double_sided=True))
            self.assertEqual(config, dict(meshes=entries))
            self.assertTrue((active / 'fittings.glb').read_bytes().startswith(
                b'glTF'))
            with self.assertRaises(FileExistsError):
                polish.write_pack(base, out, prims)
            (base / 'combined/235/zone.json').write_bytes(b'{"meshes":[]}')
            with self.assertRaisesRegex(ValueError, 'street details'):
                polish.write_pack(base, root / 'bad', prims)


if __name__ == '__main__':
    unittest.main()
