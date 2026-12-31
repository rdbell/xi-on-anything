"""Check the Windurst Waters pack without a game installation."""

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
# pylint: disable-next=wrong-import-position
from pbr import windurst_waters as water


def _points(mesh):
    return np.array([v[0] for v in mesh.verts], dtype=np.float32)


def _fixtures():
    models = {name: dict(subs=[dict(mesh_hash=key, flags=0)])
              for name, key in water.HOSTS.items()}
    objects = []
    for name, x, z, count in [
            ('wi_s_yane', -62, 26, 1), ('wi_s_yane', -75, -2, 1),
            ('wi_k_ramp', -70, 30, 4), ('wi_k_tubo01', -72, 22.4, 2),
            ('wi_k_tubo03', -73.5, 22.7, 1)]:
        for i in range(count):
            objects.append(dict(name=name, pos=(x + .1 * i, 0., z),
                                rot=(0., .4, 0.), scale=(1., 1., 1.)))
    return objects, models


class WindurstWatersTest(unittest.TestCase):
    """Check foliage, fittings, waterlines and the first zone manifest."""

    def test_cutout_edges_stay_flat(self):
        sheet = Image.new('RGBA', (9, 9))
        for x in range(2, 7):
            for y in range(2, 7):
                sheet.putpixel((x, y), (30 * x, 17 * y, 0, 136))
        before = sheet.tobytes()
        normals = np.array(water.relief(sheet))
        self.assertEqual(sheet.tobytes(), before)
        self.assertTrue((normals[:3] == [128, 128, 255]).all())
        self.assertTrue((normals[:, 6:] == [128, 128, 255]).all())
        self.assertLess(normals[4, 4, 0], 128)
        self.assertGreater(normals[4, 4, 1], 128)

    def test_material_scope_and_existing_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            out = base / 'materials'
            for name, pack, meshes in water.RETAINED:
                src = base / pack / 'pack' / 'materials'
                src.mkdir(parents=True, exist_ok=True)
                for mesh in meshes:
                    key = f'{water.SHEETS[name]:016x}-{mesh:016x}'
                    (src / f'{key}.mat').write_bytes(b'keep_alpha=1\n')
                    (src / f'{key}_normal.dds').write_bytes(b'original')
            textures = {('model', k): (v, 8, 8, bytes(256))
                        for k, v in water.SHEETS.items()}
            models = {'tree': dict(subs=[
                dict(tex_key=('model', 'win_w01c'), mesh_hash=32),
                dict(tex_key=('model', 'win_w01c'), mesh_hash=0),
                dict(tex_key=('model', 'win_w01c'),
                     mesh_hash=0xb65fd1464b7787a6),
                dict(tex_key=('model', 'other'), mesh_hash=123)])}
            water.materials(out, base, models, textures)
            hashes = {p.name[:16] for p in out.iterdir()}
            self.assertEqual(len(hashes), 11)
            self.assertEqual(hashes, {f'{k:016x}'
                                     for k in water.SHEETS.values()})
            self.assertFalse(list(out.glob('*_albedo*')))
            fixed = '65db1b36d222c505-0000000000000020'
            self.assertIn('source_cutout=1',
                          (out / f'{fixed}.mat').read_text('utf-8'))
            self.assertEqual(len(list(out.glob(f'{fixed}_*'))), 1)
            self.assertFalse(list(out.glob('*-0000000000000000*')))
            bark = '65db1b36d222c505-b65fd1464b7787a6'
            self.assertEqual((out / f'{bark}_normal.dds').read_bytes(),
                             b'original')
            self.assertFalse((out / f'{bark}_normal.png').exists())

    def test_marsh_bytes_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            out = base / 'new'
            out.mkdir()
            cfg = dict(terrain_y=20, short_grass=True,
                       marsh_grass=['4fa59474c8e28e3f'])
            (base / 'zone.json').write_text(json.dumps(cfg), 'utf-8')
            (base / 'marsh.png').write_bytes(b'original')
            with self.assertRaisesRegex(ValueError, 'grass map'):
                water.terrain(base, out)
            digest = hashlib.sha256(b'original').hexdigest()
            with mock.patch.object(water, '_MARSH', digest):
                water.terrain(base, out)
            self.assertEqual((out / 'marsh.png').read_bytes(), b'original')
            actual = json.loads((out / 'zone.json').read_text('utf-8'))
            self.assertEqual(actual.pop('meshes'),
                             [dict(file='waters.glb', space='ffxi')])
            self.assertEqual(actual, cfg)
            (base / 'other.glb').touch()
            with self.assertRaisesRegex(ValueError, 'grass pack'):
                water.terrain(base, out)

    def test_lotuses_follow_both_waterlines(self):
        meshes = [bastok_arch.Mesh() for _ in range(5)]
        water.banks(*meshes)
        pads, petals, _, stones, _ = map(_points, meshes)
        for level in (0., 2.5):
            bases = petals[np.isclose(petals[:, 1], level - .021)]
            self.assertTrue(len(bases))
            for base in np.unique(bases, axis=0):
                self.assertTrue(np.any((pads == base).all(axis=1)))
            shore = stones[np.abs(stones[:, 1] - level) < 1.]
            self.assertLess(shore[:, 1].min(), level)
            self.assertGreater(shore[:, 1].max(), level)
        for mesh in meshes:
            x, _, z = _points(mesh).T
            self.assertFalse(((x > 84.5) & (x < 90.) &
                              (z > 39.) & (z < 53.)).any())

    def test_geometry_and_budget(self):
        meshes = [bastok_arch.Mesh() for _ in range(7)]
        wood, cord, leaves, petals, gold, stones, grass = meshes
        water.craft(*_fixtures(), wood, cord)
        water.gardens(leaves, petals, grass)
        water.banks(leaves, petals, gold, stones, grass)
        self.assertLessEqual(sum(len(m.tris) for m in meshes), 38000)
        self.assertTrue(all(.5 <= v[2][0] <= .58 for v in wood.verts))
        for mesh in meshes:
            ids = np.array(mesh.tris)
            a, b, c = _points(mesh)[ids].transpose(1, 0, 2)
            normals = np.array([v[1] for v in mesh.verts])
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            area = np.cross(b - a, c - a)
            self.assertTrue(((area * normals[ids[:, 0]]).sum(1) < 0).all())

    def test_refuse_unknown_host_and_unsafe_output(self):
        objects, models = _fixtures()
        models['wi_s_yane']['subs'][0]['mesh_hash'] = 0
        with self.assertRaisesRegex(ValueError, 'wi_s_yane'):
            water.craft(objects, models, bastok_arch.Mesh(),
                        bastok_arch.Mesh())
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            game, verdure = base / 'game', base / 'verdure'
            for out in (base, game / 'pack', verdure / 'pack'):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    water.bake(game, verdure, out)


if __name__ == '__main__':
    unittest.main()
