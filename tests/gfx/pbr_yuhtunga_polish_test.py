"""Check Yuhtunga's trunk and bank additions without a game install."""

import json
import pathlib
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
# pylint: disable-next=wrong-import-position
from pbr import yuhtunga_polish as polish


def _textures():
    raw = bytes((92, 126, 67, 255)) * (128 * 256)
    return {('model', name): (1, 128, 256, raw)
            for name in ('yu_w02c', 'yu_w03c', 'yu_w17c', 'kabe_ki', 'iwa')}


def _banks(path):
    folder = path / 'zones' / '123'
    folder.mkdir(parents=True)
    manifest = dict(terrain_y=30., marsh_grass=['ed87449e9573b67d'],
                    meshes=[dict(file='beds.glb', space='ffxi'),
                            dict(file='detail.glb', space='ffxi', wet=False)])
    (folder / 'zone.json').write_text(json.dumps(manifest), encoding='utf-8')
    for name in ('beds.glb', 'detail.glb', 'marsh.png'):
        (folder / name).write_bytes(name.encode())
    return manifest


class YuhtungaPolishTest(unittest.TestCase):
    """Exercise the full layout with synthetic plant and wood sheets."""

    @classmethod
    def setUpClass(cls):
        cls.parts = polish.build(_textures())

    def test_rosette_straddles_bark_and_spreads_in_three_dimensions(self):
        mesh = types.SimpleNamespace(verts=[], tris=[])
        polish.rosette(mesh, (0., 0., 0.), 0., 1., np.random.default_rng(5))
        points, _, _, uv = map(np.asarray, zip(*mesh.verts))
        self.assertTrue((points[uv[:, 1] > .99, 0] < 0).all())
        self.assertTrue((points[uv[:, 1] < .01, 0] > 0).all())
        self.assertLess(points[:, 1].min(), -.5)
        self.assertGreater(points[:, 1].max(), .25)
        self.assertGreater(np.ptp(points[:, 2]), 1.)

    def test_geometry_and_budget(self):
        count = sum(len(part['tris']) for part in self.parts)
        self.assertGreaterEqual(count, 12000)
        self.assertLessEqual(count, 24000)
        for part in self.parts:
            with self.subTest(mesh=part['node_name']):
                points, normals, colors, uv = map(np.asarray,
                                                  zip(*part['verts']))
                self.assertTrue(np.isfinite(points).all())
                self.assertTrue(np.isfinite(uv).all())
                self.assertTrue(((colors >= 0) & (colors <= 1)).all())
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
                faces = points[part['tris']]
                edges = faces[:, 1:] - faces[:, :1]
                cross = np.cross(edges[:, 0], edges[:, 1])
                self.assertGreater(np.linalg.norm(cross, axis=1).min(), 1e-8)

    def test_clearing_stays_on_the_land_side_of_the_pool_rocks(self):
        for part in self.parts:
            positions = np.array([v[0] for v in part['verts']])
            clearing = positions[positions[:, 0] > 350]
            self.assertGreater(len(clearing), 0)
            self.assertLess(clearing[:, 2].max(), 248)
            self.assertGreater(clearing[:, 0].min(), 382)

    def test_only_the_fronds_use_cutouts(self):
        materials = {part['mat_name']: part['alpha_test']
                     for part in self.parts}
        self.assertEqual(materials, dict(crowns=True, shoots=False, wood=False,
                                         stones=False, ginger=False))
        for part in self.parts:
            self.assertTrue(part['albedo_png'].startswith(b'\x89PNG'))
            self.assertEqual(part['metallic'], 0)
            self.assertEqual(part['roughness'], 1)

    def test_rejects_an_existing_output_with_other_materials(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp) / 'banks'
            out = pathlib.Path(tmp) / 'out'
            _banks(base)
            (out / 'materials').mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                polish.write_pack(base, out, self.parts)
            self.assertFalse((out / 'pack.json').exists())

    def test_pack_preserves_banks_and_has_no_texture_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp) / 'banks'
            out = pathlib.Path(tmp) / 'out'
            manifest = _banks(base)
            polish.write_pack(base, out, self.parts)
            config = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual(config['priority'], 220)
            folder = out / 'zones' / '123'
            self.assertEqual({p.name for p in out.iterdir()},
                             {'zones', 'pack.json'})
            self.assertEqual(list((out / 'zones').iterdir()), [folder])
            self.assertEqual({p.name for p in folder.iterdir()},
                             {'beds.glb', 'detail.glb', 'marsh.png',
                              'zone.json', 'polish.glb'})
            for name in ('beds.glb', 'detail.glb', 'marsh.png'):
                self.assertEqual((folder / name).read_bytes(), name.encode())
            zone = json.loads((folder / 'zone.json').read_bytes())
            self.assertEqual(zone['meshes'].pop(),
                             dict(file='polish.glb', space='ffxi', wet=False))
            self.assertEqual(zone, manifest)
            with self.assertRaises(ValueError):
                polish.write_pack(out, base / 'duplicate', self.parts)
            with self.assertRaises(FileExistsError):
                polish.write_pack(base, out, self.parts)


if __name__ == '__main__':
    unittest.main()
