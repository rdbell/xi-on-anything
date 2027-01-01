"""Check the Windurst district pack without a game installation."""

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
from pbr import windurst_sister as sister  # pylint: disable=wrong-import-position


def _parts():
    mesh = bastok_arch.Mesh()
    mesh.face(np.array([(0., 0, 0), (1, 0, 0), (0, 1, 0)]),
              [(0, 0), (1, 0), (0, 1)], False, 1.)
    part = mesh.primitive('stone', Image.new('RGB', (8, 8), 'white'))
    part['hide'] = dict(mesh_hash='435e6d9c9896d506',
                        tex_hash='c885b4f25b76a57b')
    return [part]


class SisterTest(unittest.TestCase):
    """Exercise the two zones' shared mesh and material contracts."""

    def _check(self, mesh):
        p = np.array([v[0] for v in mesh.verts])
        normals = np.array([v[1] for v in mesh.verts])
        indices = np.array(mesh.tris)
        a, b, c = p[indices].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((np.linalg.norm(cross, axis=1) > 1e-7).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((cross * normals[indices[:, 0]]).sum(1) < 0).all())
        return p.T

    def test_rounded_trunk_keeps_uv_seams_closed(self):
        face = np.array([[1., 0, 0, 1, 0, 0, 255, 0, 0],
                         [0., 1, 0, 0, 1, 0, 255, 1, 0],
                         [1., 0, 1, 1, 0, 0, 255, 0, 1]])
        other = face[[1, 0, 2]].copy()
        other[2, 2] = -1
        other[:, 7] += 2
        rows = sister.rounded(np.stack([face, other]))
        np.testing.assert_allclose(np.linalg.norm(rows[:, :, 3:6], axis=2), 1)
        sides = rows.reshape(2, -1, 9)
        edges = [np.unique(side[side[:, 2] == 0], axis=0) for side in sides]
        a, b = edges
        self.assertGreater(len(a), 2)
        np.testing.assert_allclose(a[:, :7], b[:, :7])
        np.testing.assert_allclose(b[:, 7] - a[:, 7], 2)
        self.assertGreater((a[:, 0] + a[:, 1]).max(), 1.)
        np.testing.assert_allclose(a[[0, -1]], face[[1, 0]])

    def test_ship_clearance(self):
        meshes = {k: bastok_arch.Mesh() for k in
                  ('wood', 'rope', 'brass', 'iron')}
        sister.harbor(meshes)
        for mesh in meshes.values():
            x, y, z = self._check(mesh)
            self.assertTrue((y < -2.7).all())
            self.assertTrue((x > 6.25).all())
            self.assertTrue((z < 12.7).all())
        _, y, _ = self._check(meshes['rope'])
        self.assertGreater(y.max(), -2.86)

    def test_lawn_height(self):
        points = [(0, 0, 0), (2, -2, 0), (0, -4, 2)]
        item = dict(name='bank', pos=(5, 2, 9), rot=(0, 0, 0), scale=(1,) * 3)
        part = dict(mesh_hash=17, flags=0, verts=[(p,) for p in points],
                    tris=[(0, 1, 2)])
        models = {'bank': dict(subs=[part])}
        sample = sister.ground([item], models, {'bank': 17})
        np.testing.assert_allclose(sample(5.5, 9.5), [5.5, .5, 9.5])
        with self.assertRaises(ValueError):
            sample(8, 11)
        with self.assertRaises(ValueError):
            sister.ground([item], models, {'bank': 18})

    def test_ground_color_survives_zero_alpha(self):
        tile = Image.new('RGBA', (8, 8), (120, 160, 80, 0))
        tile.putpixel((7, 7), (120, 160, 80, 136))
        maps = sister.loam(tile)
        self.assertEqual(set(maps), {'albedo', 'normal', 'orm'})
        rgb = np.asarray(maps['albedo'])
        self.assertEqual(rgb.shape, (32, 32, 4))
        self.assertEqual(rgb[0, 0, 3], 0)
        self.assertGreater(rgb[-1, -1, 3], 0)
        opaque = sister.loam(tile.convert('RGB').convert('RGBA'))
        np.testing.assert_array_equal(rgb[:, :, :3],
                                      np.asarray(opaque['albedo'])[:, :, :3])
        self.assertGreater(np.ptp(np.asarray(maps['normal'])[:, :, 0]), 0)
        ao, rough, metal = np.asarray(maps['orm']).transpose(2, 0, 1)
        self.assertGreater(np.ptp(ao), 0)
        self.assertGreater(rough.min(), 180)
        self.assertFalse(metal.any())

    def test_first_manifest_preserves_marsh(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            src = root / 'terrain' / 'zones' / '239'
            src.mkdir(parents=True)
            cfg = dict(terrain_y=20, short_grass=True,
                       marsh_grass=['d6e60d9d5e08a6ba'])
            (src / 'zone.json').write_text(json.dumps(cfg), 'utf-8')
            (src / 'marsh.png').write_bytes(b'original mask')
            sister.write_zone(root / 'pack', root / 'terrain', 239, _parts())
            dest = root / 'pack' / 'zones' / '239'
            data = json.loads((dest / 'zone.json').read_text('utf-8'))
            mask = (dest / 'marsh.png').read_bytes()
            self.assertEqual(mask, b'original mask')
            self.assertEqual(data.pop('hide'), [_parts()[0]['hide']])
            meshes = data.pop('meshes')
            self.assertEqual(data, cfg)
            self.assertEqual(len(meshes), 1)
            for mesh in meshes:
                self.assertEqual(mesh['space'], 'ffxi')
                header = (dest / mesh['file']).read_bytes()[:4]
                self.assertEqual(header, b'glTF')
            self.assertNotIn('emissive', meshes[0])
            (src / 'zone.json').write_text('{}', 'utf-8')
            with self.assertRaisesRegex(ValueError, 'grass'):
                sister.write_zone(root / 'bad', root / 'terrain', 239, _parts())

    def test_port_uses_its_own_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            parts = _parts()
            sister.write_zone(root, root / 'absent', 240, parts)
            target = root / 'zones' / '240'
            cfg = json.loads((target / 'zone.json').read_text('utf-8'))
            self.assertEqual(set(cfg), {'meshes', 'hide', 'lights'})
            self.assertEqual(len(cfg['lights']), 1)
            self.assertNotIn('emissive', cfg['meshes'][0])
            self.assertFalse((target / 'marsh.png').exists())
            self.assertEqual(cfg['hide'], [parts[0]['hide']])

    def test_district_materials(self):
        self.assertEqual(sister.SHEETS, {
            't_win00c': 0x1e8005b6ba132a83,
            't_win15c': 0xd6f45c1b62f1c90f,
        })

    def test_unsafe_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            game, base = root / 'game', root / 'terrain'
            for out in (root, game / 'pack', base / 'pack'):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    sister.build(game, base, out, None)


if __name__ == '__main__':
    unittest.main()
