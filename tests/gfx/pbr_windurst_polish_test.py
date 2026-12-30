"""Check Windurst waterlines, roof trim and the additive zone pack."""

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
from pbr import windurst_polish as trim  # pylint: disable=wrong-import-position


def _points(mesh):
    return np.array([v[0] for v in mesh.verts], dtype=np.float32)


class WindurstPolishTest(unittest.TestCase):
    """Exercise the profiles without a game installation."""

    def _check_faces(self, mesh):
        points = _points(mesh)
        normals = np.array([v[1] for v in mesh.verts])
        indices = np.array(mesh.tris)
        a, b, c = points[indices].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue((np.linalg.norm(area, axis=1) > 1e-6).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((area * normals[indices[:, 0]]).sum(1) < 0).all())

    def test_banks_leave_the_reflection_open(self):
        banks = [bastok_arch.Mesh() for _ in range(4)]
        trim.banks(*banks)
        for mesh in banks:
            self._check_faces(mesh)
            x, _, z = _points(mesh).T
            self.assertFalse(((z > 0) & (x > -12.) & (x < -10.)).any())
            self.assertFalse(((z > 56) & (z < 67) &
                              (x > -12.6) & (x < -4.5)).any())

    def test_blossoms_sit_on_pads_above_the_water(self):
        petals, gold, leaves, stones = (bastok_arch.Mesh() for _ in range(4))
        trim.banks(petals, gold, leaves, stones)
        pads = _points(leaves)
        original = [(-13.02, 1.482, 61), (-3.55, 1.482, 62.9),
                    (-6.85, 1.482, 69)]
        centers = np.vstack([pads, original])
        for level in (1.5, 4.):
            points = _points(petals)
            blooms = points[(points[:, 2] > 0) == (level == 1.5)]
            self.assertAlmostEqual(blooms[:, 1].max(), level - .018, places=5)
            bases = blooms[np.isclose(blooms[:, 1], level - .018)]
            for base in np.unique(bases, axis=0):
                distance = np.linalg.norm(centers - base, axis=1)
                self.assertLess(distance.min(), 1e-5)
            _, y, z = _points(stones).T
            bank = y[(z > 0) == (level == 1.5)]
            self.assertGreater(bank.max(), level)
            self.assertLess(bank.min(), level)

    def test_trim_keeps_the_walk_and_stall_clear(self):
        for recipe, clearance in [(trim.arch, 4.34), (trim.posts, 3.9),
                                  (trim.pavilion, 2.), (trim.stall, 1.4),
                                  (trim.gate, 2.7)]:
            with self.subTest(recipe=recipe.__name__):
                wood, cord = bastok_arch.Mesh(), bastok_arch.Mesh()
                recipe(wood, cord)
                for mesh in (wood, cord):
                    self._check_faces(mesh)
                    self.assertLess(_points(mesh)[:, 1].max(), -clearance)
                for vertex in wood.verts:
                    self.assertTrue(.54 <= vertex[2][0] <= .60)

    def test_triangle_budget(self):
        banks = [bastok_arch.Mesh() for _ in range(4)]
        trim.banks(*banks)
        total = sum(len(m.tris) for m in banks)
        for recipe, count in [(trim.pavilion, 2), (trim.stall, 1),
                              (trim.arch, 5), (trim.posts, 3),
                              (trim.gate, 1)]:
            wood, cord = bastok_arch.Mesh(), bastok_arch.Mesh()
            recipe(wood, cord)
            total += count * (len(wood.tris) + len(cord.tris))
        self.assertLessEqual(total, 22000)

    def test_refuse_unfamiliar_bank(self):
        models = {'wi_hand20': dict(subs=[dict(mesh_hash=0, flags=0)])}
        with self.assertRaisesRegex(ValueError, 'Unknown mesh'):
            trim.build(([], models, {}, None))

    def test_pack_preserves_the_flora_manifest_and_assets(self):
        wood = bastok_arch.Mesh()
        trim.posts(wood, bastok_arch.Mesh())
        prim = wood.primitive('wood', Image.new('RGB', (4, 4)))
        with tempfile.TemporaryDirectory() as temp:
            base = pathlib.Path(temp) / 'flora'
            out = pathlib.Path(temp) / 'out'
            src = base / 'zones' / '241'
            src.mkdir(parents=True)
            cfg = dict(terrain_y=20, short_grass=True,
                       marsh_grass=['d138df29b58c6e00'],
                       meshes=[dict(file='woods.glb', space='ffxi'),
                               dict(file='flora.glb', space='ffxi')])
            original = json.dumps(cfg) + '\n'
            (src / 'zone.json').write_text(original, 'utf-8')
            assets = ('marsh.png', 'woods.glb', 'flora.glb')
            for name in assets:
                (src / name).write_bytes(name.encode())
            trim.write_pack(base, out, [prim])
            dst = out / 'zones' / '241'
            for name in assets:
                self.assertEqual((dst / name).read_bytes(), name.encode())
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            self.assertEqual(info['priority'], 220)
            self.assertEqual((dst / 'polish.glb').read_bytes()[:4], b'glTF')
            entry = ', {"file": "polish.glb", "space": "ffxi"}'
            manifest = (dst / 'zone.json').read_text('utf-8')
            self.assertEqual(manifest.count(entry), 1)
            self.assertEqual(manifest.replace(entry, ''), original)
            with self.assertRaisesRegex(ValueError, 'flora and craft'):
                trim.write_pack(out, base.parent / 'other', [prim])


if __name__ == '__main__':
    unittest.main()
