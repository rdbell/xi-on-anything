"""Check Windurst timber, bank plants and the grass pack contract."""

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
from pbr import windurst_arch as arch  # pylint: disable=wrong-import-position


def _positions(mesh):
    return np.array([v[0] for v in mesh.verts], dtype=np.float32)


class WindurstArchTest(unittest.TestCase):
    """Check the mesh in the same precision used by Studio."""

    def setUp(self):
        self.wood = bastok_arch.Mesh()
        self.cord = bastok_arch.Mesh()

    def _check_faces(self, mesh):
        points = _positions(mesh)
        normals = np.array([v[1] for v in mesh.verts])
        indices = np.array(mesh.tris)
        a, b, c = points[indices].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue((np.linalg.norm(area, axis=1) > 1e-6).all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((area * normals[indices[:, 0]]).sum(1) < 0).all())

    def test_frames_and_bindings(self):
        arch.pavilion(self.wood, self.cord)
        arch.stall(self.wood, self.cord)
        arch.gate(self.wood, self.cord)
        arch.walkway(self.wood, self.cord, [[(0, 0), (2, 1), (2, 4)]])
        for mesh in (self.wood, self.cord):
            self._check_faces(mesh)
        for _, _, color, _ in self.wood.verts:
            self.assertTrue(.5 <= color[0] <= .65)

    def test_pavilion_follows_outer_bows(self):
        arch.pavilion(self.wood, self.cord)
        points = _positions(self.wood)
        for foot in [(1.4, 0, 4.15), (-2.625, 0, -3.425)]:
            self.assertLess(np.linalg.norm(points - foot, axis=1).min(), .12)
        self.assertGreater(points[:, 1].min(), -3.7)
        self.assertLess(points[:, 1].max(), .05)

    def test_counter_stays_above_shutter_and_inside_jambs(self):
        arch.counter(self.wood, self.cord)
        self._check_faces(self.wood)
        points = _positions(self.wood)
        self.assertLess(abs(points[:, 0]).max(), 1.05)
        self.assertLess(points[:, 1].max(), -4.)
        self.assertGreater(points[:, 2].min(), -.2)
        self.assertFalse(self.cord.tris)

    def test_plant_roots_and_open_river(self):
        blades, leaves = bastok_arch.Mesh(), bastok_arch.Mesh()
        arch.banks(blades, leaves)
        for mesh in (blades, leaves):
            self._check_faces(mesh)
            x, _, z = _positions(mesh).T
            self.assertFalse(((z > 56) & (z < 66) &
                              (x > -12) & (x < -6)).any())
        _, y, z = _positions(blades).T
        for roots, level in [(y[z > 0], 1.5), (y[z < 0], 4.)]:
            self.assertAlmostEqual(roots.max(), level + .19, places=5)
            self.assertLess(roots.min(), level - .5)

    def test_pad_rim_clears_water(self):
        mesh = bastok_arch.Mesh()
        arch.pad(mesh, np.array([0., 1.482, 0.]), .29, .5)
        self._check_faces(mesh)
        self.assertTrue(all(n[1] < 0 for _, n, _, _ in mesh.verts))
        self.assertTrue((_positions(mesh)[:, 1] < 1.5).all())

    def test_reject_unreviewed_source_mesh(self):
        name = 'wi_h_tent00'
        models = {name: dict(subs=[dict(mesh_hash=0, flags=0)])}
        with self.assertRaisesRegex(ValueError, 'Unknown mesh'):
            arch.build(([dict(name=name)], models, {}, None))

    def test_pack_preserves_tufts_and_adds_only_zone_mesh(self):
        arch.stall(self.wood, self.cord)
        prim = self.wood.primitive('wood', Image.new('RGB', (4, 4)))
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, out = root / 'grass', root / 'out'
            folder = base / 'zones' / '241'
            folder.mkdir(parents=True)
            config = dict(terrain_y=20, short_grass=True,
                          marsh_grass=['d138df29b58c6e00'])
            (folder / 'zone.json').write_text(json.dumps(config), 'utf-8')
            (folder / 'marsh.png').write_bytes(b'original grass map')
            arch.write_pack(base, out, [prim])
            zone = out / 'zones' / '241'
            self.assertEqual((zone / 'marsh.png').read_bytes(),
                             (folder / 'marsh.png').read_bytes())
            config['meshes'] = [dict(file='woods.glb', space='ffxi')]
            actual = json.loads((zone / 'zone.json').read_text('utf-8'))
            self.assertEqual(actual, config)
            self.assertEqual({p.relative_to(out).as_posix()
                              for p in out.rglob('*') if p.is_file()},
                             {'pack.json', 'zones/241/zone.json',
                              'zones/241/woods.glb', 'zones/241/marsh.png'})
            (folder / 'other.glb').touch()
            with self.assertRaisesRegex(ValueError, 'grass pack'):
                arch.write_pack(base, root / 'another', [prim])


if __name__ == '__main__':
    unittest.main()
