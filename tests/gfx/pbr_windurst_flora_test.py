"""Check the Windurst Woods plantings, timber and additive pack."""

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
from pbr import windurst_flora as flora  # pylint: disable=wrong-import-position


def _points(mesh):
    return np.array([v[0] for v in mesh.verts], dtype=np.float32)


class WindurstFloraTest(unittest.TestCase):
    """Exercise the profiles without game data."""

    def setUp(self):
        self.wood = bastok_arch.Mesh()
        self.cord = bastok_arch.Mesh()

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

    def test_plants_clear_the_river_and_gate(self):
        plants = [bastok_arch.Mesh() for _ in range(3)]
        flora.planting(*plants)
        for mesh in plants:
            self._check_faces(mesh)
            x, _, z = _points(mesh).T
            river = (z > 56) & (z < 67) & (x > -13.5) & (x < -3)
            gate = (x > 110) & (abs(z + 40) < 3.5)
            self.assertFalse(river.any())
            self.assertFalse(gate.any())
        x, y, z = _points(plants[0]).T
        pavilion = (x > 12) & (x < 18) & (z < -50)
        self.assertGreater(y[pavilion].max(), 2.)
        self.assertLess(y[pavilion].min(), 1.5)
        self.assertLess(sum(len(m.tris) for m in plants), 18000)

    def test_walks_leave_the_junction_open(self):
        flora.walks(self.wood, self.cord)
        for mesh in (self.wood, self.cord):
            self._check_faces(mesh)
            x, y, z = _points(mesh).T
            self.assertFalse(((x > 48) & (x < 68) & (abs(z - 100) < 2)).any())
            span = (z > 54) & (z < 56) & (x > -13) & (x < -5)
            self.assertTrue((y[span] > -4.30).all())
        self.assertTrue(all(.52 <= v[2][0] <= .61 for v in self.wood.verts))

    def test_auction_ribs_end_above_the_paper(self):
        flora.lantern(self.wood, self.cord, 1.)
        for mesh in (self.wood, self.cord):
            self._check_faces(mesh)
            x, y, z = _points(mesh).T
            self.assertLess(y.max(), -6.78)
            self.assertLess(np.hypot(x, z + .288).max(), .13)

    def test_stall_and_bottle_rack(self):
        flora.lantern(self.wood, self.cord, .5)
        for mesh in (self.wood, self.cord):
            _, y, _ = _points(mesh).T
            self.assertLess(y.max(), -3.12)
            self.assertGreater(y.min(), -3.4)
        flora.shelves(self.wood, self.cord)
        for mesh in (self.wood, self.cord):
            self._check_faces(mesh)
            for height in (.481, .959, 1.438):
                self.assertTrue((abs(_points(mesh)[:, 1] + height) < .03).any())

    def test_reject_unknown_terrain(self):
        models = {'wi_hand20': dict(subs=[dict(mesh_hash=0, flags=0)])}
        with self.assertRaisesRegex(ValueError, 'Unknown mesh'):
            flora.build(([], models, {}, None))

    def test_pack_preserves_grass_and_timber(self):
        flora.shelves(self.wood, self.cord)
        prim = self.wood.primitive('wood', Image.new('RGB', (4, 4)))
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, out = root / 'timber', root / 'out'
            src = base / 'zones' / '241'
            src.mkdir(parents=True)
            cfg = dict(terrain_y=20, short_grass=True,
                       marsh_grass=['d138df29b58c6e00'],
                       meshes=[dict(file='woods.glb', space='ffxi')])
            (src / 'zone.json').write_text(json.dumps(cfg), 'utf-8')
            (src / 'marsh.png').write_bytes(b'grass map')
            (src / 'woods.glb').write_bytes(b'original timber')
            flora.write_pack(base, out, [prim])
            dst = out / 'zones' / '241'
            for name in ('marsh.png', 'woods.glb'):
                self.assertEqual((src / name).read_bytes(),
                                 (dst / name).read_bytes())
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            self.assertGreater(info['priority'], 218)
            cfg['meshes'].append(dict(file='flora.glb', space='ffxi'))
            self.assertEqual(json.loads((dst / 'zone.json').read_text('utf-8')),
                             cfg)
            self.assertEqual((dst / 'flora.glb').read_bytes()[:4], b'glTF')
            with self.assertRaisesRegex(ValueError, 'timber and reeds'):
                flora.write_pack(out, root / 'other', [prim])


if __name__ == '__main__':
    unittest.main()
