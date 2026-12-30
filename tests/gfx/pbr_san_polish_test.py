"""Check Southern San d'Oria's planting beds, hardware and zone manifest."""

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
from pbr import san_detail  # pylint: disable=wrong-import-position
from pbr import san_polish as polish  # pylint: disable=wrong-import-position


class PolishTest(unittest.TestCase):
    """Check the local geometry against the original fixture dimensions."""

    def _points(self, mesh):
        points = np.array([v[0] for v in mesh.verts], dtype=np.float32)
        normals = np.array([v[1] for v in mesh.verts])
        faces = np.array(mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((area * normals[faces[:, 0]]).sum(1) < -1e-6).all())
        return points

    def test_beds_clear_trunk_and_stay_inside_soil(self):
        for index in (121, 1417, 1418):
            plants = polish.garden_parts(dict(name='obj_kadan01', index=index))
            leaves, red, gold = map(self._points, plants)
            self.assertAlmostEqual(leaves[:, 1].max(), -.592, places=5)
            for points in (leaves, red, gold):
                radius = np.linalg.norm(points[:, [0, 2]], axis=1)
                self.assertGreater(radius.min(), .26)
                self.assertLess(radius.max(), .877 * np.cos(np.pi / 8))
                self.assertGreater(points[:, 1].min(), -1.1)
            for flowers in (red, gold):
                self.assertLess(flowers[:, 1].max(), -.751)

    def test_western_beds_clear_the_path_and_steps(self):
        plants = polish.garden_parts(dict(name='mid_04', index=11))
        leaves, red, gold = map(self._points, plants)
        self.assertAlmostEqual(leaves[:, 1].max(), 2.11, places=5)
        for points in (leaves, red, gold):
            clearance = min(san_detail.lawn_clearance(x - 20, z - 20)
                            for x, _, z in points)
            self.assertGreater(clearance, .25)

    def test_hook_and_links_clear_glass(self):
        mesh = bastok_arch.Mesh()
        polish.hanger(mesh)
        points = self._points(mesh)
        # The lowest link enters the metal lid, which ends at -.559.
        below = points[points[:, 1] > -.559]
        self.assertGreater(below[:, 2].min(), -.1)
        chain = points[points[:, 2] < -.2]
        self.assertLess(chain[:, 1].max(), -.559)
        self.assertGreater(chain[:, 1].max(), -.62)
        self.assertLess(chain[:, 1].min(), -1.)

    def test_hinges_stay_between_the_top_and_diagonal_cleats(self):
        mesh = bastok_arch.Mesh()
        polish.hinges(mesh)
        points = self._points(mesh)
        self.assertGreater(points[:, 1].min(), -1.567)
        self.assertLess(abs(points[:, 0]).max(), .45)
        self.assertTrue((points[:, 1] + .81 * points[:, 0] < -.9).all())
        self.assertGreater(points[:, 2].max(), -.783)
        self.assertLess(points[:, 2].min(), -.834)

    def test_gate_has_one_central_shoe_and_an_open_passage(self):
        gate = bastok_arch.Mesh()
        for scale in (1, -1):
            half = bastok_arch.Mesh()
            polish.portcullis(half, center=scale == 1)
            polish.san_arch.place(gate, half, dict(
                pos=(0, 0, 0), rot=(0, 0, 0), scale=(scale, 1, 1)))
        points = self._points(gate)
        self.assertLess(points[:, 1].max(), -7.)
        self.assertLess(abs(points[:, 0]).max(), 2.43)
        centers = np.rint(points[:, 0] / 1.1).astype(int)
        _, counts = np.unique(centers, return_counts=True)
        self.assertEqual(len(counts), 5)
        self.assertEqual(len(set(counts)), 1)

    def test_balcony_straps_clear_crest(self):
        mesh = bastok_arch.Mesh()
        polish.sign(mesh)
        points = self._points(mesh)
        self.assertGreater(abs(points[:, 0]).min(), .563)
        self.assertLess(abs(points[:, 0]).max(), 1.125)

    def test_reject_unknown_mesh_or_placement(self):
        with self.assertRaisesRegex(ValueError, 'Missing reviewed mesh'):
            polish.build([], {})
        models = {'obj_kadan01': dict(subs=[
            dict(mesh_hash=0xfdf2b57a93037410, flags=0)])}
        with self.assertRaisesRegex(ValueError, 'Unexpected placement'):
            polish.build([dict(index=121, name='obj_chair01')], models)

    def test_civic_pack_bytes_and_active_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, game, out = root / 'base', root / 'game', root / 'out'
            names = ['detail.glb', 'trim.glb', 'civic.glb']
            entries = [dict(file=f, space='ffxi') for f in names]
            for folder, count in (('zones', 2), ('civic', 3)):
                source = base / folder / '230'
                source.mkdir(parents=True)
                config = dict(meshes=entries[:count])
                (source / 'zone.json').write_text(
                    json.dumps(config, indent=2), 'utf-8')
                for name in names[:count]:
                    (source / name).write_bytes(name.encode())
            mesh = bastok_arch.Mesh()
            polish.hanger(mesh)
            part = mesh.primitive('iron', Image.new('RGB', (4, 4)))
            with mock.patch.object(polish.zone, 'resolve_zone_dat',
                                   return_value='city') as resolve, \
                    mock.patch.object(polish.zone, 'load_zone_dat',
                                      return_value=([], {}, {}, None)), \
                    mock.patch.object(polish, 'build', return_value=[part]):
                polish.write_pack(game, base, out)
            resolve.assert_called_once_with(str(game), 230)
            for original in base.rglob('*'):
                if original.is_file():
                    copy = out / original.relative_to(base)
                    self.assertEqual(copy.read_bytes(), original.read_bytes())
            info = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual(info['priority'], 220)
            active = out / info['zones_dir'] / '230'
            config = json.loads((active / 'zone.json').read_bytes())
            self.assertEqual(config['meshes'], entries + [
                dict(file='polish.glb', space='ffxi')])
            for name in names:
                self.assertEqual((active / name).read_bytes(), name.encode())
            self.assertEqual((active / 'polish.glb').read_bytes()[:4], b'glTF')
            for target in (out, game / 'new'):
                with self.assertRaises(ValueError):
                    polish.write_pack(game, base, target)
            (base / 'civic/230/zone.json').write_text('{}', 'utf-8')
            with self.assertRaisesRegex(ValueError, 'civic pack'):
                polish.write_pack(game, base, root / 'bad')


if __name__ == '__main__':
    unittest.main()
