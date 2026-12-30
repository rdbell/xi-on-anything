"""Check San d'Oria trim, placement and zone pack isolation."""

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
from pbr import san_arch as arch  # pylint: disable=wrong-import-position


class SanArchTest(unittest.TestCase):
    """Check the same winding and precision used by the zone mesh."""

    def setUp(self):
        self.mesh = arch.bastok_arch.Mesh()

    def _check(self, mesh):
        points = np.array([v[0] for v in mesh.verts], dtype=np.float32)
        normals = np.array([v[1] for v in mesh.verts])
        faces = np.array(mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        areas = np.cross(b - a, c - a)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((areas * normals[faces[:, 0]]).sum(1) < -1e-6).all())
        return points

    def test_stall_hem_and_seasoned_timber(self):
        cloth = arch.bastok_arch.Mesh()
        arch.stall(cloth, self.mesh)
        arch.cleats(self.mesh)
        self._check(self.mesh)
        shades = np.array([v[2][:3] for v in self.mesh.verts])
        self.assertGreaterEqual(shades.min(), .5)
        self.assertLessEqual(shades.max(), .6)
        points = self._check(cloth)
        for sign in (-1, 1):
            edge = points[points[:, 0] * sign > 2.4]
            self.assertGreater(np.ptp(edge[:, 2]), 5)
            self.assertGreater(np.ptp(edge[:, 1]), .4)
            self.assertLess(edge[:, 1].max(), -.96)

    def test_banner_folds_clear_the_source_and_keep_the_crest(self):
        rod = arch.bastok_arch.Mesh()
        arch.banner(self.mesh, rod)
        points = self._check(self.mesh)
        uv = np.array([v[3] for v in self.mesh.verts])
        np.testing.assert_allclose(uv.min(0), [1 / 128, .25])
        np.testing.assert_allclose(uv.max(0), [63 / 128, .998])
        bands = uv[np.array(self.mesh.tris), 1]
        self.assertTrue(((bands.max(1) < .65) | (bands.min(1) > .92)).all())
        self.assertGreater(abs(points[:, 2]).min(), .051)
        self.assertGreater(points[:, 1].max(), 4.69)
        self.assertGreater(np.ptp(abs(points[:, 2])), .05)
        ends = self._check(rod)
        self.assertLess(ends[:, 0].min(), points[:, 0].min())
        self.assertGreater(ends[:, 0].max(), points[:, 0].max())

    def test_lantern_glass_stays_exposed(self):
        arch.lantern(self.mesh)
        points = self._check(self.mesh)
        heights = points[np.array(self.mesh.tris), 1]
        self.assertTrue(((heights.max(1) <= -.559) |
                         (heights.min(1) >= -.056)).all())

    def test_planter_clears_terrace_grass(self):
        arch.planter(self.mesh)
        placed = arch.bastok_arch.Mesh()
        item = dict(pos=(0, 0, 0), rot=(0, 0, 0), scale=(1.4, 1, 1.4))
        arch.place(placed, self.mesh, item)
        points = self._check(placed)
        self.assertGreater(np.linalg.norm(points[:, [0, 2]], axis=1).min(),
                           1.13)
        self.assertLess(points[:, 1].min(), -.7)
        self.assertGreater(points[:, 1].max(), -.7)

    def test_risers_follow_turns_and_skip_ramps(self):
        rows = np.zeros((4, 3, 9))
        rows[:, :, 0] = [[0, 1, 0], [1, 2, 1], [2, 2, 2], [2, 3, 2]]
        rows[2, :, 2] = [0, 1, 0]
        rows[:, 2, 1] = .25
        rows[:, :, 5] = 1
        rows[2, :, 3] = -1
        rows[:3, 2, 8] = .03125
        path, = arch.risers(rows)
        np.testing.assert_array_equal(path, [[0, 0, 0], [2, 0, 0], [2, 0, 1]])
        arch.coping(self.mesh, path, .113, .01)
        mirrored = arch.bastok_arch.Mesh()
        item = dict(pos=(20, 0, -20), rot=(0, 0, 0), scale=(-1, 1, 1))
        arch.place(mirrored, self.mesh, item)
        points = self._check(mirrored)
        self.assertLess(points[:, 0].min(), 18)
        self.assertAlmostEqual(points[:, 0].max(), 20)

    def test_reject_unknown_source(self):
        with self.assertRaisesRegex(ValueError, 'Missing reviewed mesh'):
            arch.build([], {}, {}, [])

    def test_pack_keeps_gardens_and_mounts_only_in_zone_230(self):
        arch.lantern(self.mesh)
        image = Image.new('RGB', (4, 4))
        trim = self.mesh.primitive('iron', image)
        garden = self.mesh.primitive('garden', image)
        with tempfile.TemporaryDirectory() as temp:
            game = pathlib.Path(temp) / 'game'
            pack = pathlib.Path(temp) / 'pack'
            with mock.patch.object(arch.zone, 'resolve_zone_dat',
                                   return_value='city') as resolve, \
                    mock.patch.object(arch.zone, 'load_zone_dat',
                                      return_value=([], {}, {}, None)), \
                    mock.patch.object(arch.san_detail, 'geometry',
                                      return_value=[garden]), \
                    mock.patch.object(arch, 'build', return_value=[trim]):
                arch.write_pack(game, pack)
            resolve.assert_called_once_with(str(game), 230)
            files = {p.relative_to(pack).as_posix() for p in pack.rglob('*')
                     if p.is_file()}
            self.assertEqual(files, {'pack.json', 'zones/230/zone.json',
                                     'zones/230/detail.glb',
                                     'zones/230/trim.glb'})
            folder = pack / 'zones' / '230'
            config = json.loads((folder / 'zone.json').read_text('utf-8'))
            self.assertEqual(config, {'meshes': [
                {'file': 'detail.glb', 'space': 'ffxi'},
                {'file': 'trim.glb', 'space': 'ffxi'}]})
            reference = pathlib.Path(temp) / 'reference.glb'
            arch.zone.write_zone_glb(reference, [garden], 'ffxi')
            self.assertEqual(reference.read_bytes(),
                             (folder / 'detail.glb').read_bytes())
            for target in (pack, game / 'pack'):
                with self.assertRaises(ValueError):
                    arch.write_pack(game, target)


if __name__ == '__main__':
    unittest.main()
