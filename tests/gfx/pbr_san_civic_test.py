"""Check Southern San d'Oria fittings and additive zone pack loading."""

import json
import pathlib
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import san_civic as civic  # pylint: disable=wrong-import-position


class CivicTest(unittest.TestCase):
    """Check the local fittings before baking them into world space."""

    def setUp(self):
        self.mesh = civic.bastok_arch.Mesh()

    def _points(self, mesh):
        points = np.array([v[0] for v in mesh.verts], dtype=np.float32)
        normals = np.array([v[1] for v in mesh.verts])
        faces = np.array(mesh.tris)
        a, b, c = points[faces].transpose(1, 0, 2)
        areas = np.cross(b - a, c - a)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        self.assertTrue(((areas * normals[faces[:, 0]]).sum(1) < -1e-6).all())
        return points

    def test_barrel_clearance_and_bung(self):
        civic.barrel(self.mesh)
        points = self._points(self.mesh)
        radii = np.linalg.norm(points[:, [0, 2]], axis=1)
        self.assertLess(2 * radii.max(), .953)
        lid = points[points[:, 1] < -1.1]
        ring = np.linalg.norm(lid[:, [0, 2]] - [.14, 0], axis=1)
        self.assertGreater(ring.min(), .04)
        self.assertLess(ring.max(), .08)
        self.assertLess(lid[:, 1].min(), -1.16)
        self.assertGreater(lid[:, 1].max(), -1.16)
        for y in (-.89, -.31):
            self.assertTrue((radii[abs(points[:, 1] - y) < .05] > .46).any())

    def test_tray_rails_follow_slope_and_use_dark_timber(self):
        civic.bins(self.mesh)
        points = self._points(self.mesh)
        shades = np.array([v[2][:3] for v in self.mesh.verts])
        self.assertGreaterEqual(shades.min(), .50)
        self.assertLessEqual(shades.max(), .56)
        front = points[points[:, 2] < -.45, 1]
        back = points[points[:, 2] > .45, 1]
        self.assertAlmostEqual(front.min() - back.min(), .226, places=2)

    def test_pottery_handles_and_open_mouth(self):
        for z, top, radius, height in ((.445, -1.094, .213, .399),
                                       (-.29, -.803, .192, .224)):
            mesh = civic.bastok_arch.Mesh()
            civic.pottery(mesh, z, top, radius, height)
            points = self._points(mesh)
            radii = np.linalg.norm(points[:, [0, 2]] - [.003, z], axis=1)
            self.assertGreater(radii.min(), .11)
            for sign in (-1, 1):
                self.assertGreater((sign * points[:, 0]).max(), .35)

    def test_arch_stays_above_the_lamps_when_mirrored(self):
        civic.arch(self.mesh)
        other = civic.bastok_arch.Mesh()
        civic.san_arch.place(other, self.mesh, dict(
            pos=(-20, 0, -60), rot=(0, 0, 0), scale=(-1, 1, 1)))
        points = self._points(other)
        self.assertLess(points[:, 1].max(), -1.7)
        self.assertLess(points[:, 0].max(), -36)
        self.assertGreater(points[:, 0].min(), -44)
        self.assertGreater(points[:, 2].max(), -38.5)

    def test_crevice_growth_stays_on_the_base(self):
        civic.sprig(self.mesh, random.Random(230), (0, 0, 0), .8)
        points = self._points(self.mesh)
        self.assertGreater(points[:, 1].min(), -1)
        self.assertLess(points[:, 1].min(), -.78)
        self.assertLess(points[:, 1].max(), .05)
        self.assertLess(abs(points[:, 2]).max(), .25)

    def test_unknown_source(self):
        with self.assertRaisesRegex(ValueError, 'Missing reviewed mesh'):
            civic.build([], {}, [])

    def test_additive_manifest_preserves_original_bytes(self):
        civic.arch(self.mesh)
        part = self.mesh.primitive('arch', Image.new('RGB', (4, 4)))
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base = root / 'base'
            game = root / 'game'
            out = root / 'new'
            source = base / 'zones' / '230'
            source.mkdir(parents=True)
            names = ['detail.glb', 'trim.glb']
            config = dict(meshes=[dict(file=f, space='ffxi') for f in names])
            for name in names:
                (source / name).write_bytes(name.encode())
            manifest = source / 'zone.json'
            manifest.write_text(json.dumps(config, indent=2), 'utf-8')
            with mock.patch.object(civic.zone, 'resolve_zone_dat',
                                   return_value='city') as resolve, \
                    mock.patch.object(civic.zone, 'load_zone_dat',
                                      return_value=([], {}, {}, None)), \
                    mock.patch.object(civic, 'build', return_value=[part]):
                civic.write_pack(game, base, out)
            resolve.assert_called_once_with(str(game), 230)
            info = json.loads((out / 'pack.json').read_bytes())
            self.assertGreater(info['priority'], 218)
            active = out / info['zones_dir'] / '230'
            cfg = json.loads((active / 'zone.json').read_bytes())
            self.assertEqual(cfg['meshes'], config['meshes'] + [
                dict(file='civic.glb', space='ffxi')])
            self.assertEqual((active / 'civic.glb').read_bytes()[:4], b'glTF')
            for name in names:
                self.assertEqual((active / name).read_bytes(),
                                 (source / name).read_bytes())
            for name in names + ['zone.json']:
                self.assertEqual((out / 'zones' / '230' / name).read_bytes(),
                                 (source / name).read_bytes())
            for target in (out, game / 'new'):
                with self.assertRaises(ValueError):
                    civic.write_pack(game, base, target)
            manifest.write_text('{}', 'utf-8')
            with self.assertRaisesRegex(ValueError, 'garden and trim'):
                civic.write_pack(game, base, root / 'bad')


if __name__ == '__main__':
    unittest.main()
