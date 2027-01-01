"""Check West Ronfaure planting, gate clearance and zone isolation."""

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
from pbr import jugner_detail  # pylint: disable=wrong-import-position
from pbr import ronfaure  # pylint: disable=wrong-import-position
from pbr import ronfaure_west as west  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _hillside(span=5):
    points = [(x, .25 * x, z) for x in (-span, span)
              for z in (-span, span)]
    sub = {'verts': [(p,) for p in points], 'flags': 0,
           'tex_key': ('model', 'ron_wf'), 'tris': [(0, 1, 2), (1, 2, 3)]}
    tile = {'name': 'hill', 'pos': (0, 0, 0), 'world': np.eye(4).ravel()}
    models = {'hill': {'subs': [sub]}}
    return west._terrain(([tile], models, {}, None), (0, 0), 6)


class RonfaureWestTest(unittest.TestCase):
    """Exercise the pack without game data."""

    def test_grass_follows_slope_and_skips_unsupported_edges(self):
        mesh = jugner_detail.Mesh()
        west._tufts(mesh, _hillside(), [(1., 0.), (5., 0.), (7., 2.)],
                    np.random.default_rng(100))
        self.assertEqual(len(mesh.tris), 2)
        x, y, _ = np.array([v[0] for v in mesh.verts]).T
        depth = y - .25 * x
        np.testing.assert_allclose(depth[:2], .055)
        self.assertTrue((depth[2:] < 0).all())

    def test_leaf_trim_keeps_texture_aligned(self):
        mesh = jugner_detail.Mesh()
        rows = np.array([[[0., y, 0.], [2., y, 0.]] for y in (0, -1, -2)])
        west._blade(mesh, rows, 1, [.4, .5, .6], inset=(12, 0, 48))
        self.assertEqual(len(mesh.tris), 4)
        x = np.array([v[0][0] for v in mesh.verts])
        u, v = np.array([v[3] for v in mesh.verts]).T
        np.testing.assert_allclose(x, [.1, 1.9, 0., 2., .4, 1.6])
        np.testing.assert_allclose(1024 * u - 264, x * 120)
        np.testing.assert_allclose(512 * v, [248, 248, 128, 128, 8, 8])

    def test_gate_fittings_leave_the_road_open(self):
        for side in (-1, 1):
            stone, wood, iron, brass, glass = [jugner_detail.Mesh()
                                              for _ in range(5)]
            west._parapet(stone, wood, iron, side)
            west._lantern(iron, brass, glass, side)
            for mesh in (stone, wood, iron, brass, glass):
                self.assertTrue(mesh.tris)
                xyz = np.array([v[0] for v in mesh.verts])
                across = (xyz - west._PORTAL) @ west._ACROSS
                self.assertGreater((side * across).min(), 3.5)
                normals = np.array([v[1] for v in mesh.verts])
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            for _, _, color, _ in wood.verts:
                self.assertTrue(.5 <= color[0] <= .58)

    def test_no_walk_through_boulders_or_logs(self):
        with mock.patch.object(west, '_terrain', return_value=_hillside(500)):
            with mock.patch.object(west, '_atlas', return_value=None):
                parts = west._woodland(([], {}, {}, []), {}, {})
        self.assertEqual([p['mat_name'] for p in parts], ['groundcover'])
        self.assertTrue(parts[0]['alpha_test'])
        self.assertTrue(parts[0]['tris'])

    def test_roots_require_trunk_collision_and_end_at_the_base(self):
        wood = jugner_detail.Mesh()
        ground = _hillside()
        tree = {'name': 'oak', 'pos': (0, 0, 0)}
        rng = np.random.default_rng(100)
        faces = [[(.4, 0, 0), (.6, 0, .2), (.5, 0, .4)]]
        source = [tree], {}, {}, faces
        west.collar(wood, ground, source, 'oak', (0, 0), rng)
        self.assertFalse(wood.verts)
        faces.append([(.6, 0, -.1), (.6, 0, .1), (.5, -.9, .1)])
        west.collar(wood, ground, source, 'oak', (0, 0), rng)
        self.assertTrue(wood.tris)
        points = np.array([v[0] for v in wood.verts])
        self.assertLess(np.linalg.norm(points[:, ::2], axis=1).max(), 1.)


class RonfaurePackTest(unittest.TestCase):
    """Check both fields and their shared material bindings."""

    def test_matte_maps_use_only_local_sheets_and_keep_color(self):
        self.assertEqual(set(ronfaure._SHEETS.values()), {
            0x75917b11a77a911b, 0x76268e8c8217eddf,
            0x516674764b75ab28, 0x5fccd7ee95ad4b01})
        source = Image.new('RGB', (24, 16), (64, 108, 42))
        source.paste((84, 82, 80), (0, 0, 12, 16))
        for name in ronfaure._SHEETS:
            maps = ronfaure.maps(name, source)
            self.assertEqual(set(maps), {'normal', 'orm'})
            orm = np.asarray(maps['orm'])
            self.assertEqual(orm.shape, (64, 96, 3))
            self.assertFalse(orm[:, :, 2].any())
            rough = orm[:, :, 1]
            self.assertGreaterEqual(rough.min(), 219)
            self.assertGreater(rough[:, 60:].mean(), rough[:, :36].mean())
            self.assertGreater(np.asarray(maps['normal'])[:, :, 0].std(), 5)

    def test_both_manifests_use_zone_space(self):
        mesh = jugner_detail.Mesh()
        west._fern(mesh, np.zeros(3), .8, np.random.default_rng(100))
        parts = [mesh.primitive('groundcover', None)]
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / 'pack'
            for number in (100, 101):
                ronfaure._write_zone(out, number, parts)
                folder = out / 'zones' / str(number)
                zone = (folder / 'zone.json').read_text(encoding='utf-8')
                self.assertEqual(json.loads(zone), {
                    'meshes': [{'file': 'ronfaure.glb', 'space': 'ffxi'}]})
                data = (folder / 'ronfaure.glb').read_bytes()
                self.assertEqual(data[:4], b'glTF')
        self.assertEqual(ronfaure._PACK['priority'], 237)

    def test_refuse_existing_output_and_game_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            game = root / 'game'
            game.mkdir()
            for out in (root, game / 'new'):
                with self.assertRaisesRegex(ValueError, 'Choose a new output'):
                    ronfaure.build(game, out, None)
            self.assertFalse(list(game.iterdir()))


if __name__ == '__main__':
    unittest.main()
