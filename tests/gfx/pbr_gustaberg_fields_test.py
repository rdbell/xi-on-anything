"""Check Gustaberg terrain, plant placement and material scope."""

import importlib.util
import json
import pathlib
import sqlite3
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from pbr import gustaberg_fields as fields
else:
    np = fields = None

# pylint: disable=protected-access


def _source(number, slope=.2):
    """Put a decal over a sloping tile and a solid tree."""
    index, tree = next(iter(fields._TREES[number].items()))
    objects = [dict(name='tile', pos=(0, 0, 0), index=0,
                    world=np.eye(4).ravel()),
               dict(name=tree, pos=(0, 0, 0), index=index, scale=(1, 1, 1))]
    ground = dict(tex_key=('model', 'gus_01'), flags=0,
                  verts=[((x, slope * x, z),)
                         for x in (-10, 10) for z in (-10, 10)],
                  tris=[(0, 1, 2), (1, 2, 3)])
    decal = dict(ground, flags=1,
                 verts=[((x, -3, z),) for (x, _, z), in ground['verts']])
    textures = {('model', name): (int(key, 16), 16, 16,
                                  bytes([90, 71, 48, 119]) * 256)
                for name, key in fields._SHEETS.items()}
    textures['model', 'gu_wo6c'] = (1, 128, 128, bytes([75, 55, 31, 255]) *
                                    16384)
    collision = [[(0, 0, .1), (0, -1, .1), (.1, 0, 0)]]
    return objects, {'tile': dict(subs=[ground, decal])}, textures, collision


def _catalog(path):
    db = sqlite3.connect(path)
    with db:
        db.execute('CREATE TABLE submeshes(zone, texture, mesh, model)')
        db.executemany('INSERT INTO submeshes VALUES (?, "", "", "")',
                       [(i,) for i in range(298)])
        for key in fields._SHEETS.values():
            rows = [(106, key, '0000000000000001', 'flat00_m'),
                    (107, key, '0000000000000001', 'flat00_m'),
                    (107, key, '0000000000000002', 'yama00_m'),
                    (106, key, '0000000000000000', 'miti00_m'),
                    (107, key, '0000000000000003', 'gu_w10_h')]
            for n in (88, 100, 101, 115, 116, *range(231, 242)):
                rows.extend((zone, key, f'{n:016x}', 'flat00_m')
                            for zone in (106, n))
            db.executemany('INSERT INTO submeshes VALUES (?, ?, ?, ?)', rows)
    db.close()


def _encode(unused_cooker, image, unused_kind, output, unused_skip):
    output.write_bytes(image.tobytes())


@unittest.skipUnless(fields, 'Requires NumPy and Pillow')
class FieldsTest(unittest.TestCase):
    """Exercise both zones without reading game files."""

    def setUp(self):
        beds = {106: ((1, 1),), 107: ((1, 1),)}
        patch = mock.patch.object(fields, '_BEDS', beds)
        patch.start()
        self.addCleanup(patch.stop)
        self.source = _source(106)
        self.rng = np.random.default_rng(106)

    def test_no_walk_through_boulders_in_either_zone(self):
        for number in (106, 107):
            parts = fields._fields(_source(number), number)
            self.assertEqual([p['mat_name'] for p in parts], ['roots', 'scrub'])
            roots, plants = parts
            self.assertTrue(roots['tris'])
            self.assertTrue(plants['tris'])
            for (x, _, z), *_ in roots['verts']:
                self.assertLess(np.hypot(x, z), .73)
            blades = [p for p, _, _, uv in plants['verts'] if uv[1] == .03]
            self.assertTrue(blades)
            self.assertTrue(all(y > .2 * x for x, y, _ in blades))

    def test_tree_without_trunk_collision_has_no_roots(self):
        floor = [[(-1, 0, 1), (1, 0, -1), (1, 0, 1)]]
        roots, _ = fields._fields((*self.source[:3], floor), 106)
        self.assertFalse(roots['tris'])

    def test_root_edges_and_tips_stay_buried(self):
        mesh = mock.Mock()
        ground = fields._ground(self.source, 106)
        fields._roots(mesh, ground, (0, 0), 1., self.rng)
        self.assertEqual(mesh.strip.call_count, 6)
        for call in mesh.strip.call_args_list:
            flat, y = call.args[:2]
            depth = y - .2 * flat[..., 0]
            self.assertTrue((depth[:, [0, -1]] > 0).all())
            self.assertTrue((depth[-1] > 0).all())
            self.assertLess(depth[0, 2], 0)

    def test_skip_cliffs_and_missing_ground(self):
        ground = fields._ground(_source(106, 2.), 106)
        for center in ((0, 0), (20, 20)):
            mesh = mock.Mock()
            fields._roots(mesh, ground, center, 1., self.rng)
            mesh.strip.assert_not_called()
            with mock.patch.object(fields, '_tuft') as tuft:
                fields._patch(mesh, ground, center, .6, self.rng, 3)
                tuft.assert_not_called()

    def test_matte_grain_preserves_source_alpha_and_color(self):
        for name in fields._SHEETS:
            image = fields._image(self.source[2], name)
            image.paste((90, 71, 48, 0), (0, 0, 8, 16))
            maps = fields._maps(image, name)
            self.assertEqual(maps, fields._maps(image, name))
            orm = np.asarray(maps['orm'])
            self.assertGreaterEqual(orm[..., 1].min(), .85 * 255)
            self.assertFalse(orm[..., 2].any())
            normal = np.asarray(maps['normal'])
            self.assertGreater(normal[..., 2].min(), 230)
            self.assertGreater(normal[..., 0].std(), 2)
            if name == 'gus_01':
                self.assertNotIn('albedo', maps)
                continue
            color = np.asarray(maps['albedo'])
            np.testing.assert_array_equal(color[::4, ::4, 3],
                                          np.asarray(image)[..., 3])
            np.testing.assert_allclose(color[..., :3].mean(axis=(0, 1)),
                                       [90, 71, 48], atol=3)

    @mock.patch.object(fields.steps, 'encode', _encode)
    @mock.patch.object(fields.zone, 'load_zone_dat', _source)
    @mock.patch.object(fields.zone, 'resolve_zone_dat', side_effect=[106, 107])
    def test_pack_has_only_plants_and_exclusive_pairs(self, resolve):
        with tempfile.TemporaryDirectory() as tmp:
            game = pathlib.Path(tmp) / 'game'
            out = game.parent / 'pack'
            catalog = game.parent / 'world.db'
            _catalog(catalog)
            fields.build(game, out, catalog, None)
            self.assertEqual(resolve.call_args_list,
                             [mock.call(str(game), n) for n in (106, 107)])
            info = json.loads((out / 'pack.json').read_bytes())
            self.assertEqual(info['priority'], 239)
            self.assertEqual({p.name for p in out.iterdir()},
                             {'pack.json', 'zones', 'materials'})
            stems = {f'{key}-{i:016x}' for key in fields._SHEETS.values()
                     for i in (1, 2)}
            folder = out / 'materials'
            self.assertEqual({p.stem for p in folder.glob('*.mat')}, stems)
            for path in folder.iterdir():
                self.assertIn(path.stem.split('_')[0], stems)
            zones = out / 'zones'
            self.assertEqual({p.name for p in zones.iterdir()}, {'106', '107'})
            for folder in zones.iterdir():
                zone = json.loads((folder / 'zone.json').read_bytes())
                self.assertEqual(zone, {'meshes': [dict(
                    file='fields.glb', space='ffxi', double_sided=True)]})
                glb = (folder / 'fields.glb').read_bytes()
                size, = struct.unpack_from('<I', glb, 12)
                data = json.loads(glb[20:20 + size])
                self.assertEqual([m['name'] for m in data['materials']],
                                 ['roots', 'scrub'])

    @mock.patch.object(fields.zone, 'load_zone_dat', _source)
    @mock.patch.object(fields.zone, 'resolve_zone_dat', side_effect=[106, None])
    def test_missing_south_leaves_no_partial_pack(self, unused_resolve):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaisesRegex(ValueError, 'zone 107'):
                fields.build(root / 'game', root / 'pack', None, None)
            self.assertFalse(list(root.iterdir()))

    def test_reject_existing_pack_and_game_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            game = root / 'game'
            for out in (root, game, game / 'fields'):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    fields.build(game, out, None, None)
            self.assertFalse(game.exists())


if __name__ == '__main__':
    unittest.main()
