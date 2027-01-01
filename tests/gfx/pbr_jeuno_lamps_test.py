"""Check Jeuno's lamp anchors, light placement and zone pack composition."""

import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_lamps as lamps  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _source(number, name=None, scale=(1, 1, 1)):
    models = {}
    objects = []
    for fixture, (key, sheet) in lamps._FIXTURES[number].items():
        sub = dict(mesh_hash=key, tex_key=('model', sheet), flags=0)
        models[fixture] = dict(subs=[sub])
        if name and name != fixture:
            continue
        pos = (22., -1., 17.)
        rot = (0., math.pi / 2, 0.)
        world = lamps.zone.make_trs_row(*pos, *rot, *scale)
        objects.append(dict(name=fixture, pos=pos, rot=rot, scale=scale,
                            world=world))
    return objects, models, {}, []


def _base(base, count=1):
    for number in range(243, 247):
        folder = base / 'zones' / str(number)
        folder.mkdir(parents=True)
        (folder / 'roses.glb').write_bytes(b'flowers')
        cfg = dict(meshes=[dict(file='roses.glb', space='ffxi')],
                   lights=[dict(pos=[1, 2, 3])] * count)
        (folder / 'zone.json').write_text(json.dumps(cfg), encoding='utf-8')


class JeunoLampsTest(unittest.TestCase):
    """Use local poses and the production mesh writer."""

    def test_surveyed_shapes(self):
        for number in range(243, 247):
            objects, models, _, _ = _source(number)
            iron, glass, lights = lamps.fittings(number, objects, models)
            self.assertTrue(lights)
            for mesh in (iron, glass):
                xyz, normals, _, uv = map(np.array, zip(*mesh['verts']))
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                self.assertTrue(np.isfinite(xyz).all())
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
                faces = np.array(mesh['tris'])
                s, t = np.diff(uv.astype('f')[faces], axis=1).transpose(1, 0, 2)
                area = s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]
                self.assertGreater(abs(area).min(), 1e-7)
                points = xyz.astype(np.float32)[faces].transpose(1, 0, 2)
                a, b, c = points
                cross = np.cross(b - a, c - a)
                dots = np.sum(cross * normals[faces[:, 0]], axis=1)
                self.assertTrue((dots < -1e-6).all())

    def test_mirrored_glass_and_light(self):
        for sign in (-1, 1):
            objects, models, _, _ = _source(244, 'gaitou01', (1, 1, sign))
            _, glass, lights = lamps.fittings(244, objects, models)
            center = np.array([22 + sign * .825, -7.184, 17])
            vertices = np.array([row[0] for row in glass['verts']])
            self.assertLess(np.abs(vertices - center).max(), .31)
            self.assertEqual(len(lights), 1)
            np.testing.assert_allclose(lights[0]['pos'], center + [0, 1.5, 0])
            self.assertGreater(lights[0]['range'], 7.)
            red, green, blue = lights[0]['color']
            self.assertTrue(0 < blue < green < red < 1)

    def test_garden_spiral_shares_a_light(self):
        objects, models, _, _ = _source(243, '_lamp04')
        _, glass, lights = lamps.fittings(243, objects, models)
        self.assertEqual(len(lights), 1)
        np.testing.assert_allclose(lights[0]['pos'], [22, -3.48, 17])
        xyz = np.array([row[0] for row in glass['verts']])
        rings = xyz.reshape((3, -1, 3)).mean(1) - [22, -1, 17]
        np.testing.assert_allclose(np.diff(rings[:, 1]), [.26, .26])
        np.testing.assert_allclose(np.linalg.norm(rings[:, ::2], axis=1),
                                   .622)

    def test_court_glow_follows_paired_sconces(self):
        objects, models, _, _ = _source(243, '_lamp01')
        self.assertFalse(lamps.fittings(243, objects, models)[2])
        fixtures = []
        for sign in (-1, 1):
            pos = (22.38, 6.5, -36.256 + sign * 2.5)
            scale = (sign, 1, 1)
            world = lamps.zone.make_trs_row(*pos, *objects[0]['rot'], *scale)
            fixtures.append(dict(objects[0], pos=pos, scale=scale, world=world))
        _, glass, pair = lamps.fittings(243, fixtures, models)
        self.assertEqual(len(pair), 2)
        panes = np.array([v[0] for v in glass['verts']])
        for light, pane in zip(pair, np.split(panes, 2)):
            np.testing.assert_allclose(light['pos'], pane.mean(0) + [0, 1.5, 0])
            self.assertEqual(light['range'], 4.2)
            self.assertEqual(light['day_fade'], 1.)
        spiral = _source(243, '_lamp04')[0]
        others = [dict(f, name='_lamp02') for f in fixtures]
        _, _, combined = lamps.fittings(243, fixtures + spiral + others, models)
        self.assertEqual(combined[1:], pair)
        self.assertEqual(combined[0]['day_fade'], .45)

    def test_court_passages_reach_the_steps(self):
        objects, models, _, _ = _source(243, '_lamp01')
        item = objects[0]
        for pos in ((3.16, -.8, 27.7), (54., 7.34, -75.5)):
            world = lamps.zone.make_trs_row(*pos, *item['rot'], *item['scale'])
            lamp = dict(item, pos=pos, world=world)
            _, glass, lights = lamps.fittings(243, [lamp], models)
            self.assertEqual(len(lights), 1)
            center = np.mean([v[0] for v in glass['verts']], axis=0)
            np.testing.assert_allclose(lights[0]['pos'], center + [0, 1.5, 0])
            self.assertEqual(lights[0]['range'], 7.8)
            self.assertEqual(lights[0]['day_fade'], 1.)
        pos = (3.15, -2.5, -105.)
        world = lamps.zone.make_trs_row(*pos, *item['rot'], *item['scale'])
        gate = dict(item, pos=pos, world=world)
        self.assertFalse(lamps.fittings(243, [gate], models)[2])

    def test_court_halo_sources(self):
        masks = lamps._halo_masks(243)
        self.assertEqual(len(masks), 11)
        by_pos = {tuple(m['pos']): (m['range'], m['quadratic']) for m in masks}
        self.assertEqual(len(by_pos), 11)
        self.assertEqual(by_pos.pop((23, 0, 64)), (10, .5))
        self.assertEqual(by_pos.pop((-23, 0, 64)), (6, .5))
        self.assertEqual(set(by_pos.values()), {(6, 1 / 3)})
        self.assertIn((20.620, 6.5, -36.256), by_pos)
        self.assertIn((.053, -2.589, -105.715), by_pos)

    def test_scaled_wall_light(self):
        objects, models, _, _ = _source(244, 'lamp', (1.2, 1.2, -1.2))
        _, _, lights = lamps.fittings(244, objects, models)
        pos = lights[0]['pos']
        self.assertAlmostEqual(pos[1] - 1.5, -1 + .526 * 1.2)

    def test_gate_glow_follows_glass(self):
        for number, gate in [(244, (14.32, -2.87, -15.76)),
                             (245, (3.18, -2.87, 24.79)),
                             (246, (-122.39, -2.87, -3.40))]:
            objects, models, _, _ = _source(number, 'lamp')
            self.assertEqual(len(objects), 1)
            item = objects[0]
            pos = (gate[0], gate[1] - 2.026, gate[2] - .626)
            item.update(pos=pos, rot=(0., 0., 0.),
                        world=lamps.zone.make_trs_row(*pos, 0, 0, 0, 1, 1, 1))
            _, glass, lights = lamps.fittings(number, objects, models)
            self.assertEqual(len(lights), 1)
            light = lights[0]
            np.testing.assert_allclose(light['pos'], gate)
            center = np.mean([v[0] for v in glass['verts']], axis=0)
            np.testing.assert_allclose(center + [0, 1.5, 0], gate, atol=.01)
            self.assertEqual(light['day_fade'], 1.)
            if number != 244:
                far = _source(number, 'lamp')[0]
                self.assertFalse(lamps.fittings(number, far, models)[2])

    def test_unreviewed_models(self):
        for change in (dict(mesh_hash=0), dict(flags=1),
                       dict(tex_key=('model', 'sign'))):
            objects, models, _, _ = _source(246)
            models['gaitou01']['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, 'gaitou01'):
                lamps.fittings(246, objects, models)
        with self.assertRaisesRegex(ValueError, 'No lamps'):
            lamps.fittings(246, [], _source(246)[1])

    @mock.patch.object(lamps.zone, 'resolve_zone_dat', lambda _, n: n)
    @mock.patch.object(lamps.zone, 'load_zone_dat', _source)
    def test_garden_pack_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, out = root / 'prior', root / 'lamps'
            _base(base)
            lamps.write_pack(root / 'game', out, base)
            for folder in (out / 'zones').iterdir():
                cfg = json.loads((folder / 'zone.json').read_text('utf-8'))
                original = base / 'zones' / folder.name
                first = json.loads((original / 'zone.json').read_text('utf-8'))
                self.assertEqual(cfg['lights'][0], first['lights'][0])
                if folder.name == '243':
                    self.assertEqual(len(cfg['no_halo']), 11)
                else:
                    masks = cfg['no_halo']
                    if folder.name == '244':
                        self.assertEqual(masks.pop(), dict(
                            pos=[-36.357, -4.615, 25.032], range=6,
                            quadratic='variable'))
                    self.assertEqual(len(masks), 2)
                    self.assertNotEqual(masks[0]['pos'], masks[1]['pos'])
                    for mask in masks:
                        self.assertEqual(mask['range'], 6)
                        falloff = .125 if folder.name == '245' else .25
                        self.assertEqual(mask['quadratic'], falloff)
                self.assertEqual(cfg['meshes'][:1], first['meshes'])
                self.assertEqual((folder / 'roses.glb').read_bytes(),
                                 b'flowers')
                self.assertGreater(len(cfg['lights']), 1)
                for light in cfg['lights'][1:]:
                    self.assertEqual(light['day_fade'], .45)
                _, metal, glass = cfg['meshes']
                self.assertNotIn('emissive', metal)
                self.assertNotIn('day_fade', metal)
                self.assertEqual(glass['day_fade'], .35)
                self.assertEqual(glass['emissive'], [.33, .165, .052])
                for part in (metal, glass):
                    file = folder / part['file']
                    self.assertEqual(file.read_bytes()[:4], b'glTF')
                    self.assertFalse((original / part['file']).exists())

    @mock.patch.object(lamps.zone, 'resolve_zone_dat', lambda _, n: n)
    @mock.patch.object(lamps.zone, 'load_zone_dat', _source)
    def test_refuse_overflow_and_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            game, base, out = root / 'game', root / 'prior', root / 'lamps'
            _base(base, 32)
            with self.assertRaisesRegex(ValueError, 'limits'):
                lamps.write_pack(game, out, base)
            self.assertFalse(out.exists())
            for dest in (game / 'trial', base / 'trial', root):
                with self.assertRaisesRegex(ValueError, 'outside'):
                    lamps.write_pack(game, dest, base)


if __name__ == '__main__':
    unittest.main()
