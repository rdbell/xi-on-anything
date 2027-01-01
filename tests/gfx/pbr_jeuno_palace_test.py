"""Check the Ru'Lude terrace, garden beds and fountain overlay."""

import io
import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_palace as palace  # pylint: disable=wrong-import-position


_WALLS = {
    'way04': (0xb4c8984893305ae6, 'tuika_00', (-4, -1, -98)),
    'way08': (0xaa823caf8be1bd40, 'tuika_00', (4, -1, -98)),
    'way05a': (0x41b2e379fc5a75f2, 'tuika_00', (-11, 8, -47)),
    'way05b': (0x477d960349bd1769, 'tuika_00', (-16, 8, -47)),
    'way06a': (0x45bc1196571a28e5, 'tuika_00', (-11, 8, -32)),
    'way09a': (0xa91c4fabb4384884, 'tuika_00', (11, 8, -47)),
    'way09b': (0x2f61f9ed007e0d14, 'tuika_00', (1, 8, -60)),
    'way10a': (0x2667dd9a7b2d35b4, 'tuika_00', (11, 8, -32)),
    'way10b': (0x8683dd38d3c7e117, 'tuika_00', (16, 8, -33)),
    'way12a': (0xff2e4187ec2127bc, 'tuika_00', (42, 9, -76)),
    'way12': (0x4fc2e2f6a9c2cc91, 'tuika_00', (54, 8, -60)),
    'way06': (0x6ce8ef26a28d6160, 'tuika_00', (-4, 7.7, -28)),
    'way10': (0x3095ea12600d9a6, 'tuika_00', (4, 7.7, -28)),
    'way09': (0x16ce9d4a1eadca40, 'tuika_00', (37, -1, -46.5)),
    'way13': (0x542722aeddaa0b3f, 'tuika_00', (43, -1, -29)),
    'kou01': (0xdf9189f3f3515017, 'tuika_00', (4, 2, 108)),
    'kou01a': (0x3120528b129441aa, 'kaka', (4, -3.75, 88)),
    'dai_02': (0x45b1eca2428771ba, 'map06', (5.25, 2, 96.63)),
}


def _surface(key, texture, points=()):
    verts = [(p, (0, -1, 0), 0, (0, 0)) for p in points]
    faces = [(0, i - 1, i) for i in range(2, len(points))]
    return dict(mesh_hash=key, tex_key=('model', texture),
                verts=verts, tris=faces)


def _source():
    """Place mirrored court lawns and the four tiles of the terrace."""
    objects = []
    models = {}

    def place(name, pos=(0, 0, 0), scale=(1, 1, 1), angle=0.):
        objects.append(dict(name=name, index=len(objects), pos=pos,
                            rot=(0., angle, 0.), scale=scale))

    tiles = {
        'way09': (0x4cd1883ff32df8b0, [(37.5, -46), (40, -46), (40, -40)]),
        'way12': (0x18c9c7838e97f84f, [(42.5, -46), (40, -46), (40, -40)]),
        'way10': (0xa8b3a7ef468ac415, [(40, -40), (40, -29.5), (39.19, -29.6),
                                       (38.22, -30.22), (37.6, -31.18),
                                       (37.5, -32)]),
        'way13': (0x50e35ea81f561b62, [(40, -40), (42.5, -29.5), (40, -29.5)])
    }
    for name, (key, corners) in tiles.items():
        points = [(x, -1., z) for x, z in corners]
        models[name] = dict(subs=[_surface(key, 'kusa', points)])
        place(name)
    for name, key, start in [('kou01', 0xb9a03291282a483b, 108),
                             ('kou02', 0x9088ac9591f285c2, 108.25)]:
        points = [(4.5, 3., start), (11.5, 3., start), (11.5, 3., 113.7),
                  (9.7, 3., 115.5), (4.5, 3., 115.5)]
        models[name] = dict(subs=[_surface(key, 'kusa', points)])
        for sign in (-1., 1.):
            if name == 'kou01':
                place(name, scale=(sign, 1., 1.))
            else:
                place(name, (0., 0., 236.), (sign, 1., -1.))
    models['funsui'] = dict(subs=[_surface(0xa3f5a9edbf181c44, 'tuika_00'),
                                  _surface(0x59709cfc03f354e9, 'map17')])
    models['_ju_w031_h'] = dict(subs=[_surface(0x3c93478a087fdee9, 'ju_w07c')])
    for name, (key, texture, corner) in _WALLS.items():
        x, y, z = corner
        points = [corner, (x + 1., y, z), (x, y - 1., z)]
        if name not in models:
            models[name] = dict(subs=[])
            place(name)
            if name in ('kou01a', 'dai_02'):
                place(name, scale=(-1., 1., 1.))
        models[name]['subs'].append(_surface(key, texture, points))
    models['gete02'] = dict(subs=[_surface(0x6cffd880fcc771ab, 'map06')])
    for z in (10., 21.99):
        place('gete02', (7., 4., z), angle=1.5 * math.pi)
    place('funsui', (0., 9., -44.), angle=1.5 * math.pi)
    place('_ju_w031_h', (7., 3.1, 111.), scale=(-1., 1., 1.), angle=.73)
    place('_lamp01', (160., 99., 260.))
    return objects, models, {}, []


def _points(mesh):
    return np.array([p for p, _, _, _ in mesh.verts])


class PalaceTest(unittest.TestCase):
    """Run the generator against synthetic placements and the real writer."""

    def test_seated_on_both_steps(self):
        points = _points(palace.fountain())
        self.assertLess(abs(points[:, [0, 2]]).max(), 4.58)
        self.assertLess(points[:, 1].max(), 0.)
        pedestal = points[points[:, 1] < -1.]
        self.assertLess(abs(pedestal[:, 0]).max(), 1.68)
        self.assertLess(abs(pedestal[:, 2]).max(), 2.27)
        self.assertGreater(pedestal[:, 1].min(), -1.94)

    def test_continuous_terrace_inlay(self):
        objects, models, _, _ = _source()
        mesh = palace.borders(objects, models)
        points, normals, _, uv = map(np.array, zip(*mesh.verts))
        radial = points[:, [0, 2]] - [40., -32.]
        radius = np.linalg.norm(radial, axis=1)
        bend = ((radial[:, 0] <= 0) & (radial[:, 1] >= 0) &
                np.isclose(radius, 2.597) & np.isclose(points[:, 1], -1.198))
        face = bend & np.isclose(normals[:, 1], 0.)
        np.testing.assert_allclose(normals[face][:, [0, 2]],
                                   radial[face] / 2.597, atol=1e-6)
        # Check both sides of each UV seam, including the straight runs.
        self.assertEqual(sum(uv[face, 0] < .01), 5)
        self.assertEqual(sum(uv[face, 0] > .99), 5)
        self.assertGreater(len(np.unique(points[face], axis=0)), 12)

    def test_stone_grain_at_different_scales(self):
        objects, models, _, _ = _source()
        stone, _ = palace.palace(objects, models)
        with Image.open(io.BytesIO(stone['albedo_png'])) as image:
            atlas = np.asarray(image.convert('RGB'), dtype=float).mean(axis=2)
        lip, _, _, _, block, _ = np.split(atlas, 6)
        lip = lip[15:-15, 18:-18]
        block = block[15:-15, 18:-18]
        # The thin bevels need less vertical detail than the block faces.
        self.assertLess(np.diff(lip, axis=0).std(), 4.)
        self.assertGreater(lip.std(), 10.)
        for axis in (0, 1):
            self.assertGreater(np.diff(block, axis=axis).std(), 9.)

    def test_clear_paths_and_flame(self):
        objects, models, _, _ = _source()
        stone, _ = palace.palace(objects, models)
        points = np.array([p for p, _, _, _ in stone['verts']])
        x, y, z = points.T
        self.assertLess(len(stone['tris']), 9500)
        for low, high, clearance in [(-30, -10, 3.4), (88, 107, 3.9)]:
            run = abs(x[(z >= low) & (z <= high) & (y > 0)])
            self.assertGreater(len(run), 0)
            self.assertGreaterEqual(run.min(), clearance)
        for gate in (10., 21.99):
            self.assertLess(y[abs(z - gate) < 2.].max(), -9.)
        flame = (abs(z + 44) < 1.2) & (y < 4.8) & (y > 3.4)
        self.assertGreater(abs(x[flame]).min(), .5)

    def test_paired_parapets(self):
        objects, models, _, _ = _source()
        stone, _ = palace.palace(objects, models)
        points, normals, _, uv = map(np.array, zip(*stone['verts']))
        x, y, z = points.T
        for across, along, axis, level, left, right, start, stop in [
                (z, x, 2, 8, -53, -47, -16, -11),
                (z, x, 2, 8, -39, -33, 11, 16),
                (x, z, 0, 8, 1, 7, -60, -55),
                (x, z, 0, -1, -4, 4, -98, -88),
                (z, x, 2, 8, -56, -49, 23, 44),
                (x, z, 0, 8, 44, 54, -59.68, -56),
                (x, z, 0, 9, 42, 56, -76, -65)]:
            with self.subTest(start=start, stop=stop):
                run = (along > start + .1) & (along < stop - .1)
                low = (y >= level - .2) & (y < level + 1.)
                inside = (across > left + .08) & (across < right - .08)
                self.assertFalse(np.any(run & low & inside))
                for wall, sign in [(left, 1), (right, -1)]:
                    face = (uv[:, 1] > 5 / 6) & (normals[:, axis] * sign > .99)
                    cut = along[low & face & (abs(across - wall) < .04)]
                    cut = cut[(cut > start - 1.3) & (cut < stop + 1.3)]
                    self.assertLessEqual(cut.min(), start + .03)
                    self.assertGreaterEqual(cut.max(), stop - .03)
                    self.assertLess(np.diff(np.sort(cut)).max(), 1.3)

    def test_masonry_anchors(self):
        objects, models, _, _ = _source()
        for name in ('way04', 'way08', 'way09b', 'way10b', 'way12a',
                     'dai_02', 'kou01a', 'gete02'):
            with self.subTest(name=name):
                copy = [o for o in objects if o['name'] != name or
                        o['scale'][0] < 0.]
                with self.assertRaisesRegex(ValueError, 'placement'):
                    palace.palace(copy, models)
        for name in ('way05b', 'way12'):
            with self.subTest(name=name):
                subs = models[name]['subs']
                with mock.patch.dict(subs[-1], mesh_hash=0):
                    with self.assertRaisesRegex(ValueError, 'stone mesh'):
                        palace.palace(objects, models)

    def test_seeded_spires(self):
        points = _points(palace.flowers(801))
        np.testing.assert_array_equal(points, _points(palace.flowers(801)))
        self.assertFalse(np.array_equal(points, _points(palace.flowers(802))))
        self.assertGreater(points[:, 1].min(), -1.7)
        self.assertLess(points[:, 1].min(), -1.3)
        self.assertLess(np.linalg.norm(points[:, [0, 2]], axis=1).max(), 1.15)

    def test_placed_on_both_sides(self):
        objects, models, _, _ = _source()
        stone, plants = palace.palace(objects, models)
        self.assertTrue(plants['double_sided'])
        for mesh in (stone, plants):
            positions, normals, _, uv = map(np.array, zip(*mesh['verts']))
            self.assertTrue(((uv > 0) & (uv < 1)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(mesh['tris'])
            a, b, c = positions.astype('f')[faces].transpose(1, 0, 2)
            dot = (np.cross(b - a, c - a) * normals[faces[:, 0]]).sum(1)
            self.assertLess(dot.max(), -1e-6)
            self.assertLess(positions[:, 0].max(), 56.6)
            if mesh is stone:
                self.assertLess(positions[:, 0].min(), -11.5)
            else:
                self.assertLess(abs(positions[:, 0] - 7).max(), 1.15)

    def test_require_matching_anchors(self):
        objects, models, _, _ = _source()
        with self.assertRaisesRegex(ValueError, 'lawn'):
            palace.palace(objects[1:], models)
        with self.assertRaisesRegex(ValueError, 'placements'):
            palace.palace(objects[:-2], models)
        models['funsui']['subs'][1]['mesh_hash'] = 0
        with self.assertRaisesRegex(ValueError, 'pedestal'):
            palace.palace(objects, models)

    def test_preserve_prior_zone_overlays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base, game, out = root / 'base', root / 'game', root / 'out'
            prior = dict(meshes=[dict(file='roses.glb', space='ffxi')],
                         lamps=[dict(id=4)])
            for n in ('243', '244'):
                folder = base / 'zones' / n
                folder.mkdir(parents=True)
                (folder / 'zone.json').write_text(json.dumps(prior), 'utf-8')
                (folder / 'roses.glb').write_bytes(b'prior')
            with mock.patch.object(palace.zone, 'resolve_zone_dat',
                                   return_value='243') as resolve, \
                    mock.patch.object(palace.zone, 'load_zone_dat',
                                      return_value=_source()):
                palace.write_pack(game, out, base)
                resolve.assert_called_once_with(str(game), 243)
                with self.assertRaisesRegex(ValueError, 'already'):
                    palace.write_pack(game, root / 'duplicate', out)
                self.assertFalse((root / 'duplicate').exists())
            for dest in (out, game / 'trial', base / 'trial'):
                with self.assertRaises(ValueError):
                    palace.write_pack(game, dest, base)
            zone = pathlib.Path('zones/243')
            self.assertFalse((base / zone / 'palace.glb').exists())
            self.assertEqual((out / zone / 'palace.glb').read_bytes()[:4],
                             b'glTF')
            self.assertEqual((out / zone / 'roses.glb').read_bytes(), b'prior')
            self.assertEqual((out / 'zones/244/zone.json').read_text('utf-8'),
                             json.dumps(prior))
            config = json.loads((out / zone / 'zone.json').read_text('utf-8'))
            prior['meshes'].append(dict(file='palace.glb', space='ffxi'))
            self.assertEqual(config, prior)


if __name__ == '__main__':
    unittest.main()
