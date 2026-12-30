"""Check the Ru'Lude terrace, garden beds and fountain overlay."""

import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_palace as palace  # pylint: disable=wrong-import-position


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
            self.assertLess(positions[:, 0].max(), 43.)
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
