"""Check East Sarutabaruta's savanna on two sloping terrain tiles."""

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import sarutabaruta  # pylint: disable=wrong-import-position
# pylint: disable-next=wrong-import-position
from pbr import sarutabaruta_east as east

# pylint: disable=protected-access


def _object(name, x, z, y=0.):
    world = np.eye(4)
    world[3, :3] = (x, y, z)
    return dict(name=name, index=x, pos=(x, y, z), scale=(1., 1., 1.),
                world=world.ravel())


def _source():
    objects = [_object('soil', 120, 244), _object('soil', 240, -326),
               _object('iwa_p1', 120, 244, -5.),
               _object('_sal_w01_m', 120, 244),
               _object('sar_dohyo_m', 122, 235),
               _object('sar_mado2_m', 240, -326)]
    points = [(x, .1 * x, z) for x in (-40, 40) for z in (-40, 40)]
    tile = dict(tex_key=('model', 'sar_w1'), flags=0,
                verts=[(p, (0, -1, 0), 0, (0, 0)) for p in points],
                tris=[(0, 1, 2), (1, 2, 3)])
    models = {'soil': dict(subs=[tile]), 'iwa_p1': dict(subs=[tile])}
    models['_sal_w01_m'] = dict(subs=[dict(mesh_hash=0x9d25ac84f975c391,
                                           flags=0, tex_key=None)])
    pixels = bytes((138, 112, 69, 255)) * 256**2
    textures = {('model', 'sal_w01c'): (0x4ed8620341296de9, 256, 256, pixels),
                ('model', 'sar_w1'): (0xe09edea80f079d9d, 256, 256, pixels)}
    ring = [(124, 244), (120, 248), (116, 244), (120, 240)]
    walls = [[(x, 0, z), (x, -2, z), (ring[i - 1][0], 0, ring[i - 1][1])]
             for i, (x, z) in enumerate(ring)]
    return objects, models, textures, walls


class SavannaTest(unittest.TestCase):
    """Check placement, surface properties and zone isolation."""

    def test_crown_uses_soil_under_rock(self):
        ground = east._ground(_source(), (120, 244), 10)
        root = east._crown(ground, (122, 244), 1.)
        np.testing.assert_allclose(root, (122., .265, 244.))
        self.assertIsNone(east._crown(ground, (180, 244), 1.))

    def test_no_walk_through_boulders_or_signs(self):
        prims = sarutabaruta.plants(east, _source())
        parts = {p['mat_name']: p for p in prims}
        self.assertEqual(set(parts), {'savanna', 'stems', 'blooms', 'roots'})
        for part in prims:
            self.assertTrue(part['tris'])
            self.assertEqual(part['metallic'], 0.)
            self.assertGreater(part['roughness'], .9)
        points = np.array([v[0] for v in parts['roots']['verts']])
        offsets = points[:, ::2] - (120, 244)
        self.assertLess(np.linalg.norm(offsets, axis=1).max(), 4.81)

    def test_tree_without_collision_gets_no_roots(self):
        objects, models, textures, _ = _source()
        prims = sarutabaruta.plants(east, (objects, models, textures, []))
        self.assertNotIn('roots', [p['mat_name'] for p in prims])

    def test_unknown_profile_stops_bake(self):
        source = _source()
        source[1]['_sal_w01_m']['subs'][0]['mesh_hash'] = 0
        with self.assertRaisesRegex(ValueError, '_sal_w01_m'):
            sarutabaruta.plants(east, source)


if __name__ == '__main__':
    unittest.main()
