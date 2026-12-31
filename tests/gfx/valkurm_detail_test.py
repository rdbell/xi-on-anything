"""Test the sun and surf where they meet Valkurm's scenery."""

import json
import os
import pathlib
import sys
import tempfile
import unittest

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import valkurm  # pylint: disable=wrong-import-position
from pbr import valkurm_shade  # pylint: disable=wrong-import-position
from pbr import valkurm_surf  # pylint: disable=wrong-import-position


def _tree():
    """Model a crown and the sand collar drawn over its trunk."""
    blade = [((j / 9., -10., i), (0., -1., 0.), 0x80808080, (0., j / 9.))
             for i in range(12) for j in range(9)]
    faces = [(9*i, 9*i + 1, 9*i + 2) for i in range(12)] * 8
    leaves = dict(tex_key=('model', 'kin_w02c'), verts=blade, tris=faces)
    collar = dict(tex_key=('model', 'kin_ws01'), verts=blade, tris=faces)
    tree = dict(name='_kin_w01_m', pos=(5, 7, 0), rot=(0, 0, 0),
                scale=(1, 1, 1))
    return [tree], {'_kin_w01_h': dict(subs=[leaves, collar])}, {}, []


def _post(x, y, z):
    points = [(x - 1, y - 1, z), (x + 1, y - 1, z), (x, y + 1, z)]
    return dict(verts=[(p,) for p in points], tris=[(0, 1, 2)])


class ValkurmDetailTest(unittest.TestCase):
    """Keep the light geometry out of the visible mesh list."""

    def test_both_tiers(self):
        palm = Image.new('RGBA', (8, 8), (84, 97, 51, 128))
        shade, = valkurm_shade.build(_tree(), palm)
        self.assertTrue(shade['alpha_test'])
        self.assertEqual(len(shade['tris']), 192)
        self.assertEqual(len(shade['verts']), 216)
        self.assertEqual(shade['verts'][0][0], (5., -3., 0.))
        self.assertTrue(all(108 <= i < 216
                            for tri in shade['tris'][96:] for i in tri))
        self.assertNotEqual(shade['verts'][0][0], shade['verts'][108][0])

    def test_no_crown(self):
        with self.assertRaisesRegex(ValueError, 'No Valkurm palms'):
            valkurm_shade.build(([], {}, {}, []), None)

    def test_three_beaches(self):
        features = [_post(-758., -4., 149.), _post(-181., 4., -118.),
                    _post(299., 4., -158.)]
        for idx, part in enumerate(features):
            with self.subTest(beach=idx):
                img = valkurm_surf.build(([], {}, {}, []), [part])
                self.assertEqual(img.size, (2048, 512))
                self.assertEqual([c > 0 for c in img.getpixel((1024, 64))],
                                 [i == idx for i in range(3)])
                self.assertEqual(img.getpixel((1098, 64)), (0, 0, 0))

    def test_submerged_and_dry(self):
        coast = [_post(-758., -2., 149.), _post(299., 2., -158.)]
        img = valkurm_surf.build(([], {}, {}, []), coast)
        self.assertIsNone(img.getbbox())

    def test_ground_contact(self):
        beaches = [(-758., -4., 149.), (-181., 4., -118.),
                   (299., 4., -158.)]
        for i, (x, y, z) in enumerate(beaches):
            with self.subTest(beach=i):
                part = _post(x, y, z)
                part['verts'] = [((x-1, y, z-1),), ((x+1, y, z-1),),
                                 ((x, y, z+1),)]
                shade = valkurm_surf.contacts([part])
                self.assertEqual(shade.size, (2048, 512))
                for j, level in enumerate((8, 26, 44)):
                    row = round(512 * level / 54)
                    self.assertEqual(shade.getpixel((1024, row)) > 0, i == j)
                    self.assertEqual(shade.getpixel((1056, row)), 0)

    def test_airborne_debris(self):
        part = _post(-181., 2., -118.)
        self.assertIsNone(valkurm_surf.contacts([part]).getbbox())

    def test_native_roots(self):
        obj = dict(name='roots', pos=(-181., 4., -118.), rot=(0, 0, 0),
                   scale=(1, 1, 1))
        part = _post(0., 0., 0.)
        part['tex_key'] = ('model', 'kin_w06c')
        scene = ([obj], {'roots': dict(subs=[part])}, {}, [])
        img = valkurm_surf.build(scene, [])
        self.assertGreater(img.getpixel((1024, 64))[1], 100)
        part['tex_key'] = ('model', 'ken_sn1')
        self.assertIsNone(valkurm_surf.build(scene, []).getbbox())

    @unittest.skipUnless(os.getenv('FFXI_GAME'), 'Set FFXI_GAME')
    def test_detailed_pack(self):
        with tempfile.TemporaryDirectory() as folder:
            pack = pathlib.Path(folder) / 'dunes'
            valkurm.build(pathlib.Path(os.environ['FFXI_GAME']), pack, True)
            assets = pack / 'zones' / '103'
            info = json.loads((assets / 'zone.json').read_text('utf-8'))
            self.assertEqual([m['file'] for m in info['meshes']],
                             [f'valkurm_{name}.glb' for name in
                              ('beds', 'groves', 'coast', 'craft', 'rock')])
            for name in ['shade.glb'] + [m['file'] for m in info['meshes']]:
                with (assets / name).open('rb') as data:
                    self.assertEqual(data.read(4), b'glTF')
            with Image.open(assets / 'wash.png') as wash:
                self.assertTrue(all(hi > 128 for _, hi in wash.getextrema()))


if __name__ == '__main__':
    unittest.main()
