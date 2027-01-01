"""Check the open stairs, rail joints and cloth marks in Port Jeuno."""

import io
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_market  # pylint: disable=wrong-import-position


def _source():
    objects = [dict(name='tento', pos=(-42., -.1, 8.), scale=(1., 1., 1.),
                    rot=(0., 0., 0.)),
               dict(name='tento', pos=(-32., -.1, -8.), scale=(-1., 1., 1.),
                    rot=(0., 0., 0.))]
    models = {}
    for name, sheet, key, flags in [
            ('tento', 'e', 0x45c29e135bcb123b, 0x2000),
            ('kaidan3', 'g', 0xa1dbd878ecc70f0e, 0),
            ('k_zakka', 'l', 0x70332ec6086093a6, 0),
            ('k_choko', 'l', 0x5dc0340e70a261a9, 0)]:
        sub = dict(mesh_hash=key, tex_key=('model', sheet), flags=flags)
        models[name] = dict(subs=[sub])
    textures = {}
    for key, digest, w, h in [('g', 0x33539e3636f8943f, 256, 256),
                              ('l', 0x4a4cc60565676df3, 128, 256),
                              ('mark_01', 0x3bbb0155ba451d2e, 128, 64),
                              ('mark_02', 0x3b00becb924ff1a5, 128, 64)]:
        image = np.full((h, w, 4), 136, 'uint8')
        if key == 'mark_01':
            image[33:63, 33:63, 0] = 252
            image[42:54, 42:54, 0] = 36
        if key == 'mark_02':
            image[1:31, 65:95, 0] = 36
            image[10:22, 74:86, 0] = 252
        textures['model', key] = digest, w, h, image.tobytes()
    return objects, models, textures


class MarketTest(unittest.TestCase):
    """Build both mirrored stairways from local texture fixtures."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.parts = jeuno_market.market(246, *_source())

    def test_all_faces_and_texture_coordinates(self):
        for part in self.parts:
            points, normals, _, uv = map(np.array, zip(*part['verts']))
            faces = np.array(part['tris'])
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            a, b, c = points.astype('f')[faces].transpose(1, 0, 2)
            dot = (np.cross(b - a, c - a) * normals[faces[:, 0]]).sum(1)
            self.assertLess(dot.max(), -1e-6)
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            a, b, c = uv[faces].transpose(1, 0, 2)
            area = np.linalg.det(np.stack((b - a, c - a), axis=1))
            self.assertGreater(abs(area).min(), 1e-6)

    def test_only_on_stone_curbs(self):
        for part in self.parts:
            x, y, z = np.array([v[0] for v in part['verts']]).T
            local = np.where(z > 0, x + 42, -32 - x)
            self.assertGreater(local.min(), -9.)
            self.assertLess(local.max(), 11.59)
            self.assertGreater(y.min(), -1.25)
            self.assertLess(y.max(), -.085)
            edge = abs(abs(z) - 8.)
            self.assertGreater(edge.min(), 1.9)
            self.assertLess(edge.max(), 2.9)
            if part['mat_name'] == 'market_stone':
                self.assertGreater(y.max(), -.1)
                bases = np.column_stack((x, z))[y > -.1]
                self.assertEqual(len(np.unique(bases, axis=0)), 28 * 8)

    def test_shade_under_the_cloth_and_shoes(self):
        oak = next(p for p in self.parts if p['mat_name'] == 'market_oak')
        posts, _, light, _ = map(np.array, zip(*oak['verts']))
        x, _, z = posts.T
        local = np.where(z > 0, x + 42, -32 - x)
        self.assertLess(light[local < 0, 0].max(), light[local > 10, 0].min())
        feet = next(p for p in self.parts if p['mat_name'] == 'market_stone')
        with Image.open(io.BytesIO(feet['albedo_png'])) as image:
            stone = np.array(image)
        self.assertLess(stone[48, 48, 0], stone[48, 8, 0])

    def test_gold_marks_on_opposite_stairs(self):
        flags = [part for part in self.parts if part.get('double_sided')]
        self.assertEqual(len(flags), 2)
        for part in flags:
            z = np.array([v[0][2] for v in part['verts']])
            with Image.open(io.BytesIO(part['albedo_png'])) as image:
                flag = np.array(image)
            self.assertGreater(flag[63, 64, 1], flag[63, 34, 1])
            if part['mat_name'] == 'market_shop':
                self.assertGreater(z.min(), 0.)
                self.assertGreater(flag[63, 34, 0], flag[63, 34, 2])
            else:
                self.assertLess(z.max(), 0.)
                self.assertLess(flag[63, 34, 0], flag[63, 34, 2])

    def test_unmatched_survey(self):
        objects, models, textures = _source()
        with self.assertRaisesRegex(ValueError, 'Port Jeuno'):
            jeuno_market.market(245, objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'sheet'):
            jeuno_market.market(246, objects, models, {})
        with self.assertRaisesRegex(ValueError, 'two'):
            jeuno_market.market(246, objects * 2, models, textures)
        with self.assertRaisesRegex(ValueError, 'two'):
            jeuno_market.market(246, [objects[0]] * 2, models, textures)
        for name in models:
            broken = dict(models, **{name: {}})
            with self.assertRaisesRegex(ValueError, name):
                jeuno_market.market(246, objects, broken, textures)


if __name__ == '__main__':
    unittest.main()
