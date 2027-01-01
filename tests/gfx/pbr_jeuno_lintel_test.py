"""Check Upper Jeuno's carved lintels and the clearance above each door."""

import io
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_lintel  # pylint: disable=wrong-import-position

_SURVEY = {
    'h_syoku0': (0xa4e79802d5de6f8f, 80, 119, (0, -4.1, -6.742), (1, 0, 0)),
    'h_minka0': (0xbc7da9c01052feee, 2, 8, (0, -4.1, -6.842), (1, 0, 0)),
    'h_shop0': (0x12e2f5ead362f54c, 16, 18, (-10.542, -3.6, 0), (0, 0, -1)),
    'h_kusuri0': (0x2e058094dbbe7151, 2, 8, (8.342, -3.6, 0), (0, 0, 1)),
}
_SHEET = ('model', 'komono_2')


def _fixture():
    models = {}
    up = np.array([0., -1., 0.])
    arc = [(0., .58588), (.34888, .55), (.76631, .44649), (1.07738, .23177),
           (1.2, 0.)]
    for name, (key, center, end, base, axis) in _SURVEY.items():
        verts = [None] * max(10, end + 1)
        verts[center] = (base,)
        free = [i for i in range(10) if i not in (center, end)]
        indices = free[:8] + [end]
        for i, j in zip(indices, range(-4, 5)):
            x, y = arc[abs(j)]
            verts[i] = (base + np.sign(j) * x * np.array(axis) + y * up,)
        tris = [(center, i, j) for i, j in zip(indices, indices[1:])]
        if name == 'h_kusuri0':
            verts.append(verts[indices[4]])
            tris[4] = (center, len(verts) - 1, indices[5])
        sub = dict(tex_key=_SHEET, mesh_hash=key, flags=0, verts=verts,
                   tris=tris)
        models[name] = dict(subs=[sub])
    pixels = bytes([103, 96, 90, 255]) * 256**2
    return models, {_SHEET: (0x54ab749564b6acb9, 256, 256, pixels)}


def _object(name, sign=1):
    return dict(name=name, pos=(0., 0., 0.), rot=(0., 0., 0.),
                scale=(sign, 1., 1.))


class JeunoLintelTest(unittest.TestCase):

    def test_stationary_arch_clearance(self):
        models, textures = _fixture()
        for name, (_, _, _, base, axis) in _SURVEY.items():
            objects = [_object(name), _object('door_ins'), _object('h_shop')]
            part, = jeuno_lintel.lintel(244, objects, models, textures)
            self.assertEqual(len(part['tris']), 28)
            delta = np.array([v[0] for v in part['verts']]) - base
            self.assertLess(np.max(abs(delta @ axis)), 1.2)
            self.assertLess(delta[:, 1].max(), 0.)
            self.assertGreater(delta[:, 1].min(), -.586)
            depth = delta @ np.cross(axis, [0, -1, 0])
            self.assertAlmostEqual(depth.min(), -.003)
            self.assertAlmostEqual(depth.max(), .012)

    def test_mirrored_shop_winding_and_uvs(self):
        objects = [_object('h_shop0', sign) for sign in (1, -1)]
        mesh, = jeuno_lintel.lintel(244, objects, *_fixture())
        pos, normals, _, uv = map(np.array, zip(*mesh['verts']))
        self.assertLess(pos[:len(pos) // 2, 0].max(), -10.5)
        self.assertGreater(pos[len(pos) // 2:, 0].min(), 10.5)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        indices = np.array(mesh['tris'])
        a, b, c = pos.astype('f')[indices].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        dot = (cross * normals[indices[:, 0]]).sum(axis=1)
        self.assertTrue((dot < -1e-6).all())
        self.assertTrue(((uv >= 0) & (uv <= 1)).all())
        a, b, c = uv.astype('f')[indices].transpose(1, 0, 2)
        du, dv = (b - a).T
        eu, ev = (c - a).T
        self.assertTrue((abs(du * ev - dv * eu) > 1e-8).all())

    def test_crest_and_scrolls(self):
        mesh, = jeuno_lintel.lintel(244, [_object('h_syoku0')], *_fixture())
        image = Image.open(io.BytesIO(mesh['albedo_png'])).convert('L')
        # The crest and two scrolls should stand out even on plain stone.
        tone = np.asarray(image, float)
        for x in (.37, .5, .63):
            col = int(x * image.width)
            strip = tone[image.height // 3:3 * image.height // 4, col]
            self.assertGreater(np.ptp(strip), 45)

    def test_reject_other_meshes_and_sheets(self):
        objects = [_object('h_syoku0')]
        for change in (dict(flags=4096), dict(mesh_hash=0),
                       dict(tex_key=('model', 'doors'))):
            models, textures = _fixture()
            models['h_syoku0']['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, 'h_syoku0'):
                jeuno_lintel.lintel(244, objects, models, textures)
        models, textures = _fixture()
        textures[_SHEET] = (0, *textures[_SHEET][1:])
        with self.assertRaisesRegex(ValueError, 'texture'):
            jeuno_lintel.lintel(244, objects, models, textures)

    def test_other_zones_and_moving_doors(self):
        for zone in (188, 243, 245, 246, 297):
            self.assertEqual(jeuno_lintel.lintel(zone, [], {}, {}), [])
        with self.assertRaisesRegex(ValueError, 'placements'):
            jeuno_lintel.lintel(244, [_object('door_ins')], *_fixture())


if __name__ == '__main__':
    unittest.main()
