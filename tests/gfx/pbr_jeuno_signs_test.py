"""Check Jeuno's painted shop marks, frames and iron brackets."""

import io
import math
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_signs  # pylint: disable=wrong-import-position


def _draw(key, sheet, flags=0):
    return dict(mesh_hash=key, tex_key=('model', sheet), flags=flags)


def _source(number, name):
    item = dict(name=name, pos=(0., 0., 0.), scale=(1., 1., 1.),
                rot=(0., 0., 0.))
    sheet, height = ('kanban', 128) if number == 244 else ('l', 256)
    if name.startswith('kn_'):
        subs = [_draw(0x97546d50733f1403, 'e_kanban'),
                _draw(0x3c272e9b9abe3a18, 'sin_1', 32768)]
    else:
        shops = jeuno_signs._SHOPS  # pylint: disable=protected-access
        subs = [_draw(shops[number][name], sheet)]
        if number == 244:
            decal = {'k_buki': 0x54cf953717714f17,
                     'k_zakka': 0xf2e73a087f90f45b,
                     'k_choko': 0xfadb71b0ed251888}[name]
            arm = (0xb7b9620700fb191b if name == 'k_choko'
                   else 0x5ad69bbfdee40f19)
            subs.extend([_draw(arm, 'bronze'), _draw(decal, 'sin_1', 32768)])
    pixels = bytes([80, 63, 42, 128]) * 128 * height
    textures = {('model', sheet): (0, 128, height, pixels)}
    art = np.full((64, 128, 4), (41, 48, 74, 136), np.uint8)
    # A vertical paint edge and a worn strip across the top.
    art[:, 80:96, :3] = (180, 157, 82)
    art[:, 32:48, :3] = (240, 238, 224)
    art[32:44, :, 3] = 0
    for tag, key in (('sin_1', 0xeb1dfe972eaed226),
                     ('mark_01', 0x3bbb0155ba451d2e),
                     ('mark_02', 0x3b00becb924ff1a5)):
        textures['model', tag] = (key, 128, 64, art.tobytes())
    return [item], {name: dict(subs=subs)}, textures


def _parts(number, name):
    parts = jeuno_signs.signs(number, *_source(number, name))
    return {part['mat_key']: part for part in parts}


def _port_posts():
    objects, models, textures = _source(246, 'k_choko')
    for x in (-44., -30.):
        objects.append(dict(objects[0], name='k_hasira', pos=(x, -.1, 5.6)))
    models['k_hasira'] = dict(subs=[_draw(0x5f774682a3ce3b82, 's'),
                                     _draw(0x34422b7244c77013, 'e')])
    art = np.full((128, 256, 4), (78, 70, 62, 128), np.uint8)
    art[26:64, 48:64, :3] += 52
    textures['model', 'e'] = (0x4278fe3430b77ffb, 256, 128, art.tobytes())
    return objects, models, textures


def _painted_tile(part):
    uv = np.array([v[3] for v in part['verts']])
    image = Image.open(io.BytesIO(part['albedo_png'])).convert('RGB')
    left, top = (uv.min(0) * image.size).astype(int)
    right, bottom = np.ceil(uv.max(0) * image.size).astype(int)
    return np.array(image.crop((left, top, right, bottom)), dtype=int)


class JeunoSignsTest(unittest.TestCase):
    """Exercise both faces of the hanging boards and the tilted stands."""

    def test_emblem_clearance(self):
        for number in (244, 246):
            for name, y, z, height, width, span in (
                    ('k_choko', .1495, -1.5, .348, .354, .745),
                    ('k_zakka', .036, -1.4, .351, .351, .828)):
                parts = _parts(number, name)
                self.assertCountEqual(parts, ['sign_wood', 'sign_gilt',
                                              'sign_paint', 'sign_iron'])
                for key in ('sign_wood', 'sign_gilt', 'sign_iron'):
                    part = parts[key]
                    xyz = np.array([p for p, *_ in part['verts']])
                    self.assertGreaterEqual(xyz[:, 2].min(), z - span)
                    self.assertLess(xyz[:, 2].max(), 0.)
                    self.assertAlmostEqual(xyz[:, 0].min(), -xyz[:, 0].max())
                    # Each triangle must lie beyond one side of the opening.
                    faces = xyz[np.array(part['tris'])]
                    dy, dz = faces[:, :, 1] - y, faces[:, :, 2] - z
                    clear = ((dy.min(1) > height) | (dy.max(1) < -height) |
                             (dz.min(1) > width) | (dz.max(1) < -width))
                    self.assertTrue(clear.all(), (number, name, key))
                arm = np.array([p for p, *_ in parts['sign_iron']['verts']])
                self.assertAlmostEqual(arm[:, 2].min(), z, delta=.01)
                self.assertGreater(arm[:, 2].max(), -.2)

    def test_mark_faces_out_on_both_sides(self):
        for number in (244, 246):
            part = _parts(number, 'k_choko')['sign_paint']
            xyz, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertEqual(len(part['tris']), 4)
            self.assertTrue((abs(xyz[:, 0]) > .125).all())
            self.assertTrue((abs(xyz[:, 0]) < .161).all())
            self.assertTrue((normals[:, 0] * xyz[:, 0] > 0).all())
            horizontal = (xyz[:, 2] + 1.5) * normals[:, 0]
            u = uv[:, 0] - uv[:, 0].mean()
            self.assertTrue((horizontal * u > 0).all())
            self.assertTrue(((xyz[:, 1] - .1495) * (uv[:, 1] - .5) > 0).all())

    def test_worn_ink_has_no_halo(self):
        tile = _painted_tile(_parts(244, 'k_choko')['sign_paint'])
        row = tile[-10, :, 0]
        self.assertGreater(row[-1] - row[0], 100)
        self.assertTrue((np.diff(row) >= 0).all())
        self.assertGreater(tile[-10, -10, 0], tile[10, -10, 0] + 40)
        self.assertGreater(tile[-10, 8, 2], tile[-10, 8, 0])
        self.assertGreater(tile[-10, -8, 0], tile[-10, -8, 2])

    def test_easel_uses_the_shop_mark(self):
        parts = _parts(244, 'kn_buki')
        self.assertNotIn('sign_iron', parts)
        face = parts['sign_paint']
        self.assertEqual(len(face['tris']), 2)
        xyz, normals, _, uv = map(np.array, zip(*face['verts']))
        np.testing.assert_allclose(normals[:, 1], -.23)
        self.assertTrue((normals[:, 2] < -.97).all())
        self.assertTrue((xyz[:, 0] * (uv[:, 0] - uv[:, 0].mean()) > 0).all())
        np.testing.assert_array_equal(
            _painted_tile(face),
            _painted_tile(_parts(244, 'k_buki')['sign_paint']))

    def test_lower_rail_covers_the_easel_edge(self):
        wood = _parts(244, 'kn_buki')['sign_wood']
        # The top front edge of the original crossbar must sit inside
        # the bevel or a broken dark line shows through the wood.
        edge = (0., -.499224, -.496099)
        clearance = [(p - edge) @ n for p, n, *_ in wood['verts']
                     if abs(p[0]) > .48 and p[1] > -.6]
        self.assertGreater(min(clearance), .001)

    def test_port_post_footings(self):
        meshes = jeuno_signs.signs(246, *_port_posts())
        parts = {part['mat_key']: part for part in meshes}
        block = parts['sign_granite']
        xyz, normals, _, uv = map(np.array, zip(*block['verts']))
        self.assertTrue(((uv >= 0.) & (uv <= 1.)).all())
        shoes = np.array([v[0] for v in parts['sign_iron']['verts']])
        for x in (-44., -30.):
            center = [x - .0005, -.1, 5.623]
            local = xyz - center
            placed = abs(local[:, 0]) < 1.
            foot = local[placed]
            self.assertGreater(foot[:, 1].max(), 0.)
            self.assertLess(abs(foot[:, (0, 2)]).max(), .44)
            side = foot[:, (0, 2)] * normals[placed][:, (0, 2)]
            self.assertTrue((side.sum(1) > 0.).all())
            shoe = shoes[abs(shoes[:, 0] - x) < 1.] - center
            self.assertGreater(shoe[:, 1].max(), foot[:, 1].min())
            self.assertLess(shoe[:, 1].min(), -1.3)
        tile = np.array(Image.open(io.BytesIO(block['albedo_png'])))[:, :, :3]
        self.assertGreater(tile[:, -32, 0].mean(), tile[:, 32, 0].mean() + 40)
        self.assertLess(tile[5].mean(), tile[125].mean())
        relief = Image.open(io.BytesIO(block['normal_png']))
        self.assertEqual(relief.size, (tile.shape[1], tile.shape[0]))

    def test_port_post_source(self):
        objects, models, textures = _port_posts()
        sheet = textures.pop(('model', 'e'))
        with self.assertRaisesRegex(ValueError, 'post artwork'):
            jeuno_signs.signs(246, objects, models, textures)
        textures['model', 'e'] = sheet
        models['k_hasira']['subs'].pop()
        with self.assertRaisesRegex(ValueError, 'post mesh'):
            jeuno_signs.signs(246, objects, models, textures)

    def test_mirror_and_scale(self):
        objects, models, textures = _source(246, 'k_choko1')
        objects[0].update(pos=(42., -5., 6.), scale=(-.65, .65, .65),
                          rot=(0., math.pi / 2, 0.))
        objects.extend([dict(name='lamp2'), dict(name='hiyoke')])
        for part in jeuno_signs.signs(246, objects, models, textures):
            xyz, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv >= 0.) & (uv <= 1.)).all())
            self.assertAlmostEqual(xyz[:, 2].mean(), 6.)
            if part['mat_key'] in ('sign_wood', 'sign_paint'):
                self.assertAlmostEqual(xyz[:, 0].mean(), 42. - 1.5 * .65)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            faces = np.array(part['tris'])
            a, b, c = xyz.astype('f')[faces].transpose(1, 0, 2)
            dots = np.sum(np.cross(b - a, c - a) * normals[faces[:, 0]], axis=1)
            self.assertTrue((dots < -1e-6).all())

    def test_unreviewed_draws(self):
        for i, change in ((0, dict(mesh_hash=0)), (0, dict(flags=32768)),
                          (0, dict(tex_key=('model', 'sin_1'))),
                          (1, dict(mesh_hash=0)), (2, dict(flags=0)),
                          (2, dict(mesh_hash=0xf2e73a087f90f45b))):
            objects, models, textures = _source(244, 'k_buki')
            models['k_buki']['subs'][i].update(change)
            with self.assertRaisesRegex(ValueError, 'k_buki'):
                jeuno_signs.signs(244, objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'No shop signs'):
            jeuno_signs.signs(246, [dict(name='gaitou01')], {}, {})

    def test_unreviewed_artwork(self):
        for number, tag in ((244, 'sin_1'), (246, 'mark_02')):
            objects, models, textures = _source(number, 'k_choko')
            textures['model', tag] = (0, 128, 64, b'')
            with self.assertRaisesRegex(ValueError, tag):
                jeuno_signs.signs(number, objects, models, textures)


if __name__ == '__main__':
    unittest.main()
