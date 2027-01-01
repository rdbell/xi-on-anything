"""Check Jeuno's fitted notices and grilles without loading game data."""

import io
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_notices  # pylint: disable=wrong-import-position


def _textures():
    textures = {}
    for name, key, width, height in (
            ('door', 0x85b8dbbec5a66f58, 128, 256),
            ('stone01', 0x881ff7957ae6fb8c, 256, 256),
            ('ura_01', 0x15f0ce8619f0c282, 128, 256),
            ('box', 0x99f218d0c7b65558, 256, 128),
            ('stone02', 0x4b866f9bef69e991, 256, 256)):
        image = Image.new('RGBA', (width, height), (165, 165, 165, 136))
        if name == 'door':
            image.paste((89, 89, 89, 136), (42, 130, 52, 158))
            image.paste((255, 0, 0, 0), (41, 130, 42, 158))
        if name == 'box':
            image.putalpha(0)
        textures['model', name] = (key, width, height, image.tobytes())
    return textures


def _item(name, mirror=1):
    return dict(name=name, pos=(0., 0., 0.), rot=(0., 0., 0.),
                scale=(mirror, 1., 1.))


def _wall(name, key, rect):
    l, t, r, b = rect
    corners = [(l, t), (r, t), (l, b), (r, b)]
    verts = [((u, v, 0.), (0., 0., -1.), 0, (u / 128, v / 256))
             for u, v in corners]
    return dict(mesh_hash=key, flags=0x8000, tex_key=('model', name),
                verts=verts, tris=[(0, 1, 2), (1, 3, 2)])


def _block():
    return {'block01': dict(subs=[
        _wall('door', 0xc69515ca015bd67e, (168, 124, 196, 165)),
        _wall('ura_01', 0xe2e43439d537c81f, (0, 0, 8, 8))])}


def _triangles(part):
    points, normals, colors, uv = map(np.array, zip(*part['verts']))
    for values in (colors, uv):
        np.testing.assert_array_equal((values >= 0) & (values <= 1), True)
    faces = np.array(part['tris'])
    triangles = points[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    length = np.linalg.norm(cross, axis=1)
    np.testing.assert_array_less(1e-9, length)
    normal = -cross / length[:, None]
    dot = np.einsum('ij,ikj->ik', normal, normals[faces])
    np.testing.assert_allclose(dot, 1., atol=1e-6)
    return triangles


def _inside_edges(a, b):
    """Check that each edge of a has some part of b strictly inside."""
    edge = np.roll(a, -1, axis=1) - a
    normal = edge[..., ::-1] * [-1, 1]
    offset = b[:, None] - a[:, :, None]
    side = np.einsum('ijk,ijlk->ijl', normal, offset)
    return (side.max(axis=2) > 1e-10).all(axis=1)


class JeunoNoticesTest(unittest.TestCase):
    """Exercise the original paper islands and both mirrored grilles."""

    def setUp(self):
        self.textures = _textures()

    def test_ink_has_no_halo_or_bleed_from_neighbor(self):
        part, = jeuno_notices.notices(245, [_item('block01')], _block(),
                                      self.textures)
        image = Image.open(io.BytesIO(part['albedo_png'])).convert('RGB')
        uv = np.array([v[3] for v in part['verts']]) * image.size
        left, top = np.rint(uv.min(axis=0)).astype(int)
        right, bottom = np.rint(uv.max(axis=0)).astype(int)
        tile = np.array(image.crop((left, top, right, bottom)), dtype=int)
        np.testing.assert_array_equal(tile[..., 0], tile[..., 1])
        np.testing.assert_array_equal(tile[..., 0], tile[..., 2])
        self.assertTrue((np.diff(tile[..., 0], axis=1) >= 0).all())
        self.assertTrue((np.diff(tile, axis=0) == 0).all())
        self.assertGreater(tile[0, -1, 0] - tile[0, 0, 0], 100)

    def test_wrapped_print_fits_mirrored_wall(self):
        for sign in (1, -1):
            part, = jeuno_notices.notices(245, [_item('block01', sign)],
                                          _block(), self.textures)
            points = _triangles(part).reshape(-1, 3)
            np.testing.assert_allclose(abs(points[:, 0]).min(), 128 + 42)
            np.testing.assert_allclose(abs(points[:, 0]).max(), 128 + 62)
            np.testing.assert_allclose(points[:, 1].min(), 130)
            np.testing.assert_allclose(points[:, 1].max(), 158)
            self.assertAlmostEqual(points[:, 2].min(), -.028)
            self.assertAlmostEqual(points[:, 2].max(), 0.)

    def test_grille_bevels_share_edges_without_crossing(self):
        sub = dict(mesh_hash=0x9ccbe2d340fe184d, flags=0,
                   tex_key=('model', 'stone02'))
        models = {'iriguti': dict(subs=[sub])}
        for sign in (1, -1):
            part, = jeuno_notices.notices(245, [_item('iriguti', sign)],
                                          models, self.textures)
            triangles = _triangles(part)
            x = triangles[:, :, 0] * sign
            self.assertTrue((abs(x) > 1.34).all())
            self.assertTrue((abs(x) < 1.85).all())
            self.assertEqual((x > 0).sum(), (x < 0).sum())
            # Every bevel slopes into a recess. Only the two backing
            # panels are flat across the full width of a grille.
            front = triangles[np.ptp(triangles[:, :, 2], axis=1) > 0]
            a, b, c = front.transpose(1, 0, 2)
            area = np.cross(b - a, c - a)[:, 2]
            self.assertTrue((area > 0).all())
            # Project one of the paired grilles onto the wall. A pair of
            # bevels must have a separating edge, even inside each curl.
            faces = front[front[:, 0, 0] > 0, :, :2]
            boxes = (faces.min(1)[:, None] < faces.max(1)).all(axis=2)
            i, j = np.where(np.triu(boxes & boxes.T, k=1))
            overlap = (_inside_edges(faces[i], faces[j]) &
                       _inside_edges(faces[j], faces[i]))
            self.assertFalse(overlap.any())

    def test_frame_leaves_the_auction_notice_visible(self):
        sub = _wall('box', 0xd684c6659e4463bd, (203, 73, 245, 118))
        sub['flags'] = 0
        sub['tris'] = [(0, 1, 2)] * 6 + sub['tris']
        sub['verts'] = [(((x - 224) * .0165, (y - 96) * .018, -.06),
                         n, c, (x / 256, y / 128))
                        for (x, y, _), n, c, _ in sub['verts']]
        paper, metal = jeuno_notices.notices(
            245, [_item('bord01')], {'bord01': dict(subs=[sub])},
            self.textures)
        page = _triangles(paper)
        self.assertLess(page[..., 2].min(), -.06)
        trim = _triangles(metal)
        x, y = trim[:, :, 0], trim[:, :, 1]
        clear = ((x.min(1) > .23) | (x.max(1) < -.23) |
                 (y.min(1) > .32) | (y.max(1) < -.25))
        self.assertTrue(clear.all())

    def test_reject_other_zones_and_mismatched_bindings(self):
        objects = [_item('block01')]
        with self.assertRaisesRegex(ValueError, 'Lower Jeuno'):
            jeuno_notices.notices(244, objects, _block(), self.textures)
        for key, value in [('flags', 0), ('mesh_hash', 1),
                           ('tex_key', ('model', 'box'))]:
            models = _block()
            models['block01']['subs'][0][key] = value
            with self.assertRaisesRegex(ValueError, 'block01'):
                jeuno_notices.notices(245, objects, models, self.textures)
        self.textures['model', 'door'] = (1, 128, 256, b'')
        with self.assertRaisesRegex(ValueError, 'texture'):
            jeuno_notices.notices(245, objects, _block(), self.textures)

    def test_reject_missing_paper(self):
        tab = self.textures
        key, w, h, data = tab['model', 'door']
        pixels = bytearray(data)
        pixels[4 * (140 * w + 51) + 3] = 0
        tab['model', 'door'] = key, w, h, bytes(pixels)
        with self.assertRaisesRegex(ValueError, 'cutout'):
            jeuno_notices.notices(245, [_item('block01')], _block(), tab)


if __name__ == '__main__':
    unittest.main()
