"""Check the worn paint and placement of the Lower Jeuno signs."""

import io
import math
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_shopfront  # pylint: disable=wrong-import-position


def _object(name):
    return dict(name=name, pos=(0., 0., 0.), scale=(1., 1., 1.),
                rot=(0., 0., 0.))


def _source():
    wood = bytes([80, 65, 47, 128]) * 128 * 128
    ink = np.full((64, 128, 4), (41, 48, 74, 136), np.uint8)
    ink[:, 1:16, :3] = (242, 238, 224)
    ink[:, 80:95, :3] = (242, 238, 224)
    ink[:9, :, 3] = 0
    textures = {
        ('model', 'kanban'): (0x4a4f37392ab371cf, 128, 128, wood),
        ('model', 'mark_01'): (0x3bbb0155ba451d2e, 128, 64, ink.tobytes()),
        ('model', 'ura_02'): (0x370c030f4f7da579, 256, 256, bytes(262144)),
    }
    return textures


def _hood(name):
    if name == 'k_sake':
        wood, mark, u = 0x8a716059090e817c, 0xb3a944f6cb54aa59, 65
    else:
        wood, mark, u = 0x9c6450ff4e3fbdaa, 0x9cfca7ea0b9ca1bf, 1
    vertices = []
    for side, order in ((1, (2, 0, 3, 1)), (-1, (2, 3, 0, 1))):
        for corner in order:
            y, z = divmod(corner, 2)
            point = (.025 * side, .2 + .7 * y, -1.6 + .7 * z)
            uv = ((u + (z if side > 0 else 1 - z) * 30) / 128,
                  (1 + 30 * y) / 64)
            vertices.append((point, (side, 0., 0.), 0, uv))
    return dict(subs=[
        dict(mesh_hash=wood, tex_key=('model', 'kanban'), flags=0),
        dict(mesh_hash=mark, tex_key=('model', 'mark_01'), flags=32768,
             verts=vertices, tris=[(0, 1, 2), (1, 3, 2), (4, 5, 6), (5, 7, 6)])
    ])


def _stand():
    points = {0: (159, 133), 1: (159, 158), 2: (151, 133), 3: (129, 158),
              4: (137, 133), 5: (129, 133), 67: (141, 129), 68: (147, 129),
              232: (151, 130), 239: (137, 130)}
    vertices = [None] * 240
    normal = np.array([0., -.22, 1.]) / math.hypot(.22, 1.)
    for i, (u, v) in points.items():
        y = (v - 158) * .02
        p = ((144 - u) * .023, y, .22 * y)
        vertices[i] = (p, normal, 0, (u / 256, v / 256))
    return dict(subs=[dict(mesh_hash=0x134593c006d87cb6, flags=0,
                           tex_key=('model', 'ura_02'), verts=vertices)])


def _atlas(part):
    return np.array(Image.open(io.BytesIO(part['albedo_png'])), int)


class ShopfrontTest(unittest.TestCase):
    """Check the recipe using only synthetic boards and paint."""

    def test_different_marks_and_wear_on_both_sides(self):
        for name, slot, sign in [('k_sake', 0, 1), ('k_yado', 1, -1)]:
            parts = jeuno_shopfront.shopfront(
                245, [_object(name)], {name: _hood(name)}, _source())
            self.assertEqual(len(parts), 2)
            board, pins = parts[0], parts[1]
            self.assertGreater(pins['metallic'], 0.)
            xyz, normals, _, uv = map(np.array, zip(*board['verts']))
            painted = uv[:, 0] < 2 / 3
            np.testing.assert_allclose(abs(xyz[painted, 0]), .051)
            u = uv[painted, 0] * 3 - slot
            z = (xyz[painted, 2] + 1.25) * normals[painted, 0]
            self.assertTrue(((u - .5) * z > 0).all())
            image = _atlas(board)
            w = len(image)
            patch = image[:, w * slot:w * (slot + 1), :3]
            np.testing.assert_array_equal(patch[5, 12], [80, 65, 47])
            row = patch[-10, :, 0]
            self.assertGreater((row[-1] - row[0]) * sign, 130)
            self.assertTrue((np.diff(row) * sign >= 0).all())

    def test_pins_cover_the_painted_heads(self):
        name = 'k_sake'
        parts = jeuno_shopfront.shopfront(
            245, [_object(name)], {name: _hood(name)}, _source())
        points = np.array([v[0] for v in parts[1]['verts']])
        for side, height in ((1, .4434), (-1, .4323)):
            for y, z in ((height, -1.696), (.416, -.804)):
                mask = ((points[:, 0] * side > 0.) &
                        (abs(points[:, 2] - z) < .1))
                pin = points[mask]
                self.assertAlmostEqual(pin[:, 1].mean(), y, delta=.001)
                self.assertAlmostEqual(pin[:, 2].mean(), z, delta=.001)
                self.assertGreaterEqual(np.ptp(pin[:, 1]), .09)

    def test_lectern_keeps_the_original_writing_exposed(self):
        parts = jeuno_shopfront.shopfront(
            245, [_object('bord02')], {'bord02': _stand()}, _source())
        self.assertEqual(len(parts), 1)
        xyz, _, _, uv = map(np.array, zip(*parts[0]['verts']))
        self.assertTrue((uv[:, 0] > 2 / 3).all())
        triangles = xyz[np.array(parts[0]['tris'])]
        x, y, _ = triangles.transpose(2, 0, 1)
        outside = ((x.min(1) > .31) | (x.max(1) < -.31) |
                   (y.max(1) < -.46) | (y.min(1) > -.03))
        self.assertTrue(outside.all())
        self.assertLess(y.min(), -.57)
        raised = xyz[:, 2] - .22 * xyz[:, 1]
        self.assertLess(raised.max(), .019)
        self.assertGreater(raised.max(), .017)
        self.assertGreaterEqual(raised.min(), -1e-7)

    def test_repeated_and_mirrored_placements(self):
        name = 'k_sake'
        model = {name: _hood(name)}
        original = _object(name)
        mirror = dict(original, pos=(23., -9., .1), scale=(-.8, .8, .8),
                      rot=(0., math.pi / 2., 0.))
        items = [original, _object('k_shop'), mirror]
        for part in jeuno_shopfront.shopfront(245, items, model, _source()):
            xyz, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertEqual((xyz[:, 0] > 20).sum(), len(xyz) // 2)
            self.assertTrue(((uv >= 0.) & (uv <= 1.)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            tris = np.array(part['tris'])
            a, b, c = xyz[tris].transpose(1, 0, 2)
            dots = np.sum(np.cross(b - a, c - a) * normals[tris[:, 0]], axis=1)
            self.assertTrue((dots < -1e-6).all())

    def test_other_districts_and_unknown_sources(self):
        name = 'k_sake'
        item = _object(name)
        for i, field in ((0, 'mesh_hash'), (1, 'mesh_hash'), (1, 'flags')):
            board = _hood(name)
            board['subs'][i][field] = 0
            with self.assertRaisesRegex(ValueError, name):
                jeuno_shopfront.shopfront(245, [item], {name: board}, _source())
        textures = _source()
        textures['model', 'mark_01'] = (0, 128, 64, b'')
        with self.assertRaisesRegex(ValueError, 'mark_01'):
            jeuno_shopfront.shopfront(245, [item], {name: _hood(name)},
                                      textures)
        with self.assertRaisesRegex(ValueError, '246'):
            jeuno_shopfront.shopfront(246, [], {}, {})
        with self.assertRaisesRegex(ValueError, 'No Lower Jeuno'):
            jeuno_shopfront.shopfront(245, [_object('k_shop')], {}, _source())


if __name__ == '__main__':
    unittest.main()
