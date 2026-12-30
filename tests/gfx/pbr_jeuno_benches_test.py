"""Check the fit and materials of the Ru'Lude garden benches."""

import io
import math
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_benches  # pylint: disable=wrong-import-position


def _source():
    item = dict(name='isu', pos=(0., 0., 0.), rot=(0., 0., 0.),
                scale=(1., 1., 1.))
    sheet = ('model', 'map13')
    sub = dict(mesh_hash=0xf77a18cfd16b0e24, flags=0, tex_key=sheet)
    pixels = np.zeros((256, 256, 4), dtype='uint8')
    for i, row in enumerate((214, 224, 234, 244)):
        pixels[row:row + 7, 15:113, :3] = 60 + i * 32
    texture = (0x10bff5675aaa2c73, 256, 256, pixels.tobytes())
    return [item], {'isu': dict(subs=[sub])}, {sheet: texture}


class BenchTest(unittest.TestCase):
    """Exercise the complete overlay with a synthetic texture sheet."""

    def test_slats_and_fasteners(self):
        wood, metal = jeuno_benches.benches(*_source())
        points, normals, _, uv = map(np.array, zip(*wood['verts']))
        np.testing.assert_allclose(abs(points).max(0), [1.503, .456, .308])
        self.assertLess((abs(points[:, 0]) + abs(points[:, 2])).max(), 1.71)
        self.assertTrue(np.any(np.isclose(normals[:, 1], -math.sqrt(.5))))
        top = (points[:, 1] == points[:, 1].min()) & (normals[:, 1] == -1)
        centers = []
        for row in range(4):
            slat = points[top & (np.floor(uv[:, 1] * 4) == row)]
            self.assertGreater(np.ptp(slat[:, 0]), 2.95)
            self.assertLess(np.ptp(slat[:, 2]), .14)
            centers.append((slat[:, 2].min() + slat[:, 2].max()) / 2)
        np.testing.assert_allclose(np.diff(centers), .157)
        hardware = np.array([p for p, _, _, _ in metal['verts']])
        tips = hardware[hardware[:, 1] == hardware[:, 1].min()]
        for sign in (-1, 1):
            heads = tips[tips[:, 0] * sign > 0]
            np.testing.assert_allclose(np.unique(heads[:, 2]), centers)
        self.assertGreater(metal['metallic'], wood['metallic'])
        self.assertLess(metal['roughness'], wood['roughness'])

    def test_texture_uses_the_four_boards(self):
        wood, _ = jeuno_benches.benches(*_source())
        image = np.array(Image.open(io.BytesIO(wood['albedo_png'])))
        self.assertTrue((image[..., 3] == 255).all())
        rows = np.split(image[..., :3], 4)
        self.assertTrue((np.diff([row.mean() for row in rows]) > 20).all())
        self.assertTrue(all(row[..., 0].std() > 3 for row in rows))

    def test_rotated_and_mirrored_benches(self):
        items, models, textures = _source()
        items.append(dict(name='isu', pos=(35., 3., -45.),
                          rot=(0., math.pi / 2, 0.), scale=(-1., 1., 1.)))
        items.append(dict(name='funsui'))
        for part in jeuno_benches.benches(items, models, textures):
            points, normals, _, uv = map(np.array, zip(*part['verts']))
            self.assertTrue(((uv > 0) & (uv < 1)).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            a, b = np.split(points, 2)
            np.testing.assert_allclose(np.ptp(b, axis=0),
                                       np.ptp(a, axis=0)[::-1])
            np.testing.assert_allclose((b.min(0) + b.max(0))[[0, 2]] / 2,
                                       [35., -45.])
            faces = np.array(part['tris'])
            p, q, r = points.astype('f')[faces].transpose(1, 0, 2)
            cross = np.cross(q - p, r - p)
            self.assertLess((cross[:, None] * normals[faces]).sum(2).max(),
                            -1e-6)

    def test_reject_unmatched_sources(self):
        items, models, textures = _source()
        with self.assertRaisesRegex(ValueError, 'placements'):
            jeuno_benches.benches([], models, textures)
        with self.assertRaisesRegex(ValueError, 'texture'):
            jeuno_benches.benches(items, models, {})
        for field, value in [('mesh_hash', 0), ('flags', 1),
                             ('tex_key', ('model', 'map07'))]:
            items, models, textures = _source()
            models['isu']['subs'][0][field] = value
            with self.assertRaisesRegex(ValueError, 'mesh'):
                jeuno_benches.benches(items, models, textures)


if __name__ == '__main__':
    unittest.main()
