"""Check Jeuno's casks and planters against their placement contracts."""

import io
import math
import pathlib
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno_craft as props  # pylint: disable=wrong-import-position

# pylint: disable=protected-access


def _source(number, name=None):
    fixtures = [props._CASKS[number][:3], props._TROUGH]
    if number != 246:
        fixtures.extend(props._URNS)
    objects, models, textures = [], {}, {}
    for fixture, key, sheet in fixtures:
        sub = dict(mesh_hash=key, flags=0, tex_key=('model', sheet))
        models[fixture] = dict(subs=[sub])
        width, height = (128, 128) if sheet.startswith('ju_') else (256, 256)
        pixels = bytes([105, 74, 39, 125]) * width * height
        textures['model', sheet] = (0, width, height, pixels)
        if name is None or name == fixture:
            objects.append(dict(name=fixture, scale=(1., 1., 1.),
                                pos=(0., 0., 0.), rot=(0., 0., 0.)))
    return objects, models, textures


def _points(part):
    return np.array([v[0] for v in part['verts']])


class JeunoCraftTest(unittest.TestCase):
    """Exercise the same expanded mesh buffers as the zone exporter."""

    def test_scaled_and_mirrored_fixtures(self):
        for number in (244, 245, 246):
            objects, models, textures = _source(number)
            for item in objects:
                item.update(scale=(-.85, .95, 1.), pos=(42., -8., 113.),
                            rot=(math.pi, 5.236, math.pi))
            parts = props.craft(number, objects, models, textures)
            self.assertEqual(len(parts), 2 if number == 246 else 4)
            for part in parts:
                xyz, normals, _, uv = map(np.array, zip(*part['verts']))
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
                faces = np.array(part['tris'])
                a, b, c = xyz.astype('f')[faces].transpose(1, 0, 2)
                cross = np.cross(b - a, c - a)
                dots = np.sum(cross * normals[faces[:, 0]], axis=1)
                self.assertTrue((dots < -1e-6).all())

    def test_lids_and_hoops(self):
        for number in (244, 245, 246):
            name = props._CASKS[number][0]
            parts = props.craft(number, *_source(number, name))
            points = {p['mat_key']: _points(p) for p in parts}
            wood = points['oak']
            radii = np.linalg.norm(wood[:, ::2], axis=1)
            self.assertLess(radii.max(), .58)
            self.assertGreater(radii.max(), .556)
            self.assertTrue((wood[:, 1] < 0.).all())
            self.assertTrue((wood[:, 1] > -1.292).all())
            y = points['hardware'][:, 1]
            self.assertAlmostEqual(y.min(), -1.292)
            self.assertAlmostEqual(y.max(), 0.)

    def test_trough_rim_and_feet(self):
        objects, models, textures = _source(245, '_ju_w03_h')
        objects[0].update(pos=(22., 1., -12.), scale=(.85, 1., 1.),
                          rot=(0., math.pi / 2, 0.))
        objects.append(dict(name='gaitou01'))
        parts = props.craft(245, objects, models, textures)
        self.assertEqual(len(parts), 1)
        points = _points(parts[0]) - [22., 1., -12.]
        self.assertLess(np.abs(points[:, 0]).max(), .48)
        self.assertAlmostEqual(points[:, 1].min(), -.751)
        self.assertAlmostEqual(points[:, 1].max(), -.056)
        self.assertGreater(np.abs(points[:, 2]).max(), 1.9 * .85)
        self.assertLess(np.abs(points[:, 2]).max(), 1.97 * .85)
        feet = points[points[:, 1] > -.08, 2]
        self.assertTrue((np.abs(feet) > .8).all())
        self.assertAlmostEqual(feet.max(), -feet.min())

    def test_urn_glaze_and_base(self):
        for name, _, sheet in props._URNS:
            parts = props.craft(244, *_source(244, name))
            by_name = {p['mat_key']: p for p in parts}
            metal = _points(by_name['hardware'])
            self.assertAlmostEqual(metal[:, 1].max(), 0.)
            limit = -.93 if sheet == 'ju_w02c' else -1.16
            self.assertGreater(metal[:, 1].min(), limit)
            raw = by_name[sheet]['albedo_png']
            with Image.open(io.BytesIO(raw)) as glaze:
                self.assertEqual(glaze.getpixel((26, 92)), (105, 74, 39, 255))

    def test_unreviewed_containers(self):
        for change in (dict(flags=8192), dict(mesh_hash=0),
                       dict(tex_key=('model', 'lamp'))):
            objects, models, textures = _source(246)
            models['_ju_w03_h']['subs'][0].update(change)
            with self.assertRaisesRegex(ValueError, '_ju_w03_h'):
                props.craft(246, objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'No containers'):
            props.craft(244, *_source(244, 'lamp'))


if __name__ == '__main__':
    unittest.main()
