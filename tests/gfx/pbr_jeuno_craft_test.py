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
        if number == 246 and sheet == 'e':
            height = 128
        pixels = bytes([105, 74, 39, 125]) * width * height
        textures['model', sheet] = (0, width, height, pixels)
        if name is None or name == fixture:
            objects.append(dict(name=fixture, scale=(1., 1., 1.),
                                pos=(0., 0., 0.), rot=(0., 0., 0.)))
    return objects, models, textures


def _points(part):
    return np.array([v[0] for v in part['verts']])


def _pixels(part, key):
    with Image.open(io.BytesIO(part[key])) as image:
        return np.array(image)


class JeunoCraftTest(unittest.TestCase):
    """Exercise the same expanded mesh buffers as the zone exporter."""

    def test_scaled_and_mirrored_fixtures(self):
        for number in (244, 245, 246):
            objects, models, textures = _source(number)
            for item in objects:
                item.update(scale=(-.85, .95, 1.), pos=(42., -8., 113.),
                            rot=(math.pi, 5.236, math.pi))
            parts = props.craft(number, objects, models, textures)
            names = {'hardware', 'oak', 'ju_w03c'}
            if number != 246:
                names.update(('ju_w01c', 'ju_w02c'))
            self.assertCountEqual([p['mat_key'] for p in parts], names)
            for part in parts:
                xyz, normals, _, uv = map(np.array, zip(*part['verts']))
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
                faces = np.array(part['tris'])
                a, b, c = xyz.astype('f')[faces].transpose(1, 0, 2)
                cross = np.cross(b - a, c - a)
                dots = np.sum(cross[:, None] * normals[faces], axis=2)
                self.assertTrue((dots < -1e-6).all())
                a, b, c = uv.astype('f')[faces].transpose(1, 0, 2)
                area = np.linalg.det(np.stack((b - a, c - a), axis=1))
                self.assertTrue((abs(area) > 1e-8).all())

    def test_lids_and_hoops(self):
        for number in (244, 245, 246):
            name = props._CASKS[number][0]
            parts = props.craft(number, *_source(number, name))
            points = {p['mat_key']: _points(p) for p in parts}
            wood = points['oak']
            radii = np.linalg.norm(wood[:, ::2], axis=1)
            self.assertLess(radii.max(), .58)
            self.assertGreater(radii.max(), .556)
            self.assertGreater(wood[:, 1].min(), -1.32)
            self.assertLess(wood[:, 1].max(), .01)
            outside = (wood[:, 1] > 0.) | (wood[:, 1] < -1.292)
            self.assertTrue((radii[outside] < .42).all())
            staves = wood[radii >= .425, 1]
            self.assertGreater(staves.min(), -1.292)
            self.assertLess(staves.max(), 0.)
            y = points['hardware'][:, 1]
            self.assertAlmostEqual(y.min(), -1.292)
            self.assertAlmostEqual(y.max(), 0.)
            oak = next(p for p in parts if p['mat_key'] == 'oak')
            faces = np.array(oak['tris'])
            for sign in (-1, 1):
                depth = sign * (wood[faces, 1] + .646)
                flat = np.ptp(depth, axis=1) < 1e-6
                lid = wood[faces[flat & (depth[:, 0] > .646)]]
                a, b, c = lid.transpose(1, 0, 2)
                area = -sign * np.cross(b - a, c - a)[:, 1].sum() / 2
                self.assertGreater(area, math.pi * .37**2)

    def test_stacked_barrel_grain(self):
        objects, models, textures = _source(245, 'c_talu')
        lower = objects[0]
        lower.update(index=410, rot=(1.5 * math.pi, math.pi / 3, math.pi))
        objects.append(dict(lower, index=411, pos=(.55, 0., .96)))
        for part in props.craft(245, objects, models, textures):
            first, second = np.split(_points(part), 2)
            np.testing.assert_allclose(first, second - objects[1]['pos'],
                                       atol=1e-7)
            uv = np.array([v[3] for v in part['verts']])
            a, b = np.split(uv, 2)
            if part['mat_key'] == 'oak':
                self.assertFalse(np.array_equal(a, b))
            else:
                np.testing.assert_array_equal(a, b)

    def test_trough_rim_and_feet(self):
        objects, models, textures = _source(245, '_ju_w03_h')
        objects[0].update(pos=(22., 1., -12.), scale=(.85, 1., 1.),
                          rot=(0., math.pi / 2, 0.))
        objects.append(dict(name='gaitou01'))
        parts = props.craft(245, objects, models, textures)
        by_name = {p['mat_key']: _points(p) - [22., 1., -12.] for p in parts}
        self.assertCountEqual(by_name, ('hardware', 'ju_w03c'))
        points = by_name['hardware']
        self.assertLess(np.abs(points[:, 0]).max(), .48)
        self.assertAlmostEqual(points[:, 1].min(), -.751)
        self.assertAlmostEqual(points[:, 1].max(), -.056)
        self.assertGreater(np.abs(points[:, 2]).max(), 1.9 * .85)
        self.assertLess(np.abs(points[:, 2]).max(), 1.97 * .85)
        feet = points[points[:, 1] > -.08, 2]
        self.assertTrue((np.abs(feet) > .8).all())
        self.assertAlmostEqual(feet.max(), -feet.min())
        wall = by_name['ju_w03c']
        self.assertGreater(wall[:, 1].min(), -.73)
        self.assertLess(wall[:, 1].max(), -.1)
        self.assertGreater(wall[:, 1].max(), -.3)
        self.assertLess(np.abs(wall[:, 0]).max(), np.abs(points[:, 0]).max())
        ornaments = points[(points[:, 1] > -.65) & (points[:, 1] < -.49)]
        for side in (-1, 1):
            row = wall[np.isclose(wall[:, 1], -.555) & (side * wall[:, 0] > 0)]
            row = row[np.argsort(row[:, 2])]
            for x in (-1.15, -.58, 0., .58, 1.15):
                face = np.interp(.85 * x, row[:, 2], side * row[:, 0])
                near = np.abs(ornaments[:, 2] - .85 * x) < .1
                depth = side * ornaments[near, 0]
                depth = depth[depth > 0]
                self.assertLess(depth.min(), face)
                self.assertGreater(depth.max(), face + .02)

    def test_urn_glaze_and_base(self):
        for name, _, sheet in props._URNS:
            parts = props.craft(244, *_source(244, name))
            by_name = {p['mat_key']: p for p in parts}
            metal = _points(by_name['hardware'])
            self.assertAlmostEqual(metal[:, 1].max(), 0.)
            small = sheet == 'ju_w02c'
            scale = .802 if small else 1.
            self.assertGreater(metal[:, 1].min(), -1.16 * scale)
            y = metal[:, 1] / scale
            handles = metal[(y > -.96) & (y < -.87)]
            for sign in (-1, 1):
                reach = .48 if small else .66
                self.assertGreater((sign * handles[:, 2]).max(), reach)
            body = _points(by_name[sheet])
            radius = np.linalg.norm(body[:, ::2], axis=1)
            self.assertAlmostEqual(radius.max(), .69 if small else .771)
            self.assertTrue((body[:, 1] < 0.).all())
            soil = body[:, 1] < -1.06 * scale
            self.assertTrue(soil.any())
            self.assertGreater(body[soil, 1].min(), metal[:, 1].min())
            self.assertLess(radius[soil].max(), .36 * scale)
            glaze = _pixels(by_name[sheet], 'albedo_png')
            self.assertTrue((glaze[..., 3] == 255).all())
            color = glaze[..., :3].mean(axis=(0, 1))
            self.assertGreater(color[0], color[1])
            self.assertGreater(color[1], color[2])

    def test_urn_painted_panels(self):
        for name, _, sheet in props._URNS:
            objects, models, textures = _source(245, name)
            _, width, height, pixels = textures['model', sheet]
            art = Image.frombytes('RGBA', (width, height), pixels)
            art.paste((164, 40, 40, 255), (0, 84, 64, 127))
            art.paste((40, 40, 164, 255), (64, 84, 128, 127))
            for left, right in ((0, 3), (61, 67), (125, 128)):
                art.paste((0, 0, 0, 0), (left, 84, right, 96))
            textures['model', sheet] = (0, width, height, art.tobytes())
            parts = props.craft(245, objects, models, textures)
            urn = next(p for p in parts if p['mat_key'] == sheet)
            rgb = _pixels(urn, 'albedo_png')[..., :3]
            h, w = rgb.shape[:2]
            row = rgb[h // 2]
            self.assertGreater(row[w // 4, 0], row[w // 4, 2])
            self.assertGreater(row[3 * w // 4, 2], row[3 * w // 4, 0])
            shoulder = rgb[h // 3, [0, w // 2, w - 1]]
            self.assertTrue((shoulder.sum(axis=1) > 120).all())

    def test_urn_wall_seams(self):
        for name, _, sheet in props._URNS:
            parts = props.craft(245, *_source(245, name))
            urn = next(p for p in parts if p['mat_key'] == sheet)
            xyz, normals, _, uv = map(np.array, zip(*urn['verts']))
            radius = np.linalg.norm(xyz[:, ::2], axis=1)
            belly = np.isclose(radius, radius.max())
            faces = np.array(urn['tris'])
            strip = uv[faces[belly[faces].any(axis=1)]]
            a, b, c = strip.transpose(1, 0, 2)
            area = np.linalg.det(np.stack((b - a, c - a), axis=1))
            self.assertTrue((area > 0).all())
            self.assertLess(np.ptp(strip[:, :, 0], axis=1).max(), .1)

            points, counts = np.unique(xyz[belly], axis=0, return_counts=True)
            seams = points[counts == 2]
            self.assertEqual(len(seams), 2)
            for point in seams:
                left, right = np.flatnonzero((xyz == point).all(axis=1))
                np.testing.assert_allclose(normals[left], normals[right])
                self.assertAlmostEqual(uv[left, 1], uv[right, 1])
                self.assertGreater(abs(uv[left, 0] - uv[right, 0]), .99)

    def test_urn_soil_uses_its_own_swatch(self):
        for name, _, sheet in props._URNS:
            objects, models, textures = _source(245, name)
            _, width, height, pixels = textures['model', sheet]
            source = Image.frombytes('RGBA', (width, height), pixels)
            bed = ((97, 49, 111, 63) if sheet == 'ju_w01c'
                   else (97, 33, 127, 63))
            source.paste((12, 15, 188, 125), bed)
            textures['model', sheet] = (0, width, height, source.tobytes())
            parts = props.craft(245, objects, models, textures)
            urn = next(p for p in parts if p['mat_key'] == sheet)
            color = _pixels(urn, 'albedo_png')
            uv = np.array([v[3] for v in urn['verts']])
            y = _points(urn)[:, 1]
            u, v = (uv * color.shape[1::-1]).astype(int).T
            blue = color[v, u, 2] > 100
            np.testing.assert_array_equal(blue, y == y.min())

    def test_material_maps(self):
        parts = props.craft(245, *_source(245))
        for part in parts:
            color = _pixels(part, 'albedo_png')
            normal = _pixels(part, 'normal_png')
            orm = _pixels(part, 'orm_png')
            self.assertEqual(color.shape, normal.shape)
            self.assertEqual(color.shape, orm.shape)
            self.assertGreater(color[..., 0].std(), 4.)
            self.assertGreater(orm[..., 1].std(), 3.)
            self.assertTrue((normal[..., 2] > 127).all())
            lengths = np.linalg.norm(normal[..., :3] / 127.5 - 1., axis=2)
            np.testing.assert_allclose(lengths, 1., atol=.015)
            if part['mat_key'] == 'hardware':
                self.assertGreater(orm[..., 2].mean(), 65.)
            else:
                self.assertFalse(orm[..., 2].any())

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
