"""Check the cutouts, placements and leaf folds on Jeuno's planters."""

import importlib.util
import io
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import jeuno_shrubs
else:
    np = pil_image = jeuno_shrubs = None


def _cards(name, key, pine):
    """Give each source triangle one tip or one planter anchor."""
    count = 28 if pine else 63
    verts = []
    for i in range(count):
        t = i * math.tau / (28 if pine else 21)
        x = .4 * math.cos(t)
        z = .4 * math.sin(t)
        if not pine:
            x += (i // 21 - 1) * 1.02
        y = -2.4 - .06 * i if pine else -.91
        uv = (.49, .125) if pine else (.25, .25)
        for offset, coord in (((0, 0, 0), uv), ((.12, 0, 0), (.01, .01)),
                              ((0, 0, .12), (.49, .01))):
            pos = np.array([x, y, z]) + offset
            verts.append((pos, (0, -1, 0), 0xffffffff, coord))
    sub = dict(verts=verts, tris=np.arange(count * 3).reshape(-1, 3),
               tex_key=('model', name), flags=0x2000, mesh_hash=key)
    return dict(subs=[sub])


def _street(number):
    models = {
        '_ju_w02_h': _cards('ju_w02c', 0xe8a4b6104f80e33f, True),
        '_ju_w03_h': _cards('ju_w03c', 0xd8c7924ddc12bcbe, False),
    }
    keys = (0xd70dbb9c05cebfc1, 0x6a09daf6aa622571)
    if number == 245:
        keys = (0x84b06c3947ef4c60, 0xe0dab32cd1d89963)
        models['_ju_w021_h'] = _cards('ju_w02c', 0x8264f9232ba37f82, True)
    pixels = bytes((95, 114, 68, 255)) * 128**2
    textures = {('model', name): (key, 128, 128, pixels)
                for key, name in zip(keys, ('ju_w02c', 'ju_w03c'))}
    objects = [dict(name=name, index=i, pos=(i * 10., 0., 0.),
                    rot=(0., 0., 0.), scale=(1., 1., 1.))
               for i, name in enumerate(models)]
    return objects, models, textures


def _positions(part):
    return np.array([v[0] for v in part['verts']])


@unittest.skipIf(jeuno_shrubs is None, 'Needs NumPy and Pillow')
class StreetTest(unittest.TestCase):

    def test_sunlit_tips_keep_detail_below_the_source_highlights(self):
        branches, _ = jeuno_shrubs.shrubs(245, *_street(245))
        pixels = np.asarray(pil_image.open(io.BytesIO(branches['albedo_png'])))
        for card in np.hsplit(pixels, 2):
            alpha = card[:, :, 3]
            visible = alpha > 24
            self.assertTrue(.2 < visible.mean() < .7)
            self.assertFalse(visible[:, [0, -1]].any())
            leaves = card[visible, :3]
            self.assertTrue((leaves < [95, 114, 68]).all())
            self.assertGreater(np.ptp(leaves[:, 1]), 24)
            tips = card[visible & (alpha < 100), 1]
            self.assertLess(tips.mean(), card[alpha == 255, 1].mean())

    def test_cypress_mask_and_planter_bounds(self):
        for number in (244, 245):
            branches, leaves = jeuno_shrubs.shrubs(number, *_street(number))
            self.assertTrue(branches['alpha_test'])
            self.assertFalse(leaves.get('alpha_test', False))
            image = pil_image.open(io.BytesIO(branches['albedo_png']))
            self.assertEqual(image.getchannel('A').getextrema(), (0, 255))
            trees = 1 if number == 244 else 2
            self.assertEqual(len(branches['tris']), trees * 28 * 8)
            self.assertLessEqual(len(leaves['tris']), 63 * 6)
            points = _positions(leaves)
            self.assertLess(abs(points[:, 0] - 10.).max(), 1.75)
            self.assertLess(abs(points[:, 2]).max(), .65)
            self.assertGreater(points[:, 1].min(), -1.17)
            self.assertLess(points[:, 1].max(), -.55)

    def test_winding_after_mirrored_scale(self):
        objects, models, textures = _street(245)
        for obj in objects:
            obj['scale'] = (-.85, 1., 1.)
            obj['rot'] = (0., .73, 0.)
        for part in jeuno_shrubs.shrubs(245, objects, models, textures):
            self.assertTrue(part['double_sided'])
            faces = np.asarray(part['tris'])
            a, b, c = _positions(part)[faces].transpose(1, 0, 2)
            outward = np.cross(c - a, b - a)
            normals = np.array([v[1] for v in part['verts']])
            dot = np.sum(outward[:, None] * normals[faces], axis=2)
            self.assertTrue((dot > 0).all())

    def test_placement_seed_and_unrelated_models(self):
        objects, models, textures = _street(244)
        first = jeuno_shrubs.shrubs(244, objects, models, textures)
        objects.insert(0, dict(name='_ju_w01_h'))
        repeat = jeuno_shrubs.shrubs(244, objects, models, textures)
        for part, other in zip(first, repeat):
            np.testing.assert_array_equal(_positions(part), _positions(other))
            self.assertEqual(part['albedo_png'], other['albedo_png'])
        objects[-1]['index'] += 1
        changed = jeuno_shrubs.shrubs(244, objects, models, textures)
        self.assertFalse(np.array_equal(_positions(first[1]),
                                        _positions(changed[1])))

    def test_reject_changed_anchors_and_sheets(self):
        objects, models, textures = _street(244)
        with self.assertRaisesRegex(ValueError, 'zone 246'):
            jeuno_shrubs.shrubs(246, objects, models, textures)
        with self.assertRaisesRegex(ValueError, 'foliage'):
            jeuno_shrubs.shrubs(244, objects, models, {})
        sub = models['_ju_w02_h']['subs'][0]
        sub['tris'] = sub['tris'][1:]
        with self.assertRaisesRegex(ValueError, '_ju_w02_h'):
            jeuno_shrubs.shrubs(244, objects, models, textures)


if __name__ == '__main__':
    unittest.main()
