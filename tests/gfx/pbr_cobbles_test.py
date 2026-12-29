"""Check the rounded cobbles on a painted fixture without game files."""

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import pbr_cook  # pylint: disable=wrong-import-position

if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    from pbr import cobbles
    from pbr import steps
    from pbr import world_check
else:
    np = pil_image = cobbles = steps = world_check = None

_SIZE = (512, 256)


@unittest.skipUnless(cobbles, 'Requires NumPy and Pillow')
class CobblesTest(unittest.TestCase):

    def setUp(self):
        # Dark round stones in pale lime, with grain on top.
        y, x = np.indices(_SIZE[::-1])
        radius = np.hypot(x % 64 - 31.5, y % 64 - 31.5)
        self.stone = radius < 20
        self.joint = radius > 30
        light = np.where(radius < 25, 85, 125)
        noise = np.random.default_rng(1).normal(0, 12, light.shape)
        color = np.clip(light + noise, 0, 255)
        rgba = np.dstack((color, color, color, np.full_like(color, 128)))
        rgba[:32, :32, 3] = 0
        self.albedo = pil_image.fromarray(np.uint8(rgba))
        height = np.where(radius < 25, 230, 70)
        self.height = pil_image.fromarray(np.uint8(height))
        self.maps = cobbles.maps(self.albedo, self.height)

    def test_paint_keeps_joints_and_loses_grain(self):
        before = np.asarray(self.albedo, float)
        after = np.asarray(self.maps['albedo'], float)
        np.testing.assert_array_equal(after[:, :, 3], before[:, :, 3])
        self.assertAlmostEqual(after[:, :, 0].mean(), before[:, :, 0].mean(),
                               delta=1)
        gap = [v[self.joint, 0].mean() - v[self.stone, 0].mean()
               for v in (before, after)]
        self.assertGreater(gap[1], .85 * gap[0])
        self.assertLess(after[self.stone, 0].std(),
                        .7 * before[self.stone, 0].std())

    def test_relief_is_round(self):
        pixels = np.asarray(self.maps['normal'], float)
        height = pixels[:, :, 3]
        self.assertGreater(height[self.stone].mean(),
                           height[self.joint].mean() + 80)
        vector = pixels[:, :, :3] / 127.5 - 1
        np.testing.assert_allclose(np.linalg.norm(vector, axis=2), 1,
                                   atol=.01)
        # No thin lips. The steepest side stays under about 20 degrees.
        self.assertGreater(vector[:, :, 2].min(), .94)
        # Red points right and green points up on each stone.
        self.assertGreater(vector[32, 54, 0], .03)
        self.assertLess(vector[32, 9, 0], -.03)
        self.assertGreater(vector[9, 32, 1], .03)
        self.assertLess(vector[54, 32, 1], -.03)

    def test_joints_stay_pale_in_shade(self):
        orm = np.asarray(self.maps['orm'], float) / 255
        self.assertGreater(orm[:, :, 0].min(), .94)
        self.assertGreater(orm[:, :, 1].min(), .75)
        self.assertEqual(orm[:, :, 2].max(), 0)

    def test_blur_wraps(self):
        values = np.zeros((32, 64))
        values[0, 0] = 1
        soft = cobbles.blur(values, 3)
        self.assertAlmostEqual(soft.sum(), 1)
        self.assertAlmostEqual(soft[0, -1], soft[0, 1])
        self.assertAlmostEqual(soft[-1, 0], soft[1, 0])

    def test_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            cooker = root / 'pbr_cook'
            self.assertTrue(pbr_cook.build_cooker(str(cooker)))
            base, out = root / 'base', root / 'out'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            normal = pil_image.new('RGB', _SIZE, (128, 128, 255))
            normal.putalpha(self.height)
            for kind, image in (('albedo', self.albedo), ('normal', normal)):
                steps.encode(cooker, image, 'orm',
                             folder / f'{cobbles.KEY}_{kind}.dds')
            with mock.patch.object(cobbles, 'SIZE', _SIZE):
                for path in (base, base / 'overlay', root):
                    with self.assertRaisesRegex(ValueError, 'new folder'):
                        cobbles.build(base, path, cooker)
                cobbles.build(base, out, cooker)
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            self.assertEqual(info['priority'], 215)
            target = out / info['materials_dir']
            self.assertEqual({p.name for p in target.iterdir()},
                             {cobbles.KEY + s for s in (
                                 '.mat', '_albedo.dds', '_normal.dds',
                                 '_orm.dds')})
            for kind, skip in (('albedo', 0), ('normal', 1), ('orm', 2)):
                size = tuple(v >> skip for v in _SIZE)
                world_check.check_map(target / f'{cobbles.KEY}_{kind}.dds',
                                      size, 98)

    def test_reject_wrong_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            folder = root / 'base/materials'
            folder.mkdir(parents=True)
            (folder / f'{cobbles.KEY}_albedo.dds').write_bytes(bytes(148))
            with self.assertRaisesRegex(ValueError, 'DDS'):
                cobbles.build(root / 'base', root / 'out', None)
            self.assertFalse((root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
