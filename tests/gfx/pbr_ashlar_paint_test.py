"""Check joints, color balance and output safety for the squared stones."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import ashlar_paint
else:
    np = ashlar_paint = None

LARGE = 'a9c1c77f481799dd'
SMALL = '047e588f8750947c'


def _wall(key, paint=122):
    """Draw grey blocks. The joints are as pale as the game's usual ones."""
    heads = ashlar_paint.WALLS[key]
    course = 256 // len(heads)
    sheet = np.full((256, 256, 4), (92, 88, 84, 128), np.uint8)
    for i, line in enumerate(heads):
        top = i * course
        sheet[top:top + course, list(line), :3] = paint
        sheet[top, :, :3] = paint
    # One dark block tests that painted tones survive.
    sheet[2:course - 1, heads[0][0] + 2:heads[0][1] - 1, :3] = 60
    return Image.fromarray(sheet).resize(ashlar_paint.SIZE,
                                         Image.Resampling.NEAREST)


@unittest.skipUnless(ashlar_paint, 'Requires NumPy')
class AshlarPaintTest(unittest.TestCase):
    """Use drawn sheets so no local game data is needed."""

    @classmethod
    def setUpClass(cls):
        cls.guides = {key: _wall(key) for key in ashlar_paint.WALLS}
        cls.maps = {key: ashlar_paint.maps(guide, key)
                    for key, guide in cls.guides.items()}

    def test_joint_tables_fit_the_sheet(self):
        for key, courses in ((LARGE, 8), (SMALL, 16)):
            heads = ashlar_paint.WALLS[key]
            self.assertEqual(len(heads), courses)
            for line in heads:
                gaps = np.diff((*line, line[0] + 256))
                self.assertGreaterEqual(gaps.min(), 13)

    def test_pale_joints_recede(self):
        # Some lime may stay on small stones. The drawn joints start at 1.39.
        for key, most, middle in ((LARGE, 1.1, .85), (SMALL, 1.25, .97)):
            maps = self.maps[key]
            light = np.asarray(maps['albedo'].convert('L'), float)
            heads = ashlar_paint.WALLS[key]
            course = 256 // len(heads) * 8
            ratios = []
            for i, line in enumerate(heads):
                rows = light[i * course + course // 3:
                             i * course + 2 * course // 3].mean(axis=0)
                for x in line:
                    joint, *sides = (
                        rows.take(range(x * 8 + a, x * 8 + b), mode='wrap')
                        for a, b in ((2, 6), (-36, -24), (32, 44)))
                    face = max(side.mean() for side in sides)
                    ratios.append(joint.mean() / face)
            self.assertLess(max(ratios), most)
            self.assertLess(np.median(ratios), middle)

    def test_lime_needs_pale_paint_and_breaks_up(self):
        bare = ashlar_paint.maps(_wall(LARGE, 70), LARGE)['albedo']
        rows = [np.asarray(image.convert('L'), float)[264:276].mean(axis=0)
                for image in (self.maps[LARGE]['albedo'], bare)]
        gain = rows[0] / rows[1]
        self.assertGreater(np.percentile(gain, 90), 1.08)
        self.assertGreater(np.ptp(np.percentile(gain, (10, 90))), .06)

    def test_mortar_varies(self):
        for maps in self.maps.values():
            light = np.asarray(maps['albedo'].convert('L'), float)[2:6]
            self.assertGreater(light.std() / light.mean(), .06)

    def test_color_and_mask_hold(self):
        for key, maps in self.maps.items():
            before = np.asarray(self.guides[key], float)
            after = np.asarray(maps['albedo'], float)
            np.testing.assert_allclose(after[..., :3].mean((0, 1)),
                                       before[..., :3].mean((0, 1)), atol=2)
            np.testing.assert_array_equal(after[..., 3], before[..., 3])

    def test_painted_block_tone_stays(self):
        light = np.asarray(self.maps[LARGE]['albedo'].convert('L'), float)
        dark = light[80:180, 60 * 8:100 * 8].mean()
        pale = light[80:180, 125 * 8:165 * 8].mean()
        self.assertLess(dark, .8 * pale)

    def test_normals_fall_into_the_joint(self):
        for key, maps in self.maps.items():
            normal = np.asarray(maps['normal'], float) / 127.5 - 1
            np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1,
                                       atol=.02)
            x = ashlar_paint.WALLS[key][0][1] * 8 + 4
            rows = np.s_[40:90]
            self.assertGreater(normal[rows, x - 12:x - 4, 0].mean(), .05)
            self.assertLess(normal[rows, x + 4:x + 12, 0].mean(), -.05)
            self.assertLess(normal[-12:-4, :, 1].mean(), -.05)
            self.assertGreater(normal[4:12, :, 1].mean(), .05)

    def test_maps_repeat_and_wrap(self):
        again = ashlar_paint.maps(self.guides[LARGE], LARGE)
        for kind, image in self.maps[LARGE].items():
            self.assertEqual(image.tobytes(), again[kind].tobytes())
        rough = np.asarray(again['orm'], float)[..., 1]
        for sheet in (rough, rough.T):
            seam = np.abs(sheet[0] - sheet[-1]).mean()
            inside = np.abs(np.diff(sheet, axis=0)).mean(axis=1).max()
            self.assertLessEqual(seam, inside + .5)

    def test_refuse_unsafe_inputs(self):
        with self.assertRaisesRegex(ValueError, 'size'):
            ashlar_paint.maps(Image.new('RGBA', (64, 64)), LARGE)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            link = root / 'link'
            link.symlink_to(root / 'missing')
            for out in (root, root / 'base/sub', link):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    ashlar_paint.build(root / 'base', out, None)


if __name__ == '__main__':
    unittest.main()
