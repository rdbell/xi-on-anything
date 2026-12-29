"""Check forest floor relief and compressed maps without game assets."""

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    import numpy as np
    from PIL import Image as pil_image
    import pbr_cook
    from pbr import forest_floor
    from pbr import steps
    from pbr import world_check
else:
    np = pil_image = pbr_cook = forest_floor = steps = world_check = None


@unittest.skipUnless(forest_floor, 'Requires NumPy and Pillow')
class ForestFloorTest(unittest.TestCase):

    def test_flat_soil_has_no_grain(self):
        source = pil_image.new('RGBA', (128, 256), (74, 48, 32, 136))
        maps, mask = forest_floor.maps(source, forest_floor.SOIL)
        trial, _ = forest_floor.maps(source, forest_floor.SOIL,
                                     soil_detail=True)
        for kind, image in maps.items():
            self.assertEqual(image.tobytes(), trial[kind].tobytes())
        self.assertEqual(maps['albedo'].tobytes(), source.tobytes())
        self.assertEqual(maps['normal'].getextrema(),
                         ((128, 128), (128, 128), (255, 255)))
        self.assertEqual(maps['orm'].getchannel('B').getextrema(), (0, 0))
        self.assertEqual(mask.min(), 1)

    def test_root_crosses_wrap(self):
        source = pil_image.new('RGBA', (256, 256), (63, 44, 32, 136))
        source.paste((147, 116, 64, 0), (124, 24, 132, 232))
        pixels = np.asarray(source)
        rolled = pil_image.fromarray(np.roll(pixels, 128, axis=1))
        maps, _ = forest_floor.maps(source, forest_floor.SOIL)
        shifted, _ = forest_floor.maps(rolled, forest_floor.SOIL)
        for kind, image in maps.items():
            ref = np.roll(np.asarray(image), image.width // 2, axis=1)
            np.testing.assert_array_equal(ref, np.asarray(shifted[kind]))
        color = np.asarray(maps['albedo'])
        np.testing.assert_array_equal(color[..., 3], pixels[..., 3])
        np.testing.assert_allclose(color.mean((0, 1)), pixels.mean((0, 1)),
                                   atol=1)
        normal = np.asarray(maps['normal'])
        self.assertLess(normal[64, 61, 0], 128)
        self.assertGreater(normal[64, 66, 0], 128)
        self.assertGreater(normal[..., 2].min(), 210)

    def test_detail_follows_faint_marks_across_the_wrap(self):
        source = pil_image.new('RGBA', (128, 256), (64, 58, 42, 136))
        source.paste((76, 70, 54, 0), (64, 24, 65, 232))
        source.paste((192, 186, 170, 255), (96, 24, 97, 232))
        key = forest_floor.SOIL
        base, _ = forest_floor.maps(source, key)
        trial, _ = forest_floor.maps(source, key, soil_detail=True)
        pixels = np.asarray(source)
        rolled = pil_image.fromarray(np.roll(pixels, (128, 64), axis=(0, 1)))
        shifted, _ = forest_floor.maps(rolled, key, soil_detail=True)
        for kind, image in trial.items():
            offset = (image.height // 2, image.width // 2)
            ref = np.roll(np.asarray(image), offset, axis=(0, 1))
            np.testing.assert_array_equal(ref, np.asarray(shifted[kind]))
        color = np.asarray(trial['albedo'])
        np.testing.assert_array_equal(color[..., 3], pixels[..., 3])
        delta = color.astype(int) - np.asarray(base['albedo'])
        self.assertGreater(delta[128, 64, 0], 0)
        self.assertGreater(delta[128, 64, 0], delta[128, 96, 0])
        np.testing.assert_allclose(delta.mean((0, 1)), 0, atol=1)
        self.assertEqual(trial['normal'].tobytes(), base['normal'].tobytes())
        rough = trial['orm'].getchannel('G')
        self.assertGreaterEqual(rough.getextrema()[0], round(.65 * 255))
        self.assertGreater(rough.getextrema()[0],
                           base['orm'].getchannel('G').getextrema()[0])

    def test_cliff_and_grey_rock(self):
        source = pil_image.new('RGB', (256, 512), (78, 91, 45))
        source.paste((93, 92, 89), (0, 128, 128, 512))
        _, mask = forest_floor.maps(source, forest_floor.JUGNER)
        self.assertEqual(mask[:64].max(), 0)
        self.assertEqual(mask[128:192, 16:48].max(), 0)
        self.assertEqual(mask[128:192, 80:112].min(), 1)
        self.assertGreater(mask[135, 0], 0)
        self.assertLess(mask[135, 0], 1)

    def test_reject_incomplete_or_unsafe_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            base = pathlib.Path(temp) / 'base'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            out = base.parent / 'out'
            params = folder / f'{forest_floor.JUGNER}.mat'
            params.write_text('keep_alpha=1\nkeep_alpha=0\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'original alpha'):
                forest_floor.build(base, out, None)
            params.write_text('keep_alpha=1\n', encoding='utf-8')
            for path in (base, base / 'out', base.parent):
                with self.assertRaises(ValueError):
                    forest_floor.build(base, path, None)
            with self.assertRaises(FileNotFoundError):
                forest_floor.build(base, out, None)
            self.assertEqual(list(base.parent.iterdir()), [base])

    def test_cooked_sheet(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, out = root / 'base', root / 'pack'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            key = forest_floor.JUGNER
            size = (256, 512)
            cooker = root / 'pbr_cook'
            self.assertTrue(pbr_cook.build_cooker(str(cooker)))
            params = 'keep_alpha=1\nantitile=0\n'
            (folder / f'{key}.mat').write_text(params, encoding='utf-8')
            for kind, value, skip in (('albedo', (71, 92, 47), 0),
                                      ('normal', (128, 128, 255), 1),
                                      ('orm', (236, 156, 0), 2)):
                image = pil_image.new('RGB', size, value)
                if kind == 'albedo':
                    image.paste((96, 126, 66), (60, 256, 100, 384))
                steps.encode(cooker, image, kind,
                             folder / f'{key}_{kind}.dds', skip)
            with mock.patch.object(forest_floor, 'SHEETS', {key: size}):
                forest_floor.build(base, out, cooker)
            info = json.loads((out / 'pack.json').read_text(encoding='utf-8'))
            result = out / info['materials_dir']
            text = (result / f'{key}.mat').read_text(encoding='utf-8')
            self.assertEqual(text, params)
            for kind, skip, fmt in (('albedo', 0, 98), ('normal', 1, 83),
                                    ('orm', 2, 98)):
                path = result / f'{key}_{kind}.dds'
                dims = tuple(n >> skip for n in size)
                world_check.check_map(path, dims, fmt)
                before = (folder / path.name).read_bytes()
                after = path.read_bytes()
                self.assertNotEqual(before, after)
                offset = 148
                for level in range(4):
                    count = (dims[0] >> level) * (dims[1] >> level)
                    end = offset + count // 4
                    self.assertEqual(before[offset:end], after[offset:end])
                    offset += count
                self.assertEqual(before[offset:], after[offset:])

    def test_soil_overlay_only_cooks_soil(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base = root / 'base'
            folder = base / 'materials'
            folder.mkdir(parents=True)
            out = root / 'overlay'
            key = forest_floor.SOIL
            size = (128, 256)
            cooker = root / 'pbr_cook'
            self.assertTrue(pbr_cook.build_cooker(str(cooker)))
            (folder / f'{key}.mat').write_text('keep_alpha=1\n',
                                               encoding='utf-8')
            image = pil_image.new('RGB', size, (67, 48, 37))
            image.paste((192, 186, 170), (60, 0, 68, 256))
            for kind, skip in (('albedo', 0), ('normal', 1), ('orm', 2)):
                steps.encode(cooker, image, kind,
                             folder / f'{key}_{kind}.dds', skip)
            with mock.patch.dict(forest_floor.SHEETS, {key: size}):
                forest_floor.build(base, out, cooker, soil_detail=True)
            info = json.loads((out / 'pack.json').read_text(encoding='utf-8'))
            self.assertGreater(info['priority'], forest_floor.PACK['priority'])
            result = out / info['materials_dir']
            self.assertEqual({p.name for p in result.iterdir()},
                             {p.name for p in folder.iterdir()})
            with pil_image.open(result / f'{key}_orm.dds') as orm:
                self.assertGreater(orm.getchannel('G').getextrema()[0], 160)


if __name__ == '__main__':
    unittest.main()
