"""Check the four Jeuno paving layouts and the Port street bindings."""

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
    from pbr import jeuno_paving as paving
else:
    np = pil_image = paving = None

_STREETS = ('6606be6c97e9c716', '82098348f186b748', '3d1326e51271ad96',
            '92ba93598fee5160', 'eab58b0e2f155b2e', 'd578bd40a13de8b2')


def _guide(key):
    pixels = np.full((1024, 1024, 4), 105, dtype=np.uint8)
    pixels[:, :, 3] = np.arange(1024, dtype=np.uint8)
    if key == paving.UPPER:
        pixels[:, 219:221, :3] = 170
        pixels[759:761, :, :3] = 45
    if key == paving.PORT:
        pixels[:, :512, :3] = (250, 5, 30)
    return pil_image.fromarray(pixels)


@unittest.skipUnless(paving, 'Requires NumPy and Pillow')
class JeunoPavingTest(unittest.TestCase):
    """Use flat stone so only the painted and measured seams stand out."""

    @classmethod
    def setUpClass(cls):
        keys = paving.GARDENS, paving.UPPER, paving.LOWER, paving.PORT
        cls.maps = {key: paving.maps(key, _guide(key)) for key in keys}

    def _check_joint(self, key, axis, rows, line):
        maps = self.maps[key]
        normal = np.asarray(maps['normal']).swapaxes(0, axis)[rows]
        orm = np.asarray(maps['orm']).swapaxes(0, axis)[rows]
        seam = slice(line - 1, line + 1)
        face = slice(line + 9, line + 12)
        self.assertLess(normal[:, seam, 3].mean(),
                        normal[:, face, 3].mean() - 30)
        self.assertLess(orm[:, seam, 0].mean(), orm[:, face, 0].mean())
        self.assertGreater(orm[:, seam, 1].mean(), orm[:, face, 1].mean())
        # Red points into the joint. The shader flips green.
        slopes = normal[:, :, axis].mean(0) - 127.5
        if axis:
            slopes = -slopes
        self.assertGreater(slopes[line - 4:line - 1].mean(), 5)
        self.assertLess(slopes[line + 1:line + 4].mean(), -5)

    def test_mosaic_surrounds_and_center(self):
        for axis in (0, 1):
            for line in (20, 48, 96):
                self._check_joint(paving.GARDENS, axis, slice(106, 116), line)

    def test_upper_traces_both_lime_and_cracks(self):
        self._check_joint(paving.UPPER, 0, slice(360, 656), 220)
        self._check_joint(paving.UPPER, 1, slice(360, 656), 760)

    def test_lower_fans_keep_pale_joints(self):
        color = np.asarray(self.maps[paving.LOWER]['albedo'])
        for axis in (0, 1):
            self._check_joint(paving.LOWER, axis, slice(500, 524), 335)
            band = color.swapaxes(0, axis)[500:524, :, 0]
            self.assertGreater(band[:, 334:336].mean(), band[:, 344:347].mean())

    def test_lower_spokes_stop_at_the_next_course(self):
        pixels = np.array(_guide(paving.LOWER))
        # A worn gap in a spoke and a lone fleck in the neighboring course.
        pixels[510:514, 308:331, :3] = 142
        pixels[510:514, 317:321, :3] = 105
        pixels[510:514, 284:288, :3] = 142
        maps = paving.maps(paving.LOWER, pil_image.fromarray(pixels))
        height = np.asarray(maps['normal'], np.int16)[:, :, 3]
        for col in (307, 319, 331):
            self.assertLess(height[511, col], height[502, col] - 50)
        for col in (286, 351):
            self.assertGreater(height[511, col], 185)
        ao = np.asarray(maps['orm'])[:, :, 0]
        self.assertLess(ao[511, 319], ao[502, 319])

    def test_port_wear_and_slab_tones_follow_the_paint(self):
        pixels = np.array(_guide(paving.PORT))
        pixels[192:320, 576:704, :3] = (120, 115, 110)
        pixels[192:320, 704:832, :3] = (100, 95, 90)
        pixels[216:222, 580:584, :3] = 50
        maps = paving.maps(paving.PORT, pil_image.fromarray(pixels))
        height = np.asarray(maps['normal'], np.int16)[:, :, 3]
        rough = np.asarray(maps['orm'])[:, :, 1]
        self.assertLess(height[218, 582], height[244, 582] - 30)
        self.assertGreater(rough[218, 582], rough[244, 582])
        self.assertGreater(height[256, 640], height[256, 768] + 10)
        self.assertLess(rough[256, 640], rough[256, 768])
        for image in maps.values():
            data = np.asarray(image)
            np.testing.assert_array_equal(data[:, :512], data[:, 512:])
        color = np.asarray(maps['albedo'], np.int16)[:, :, :3]
        self.assertGreater(color[256, 640, 0] - color[256, 768, 0], 30)
        source = pixels[:, 512:, :3]
        np.testing.assert_allclose(((color / 255)**2.2).mean((0, 1)),
                                   ((source / 255)**2.2).mean((0, 1)),
                                   atol=.002)

    def test_port_grid_excludes_signs(self):
        for axis in (0, 1):
            for line in (576, 704, 832, 960):
                self._check_joint(paving.PORT, axis, slice(728, 793), line)
        stone = np.asarray(self.maps[paving.PORT]['albedo'])[:, 512:]
        np.testing.assert_array_equal(stone[:, :, 0], stone[:, :, 1])

    def test_mask_and_unit_normals(self):
        for key, maps in self.maps.items():
            self.assertEqual(maps['albedo'].getchannel('A').tobytes(),
                             _guide(key).getchannel('A').tobytes())
            normals = np.asarray(maps['normal'], np.float32)
            vectors = normals[:, :, :3] / 127.5 - 1
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=2), 1,
                                       atol=.01)
            self.assertGreater(vectors[:, :, 2].min(), 0)
            self.assertEqual(maps['orm'].getchannel('B').getextrema(), (0, 0))

    def test_unrecognized_sheet(self):
        with self.assertRaises(ValueError):
            paving.maps(paving.UPPER, pil_image.new('RGBA', (512, 512)))
        with self.assertRaises(ValueError):
            paving.maps('0000000000000000', _guide(paving.UPPER))

    def test_pack(self):
        def encode(_, image, kind, path, skip):
            path.write_text(f'{kind} {image.mode} {skip}', encoding='utf-8')

        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base, out = root / 'world', root / 'overlay'
            source = base / 'materials'
            source.mkdir(parents=True)
            for key in self.maps:
                _guide(key).save(source / f'{key}_albedo.dds', 'PNG')
            with mock.patch.object(paving.world_check, 'check_map'), \
                    mock.patch.object(paving.steps, 'encode', encode):
                paving.build(base, out, 'cook')
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            folder = out / info['materials_dir']
            names = {paving.GARDENS, paving.UPPER, paving.LOWER}
            names.update(f'f5f45a11952c33d8-{mesh}' for mesh in _STREETS)
            files = {'_albedo.dds': 'albedo RGBA 0',
                     '_normal.dds': 'orm RGBA 0', '_orm.dds': 'orm RGB 1'}
            expected = {name + ext for name in names
                        for ext in (*files, '.mat')}
            self.assertEqual({p.name for p in folder.iterdir()}, expected)
            for name in names:
                settings = (folder / f'{name}.mat').read_text('utf-8')
                self.assertIn('keep_alpha=1', settings.splitlines())
                for suffix, value in files.items():
                    path = folder / (name + suffix)
                    self.assertEqual(path.read_text('utf-8'), value)

    def test_output_protection_and_failed_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            base = root / 'world'
            source = base / 'materials'
            source.mkdir(parents=True)
            link = root / 'link'
            link.symlink_to(base / 'missing')
            for path in (base, root, base / 'overlay', link):
                with self.assertRaises(ValueError):
                    paving.build(base, path, 'cook')
            invalid = source / f'{paving.GARDENS}_albedo.dds'
            invalid.write_bytes(b'bad DDS')
            with self.assertRaises(ValueError):
                paving.build(base, root / 'overlay', 'cook')
            self.assertFalse((root / 'overlay').exists())
            self.assertEqual(invalid.read_bytes(), b'bad DDS')


if __name__ == '__main__':
    unittest.main()
