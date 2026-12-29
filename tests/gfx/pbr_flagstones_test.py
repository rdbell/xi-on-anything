"""Check the paving recipe on a synthetic sheet without game files."""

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
    from pbr import flagstones
else:
    np = pil_image = flagstones = None


def _sheet():
    """Paint slabs with one bright slab, dark joints and one lime joint."""
    light = np.full((256, 256), 96, np.uint8)
    light[32:96, 32:96] = 108
    for line in range(32, 256, 64):
        light[:, line - 1:line + 1] = 70
        light[line - 1:line + 1] = 70
    light[:, 159:161] = 125
    rgb = np.dstack((light + 2, light, light - 4, np.full_like(light, 127)))
    return pil_image.fromarray(rgb)


@unittest.skipUnless(flagstones, 'Requires NumPy and Pillow')
class FlagstonesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw = _sheet()
        cls.guide = cls.raw.resize((2048, 2048), pil_image.Resampling.BICUBIC)
        cls.guide.putalpha(254)
        cls.maps = flagstones.maps(cls.raw, cls.guide)
        cls.color = np.asarray(cls.maps['albedo']).astype(float)
        cls.normal = np.asarray(cls.maps['normal']).astype(float)
        cls.orm = np.asarray(cls.maps['orm']).astype(float)

    def test_joints_are_recessed_and_cracks_are_dark(self):
        for axis in (0, 1):
            height = np.swapaxes(self.normal, 0, axis)[:, :, 3]
            light = np.swapaxes(self.color, 0, axis)[:, :, 1]
            for line in range(256, 2048, 512):
                seam = slice(line - 2, line + 2)
                face = slice(line + 200, line + 300)
                self.assertLess(height[:, seam].mean(),
                                height[:, face].mean() - 80)
                if axis or line != 1280:
                    self.assertLess(light[:, seam].mean(),
                                    light[:, face].mean() * .85)

    def test_lime_joints_stay_pale(self):
        rows = slice(900, 1150)
        crack = self.color[rows, 766:770, 1].mean()
        lime = self.color[rows, 1278:1282, 1].mean()
        self.assertGreater(lime, crack * 1.2)
        self.assertGreater(lime, self.color[rows, 1480:1580, 1].mean())

    def test_slab_faces_keep_the_sunset_glint(self):
        rough = self.orm[1424:1624, 400:600, 1].mean() / 255
        self.assertAlmostEqual(rough, .61, delta=.02)

    def test_slab_tone_follows_the_art(self):
        bright = self.color[400:600, 400:600, 1].mean()
        plain = self.color[1424:1624, 400:600, 1].mean()
        self.assertGreater(bright, plain * 1.1)

    def test_color_alpha_and_wrap(self):
        guide = np.asarray(self.guide).astype(float)
        for i in range(3):
            old, new = (((v[:, :, i] / 255) ** 2.2).mean()
                        for v in (guide, self.color))
            self.assertAlmostEqual(old, new, delta=.002)
        self.assertTrue((self.color[:, :, 3] == 254).all())
        for image in (self.color, self.normal, self.orm):
            for axis in (0, 1):
                rows = np.swapaxes(image, 0, axis)
                inner = np.abs(np.diff(rows, axis=0)).mean((1, 2)).max()
                self.assertLess(np.abs(rows[0] - rows[-1]).mean(), inner + 1)

    def test_repeatable(self):
        again = flagstones.maps(self.raw, self.guide)
        for kind, image in self.maps.items():
            self.assertEqual(image.tobytes(), again[kind].tobytes())

    def test_reject_other_sizes(self):
        with self.assertRaisesRegex(ValueError, 'size'):
            flagstones.maps(self.raw, self.raw)

    def test_pack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            game, base, out = root / 'game', root / 'base', root / 'out'
            (base / 'materials').mkdir(parents=True)
            game.mkdir()
            for path in (game / 'pack', base / 'pack', base):
                with self.assertRaisesRegex(ValueError, 'new folder'):
                    flagstones.build(game, base, path, 'cook')
            key = f'{flagstones.PAVING:016x}'
            self.guide.save(base / 'materials' / f'{key}_albedo.dds', 'PNG')
            calls = {}

            def encode(_, image, kind, path, skip):
                calls[path.name] = kind, image.mode, skip
                path.write_bytes(b'dds')

            with mock.patch.object(flagstones.world_check, 'check_map'), \
                    mock.patch.object(flagstones, 'source',
                                      return_value=self.raw), \
                    mock.patch.object(flagstones.steps, 'encode', encode):
                flagstones.build(game, base, out, 'cook')
            info = json.loads((out / 'pack.json').read_text('utf-8'))
            self.assertEqual(info['priority'], 215)
            folder = out / info['materials_dir']
            self.assertEqual({p.name for p in folder.iterdir()},
                             {f'{key}.mat', *calls})
            self.assertEqual(calls, {
                f'{key}_albedo.dds': ('albedo', 'RGBA', 0),
                f'{key}_normal.dds': ('orm', 'RGBA', 0),
                f'{key}_orm.dds': ('orm', 'RGB', 1)})
            self.assertIn('keep_alpha=1',
                          (folder / f'{key}.mat').read_text('utf-8'))


if __name__ == '__main__':
    unittest.main()
