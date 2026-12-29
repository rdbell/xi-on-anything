"""Check that each city barrel keeps its own wood and material binding."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import pbr_cook  # pylint: disable=wrong-import-position

if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import cooperage
    from pbr import steps
    from pbr import world_check
else:
    np = cooperage = steps = world_check = None


@unittest.skipUnless(cooperage, 'Requires NumPy')
class CooperageTest(unittest.TestCase):
    """Use synthetic sheets and the local texture cooker without game files."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base = root / 'base'
        self.game = root / 'game'
        self.out = root / 'out'
        self.barrels = (cooperage.BASTOK, cooperage.SANDORIA)

    def test_hoops_and_lid(self):
        guide = Image.new('RGB', (512, 512), (90, 81, 67))
        for barrel in self.barrels:
            with self.subTest(zone=barrel.zone):
                maps = cooperage.surface(guide, barrel)
                orm = np.asarray(maps['orm'])
                self.assertEqual(orm[170:235, :, 2].max(), 0)
                for y in (128, 384):
                    self.assertGreater(orm[y, :240, 2].min(), 40)
                    self.assertLess(orm[y, :240, 1].mean(), 140)
                self.assertEqual(orm[128, 400, 2] == 0,
                                 barrel == cooperage.BASTOK)
                normal = np.asarray(maps['normal']) / 127.5 - 1
                length = np.linalg.norm(normal, axis=2)
                np.testing.assert_allclose(length, 1., atol=.008)
                color = np.asarray(maps['albedo'])
                np.testing.assert_allclose(color.mean((0, 1)), [90, 81, 67],
                                           atol=4)

    def test_waist_and_wrapped_edges(self):
        sheet = Image.new('RGB', (2048, 2048), (76, 74, 70))
        maps = cooperage.maps(sheet, cooperage.BASTOK)
        for kind, image in maps.items():
            with self.subTest(kind=kind):
                pixels = np.asarray(image)
                np.testing.assert_array_equal(pixels[-1, :512], pixels[0, :512])
                np.testing.assert_array_equal(pixels[:512, 512],
                                              pixels[:512, 511])
                np.testing.assert_array_equal(pixels[257:267, 8:248],
                                              pixels[257:267, 264:504])

    def test_refuse_bad_inputs(self):
        self.out.mkdir()
        link = self.out / 'link'
        link.symlink_to(self.out / 'missing')
        for path in (self.out, self.game / 'sub', self.base / 'sub', link):
            with self.assertRaisesRegex(ValueError, 'new output'):
                cooperage.build(self.game, self.base, path, None)
        with self.assertRaisesRegex(ValueError, 'atlas size'):
            cooperage.maps(Image.new('RGB', (256, 256)), cooperage.BASTOK)

    def test_reject_wrong_mesh_and_texture_pair(self):
        sub = dict(mesh_hash=cooperage.BASTOK.mesh, tex_key='t', flags=0)
        models = {'barrel': dict(subs=[sub])}
        textures = {'t': (cooperage.SANDORIA.texture, 256, 256, b'')}
        with mock.patch.object(steps.zone, 'resolve_zone_dat',
                               return_value=self.game), mock.patch.object(
                                   steps.zone, 'load_zone_dat',
                                   return_value=([], models, textures, [])):
            with self.assertRaisesRegex(ValueError, 'matching barrel'):
                cooperage.build(self.game, self.base, self.out, None)
        self.assertFalse(self.out.exists())

    def test_mesh_specific_pack(self):
        cooker = self.base.parent / 'pbr_cook'
        self.assertTrue(pbr_cook.build_cooker(str(cooker)))
        folder = self.base / 'materials'
        folder.mkdir(parents=True)
        for barrel in self.barrels:
            size = tuple(n * steps.SCALE for n in barrel.size)
            atlas = Image.new('RGB', size, (80, 75, 70))
            path = folder / f'{barrel.texture:016x}_albedo.dds'
            steps.encode(cooker, atlas, 'albedo', path)

        def source(_, zone, barrel):
            self.assertEqual(zone, barrel.zone)
            return Image.new('RGBA', barrel.size)

        with mock.patch.object(steps, 'source', side_effect=source):
            cooperage.build(self.game, self.base, self.out, cooker)
        folder = self.out / 'materials'
        self.assertEqual(len(list(folder.iterdir())), 8)
        for barrel in self.barrels:
            key = f'{barrel.texture:016x}-{barrel.mesh:016x}'
            params = (folder / f'{key}.mat').read_text(encoding='utf-8')
            self.assertIn('keep_alpha=1', params)
            for kind, scale, fmt in (('albedo', 8, 98), ('normal', 4, 83),
                                     ('orm', 2, 98)):
                size = tuple(n * scale for n in barrel.size)
                path = folder / f'{key}_{kind}.dds'
                world_check.check_map(path, size, fmt)


if __name__ == '__main__':
    unittest.main()
