"""Check Jeuno's brick courses, stone joints and masonry overlay."""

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
    from pbr import jeuno_masonry as masonry
else:
    np = pil_image = masonry = None

_ARCH = 'f1413bfd69fe881a'
_GATE = 'a30e6c88877e89f4'
_INN = '6ca1129f5ba8b8de'
_RAMP = 'ba4785bf70f1d3ff'
_QUAY = '7de178ad1f05318d'
_FLAGS = 'fb280d5fdd4e5558'
_STONE = 'a537f56f0f2eb301'


def _guide(width, height):
    pixels = np.full((height, width, 4), 85, dtype=np.uint8)
    pixels[:, :, 3] = np.arange(width, dtype=np.uint8)
    return pil_image.fromarray(pixels)


@unittest.skipUnless(masonry, 'Requires NumPy and Pillow')
class JeunoMasonryTest(unittest.TestCase):
    """Measure each joint against the stone beside it."""

    @classmethod
    def setUpClass(cls):
        cls.guide = _guide(1024, 1024)
        cls.flags = masonry.maps(_FLAGS, cls.guide)

    def _check_joint(self, maps, axis, rows, line):
        orm = np.asarray(maps['orm']).swapaxes(0, axis)[rows]
        seam = orm[:, line - 1:line + 1].mean(axis=(0, 1))
        face = orm[:, line + 7:line + 10].mean(axis=(0, 1))
        self.assertLess(seam[0], face[0] - 20)
        self.assertGreater(seam[1], face[1] + 10)
        # Red points into the joint. The shader flips green.
        normal = np.asarray(maps['normal']).swapaxes(0, axis)[rows]
        slope = normal[:, :, axis].mean(0) - 127.5
        if axis:
            slope = -slope
        self.assertGreater(slope[line - 5:line - 2].mean(), 5)
        self.assertLess(slope[line + 2:line + 5].mean(), -5)

    def test_arch_courses_stop_at_pale_stone(self):
        guide = self.guide.copy()
        guide.paste((112, 112, 112, 255), (240, 0, 480, 512))
        guide.paste((176, 176, 176, 255), (512, 0, 1024, 1024))
        maps = masonry.maps(_ARCH, guide)
        self._check_joint(maps, 1, slice(8, 224), 266)
        self._check_joint(maps, 0, slice(8, 500), 240)
        ao = np.asarray(maps['orm'])[:, :, 0]
        self.assertGreater(ao[265:267, 560:960].mean(), 245)
        self.assertGreater(ao[544:976, 239:241].mean(), 225)

    def test_gate_band_excludes_brick_joints(self):
        # The first stone band fits in the top left of the gate atlas.
        with mock.patch.dict(masonry.SHEETS, {_GATE: (256, 128)}):
            maps = masonry.maps(_GATE, _guide(1024, 512))
        self._check_joint(maps, 1, slice(832, 992), 325)
        self.assertGreater(np.asarray(maps['orm'])[324:326, :760, 0].mean(),
                           245)
        self.assertGreater(np.asarray(maps['orm'])[:, 772:796, 0].mean(),
                           245)

    def test_lime_and_missing_mortar_between_matching_bricks(self):
        guide = self.guide.copy()
        guide.paste((115, 115, 115, 128), (198, 10, 202, 30))
        guide.paste((55, 55, 55, 128), (448, 10, 452, 30))
        maps = masonry.maps(_INN, guide)
        for line in (200, 450):
            self._check_joint(maps, 0, slice(15, 25), line)
            # The next course has no painted head joint at this position.
            ao = np.asarray(maps['orm'])[36:43, line - 1:line + 1, 0]
            self.assertGreater(ao.mean(), 240)
        brick = np.asarray(maps['albedo'])[15:25, :, :3]
        face = brick[:, 240:400].mean()
        self.assertGreater(brick[:, 199:201].mean(), face + 20)
        self.assertLess(brick[:, 449:451].mean(), face - 10)
        self.assertEqual(maps['albedo'].getchannel('A').tobytes(),
                         guide.getchannel('A').tobytes())

    def test_dressed_stone_keeps_its_tone_and_face_direction(self):
        guide = _guide(1024, 512)
        maps = masonry.maps(_RAMP, guide)
        stone = np.asarray(maps['albedo'], dtype=np.float32)[:, :, :3]
        np.testing.assert_allclose(stone.mean((0, 1)), 85, atol=2)
        self.assertGreater(stone.std(), 5)
        self.assertLess(stone.std(), 12)
        normals = np.asarray(maps['normal'], dtype=np.float32) / 127.5 - 1
        np.testing.assert_allclose(normals[:, :, :2].mean((0, 1)), 0,
                                   atol=.01)
        self.assertGreater(normals[:, :, 2].min(), 0)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1,
                                   atol=.01)

    def test_grain_runs_along_the_brick_course(self):
        maps = masonry.maps(_INN, self.guide)
        # Sample the middle of the course, clear of either bed joint.
        face = np.asarray(maps['albedo'], dtype=np.float32)[16:24, :, 0]
        along = np.diff(face, axis=1).std()
        across = np.diff(face, axis=0).std()
        self.assertGreater(along, 1)
        self.assertLess(along, .8 * across)

    def test_flags_and_quay_coping(self):
        for axis in (0, 1):
            self._check_joint(self.flags, axis, slice(150, 360), 128)
        quay = masonry.maps(_QUAY, _guide(512, 1024))
        self._check_joint(quay, 0, slice(None), 64)
        self._check_joint(quay, 1, slice(0, 52), 64)
        y = np.arange(1024)
        x = 128 + y % 64
        ao = np.asarray(quay['orm'])[:, :, 0]
        self.assertLess(ao[y, x].mean(), ao[y, x + 16].mean() - 20)

    def test_carved_stone_traces_lime_and_cracks(self):
        guide = _guide(512, 512)
        guide.paste((175, 175, 175, 255), (219, 0, 221, 512))
        guide.paste((45, 45, 45, 255), (0, 359, 512, 361))
        maps = masonry.maps(_STONE, guide)
        self._check_joint(maps, 0, slice(8, 320), 220)
        self._check_joint(maps, 1, slice(240, 500), 360)

    def test_wear_is_seeded_by_sheet(self):
        repeat = masonry.maps(_FLAGS, self.guide)
        other = masonry.maps('5b82185a0cd0e5f1', self.guide)
        for kind, image in self.flags.items():
            self.assertEqual(image.tobytes(), repeat[kind].tobytes())
            self.assertNotEqual(image.tobytes(), other[kind].tobytes())

    def test_alpha_and_unit_normals(self):
        self.assertEqual(self.flags['albedo'].getchannel('A').tobytes(),
                         self.guide.getchannel('A').tobytes())
        vectors = np.asarray(self.flags['normal'], np.float32) / 127.5 - 1
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=2), 1, atol=.01)
        self.assertGreater(vectors[:, :, 2].min(), 0)
        self.assertEqual(self.flags['orm'].getchannel('B').getextrema(), (0, 0))

    def test_marks_and_emblems(self):
        for key, height, box in (
                ('881ff7957ae6fb8c', 1024, (688, 640, 1024, 1024)),
                ('10b5bff8d61268cd', 1024, (0, 0, 256, 544)),
                ('4278fe3430b77ffb', 512, (512, 256, 640, 384))):
            with self.subTest(key=key):
                guide = _guide(1024, height)
                guide.paste((170, 82, 35, 133), box)
                maps = masonry.maps(key, guide)
                self.assertEqual(maps['albedo'].crop(box).tobytes(),
                                 guide.crop(box).tobytes())
                mask = np.zeros((height, 1024), dtype=bool)
                left, top, right, bottom = box
                mask[top:bottom, left:right] = True
                orm = np.asarray(maps['orm'])
                np.testing.assert_array_equal(orm[:, :, 0] == 255, mask)
                self.assertTrue((orm[mask] == (255, 199, 0)).all())
                normal = np.asarray(maps['normal'].crop(box))
                self.assertTrue((normal == (128, 128, 255)).all())

    def test_unrecognized_sheet(self):
        with self.assertRaises(ValueError):
            masonry.maps(_QUAY, _guide(1024, 512))
        with self.assertRaises(ValueError):
            masonry.maps('0000000000000000', self.guide)


@unittest.skipUnless(masonry, 'Requires NumPy and Pillow')
class JeunoMasonryPackTest(unittest.TestCase):
    """Exercise the pack writer with two synthetic source sheets."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.base = self.root / 'world'
        self.out = self.root / 'overlay'
        self.source = self.base / 'materials'
        self.source.mkdir(parents=True)
        sheets = {_QUAY: (128, 256), _STONE: (128, 128)}
        patch = mock.patch.dict(masonry.SHEETS, sheets, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        for key, (width, height) in sheets.items():
            path = self.source / f'{key}_albedo.dds'
            _guide(width * 4, height * 4).save(path, 'PNG')

    def _encode(self, cooker, image, kind, path, skip):
        self.assertEqual(cooker, 'cook')
        path.write_text(f'{kind} {image.mode} {skip}', encoding='utf-8')

    def test_pack(self):
        with mock.patch.object(masonry.world_check, 'check_map') as check, \
                mock.patch.object(masonry.steps, 'encode', self._encode):
            masonry.build(self.base, self.out, 'cook')
        check.assert_has_calls([
            mock.call(self.source / f'{_QUAY}_albedo.dds', (512, 1024), 98),
            mock.call(self.source / f'{_STONE}_albedo.dds', (512, 512), 98),
        ], any_order=True)
        info = json.loads((self.out / 'pack.json').read_text('utf-8'))
        folder = self.out / info['materials_dir']
        files = {'_albedo.dds': 'albedo RGBA 0', '_normal.dds': 'normal RGB 0',
                 '_orm.dds': 'orm RGB 1'}
        expected = {key + ext for key in (_QUAY, _STONE)
                    for ext in (*files, '.mat')}
        self.assertEqual({p.name for p in folder.iterdir()}, expected)
        for key in (_QUAY, _STONE):
            settings = (folder / f'{key}.mat').read_text('utf-8').splitlines()
            self.assertIn('keep_alpha=1', settings)
            self.assertIn('fixed_albedo=1', settings)
            for suffix, value in files.items():
                self.assertEqual((folder / (key + suffix)).read_text('utf-8'),
                                 value)

    def test_output_protection(self):
        self.out.mkdir()
        link = self.root / 'link'
        link.symlink_to(self.root / 'missing')
        alias = self.root / 'alias'
        alias.symlink_to(self.base)
        for path in (self.base, self.out, self.base / 'new', alias / 'new',
                     link):
            with self.subTest(path=path), self.assertRaisesRegex(
                    ValueError, 'new folder'):
                masonry.build(self.base, path, 'cook')
        self.assertTrue(link.is_symlink())
        self.assertFalse((self.base / 'new').exists())

    def test_failed_build_leaves_no_partial_pack(self):
        def encode(*args):
            self._encode(*args)
            raise OSError('write failed')

        before = {p: p.read_bytes() for p in self.source.iterdir()}
        with mock.patch.object(masonry.world_check, 'check_map'), \
                mock.patch.object(masonry.steps, 'encode', encode), \
                self.assertRaisesRegex(OSError, 'write failed'):
            masonry.build(self.base, self.out, 'cook')
        self.assertEqual(set(self.root.iterdir()), {self.base})
        self.assertEqual({p: p.read_bytes() for p in self.source.iterdir()},
                         before)


if __name__ == '__main__':
    unittest.main()
