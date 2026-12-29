"""Check shop sign contrast, artwork boundaries and exact bindings."""

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import shop_signs
else:
    np = shop_signs = None


@unittest.skipUnless(shop_signs, 'Requires NumPy')
class ShopSignsTest(unittest.TestCase):
    """Use synthetic paint and a small zone fixture."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.game = pathlib.Path(work.name) / 'game'
        self.out = self.game.parent / 'pack'
        self.art = Image.new('RGBA', (128, 128), (170, 155, 130, 0))
        self.key = ('model', 's_sign')
        self.subs = [dict(mesh_hash=board.mesh, flags=0, tex_key=self.key)
                     for board in shop_signs.BOARDS]

    def test_curve_keeps_stroke_edges(self):
        ramp = np.arange(256, dtype=np.uint8)
        pixels = np.tile(np.pad(ramp, 4, mode='edge'), (9, 1))
        art = Image.fromarray(pixels).convert('RGBA')
        for board in shop_signs.BOARDS:
            face = shop_signs.Board(1, (0, 0, *art.size), board.paper_lift)
            result = shop_signs.paint(art, face)
            tones = np.asarray(result.convert('L'), int)[4, 4:-4]
            self.assertTrue((np.diff(tones) >= 0).all())
            self.assertLess(tones[95], 95)
            self.assertGreater(tones[155], 155)
            np.testing.assert_array_equal(tones[:41], ramp[:41])
            np.testing.assert_array_equal(tones[210:], ramp[210:])

    def test_preserve_sheet_edges_and_emblem(self):
        y, x = np.indices((128, 128))
        self.art.putalpha(Image.fromarray(np.uint8(x + y)))
        before = np.array(self.art)
        for board in shop_signs.BOARDS:
            after = np.asarray(shop_signs.paint(self.art, board))
            np.testing.assert_array_equal(before[:, :, 3], after[:, :, 3])
            left, top, right, bottom = board.box
            inside = ((x > left) & (x < right - 1) &
                      (y > top) & (y < bottom - 1))
            if board.emblem:
                inside &= (x > 17) | (y < 79)
            changed = np.any(before != after, axis=2)
            np.testing.assert_array_equal(changed, inside)
        np.testing.assert_array_equal(before, np.asarray(self.art))

    def _build(self, texture=0x988063991ba7d9d7):
        textures = {self.key: (texture, 128, 128, self.art.tobytes())}
        models = {'shop': {'subs': self.subs}}
        with mock.patch.object(shop_signs.zone, 'resolve_zone_dat',
                               return_value=self.game), mock.patch.object(
                                   shop_signs.zone, 'load_zone_dat',
                                   return_value=([], models, textures, [])):
            shop_signs.build(self.game, self.out)

    def test_only_two_painted_faces(self):
        self._build()
        info = (self.out / 'pack.json').read_text(encoding='utf-8')
        self.assertEqual(json.loads(info)['priority'], 205)
        dest = self.out / 'materials'
        self.assertEqual(len(list(dest.iterdir())), 4)
        for mesh in ('51e7cad817e83011', 'f0edcf283ea42775'):
            key = '988063991ba7d9d7-' + mesh
            settings = (dest / f'{key}.mat').read_text(encoding='utf-8')
            self.assertIn('keep_alpha=1', settings.splitlines())
            with Image.open(dest / f'{key}_albedo.png') as image:
                self.assertEqual(image.size, self.art.size)
                self.assertEqual(image.getchannel('A').getextrema(), (0, 0))

    def test_reject_different_sheet(self):
        with self.assertRaisesRegex(ValueError, 'sheet'):
            self._build(texture=1)
        self.assertFalse(self.out.exists())

    def test_reject_blended_or_unpaired_mesh(self):
        for field, value in [('flags', 0x8000), ('tex_key', ('model', 'x')),
                             ('mesh_hash', 0xf75c849d71d8e0a9)]:
            with self.subTest(field=field), mock.patch.dict(
                    self.subs[1], {field: value}):
                with self.assertRaisesRegex(ValueError, 'mesh'):
                    self._build()
                self.assertFalse(self.out.exists())

    def test_protect_inputs_and_existing_outputs(self):
        self.out.mkdir()
        link = self.out / 'link'
        link.symlink_to(self.game)
        for path in (self.out, self.game / 'out', link):
            with self.assertRaisesRegex(ValueError, 'new output'):
                shop_signs.build(self.game, path)


if __name__ == '__main__':
    unittest.main()
