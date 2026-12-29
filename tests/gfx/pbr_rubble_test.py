"""Check auction wall joints, color balance and pack bindings."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import pbr_cook  # pylint: disable=wrong-import-position

if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import rubble
else:
    np = rubble = None


def _wall():
    """Draw pale blocks with dark joints, a grass patch and a pit."""
    image = Image.new('RGB', (512, 256), (90, 80, 70))
    draw = ImageDraw.Draw(image)
    for y in range(32, 256, 32):
        draw.line((0, y, 319, y), (30, 25, 20), 2)
    for x in range(40, 320, 40):
        draw.line((x, 0, x, 255), (30, 25, 20), 2)
    draw.rectangle((200, 0, 319, 60), (50, 100, 30))
    draw.point((100, 112), (30, 25, 20))
    return image


@unittest.skipUnless(rubble, 'Requires NumPy')
class RubbleTest(unittest.TestCase):
    """Use a drawn sheet so no local game data is needed."""

    @classmethod
    def setUpClass(cls):
        cls.raw = _wall()
        cls.albedo = cls.raw.resize((4096, 2048), Image.Resampling.BICUBIC)
        cls.normal = Image.new('RGB', (2048, 1024), (128, 128, 255))
        cls.orm = Image.new('RGB', (1024, 512), (230, 180, 0))
        cls.maps = rubble.maps(cls.raw, cls.albedo, cls.normal, cls.orm)
        cls.height = np.asarray(cls.maps['normal'])[..., 3] / 255

    def test_joints_recede_and_faces_stay_level(self):
        self.assertLess(self.height[388:636, 480:484].mean(), .5)
        self.assertGreater(self.height[420:476, 500:620].min(), .85)

    def test_ignore_pits_and_grass(self):
        self.assertGreater(self.height[446:454, 398:406].min(), .8)
        self.assertGreater(self.height[60:200, 860:1200].min(), .7)

    def test_level_borders_and_other_panels(self):
        self.assertGreater(self.height[:, 1280:].min(), .99)
        for edge in (self.height[:2, :1280], self.height[-2:, :1280],
                     self.height[:, :2], self.height[:, 1278:1280]):
            self.assertGreater(edge.min(), .99)

    def test_normals_face_out_of_the_joint(self):
        normal = np.asarray(self.maps['normal'], float)[..., :3] / 127.5 - 1
        np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1,
                                   atol=.01)
        rows = np.s_[420:480]
        self.assertGreater(normal[rows, 474:478, 0].mean(), .02)
        self.assertLess(normal[rows, 488:492, 0].mean(), -.02)
        self.assertLess(normal[504:508, 520:600, 1].mean(), -.02)
        self.assertGreater(normal[518:522, 520:600, 1].mean(), .02)

    def test_keep_color_after_masonry_gain(self):
        size = self.albedo.size
        height = Image.fromarray(self.height.astype(np.float32)).resize(
            size, Image.Resampling.BILINEAR)
        gain = rubble.gain(np.asarray(height))[..., None]
        before = (np.asarray(self.albedo, float) / 255)**2.2
        after = (np.asarray(self.maps['albedo'], float) / 255)**2.2 * gain
        np.testing.assert_allclose(after[:, :2560].mean((0, 1)),
                                   before[:, :2560].mean((0, 1)), rtol=.03)
        np.testing.assert_allclose(after[:, 2600:].mean((0, 1)),
                                   before[:, 2600:].mean((0, 1)), rtol=.03)
        self.assertLess(after[800:1000, 958:966].mean(),
                        .8 * before[800:1000, 958:966].mean())

    def test_match_shader_gain(self):
        text = (ROOT / 'runtime/portable/gfx/gfx_pbr_msl.h').read_text('utf-8')
        self.assertIn('smoothstep(0.25, 0.88, h)', text)
        self.assertIn('mix(0.46, 1.50, face)', text)
        np.testing.assert_allclose(rubble.gain(np.array([0, .25, .88, 1])),
                                   [.46, .46, 1.5, 1.5])

    def test_refuse_unsafe_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            link = root / 'link'
            link.symlink_to(root / 'missing')
            for out in (root, root / 'game/sub', root / 'base/sub', link):
                with self.assertRaisesRegex(ValueError, 'new output'):
                    rubble.build(root / 'game', root / 'base', out, None)
            for depth in (0, .001, .02, float('nan')):
                with self.assertRaisesRegex(ValueError, 'depth'):
                    rubble.build(root / 'game', root / 'base', root / 'out',
                                 None, depth)

    def _source(self, meshes, flags=0):
        subs = [dict(mesh_hash=m, flags=flags, tex_key='wall') for m in meshes]
        rgba = self.raw.convert('RGBA').tobytes()
        textures = dict(wall=(rubble.TEXTURE, 512, 256, rgba))
        return mock.patch.multiple(
            rubble.zone, resolve_zone_dat=mock.Mock(return_value='zone'),
            load_zone_dat=mock.Mock(return_value=(
                [], dict(wall=dict(subs=subs)), textures, [])))

    def test_require_both_opaque_walls(self):
        with self._source(rubble.MESHES):
            self.assertEqual(rubble.source(None).tobytes(), self.raw.tobytes())
        for meshes, flags in ((rubble.MESHES[:1], 0), (rubble.MESHES, 32768)):
            with self._source(meshes, flags), self.assertRaisesRegex(
                    ValueError, 'texture and mesh'):
                rubble.source(None)

    def test_pack_binds_only_two_walls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cooker = root / 'pbr_cook'
            self.assertTrue(pbr_cook.build_cooker(str(cooker)))
            folder = root / 'base/materials'
            folder.mkdir(parents=True)
            for kind in ('albedo', 'normal', 'orm'):
                path = folder / f'{rubble.TEXTURE:016x}_{kind}.dds'
                rubble.steps.encode(cooker, getattr(self, kind), kind, path)
            with self._source(rubble.MESHES):
                rubble.build(root / 'game', root / 'base', root / 'out',
                             cooker)
            files = {p.name: p for p in (root / 'out/materials').iterdir()}
            keys = [f'{rubble.TEXTURE:016x}-{m:016x}' for m in rubble.MESHES]
            tails = ('.mat', '_albedo.dds', '_normal.dds', '_orm.dds')
            self.assertEqual(set(files), {k + t for k in keys for t in tails})
            for tail in tails:
                self.assertEqual(files[keys[0] + tail].read_bytes(),
                                 files[keys[1] + tail].read_bytes())
            text = files[keys[0] + '.mat'].read_text('utf-8')
            self.assertIn('pom_scale=0.0040\nmasonry=1\n', text)
            with Image.open(files[keys[0] + '_normal.dds']) as image:
                height = np.asarray(image.getchannel('A'), float) / 255
            self.assertLess(abs(height - self.height).mean(), .01)


if __name__ == '__main__':
    unittest.main()
