"""Check starter field relief, cutout bindings and pack boundaries."""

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
    from pbr import starter_fields_mats as fields
    from studio import overlays
else:
    np = pil_image = fields = overlays = None

_GRASS = '6fca3156980226bf'
_CLIFF = 'be3fc78da81dbc99'
_WALL = '40053351f80aeda7'
_BRANCH = '80bc547460baa528'


def _source():
    pixels = np.full((64, 64, 4), (116, 103, 88, 0), np.uint8)
    pixels[:, 30:33, :3] = 53
    pixels[20:44, 10:54, 3] = 119
    pixels[20:44:2, 10:54, 3] = 136
    return pil_image.fromarray(pixels)


def _dat(number):
    source = _source()
    textures = {}
    subs = []
    for key, (name, zones) in fields.SHEETS.items():
        if number not in zones:
            continue
        label = ('model', name)
        textures[label] = (int(key, 16), *source.size, source.tobytes())
        for mesh in (0, 1, number):
            subs.append(dict(tex_key=label, mesh_hash=mesh,
                             flags=0x8000 if mesh == number else 0))
    return [], {'tree': dict(subs=subs)}, textures, []


def _encode(unused_cooker, image, unused_kind, output, unused_skip):
    output.write_bytes(image.tobytes())


@unittest.skipUnless(fields, 'Requires NumPy and Pillow')
class StarterFieldsTest(unittest.TestCase):
    """Use synthetic sheets so the tests run without game data."""

    def test_cutout_ignores_color_outside_silhouette(self):
        source = _source()
        other = source.copy()
        other.paste((255, 255, 255, 0), (0, 0, 64, 20))
        for key in (_GRASS, _BRANCH):
            maps = fields.maps(key, source)
            self.assertEqual(set(maps), {'normal'})
            self.assertEqual(maps['normal'], fields.maps(key, other)['normal'])
            normal = np.asarray(maps['normal'])
            np.testing.assert_array_equal(normal[30, 100], [128, 128, 255])
            self.assertGreater(normal[100:140, 116:136, 0].std(), 2)

    def test_mortar_has_relief_on_both_terrain_passes(self):
        source = _source()
        maps = fields.maps(_WALL, source)
        opaque = source.copy()
        opaque.putalpha(255)
        self.assertEqual(maps, fields.maps(_WALL, opaque))
        normal = np.asarray(maps['normal'], np.float32) / 127.5 - 1
        self.assertEqual(normal.shape, (256, 256, 3))
        np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1, atol=.01)
        self.assertGreater(normal[:, 118:122, 0].mean(), .04)
        self.assertLess(normal[:, 130:134, 0].mean(), -.04)

    def test_matte_grain_is_repeatable(self):
        for key in (_CLIFF, _WALL, '6559f8cbfcc0eef0', 'b321ce5921811bec'):
            maps = fields.maps(key, _source())
            self.assertEqual(maps, fields.maps(key, _source()))
            if key == _CLIFF:
                self.assertEqual(set(maps), {'orm'})
                self.assertGreater(np.asarray(maps['orm'])[:, :72, 0].std(), 4)
            else:
                normal = np.asarray(maps['normal'])
                self.assertGreater(normal[:, :72, 0].std(), 4)
            orm = np.asarray(maps['orm'])
            self.assertGreaterEqual(orm[:, :, 1].min(), .85 * 255)
            self.assertEqual(orm[:, :, 2].max(), 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.game = self.root / 'game'
        self.game.mkdir()
        self.pack = self.root / 'pack'
        for module, attr, func in (
                (fields.zone, 'resolve_zone_dat', lambda _, n: n),
                (fields.zone, 'load_zone_dat', _dat),
                (fields.steps, 'encode', _encode)):
            patch = mock.patch.object(module, attr, side_effect=func)
            patch.start()
            self.addCleanup(patch.stop)

    def test_only_reviewed_sheets_and_static_cutouts(self):
        fields.build(self.game, self.pack, None)
        self.assertEqual({p.name for p in self.pack.iterdir()},
                         {'materials', 'pack.json'})
        config = json.loads((self.pack / 'pack.json').read_text('utf-8'))
        self.assertEqual(config['priority'], 229)
        folder = self.pack / 'materials'
        self.assertEqual({p.name[:16] for p in folder.iterdir()},
                         set(fields.SHEETS))
        self.assertEqual(len(fields.SHEETS), 19)
        meshes = {p.stem for p in folder.glob(f'{_GRASS}*.mat')}
        self.assertEqual(meshes, {f'{_GRASS}-{i:016x}' for i in (1, 100, 101)})
        for name in meshes:
            settings = (folder / f'{name}.mat').read_text('utf-8')
            self.assertEqual(settings, 'source_cutout=1\n')
            self.assertTrue((folder / f'{name}_normal.dds').is_file())
        layers = {p.stem for p in folder.glob(f'{_CLIFF}*.mat')}
        self.assertEqual(layers, {_CLIFF, f'{_CLIFF}-{106:016x}',
                                  f'{_CLIFF}-{107:016x}'})
        for layer in layers:
            self.assertTrue((folder / f'{layer}_orm.dds').is_file())
        self.assertFalse(list(folder.glob('*_albedo.*')))
        overlays.materials([], [self.pack])

    def test_wrong_zone_variant_stops_publication(self):
        def swapped(number):
            data = _dat(number)
            if number == 107:
                name = ('model', 'gu_w05c')
                data[2][name] = _dat(106)[2][name]
            return data

        with mock.patch.object(fields.zone, 'load_zone_dat',
                               side_effect=swapped):
            with self.assertRaisesRegex(ValueError, 'gu_w05c.*107'):
                fields.build(self.game, self.pack, None)
        self.assertFalse(self.pack.exists())

    def test_output_is_new_and_outside_game(self):
        for path in (self.root, self.game / 'pack'):
            with self.assertRaises(ValueError):
                fields.build(self.game, path, None)


if __name__ == '__main__':
    unittest.main()
