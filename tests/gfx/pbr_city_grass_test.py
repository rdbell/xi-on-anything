"""Check the Windurst lawn masks with synthetic terrain and props."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
if importlib.util.find_spec('numpy'):
    from pbr import city_grass as grass
else:
    grass = None

_GREEN = (65, 115, 46, 255)
_PATH = (150, 110, 65, 255)
_WATERS = 0x4fa59474c8e28e3f
_WALLS = 0xd6e60d9d5e08a6ba


def _surface(y=0, grade=0, flags=0, left=-6, right=6):
    verts = []
    for x in (left, right):
        for z in (-6, 6):
            pos = (x, y + grade * x, z)
            uv = (x / 12 - .5, z / 12 + 1.5)
            verts.append((pos, None, None, uv))
    return dict(tex_key='field', flags=flags, verts=verts,
                tris=[(0, 1, 2), (2, 1, 3)])


def _scene(*surfaces, props=(), sheet=None, texture=_WATERS):
    world = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, -1, 1)
    objects = [dict(name='park', world=world), *props]
    models = {'park': dict(subs=surfaces)}
    if sheet is None:
        sheet = Image.new('RGBA', (64, 32), _GREEN)
    textures = {'field': (texture, *sheet.size, sheet.tobytes())}
    return objects, models, textures


@unittest.skipUnless(grass, 'Requires NumPy')
class CityGrassTest(unittest.TestCase):
    """Read the height and density channels used by the Metal grass pass."""

    def setUp(self):
        patch = mock.patch.object(grass, '_SIDE', 32)
        patch.start()
        self.addCleanup(patch.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.game = Path(temp.name) / 'game'
        self.out = Path(temp.name) / 'pack'

    def test_height_and_placement(self):
        scene = _scene(_surface(3), _surface(0, .1), _surface(-1, flags=1))
        mask = grass.mask(*scene, _WATERS)
        self.assertEqual(mask.mode, 'RGBA')
        self.assertEqual(mask.size, (32, 32))
        self.assertEqual(mask.getchannel('R').getextrema(), (0, 0))
        self.assertEqual(mask.tobytes(), grass.mask(*scene, _WATERS).tobytes())
        # Local x=.25 at the sample center. The world transform adds 2 to y.
        _, high, low, alpha = mask.getpixel((18, 14))
        self.assertEqual(high * 256 + low, 17975)
        self.assertGreater(alpha, 140)
        self.assertEqual(mask.getchannel('A').getbbox(), (7, 3, 29, 25))

    def test_atlas_uvs_wrap_in_both_directions(self):
        sheet = Image.new('RGBA', (128, 64), _PATH)
        sheet.paste(_GREEN, (0, 0, 64, 32))
        mask = grass.mask(*_scene(_surface(), sheet=sheet), _WATERS)
        alpha = mask.getchannel('A')
        self.assertGreater(alpha.getpixel((12, 8)), 140)
        for point in ((24, 8), (12, 20), (24, 20)):
            self.assertEqual(alpha.getpixel(point), 0)

    def test_reject_steep_degenerate_and_non_lawn_inputs(self):
        for surface in (_surface(grade=.5), _surface(left=1, right=1),
                        _surface(flags=1), _surface(22), _surface(-80)):
            with self.assertRaisesRegex(ValueError, 'No lawn'):
                grass.mask(*_scene(surface), _WATERS)
        with self.assertRaisesRegex(ValueError, 'No lawn'):
            grass.mask(*_scene(_surface()), _WALLS)
        path = Image.new('RGBA', (64, 32), _PATH)
        with self.assertRaisesRegex(ValueError, 'No lawn'):
            grass.mask(*_scene(_surface(), sheet=path), _WATERS)

    def test_steps_block_grass_on_both_sides(self):
        scene = _scene(_surface(right=0), _surface(.3, left=0))
        alpha = grass.mask(*scene, _WATERS).getchannel('A')
        self.assertGreater(alpha.getpixel((16, 14)), 140)
        self.assertEqual(alpha.getpixel((17, 14)), 0)
        self.assertEqual(alpha.getpixel((18, 14)), 0)
        self.assertGreater(alpha.getpixel((19, 14)), 140)

    def test_props_clear_only_their_own_level(self):
        props = [dict(name='wi_k_tubo02', pos=(-2, 2, 0)),
                 dict(name='wi_k_tana', pos=(3, 2, 0)),
                 dict(name='wi_k_hako00', pos=(0, 5, 3)),
                 dict(name='unrelated', pos=(0, 2, -3))]
        mask = grass.mask(*_scene(_surface(), props=props), _WATERS)
        alpha = mask.getchannel('A')
        for point in ((12, 16), (14, 16), (22, 16), (25, 16)):
            self.assertEqual(alpha.getpixel(point), 0)
        for point in ((15, 16), (26, 16), (16, 22), (16, 10)):
            self.assertGreater(alpha.getpixel(point), 140)

    def test_pack_selects_short_grass_for_each_zone(self):
        zones = {238: _WATERS, 239: _WALLS}
        scenes = [(*_scene(_surface(), texture=key), None)
                  for key in zones.values()]
        with mock.patch.object(grass.zone, 'resolve_zone_dat',
                               return_value='raw.dat'), mock.patch.object(
                                   grass.zone, 'load_zone_dat',
                                   side_effect=scenes):
            grass.build(self.game, self.out)
        for number, texture in zones.items():
            folder = self.out / 'zones' / str(number)
            info = (folder / 'zone.json').read_text(encoding='utf-8')
            self.assertEqual(json.loads(info), dict(
                terrain_y=20, short_grass=True,
                marsh_grass=[f'{texture:016x}']))
            with Image.open(folder / 'marsh.png') as mask:
                self.assertEqual(mask.size, (32, 32))
                self.assertGreater(mask.getpixel((18, 14))[3], 140)

    def test_missing_zone_leaves_no_partial_pack(self):
        with mock.patch.object(grass.zone, 'resolve_zone_dat',
                               side_effect=['raw.dat', None]), \
                mock.patch.object(grass.zone, 'load_zone_dat',
                                  return_value=(*_scene(_surface()), None)):
            with self.assertRaisesRegex(ValueError, 'Missing zone 239'):
                grass.build(self.game, self.out)
        self.assertFalse(self.out.exists())

    def test_refuse_existing_or_game_folder(self):
        self.out.mkdir()
        for path in (self.out, self.game / 'overlay'):
            with self.assertRaisesRegex(ValueError, 'outside the game'):
                grass.build(self.game, path)


if __name__ == '__main__':
    unittest.main()
