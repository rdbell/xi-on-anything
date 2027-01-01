"""Check Jeuno's door leaves, iron fittings and shared source art."""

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
    from pbr import jeuno_timber as timber
else:
    np = pil_image = timber = None

_UPPER = '82a2cf9ff4be9740'
_LOWER = '85b8dbbec5a66f58'
_SHOP = '28c98d1084182739'
_BANNER = 'd0ff8e107ba095c0'
_NOTICE = 'e50dbaaa83d4c8f1'
_LAMP = '562e8638d519ff8f'
_COLOR = (86, 65, 47)


def _sheet(key):
    w, h = (256, 128) if key == _UPPER else (128, 256)
    data = np.empty((h, w, 4), dtype=np.uint8)
    data[:, :, :3] = _COLOR
    data[:, :, 3] = np.arange(w, dtype=np.uint8)
    return pil_image.fromarray(data)


def _crop(image, left, top, right, bottom):
    box = tuple(round(8 * v) for v in (left, top, right, bottom))
    return np.asarray(image.crop(box), dtype=np.float32)


@unittest.skipUnless(timber, 'Requires NumPy and Pillow')
class JeunoTimberTest(unittest.TestCase):
    """Use flat paint to measure the relief without baked shadows."""

    @classmethod
    def setUpClass(cls):
        cls.upper = timber.maps(_UPPER, _sheet(_UPPER))
        cls.lower = timber.maps(_LOWER, _sheet(_LOWER))

    def test_alpha_and_scale(self):
        for key, maps in ((_UPPER, self.upper), (_LOWER, self.lower)):
            source = _sheet(key)
            size = tuple(v * 8 for v in source.size)
            self.assertEqual({image.size for image in maps.values()}, {size})
            alpha = source.getchannel('A').resize(
                size, pil_image.Resampling.NEAREST)
            self.assertEqual(maps['albedo'].getchannel('A').tobytes(),
                             alpha.tobytes())

    def test_unpainted_areas_and_glass(self):
        for maps, boxes in (
                (self.upper, ((0, 0, 52, 128), (229, 41, 234, 71))),
                (self.lower, ((44, 0, 128, 128), (0, 128, 64, 160),
                              (83, 151, 95, 160), (21, 182, 25, 186),
                              (21, 206, 25, 210), (21, 230, 25, 234)))):
            for box in boxes:
                with self.subTest(box=box):
                    color = _crop(maps['albedo'], *box)[:, :, :3]
                    self.assertTrue((color == _COLOR).all())
                    self.assertFalse(_crop(maps['orm'], *box)[:, :, 2].any())

    def test_inn_glass_keeps_tint_and_recess(self):
        albedo = self.upper['albedo']
        pane = _crop(albedo, 106, 58, 112, 63)[:, :, :3]
        tint = pane.mean((0, 1)) / _COLOR
        self.assertLess(np.ptp(tint), .02)
        self.assertTrue(.85 < tint.mean() < 1.05)
        self.assertGreater(pane[:, :, 1].std(), 4)
        glass = _crop(self.upper['orm'], 106, 58, 112, 63)
        self.assertFalse(glass[:, :, 2].any())
        lip = _crop(albedo, 106, 64.625, 112, 64.875)[:, :, 1]
        shadow = _crop(albedo, 106, 64.125, 112, 64.5)[:, :, 1]
        self.assertGreater(lip.mean(), shadow.mean() + 30)

    def test_grain_turns_across_rails(self):
        for box, axis in (((94, 70, 122, 118), 1), ((144, 89, 159, 114), 1),
                          ((139, 29, 165, 32), 0)):
            wood = _crop(self.upper['albedo'], *box)[:, :, :3].mean(2)
            along = np.abs(np.diff(wood, axis=1 - axis)).mean()
            across = np.abs(np.diff(wood, axis=axis)).mean()
            self.assertGreater(across, 2 * along)
            self.assertGreater(wood.std(), 4)

    def test_joint_depth_and_normal_direction(self):
        for maps, x, y in ((self.lower, 13.5, 30), (self.lower, 34.5, 187),
                           (self.upper, 123.65, 92)):
            region = (x - 2, y, x + 2, y + 16)
            red = _crop(maps['normal'], *region)[:, :, 0].mean(0)
            self.assertGreater(red[12:15].mean(), 137)
            self.assertLess(red[17:20].mean(), 118)
            ao = _crop(maps['orm'], *region)[:, :, 0].mean(0)
            self.assertLess(ao[15:17].mean(), ao[:4].mean() - 50)

    def test_straps_and_locks_exclude_wood(self):
        orm = self.lower['orm']
        wood = _crop(orm, 16, 18, 20, 54).mean((0, 1))
        self.assertEqual(wood[2], 0)
        for box in ((4, 68, 7, 80), (21, 90, 27, 94), (43, 220, 47, 226),
                    (72, 185, 80, 188), (78, 151, 80, 160)):
            metal = _crop(orm, *box).mean((0, 1))
            self.assertGreater(metal[2], 100)
            self.assertLess(metal[1], wood[1] - 35)

    def test_ring_handle_and_mount(self):
        orm = self.lower['orm']
        for y in (151, 199):
            band = _crop(orm, 121.625, y, 128, y + 12)
            self.assertGreater(band[:, :, 2].min(), 120)
            self.assertFalse(_crop(orm, 116, y, 120, y + 12)[:, :, 2].any())
        ring = _crop(self.lower['albedo'], 123, 199, 127, 212)[:, :, 1]
        self.assertTrue((ring == ring[0]).all())
        self.assertGreater(ring.max(), ring.min() + 12)
        self.assertGreater(ring.min(), _COLOR[1])
        albedo = self.lower['albedo']
        slot = _crop(albedo, 124.25, 145, 125.5, 148)[:, :, 1]
        mount = _crop(albedo, 124.25, 151, 125.5, 154)[:, :, 1]
        self.assertGreater(mount.mean(), slot.mean() + 30)
        self.assertGreater(ring.max(), mount.mean() + 30)

    def test_peephole_sills_catch_light(self):
        albedo = self.lower['albedo']
        for y in (184.5, 208.5, 232.5):
            with self.subTest(y=y):
                top = _crop(albedo, 21, y - 3.25, 24, y - 3)[:, :, 1]
                sill = _crop(albedo, 21, y + 3, 24, y + 3.25)[:, :, 1]
                self.assertGreater(sill.mean(), top.mean() + 50)
                self.assertGreater(sill.mean(), _COLOR[1] + 20)

    def test_rivets_have_a_lit_crown_and_dark_seat(self):
        albedo = self.lower['albedo']
        for x, y in ((45.5, 167.8), (66.5, 135.8), (88.5, 189.8),
                     (79.5, 155.65), (98.5, 155.65), (123.3, 140.5)):
            with self.subTest(x=x, y=y):
                crown = _crop(albedo, x - .25, y - .5, x + .25, y)
                seat = _crop(albedo, x - .25, y + .75, x + .25, y + 1)
                self.assertGreater(crown[:, :, 1].mean(), _COLOR[1] + 40)
                self.assertLess(seat[:, :, 1].mean(), _COLOR[1] - 10)

    def test_split_lock_and_slotted_straps(self):
        albedo = self.lower['albedo']
        lip = _crop(albedo, 47.125, 222, 47.375, 226)[:, :, 1]
        split = _crop(albedo, 47.75, 222, 48, 226)[:, :, 1]
        self.assertGreater(lip.mean(), split.mean() + 25)
        for y in (139, 186, 233):
            with self.subTest(y=y):
                slot = _crop(albedo, 86, y - .5, 91, y + .5)[:, :, 1]
                boss = _crop(albedo, 84, y - .5, 84.75, y + .5)[:, :, 1]
                self.assertGreater(boss.mean(), slot.mean() + 20)

    def test_lock_corners_follow_mesh(self):
        orm = self.lower['orm']
        for x, y, edge in ((9, 75, 63), (42, 224, 219)):
            center = _crop(orm, x, y, x + .25, y + .5)
            corner = _crop(orm, x, edge, x + .25, edge + .5)
            self.assertGreater(center[:, :, 2].min(), 120)
            self.assertFalse(corner[:, :, 2].any())

    def test_seed_and_dimensions(self):
        repeat = timber.maps(_UPPER, _sheet(_UPPER))
        for kind, image in self.upper.items():
            self.assertEqual(image.tobytes(), repeat[kind].tobytes())
        for key, source in ((_LOWER, _sheet(_UPPER)),
                            ('unknown', _sheet(_LOWER)),
                            (_UPPER, _sheet(_UPPER).convert('RGB'))):
            with self.assertRaisesRegex(ValueError, 'door sheet'):
                timber.maps(key, source)


def _zone(number):
    if number == 244:
        key, name = _UPPER, 'doors'
        leaves = ('door_cho', 'door_ins', 'door_min', 'door_ksr', 'door_shp')
        static = {'gaitou01': [_LAMP]}
    else:
        key, name = _LOWER, 'door'
        leaves = ('door01', 'door02')
        static = {'block03': [_SHOP], 'block02': [_NOTICE], 'hata': [_BANNER]}
    texture = ('model', name)
    source = _sheet(key)
    textures = {texture: (int(key, 16), *source.size, source.tobytes())}
    models = {leaf: dict(subs=[dict(tex_key=texture, mesh_hash=i)])
              for i, leaf in enumerate(leaves, 1)}
    for model, meshes in static.items():
        models[model] = dict(subs=[dict(tex_key=texture, mesh_hash=int(m, 16))
                                   for m in meshes])
    return [], models, textures, []


@unittest.skipUnless(timber, 'Requires NumPy and Pillow')
class JeunoTimberPackTest(unittest.TestCase):
    """The game draws moving leaves by texture and static details by mesh."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.game = self.root / 'game'
        self.base = self.root / 'world'
        self.out = self.root / 'overlay'
        self.game.mkdir()
        (self.base / 'materials').mkdir(parents=True)
        self.zones = {n: _zone(n) for n in (244, 245)}
        for module, name, action in (
                (timber.zone, 'resolve_zone_dat', lambda game, n: n),
                (timber.zone, 'load_zone_dat', self.zones.get),
                (timber.steps, 'encode', self._encode)):
            patch = mock.patch.object(module, name, action)
            patch.start()
            self.addCleanup(patch.stop)

    def _encode(self, cooker, image, kind, path, skip=0):
        self.assertEqual(cooker, 'cook')
        path.write_text(f'{kind} {image.mode} {skip}', encoding='utf-8')

    def _build(self, path=None):
        timber.build(self.base, path or self.out, 'cook', game=self.game)

    def test_bindings(self):
        self._build()
        info = json.loads((self.out / 'pack.json').read_text('utf-8'))
        folder = self.out / info['materials_dir']
        expected = set()
        for key, shared in ((_UPPER, (_LAMP,)), (_LOWER, (_BANNER, _NOTICE))):
            expected.update((key + '.mat', key + '_albedo.dds'))
            settings = (folder / f'{key}.mat').read_text('utf-8').splitlines()
            self.assertIn('keep_alpha=1', settings)
            self.assertIn('fixed_albedo=1', settings)
            albedo = folder / f'{key}_albedo.dds'
            self.assertEqual(albedo.read_text('utf-8'), 'albedo RGBA 0')
            for mesh in shared:
                pair = f'{key}-{mesh}'
                expected.update((pair + '.mat', pair + '_albedo.png'))
                params = (folder / f'{pair}.mat').read_text('utf-8')
                self.assertIn('source_cutout=1', params.splitlines())
                with pil_image.open(folder / f'{pair}_albedo.png') as image:
                    self.assertEqual(image.size, _sheet(key).size)
                    self.assertEqual(image.tobytes(), _sheet(key).tobytes())
        for kind, skip in (('normal', 1), ('orm', 2)):
            name = f'{_LOWER}-{_SHOP}_{kind}.dds'
            expected.add(name)
            self.assertEqual((folder / name).read_text('utf-8'),
                             f'{kind} RGB {skip}')
        self.assertEqual({path.name for path in folder.iterdir()}, expected)

    def test_missing_or_wrong_source(self):
        for number, model in ((244, 'door_ins'), (245, 'block03')):
            with mock.patch.dict(self.zones[number][1], {model: {'subs': []}}):
                with self.assertRaisesRegex(ValueError, 'Missing'):
                    self._build()
                self.assertFalse(self.out.exists())
        self.zones[244][2].clear()
        with self.assertRaisesRegex(ValueError, 'texture'):
            self._build()
        self.assertFalse(self.out.exists())

    def test_conflict_and_output_guards(self):
        link = self.root / 'alias'
        link.symlink_to(self.base)
        dangling = self.root / 'dangling'
        dangling.symlink_to(self.out)
        for path in (self.base, self.game / 'new', self.base / 'new',
                     link / 'new', dangling):
            with self.assertRaisesRegex(ValueError, 'new folder'):
                self._build(path)
        original = self.base / 'materials' / f'{_LOWER}_orm.dds'
        original.write_bytes(b'source')
        with self.assertRaisesRegex(ValueError, 'protected'):
            self._build()
        self.assertEqual(original.read_bytes(), b'source')

    def test_interrupted_cook(self):
        with mock.patch.object(timber.steps, 'encode', side_effect=OSError):
            with self.assertRaises(OSError):
                self._build()
        self.assertEqual(set(self.root.iterdir()), {self.game, self.base})


if __name__ == '__main__':
    unittest.main()
