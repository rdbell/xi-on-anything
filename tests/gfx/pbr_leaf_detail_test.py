"""Check city foliage materials without a game installation."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import leaf_detail as leaves  # pylint: disable=wrong-import-position


class LeafDetailTest(unittest.TestCase):
    """The same textures are also used on wood and fruit."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'pack'
        self.game = self.root / 'game'
        self.plant = leaves.PLANTS[0]

    def test_match_both_hashes_and_flags(self):
        plant = self.plant
        pixels = bytes([41, 92, 36, 136, 0, 0, 0, 0])
        sub = dict(mesh_hash=plant.mesh, flags=plant.flags, tex_key='tree')
        textures = {'tree': (plant.texture, 2, 1, pixels)}
        model = {'subs': [sub]}
        dat = ([], {'tree': model}, textures, None)
        with mock.patch.object(leaves.zone, 'resolve_zone_dat',
                               return_value='tree.dat'), mock.patch.object(
                                   leaves.zone, 'load_zone_dat',
                                   return_value=dat):
            raw = leaves.sources(self.game, [plant])
            self.assertEqual(raw[f'{plant.texture:016x}'].tobytes(), pixels)
            textures['bark'] = (plant.texture + 1, 2, 1, pixels)
            for field, value in (('tex_key', 'bark'), ('mesh_hash', 0),
                                 ('flags', 0)):
                with self.subTest(field=field), mock.patch.dict(
                        sub, {field: value}):
                    with self.assertRaisesRegex(ValueError, 'zone 230'):
                        leaves.sources(self.game, [plant])

    def test_only_reviewed_meshes_get_maps_and_shoots(self):
        self.out.mkdir()
        settings = 'keep_alpha=1\nfoliage=1\n'
        names = set()
        for plant in leaves.PLANTS:
            key = f'{plant.texture:016x}'
            target = f'{key}-{plant.mesh:016x}'
            (self.root / (key + '.mat')).write_text(settings, encoding='utf-8')
            suffixes = ('_albedo.dds', '_normal.dds', '_orm.dds')
            for suffix in suffixes:
                (self.root / (key + suffix)).write_bytes(suffix.encode())
            leaves.bind(self.root, self.out, plant)
            for suffix in suffixes:
                data = (self.out / (target + suffix)).read_bytes()
                self.assertEqual(data, suffix.encode())
                names.add(target + suffix)
            names.add(target + '.mat')
            material = (self.out / (target + '.mat')).read_text(
                encoding='utf-8')
            expected = settings
            if plant.texture == 0x02e70ff0c92ffa1a:
                expected += 'canopy=sprig 0 .5 .5 1\n'
            elif plant.texture == 0x0ad3aac12b5dbb28:
                expected += 'canopy=sprig 0 0 1 1\n'
            self.assertEqual(material, expected)
        self.assertEqual(names, {p.name for p in self.out.iterdir()})
        self.assertNotIn('02e70ff0c92ffa1a-565f61f5db846e6a.mat', names)

    def test_reject_failed_palette_check(self):
        with mock.patch.object(leaves, 'sources', return_value={'x': None}), \
                mock.patch.object(leaves.subprocess, 'run'), \
                mock.patch.object(leaves.world_check, 'check',
                                  return_value={'flags': 'palette'}):
            with self.assertRaisesRegex(ValueError, 'palette'):
                leaves.build(self.game, self.out, 'cooker')
        self.assertFalse(self.out.exists())

    def test_refuse_existing_or_game_folder(self):
        self.out.mkdir()
        for path in (self.out, self.game / 'overlay'):
            with self.assertRaisesRegex(ValueError, 'new output'):
                leaves.build(self.game, path, 'cooker')


if __name__ == '__main__':
    unittest.main()
