"""Check the Bastok quay bark binding with a synthetic zone."""

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import quay_bark  # pylint: disable=wrong-import-position


class QuayBarkTest(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = pathlib.Path(temp.name)
        self.game = root / 'game'
        self.out = root / 'pack'
        self.trunk = dict(mesh_hash=0x0a10fa6bf29bdd6b, flags=0,
                          tex_key='tree', verts=[((), (), 0, (.75, .25))])
        self.textures = {'tree': (0xb3cf3f96c896b575, 256, 256, b'')}
        models = {'tree': {'subs': [self.trunk]}}
        resolve = mock.patch.object(quay_bark.zone, 'resolve_zone_dat',
                                    return_value='tree.dat')
        self.resolve = resolve.start()
        self.addCleanup(resolve.stop)
        load = mock.patch.object(quay_bark.zone, 'load_zone_dat',
                                 return_value=([], models, self.textures, []))
        load.start()
        self.addCleanup(load.stop)

    def test_only_trunk_gets_relief(self):
        quay_bark.build(self.game, self.out)
        self.resolve.assert_called_once_with(self.game.resolve(), 235)
        info = json.loads((self.out / 'pack.json').read_text(encoding='utf-8'))
        self.assertEqual(info['priority'], 205)
        folder = self.out / info['materials_dir']
        binding = folder / 'b3cf3f96c896b575-0a10fa6bf29bdd6b.mat'
        self.assertEqual(list(folder.iterdir()), [binding])
        self.assertEqual(binding.read_text(encoding='utf-8').splitlines(),
                         ['keep_alpha=1', 'bark=rough 0 0 1 0.5'])

    def test_reject_other_draws(self):
        for override in (dict(mesh_hash=0xb5d0b74534d48983),
                         dict(mesh_hash=0x62475c289f1ba0ae), dict(flags=0x2000),
                         dict(verts=[]), dict(verts=[((), (), 0, (.2, .5))])):
            with self.subTest(override=override), mock.patch.dict(
                    self.trunk, override):
                with self.assertRaises(ValueError):
                    quay_bark.build(self.game, self.out)
                self.assertFalse(self.out.exists())

    def test_reject_other_texture(self):
        self.textures['tree'] = (1, 256, 256, b'')
        with self.assertRaises(ValueError):
            quay_bark.build(self.game, self.out)
        self.assertFalse(self.out.exists())

    def test_protect_inputs_and_existing_output(self):
        self.out.mkdir()
        for out in (self.out, self.game / 'new'):
            with self.assertRaises(ValueError):
                quay_bark.build(self.game, out)
        self.assertFalse(self.game.exists())
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
