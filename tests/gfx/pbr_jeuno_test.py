"""Check how Jeuno's four districts share one staged zone pack."""

import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from pbr import jeuno  # pylint: disable=wrong-import-position

# pylint: disable=protected-access

_DISTRICT_MESHES = {
    243: {'palace', 'benches', 'topiary'},
    244: {'craft', 'architecture', 'signs', 'rails', 'doors', 'windows',
          'shrubs', 'lintel'},
    245: {'craft', 'architecture', 'banners', 'doors', 'notices', 'windows',
          'shrubs', 'shopfront'},
    246: {'craft', 'architecture', 'signs', 'quay', 'awnings', 'market'},
}


def _triangle(name):
    points = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.)]
    verts = [(p, (0., 0., -1.), (1., 1., 1., 1.), p[:2]) for p in points]
    return dict(mat_name=name, verts=verts, tris=[(0, 1, 2)])


def _light(number):
    return dict(pos=[number, -3., 5.], range=7., color=[.5, .3, .1])


class JeunoPackTest(unittest.TestCase):
    """Use tiny recipes with the production GLB and lamp writers."""

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.game = self.root / 'game'
        self.base = self.root / 'world'
        self.game.mkdir()
        self.base.mkdir()
        self.out = self.root / 'build' / 'jeuno'
        self.cooker = self.root / 'cook'

        def patch(module, name, **kwargs):
            change = mock.patch.object(module, name, autospec=True, **kwargs)
            return stack.enter_context(change)

        self.walls = patch(jeuno.jeuno_masonry, 'build',
                           side_effect=self._material('brick.mat', b'wall'))
        self.paving = patch(jeuno.jeuno_paving, 'build',
                            side_effect=self._material('road.dds', b'stone'))
        self.timber = patch(jeuno.jeuno_timber, 'build',
                            side_effect=self._material('leaf.dds', b'wood'))
        self.resolve = patch(jeuno.zone, 'resolve_zone_dat',
                             side_effect=lambda _, number: number)
        self.inspect = patch(jeuno.geometry, 'inspect',
                             side_effect=self._replacements)
        patch(jeuno.zone, 'load_zone_dat',
              side_effect=lambda number: ([number], {}, {}, []))
        patch(jeuno.jeuno_gardens, 'garden', return_value=_triangle('roses'))
        patch(jeuno.jeuno_lamps, 'fittings', side_effect=self._lamps)
        self.trees = patch(jeuno.jeuno_trees, 'write_zone',
                           return_value='0123456789abcdef')
        self.marble = patch(jeuno.jeuno_marble, 'write_zone',
                            return_value='fedcba9876543210')
        patch(jeuno.jeuno_arch, 'architecture',
              return_value=[_triangle('architecture')])
        for name in ('craft', 'signs', 'palace', 'doors', 'windows',
                     'notices', 'market', 'shrubs', 'shopfront', 'lintel'):
            patch(getattr(jeuno, 'jeuno_' + name), name,
                  return_value=[_triangle(name)])
        for recipes in jeuno._DISTRICTS.values():
            changes = {}
            for name, fn in recipes.items():
                part = _triangle(fn.__name__)
                changes[name] = mock.create_autospec(fn, return_value=[part])
            stack.enter_context(mock.patch.dict(recipes, changes))

    def _material(self, name, data):
        def write(base, out, cooker, *, game=None):
            self.assertEqual((base, cooker), (self.base, self.cooker))
            if name == 'leaf.dds':
                self.assertEqual(game, self.game)
            folder = out / 'materials'
            folder.mkdir(parents=True)
            (folder / name).write_bytes(data)
            (out / 'pack.json').write_bytes(b'{}')
        return write

    def _lamps(self, number, objects, models):
        self.assertFalse(self.out.exists())
        self.assertEqual((objects, models), ([number], {}))
        return _triangle('ironwork'), _triangle('amber'), [_light(number)]

    def _replacements(self, number, models, textures, recipes, packs):
        self.assertEqual((models, textures, packs), ({}, {}, []))
        self.assertEqual(set(recipes), {'jeuno-steps', 'jeuno-arch'})
        pairs = [key for recipe in recipes.values()
                 for key in recipe.PAIRS[number]]
        self.assertEqual(len(pairs), len(set(pairs)))
        return {}, dict.fromkeys(pairs, bytes(108))

    def _build(self):
        jeuno.build(self.game, self.base, self.out, self.cooker)

    def _failed_build(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self._build()
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.glob('*')))

    def test_complete_pack(self):
        self._build()
        self.assertEqual(list(self.out.parent.iterdir()), [self.out])
        info = json.loads((self.out / 'pack.json').read_text('utf-8'))
        self.assertEqual(info['name'], 'Jeuno')
        folder = self.out / info['materials_dir']
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()},
                         {'brick.mat': b'wall', 'road.dds': b'stone',
                          'leaf.dds': b'wood'})
        zones = self.out / 'zones'
        self.trees.assert_called_once()
        self.assertEqual(self.trees.call_args.args[0].name, '243')
        self.marble.assert_called_once_with(self.trees.call_args.args[0],
                                            self.base, self.cooker)
        self.assertEqual({int(p.name) for p in zones.iterdir()},
                         set(_DISTRICT_MESHES))
        for number, local in _DISTRICT_MESHES.items():
            folder = zones / str(number)
            cfg = json.loads((folder / 'zone.json').read_text('utf-8'))
            self.assertEqual(cfg['lights'], [_light(number)])
            self.assertEqual(cfg.get('tree_cutout'),
                             self.trees.return_value if number == 243 else None)
            stone = self.marble.return_value if number == 243 else None
            self.assertEqual(cfg.get('solid_albedo'), stone)
            expected = local | {'roses', 'ironwork', 'amber'}
            self.assertCountEqual([m['file'] for m in cfg['meshes']],
                                  [name + '.glb' for name in expected])
            for mesh in cfg['meshes']:
                self.assertEqual(mesh['space'], 'ffxi')
                file = folder / mesh['file']
                self.assertEqual('emissive' in mesh, file.stem == 'amber')
                self.assertEqual(mesh.get('day_fade'),
                                 .35 if file.stem == 'amber' else None)
                data = file.read_bytes()
                self.assertEqual(data[:4], b'glTF')
                self.assertIn(file.stem.encode(), data)
        files = {p.stem for p in (self.out / 'geometry').glob('*.xigeo')}
        self.assertEqual(files, {'244', '245', '246'})

    def test_geometry_keeps_other_zones(self):
        old = self.root / 'geometry'
        old.mkdir()
        (old / '230.xigeo').write_bytes(b'unchanged')
        (old / 'notes.txt').write_bytes(b'private')
        jeuno.build(self.game, self.base, self.out, self.cooker, old)
        folder = self.out / 'geometry'
        self.assertEqual((folder / '230.xigeo').read_bytes(), b'unchanged')
        self.assertFalse((folder / 'notes.txt').exists())

    def test_reject_geometry_conflict(self):
        old = self.root / 'geometry'
        old.mkdir()
        original = old / '245.xigeo'
        original.write_bytes(b'keep')
        with self.assertRaisesRegex(ValueError, 'Conflicting geometry'):
            jeuno.build(self.game, self.base, self.out, self.cooker, old)
        self.assertEqual(original.read_bytes(), b'keep')
        self.assertFalse(self.out.exists())

    def test_incomplete_geometry(self):
        self.inspect.side_effect = None
        self.inspect.return_value = {}, {}
        self._failed_build('Incomplete geometry')

    def test_missing_arch_set(self):
        steps = jeuno.geometry.JEUNO['jeuno-steps']
        self.inspect.side_effect = None
        self.inspect.return_value = {}, dict.fromkeys(steps.PAIRS[244], b'')
        self._failed_build('Incomplete geometry in zone 244')

    def test_missing_port_aborts_whole_pack(self):
        self.resolve.side_effect = lambda _, n: n if n != 246 else None
        self._failed_build('246')

    def test_cooker_failure_leaves_output_free_for_retry(self):
        cook = self.paving.side_effect
        self.paving.side_effect = OSError('Cooker failed')
        with self.assertRaisesRegex(OSError, 'Cooker failed'):
            self._build()
        self.assertFalse(list(self.out.parent.glob('*')))
        self.paving.side_effect = cook
        self._build()
        self.assertTrue((self.out / 'pack.json').is_file())

    def test_bad_recipe(self):
        for parts in ([], [_triangle('a'), dict(tris=[])]):
            jeuno.jeuno_craft.craft.return_value = parts
            self._failed_build('Empty craft')

    def test_name_conflicts(self):
        with mock.patch.dict(jeuno._DISTRICTS[245],
                             craft=lambda *_: [_triangle('other')]):
            self._failed_build('Duplicate craft.glb')
        self.paving.side_effect = self._material('brick.mat', b'road')
        self._failed_build('Conflicting material brick.mat')

    def test_door_sheet_conflicts_with_paving(self):
        self.timber.side_effect = self._material('road.dds', b'wood')
        self._failed_build('Conflicting material road.dds')

    def test_only_new_paths_outside_inputs(self):
        existing = self.root / 'existing'
        existing.mkdir()
        keep = existing / 'pack.json'
        keep.write_bytes(b'original')
        link = self.root / 'alias'
        link.symlink_to(self.game, target_is_directory=True)
        dangling = self.root / 'dangling'
        dangling.symlink_to(self.root / 'absent')
        for path in (existing, keep, link / 'trial', dangling,
                     self.game / 'trial', self.base / 'trial'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                jeuno.build(self.game, self.base, path, self.cooker)
        self.walls.assert_not_called()
        self.paving.assert_not_called()
        self.assertEqual(keep.read_bytes(), b'original')
        self.assertTrue(dangling.is_symlink())
        for folder in (self.game, self.base):
            self.assertFalse(list(folder.iterdir()))


if __name__ == '__main__':
    unittest.main()
