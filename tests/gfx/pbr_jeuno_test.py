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
    244: {'craft', 'architecture', 'signs', 'rails'},
    245: {'craft', 'architecture', 'banners'},
    246: {'craft', 'architecture', 'signs', 'quay', 'awnings'},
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
        self.resolve = patch(jeuno.zone, 'resolve_zone_dat',
                             side_effect=lambda _, number: number)
        patch(jeuno.zone, 'load_zone_dat',
              side_effect=lambda number: ([number], {}, {}, []))
        patch(jeuno.jeuno_gardens, 'garden', return_value=_triangle('roses'))
        patch(jeuno.jeuno_lamps, 'fittings', side_effect=self._lamps)
        patch(jeuno.jeuno_arch, 'architecture',
              return_value=[_triangle('architecture')])
        for name in ('craft', 'signs', 'palace'):
            patch(getattr(jeuno, 'jeuno_' + name), name,
                  return_value=[_triangle(name)])
        for recipes in jeuno._DISTRICTS.values():
            changes = {}
            for name, fn in recipes.items():
                part = _triangle(fn.__name__)
                changes[name] = mock.create_autospec(fn, return_value=[part])
            stack.enter_context(mock.patch.dict(recipes, changes))

    def _material(self, name, data):
        def write(base, out, cooker):
            self.assertEqual((base, cooker), (self.base, self.cooker))
            folder = out / 'materials'
            folder.mkdir(parents=True)
            (folder / name).write_bytes(data)
            (out / 'pack.json').write_bytes(b'{}')
        return write

    def _lamps(self, number, objects, models):
        self.assertFalse(self.out.exists())
        self.assertEqual((objects, models), ([number], {}))
        return _triangle('ironwork'), _triangle('amber'), [_light(number)]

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
                         {'brick.mat': b'wall', 'road.dds': b'stone'})
        zones = self.out / 'zones'
        self.assertEqual({int(p.name) for p in zones.iterdir()},
                         set(_DISTRICT_MESHES))
        for number, local in _DISTRICT_MESHES.items():
            folder = zones / str(number)
            cfg = json.loads((folder / 'zone.json').read_text('utf-8'))
            self.assertEqual(cfg['lights'], [_light(number)])
            expected = local | {'roses', 'ironwork', 'amber'}
            self.assertCountEqual([m['file'] for m in cfg['meshes']],
                                  [name + '.glb' for name in expected])
            for mesh in cfg['meshes']:
                self.assertEqual(mesh['space'], 'ffxi')
                file = folder / mesh['file']
                self.assertEqual('emissive' in mesh, file.stem == 'amber')
                data = file.read_bytes()
                self.assertEqual(data[:4], b'glTF')
                self.assertIn(file.stem.encode(), data)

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
