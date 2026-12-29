"""Check the Studio catalog without game files or a renderer."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy') and importlib.util.find_spec('PIL'):
    from studio import catalog
else:
    catalog = None


def _sample():
    """A reflected tree and a placement collapsed to a single point."""
    world = [1, 0, 1, 0, 0, -2, 0, 0, -1, 0, 1, 0, 2, 3, 4, 1]
    tree = dict(index=7, name='tree', pos=(2, 3, 4), world=world)
    lost = dict(tree, index=9, world=[0] * 16)
    verts = [((0, 0, 0),), ((2, 1, 0),), ((0, 1, 2),), ((99, 99, 99),)]
    trunk = dict(tex_key=('model', 'bark'), flags=0, mesh_hash=2**64 - 1,
                 verts=verts, tris=[(0, 1, 2)])
    leaf = dict(trunk, flags=0x2000, mesh_hash=0)
    missing = dict(trunk, tex_key=('model', 'missing'))
    keys = {('model', 'bark'): (13, 128, 64, b'')}
    meshes = {'tree': dict(subs=[trunk, leaf, missing]),
              'unused': dict(subs=[trunk])}
    return [tree, lost], meshes, keys, []


def _query(path, sql):
    with contextlib.closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


@unittest.skipUnless(catalog, 'Requires NumPy and Pillow')
class CatalogTest(unittest.TestCase):
    """Check the SQL contract and ensure reuse cannot change the input."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.game = self.root / 'game'
        self.game.mkdir()
        (self.game / 'VTABLE.DAT').touch()
        self.source = self.game / 'zone.dat'
        self.source.write_bytes(b'zone')
        self.out = self.root / 'catalog.db'
        resolve = mock.patch.object(catalog.dat, 'resolve_zone_dat',
                                    return_value=str(self.source))
        self.resolve = resolve.start()
        self.addCleanup(resolve.stop)
        read = mock.patch.object(catalog.dat, 'load_zone_dat',
                                 return_value=_sample())
        self.read = read.start()
        self.addCleanup(read.stop)

    def test_bounds_and_assets(self):
        counts = catalog.build(self.game, [230], self.out)
        self.assertEqual(counts['ok'], 1)
        self.assertEqual(_query(self.out, 'SELECT objects, skipped FROM zones'),
                         [(2, 1)])
        self.assertEqual(_query(self.out, 'SELECT count(*) FROM placements'),
                         [(2,)])
        self.assertEqual(_query(self.out, 'SELECT count(*) FROM submeshes'),
                         [(4,)])
        # The unused vertex and the empty corner of the rotated box must
        # not inflate the bounds.
        self.assertEqual(_query(self.out, """
            SELECT zone, placement, model, mesh, texture, flags, triangles,
                   xmin, ymin, zmin, xmax, ymax, zmax, submesh, width, height
            FROM instances WHERE submesh = 0"""),
                         [(230, 7, 'tree', 'ffffffffffffffff',
                           '000000000000000d', 0, 1, 0, 1, 4, 4, 3, 6,
                           0, 128, 64)])
        self.assertEqual(_query(self.out, """
            SELECT mesh, flags FROM instances WHERE submesh = 1"""),
                         [('0000000000000000', 0x2000)])
        self.assertEqual(_query(self.out, 'SELECT count(*) FROM instances'),
                         [(2,)])

    def test_reuse_refreshes_materials_and_preserves_input(self):
        catalog.build(self.game, [230], self.out)
        before = self.out.read_bytes()
        inventory = self.root / 'inventory.csv'
        inventory.write_text('hash,class,finish,alpha,decision\n'
                             '000000000000000d,wood,wood,opaque,reviewed\n',
                             encoding='utf-8')
        target = self.root / 'second.db'
        counts = catalog.build(self.game, [230], target, reuse=self.out,
                               inventory=inventory)
        self.assertEqual(counts['reused'], 1)
        self.read.assert_called_once()
        self.assertEqual(self.out.read_bytes(), before)
        self.assertEqual(_query(target, """
            SELECT DISTINCT material, finish, alpha FROM instances"""),
                         [('wood', 'wood', 'opaque')])
        self.source.write_bytes(b'edit')
        counts = catalog.build(self.game, [230], self.root / 'third.db',
                               reuse=self.out)
        self.assertEqual(counts['reused'], 0)
        self.assertEqual(self.read.call_count, 2)

    def test_unavailable_zones(self):
        self.resolve.side_effect = [None, self.source, self.source]
        self.read.side_effect = [([], {}, {}, []), ValueError('Bad DAT')]
        with contextlib.redirect_stderr(io.StringIO()):
            catalog.build(self.game, [1, 2, 3], self.out)
        self.assertEqual(_query(self.out, """
            SELECT zone, status, error FROM zones ORDER BY zone"""),
                         [(1, 'missing', 'No zone DAT'), (2, 'empty', ''),
                          (3, 'error', 'Bad DAT')])

    def test_bad_inventory_leaves_no_output(self):
        inventory = self.root / 'bad.csv'
        inventory.write_text('hash,class\nbad,wood\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            catalog.build(self.game, [230], self.out, inventory=inventory)
        self.assertFalse(self.out.exists())

    def test_output_safety(self):
        self.out.write_bytes(b'original')
        link = self.root / 'link'
        link.symlink_to(self.game)
        for path in (self.out, link / 'out', self.game / 'out'):
            with self.assertRaisesRegex(ValueError, 'outside'):
                catalog.build(self.game, [230], path)
        self.assertEqual(self.out.read_bytes(), b'original')
        self.read.assert_not_called()


if __name__ == '__main__':
    unittest.main()
