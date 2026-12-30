"""Check Yuhtunga's bank clearances, draped vines and pool stones."""

import json
import pathlib
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import jungle_beds  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
# pylint: disable-next=wrong-import-position
from pbr import yuhtunga_detail as detail


def _floor():
    points = [(5, 0, -20), (40, 0, -20), (5, 0, 25), (40, 0, 25)]
    part = dict(tex_key=('model', 'kusa'), flags=0,
                verts=[(p,) for p in points],
                tris=[(0, 1, 2), (1, 2, 3)])
    obj = dict(name='floor', pos=(0, 0, 250), rot=(0, 0, 0), scale=(1, 1, 1))
    return [obj], {'floor': {'subs': [part]}}, {part['tex_key']: (1,)}, []


def _part():
    points = [(-.2, 0, .5), (1, -2, .1), (1.1, 0, -.9)]
    verts = [(p, (0, -1, 0), (1, 1, 1, 1), (0, 0)) for p in points]
    return dict(verts=verts, tris=[(0, 1, 2)], mat_name='fern', mat_key='fern')


class YuhtungaDetailTest(unittest.TestCase):
    """Use a flat shelf and the same mesh format as the local pack."""

    def test_bank_buries_stems_and_respects_reserved_cells(self):
        reserved = {(i, j) for i in range(55) for j in range(480, 530)}
        mesh = detail.bank(_floor(), 'fernbank', reserved,
                           np.random.default_rng(4))
        self.assertTrue(mesh.tris)
        points = np.array([p for p, _, _, _ in mesh.verts])
        cells = np.floor(points[:, ::2] * 2).astype(int)
        self.assertFalse(reserved.intersection(map(tuple, cells)))
        stems = [p[1] for p, _, _, uv in mesh.verts if uv[1] == 1]
        self.assertTrue(stems)
        self.assertGreater(min(stems), 0)
        self.assertLess(points[:, 1].min(), -1)
        # pylint: disable-next=protected-access
        trail = jungle_beds._ROUTES['fernbank'][0]
        self.assertGreater(min(jungle_beds.trail_distance(p[::2], trail)
                               for p in points), 1)

    def test_occupied_bank_stays_empty(self):
        reserved = {(i, j) for i in range(100) for j in range(440, 580)}
        mesh = detail.bank(_floor(), 'fernbank', reserved,
                           np.random.default_rng(5))
        self.assertFalse(mesh.verts)
        self.assertFalse(mesh.tris)

    def test_vines_wrap_over_the_edge_and_hang_down(self):
        ledge = ((0, 0, 0), (0, 0, -4), 1.5, 5)
        curtain, leaves = detail.vines([ledge], np.random.default_rng(37))
        for mesh in (curtain, leaves):
            self.assertTrue(mesh.tris)
            points, normals, _, uv = map(np.asarray, zip(*mesh.verts))
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            self.assertGreater(points[:, 1].max(), 2.)
            self.assertLess(points[:, 0].min(), -.5)
        self.assertGreater(max(p[0] for p, *_ in curtain.verts), .5)
        self.assertLess(len(curtain.tris) + len(leaves.tris), 450)

    def test_stones_have_flat_faces_and_mossy_tops(self):
        mesh = types.SimpleNamespace(verts=[], tris=[])
        detail.stone(mesh, np.zeros(3), 1.5, 1., np.random.default_rng(58))
        points, normals, colors, _ = map(np.asarray, zip(*mesh.verts))
        vertices = points[mesh.tris]
        edges = vertices[:, 1:] - vertices[:, :1]
        faces = np.cross(edges[:, 0], edges[:, 1])
        faces /= np.linalg.norm(faces, axis=1, keepdims=True)
        for corner in range(3):
            np.testing.assert_allclose(normals[mesh.tris][:, corner], faces)
        self.assertGreater(len(np.unique(normals, axis=0)), 20)
        self.assertGreater(colors[points[:, 1] < -.7, 1].min(),
                           colors[points[:, 1] > 0, 1].max())

    def test_reads_negative_cells_from_all_beds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'beds.glb'
            other = _part()
            other['verts'][1] = ((2, 0, 1), *other['verts'][1][1:])
            zone.write_zone_glb(path, [_part(), other], 'ffxi')
            self.assertEqual(detail.bed_cells(path),
                             {(-1, 1), (2, 0), (2, -2), (4, 2)})

    def test_pack_keeps_only_zone_123_and_preserves_beds(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp) / 'base'
            out = pathlib.Path(tmp) / 'out'
            source = base / 'zones' / '123'
            source.mkdir(parents=True)
            manifest = dict(terrain_y=30, marsh_grass=['ed87449e9573b67d'],
                            meshes=[dict(file='beds.glb', space='ffxi')])
            (source / 'zone.json').write_text(json.dumps(manifest),
                                               encoding='utf-8')
            (source / 'marsh.png').write_bytes(b'grass')
            zone.write_zone_glb(source / 'beds.glb', [_part()], 'ffxi')
            detail.write_pack(base, out, [_part()])
            folder = out / 'zones' / '123'
            self.assertEqual(set((out / 'zones').iterdir()), {folder})
            self.assertEqual({p.name for p in out.iterdir()},
                             {'zones', 'pack.json'})
            for name in ('beds.glb', 'marsh.png'):
                self.assertEqual((folder / name).read_bytes(),
                                 (source / name).read_bytes())
            path = folder / 'zone.json'
            config = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(config['meshes'].pop(),
                             dict(file='detail.glb', space='ffxi', wet=False))
            self.assertEqual(config, manifest)
            self.assertTrue((folder / 'detail.glb').is_file())
            with self.assertRaises(ValueError):
                detail.write_pack(out, base / 'duplicate', [_part()])


if __name__ == '__main__':
    unittest.main()
