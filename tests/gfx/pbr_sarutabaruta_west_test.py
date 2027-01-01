"""Check West Sarutabaruta's mesh on a synthetic hillside."""

import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import bastok_arch  # pylint: disable=wrong-import-position
from pbr import sarutabaruta  # pylint: disable=wrong-import-position
# pylint: disable-next=wrong-import-position
from pbr import sarutabaruta_west as west

# pylint: disable=protected-access


def _hill(slope):
    def tile(name, height, flags=0):
        points = [(x, slope * x + height, z)
                  for x in (-10, 10) for z in (-10, 10)]
        return dict(tex_key=('model', name), flags=flags,
                    verts=[(point,) for point in points],
                    tris=[(0, 1, 2), (1, 2, 3)])

    obj = dict(name='heich_test', pos=(0, 0, 0), world=np.eye(4).ravel())
    subs = [tile('sar_kk1', 0), tile('sar_kk2', -1, 1), tile('path', -2)]
    source = ([obj], {obj['name']: dict(subs=subs)}, {}, None)
    return west._ground(source, (0, 0))


def _drift(slope):
    mesh = bastok_arch.Mesh()
    west._drift(mesh, _hill(slope), (0, 0, 3, .4, 1),
                np.random.default_rng(115))
    return mesh


class SavannaTest(unittest.TestCase):
    """Check the grass and tree collars on sloping ground."""

    def test_blades_cross_the_soil_under_the_overlay(self):
        mesh = _drift(.2)
        self.assertTrue(mesh.tris)
        x, y, _ = np.array([v[0] for v in mesh.verts]).T
        u, v = np.array([v[3] for v in mesh.verts]).T
        depth = y - .2 * x
        self.assertGreater(depth[v > .9].min(), 0)
        self.assertLess(depth[(v < .1) & (u < .5)].max(), 0)

    def test_steep_faces_and_missing_ground_stay_clear(self):
        self.assertFalse(_drift(.8).verts)
        grass = bastok_arch.Mesh()
        west._drift(grass, _hill(.2), (30, 30, 2, 0, 1),
                    np.random.default_rng(115))
        self.assertFalse(grass.verts)

    def test_no_walk_through_boulders(self):
        objects = [dict(name='_sal_w02_m', pos=(x, 0, z))
                   for x, z in [(6, 202), (-26, 250), (53, 229), (9, 277),
                                (-2, 274), (82, -166), (38, -94), (78, -154)]]
        for obj in objects:
            obj.update(scale=(1., 1., 1.), index=1)
        models = {'_sal_w02_m': dict(subs=[dict(mesh_hash=0xed24c6de0977c9ed)])}
        with mock.patch.object(west, '_ground', return_value=_hill(.1)):
            with mock.patch.object(west, '_GATE', [(0, 0, 2, 0, 1)]):
                prims = sarutabaruta.plants(west, (objects, models, {}, []))
        self.assertEqual([p['mat_name'] for p in prims], ['savanna'])
        self.assertTrue(prims[0]['tris'])
        self.assertTrue(prims[0]['double_sided'])
        # Only grass ribbons and petals have these soft upward normals.
        self.assertTrue(all(np.array_equal(v[1], west._UP)
                            for v in prims[0]['verts']))


if __name__ == '__main__':
    unittest.main()
