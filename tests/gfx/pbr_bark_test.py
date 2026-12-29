"""Test the tree material pack using generated sheets and a stub encoder."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
if importlib.util.find_spec('numpy'):
    import numpy as np
    from pbr import bark
else:
    bark = np = None


@unittest.skipUnless(bark, 'Requires NumPy')
class BarkTest(unittest.TestCase):

    def setUp(self):
        self.raw = Image.new('RGBA', (256, 256), (100, 84, 61, 136))
        self.raw.paste((60, 91, 19, 0), (0, 128, 128, 256))

    def test_shared_atlas(self):
        reference = self.raw.resize((1024, 1024), Image.Resampling.NEAREST)
        for texture, y in ((0x02e70ff0c92ffa1a, 512), (0x65db1b36d222c505, 0)):
            maps = bark.maps(self.raw, self.raw, texture)
            color = maps['albedo']
            box = (0, y, 512, 1024)
            self.assertEqual(color.crop(box).tobytes(),
                             reference.crop(box).tobytes())
            self.assertEqual(color.getchannel('A').tobytes(),
                             reference.getchannel('A').tobytes())
            normal = np.asarray(maps['normal'])[:, 512:].astype(float)
            self.assertGreater(normal[..., 0].std(), normal[..., 1].std())
            self.assertEqual(maps['orm'].getchannel('B').getextrema(), (0, 0))

    def test_mesh_bindings(self):
        def encode(cooker, image, kind, path, skip):
            self.assertEqual(cooker, 'stub')
            self.assertEqual(image.size, (1024, 1024))
            self.assertEqual(skip, int(kind == 'orm'))
            path.write_bytes(kind.encode())

        inputs = {f'{tree.texture:016x}': self.raw for tree in bark.TREES}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pack = root / 'pack'
            sources = mock.patch.object(bark.leaf_detail, 'sources',
                                        return_value=inputs)
            with sources, mock.patch.object(bark.steps, 'encode', encode):
                bark.build(root / 'game', pack, 'stub')
            info = json.loads((pack / 'pack.json').read_text(encoding='utf-8'))
            self.assertEqual(info['priority'], 189)
            materials = pack / 'materials'
            keys = {f'{t.texture:016x}-{t.mesh:016x}' for t in bark.TREES}
            self.assertEqual({p.stem for p in materials.glob('*.mat')}, keys)
            for key in keys:
                settings = (materials / f'{key}.mat').read_text('utf-8')
                self.assertIn('keep_alpha=1', settings)
                for kind in ('albedo', 'normal', 'orm'):
                    data = materials / f'{key}_{kind}.dds'
                    self.assertEqual(data.read_bytes(), kind.encode())
            with self.assertRaises(ValueError):
                bark.build(root / 'game', pack, 'stub')
            with self.assertRaises(ValueError):
                bark.build(root, root / 'unexpected', 'stub')


if __name__ == '__main__':
    unittest.main()
