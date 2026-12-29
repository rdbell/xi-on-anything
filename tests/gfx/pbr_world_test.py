"""Exercise the world builder without a game installation or weights."""

import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from pbr import world_index as index  # pylint: disable=wrong-import-position
from pbr import world_replay  # pylint: disable=wrong-import-position


def archive(name, base):
    """One raw 32-bit model texture in a padded resource chunk."""
    chunk = bytearray(80 + 32 * 32 * 4)
    struct.pack_into('<I', chunk, 4, (len(chunk) // 16 << 7) | 0x20)
    struct.pack_into('<8s8s', chunk, 17, b'model', name)
    struct.pack_into('<II2xH', chunk, 37, 32, 32, 32)
    for i in range(32 * 32):
        v = base + (i % 32)
        struct.pack_into('4B', chunk, 73 + i * 4, v, v, v, 255)
    return chunk


class WorldTest(unittest.TestCase):
    """Check real native output, selection rules and cache recovery."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.game = self.root / 'game'
        rom = self.game / 'ROM' / '0'
        rom.mkdir(parents=True)
        (self.game / 'VTABLE.DAT').write_bytes(bytes(101) + b'\1\1')
        (self.game / 'FTABLE.DAT').write_bytes(bytes(202) +
                                               struct.pack('<HH', 1, 2))
        for zone in (1, 2):
            (rom / f'{zone}.DAT').write_bytes(
                archive(b'wall', 85) + archive(b'sign', 105))

    def build(self, name, *options, success=True):
        """Run the same command as a local pack build."""
        path = self.root / name
        result = subprocess.run(
            [sys.executable, ROOT / 'tools' / 'pbr_world.py', '--game',
             self.game, '--zones', '1-3', '--out', path, *options],
            check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return path

    def test_resume(self):
        first = self.build('one')
        summary = json.loads((first / 'summary.json').read_text())
        self.assertEqual(summary['empty'], [3])
        self.assertEqual(summary['unique'], 2)
        self.assertEqual(summary['uses'], 2)
        self.assertEqual(summary['included'], 1)
        self.assertEqual(summary['decisions']['protected'], 1)
        self.assertTrue((first / 'index.html').exists())
        self.assertEqual(len(list((first / 'previews').glob('*.jpg'))), 2)
        self.build('one', success=False)
        second = self.build('two', '--no-gallery')
        self.assertEqual(json.loads((second / 'summary.json').read_text())
                         ['reused'], 1)
        cache = self.root / '.pbr-cache'
        next(cache.glob('*/*_normal.dds')).write_bytes(b'bad')
        third = self.build('three')
        self.assertEqual(json.loads((third / 'summary.json').read_text())
                         ['reused'], 0)
        for path in (first / 'materials').iterdir():
            other = third / 'materials' / path.name
            self.assertEqual(path.read_bytes(), other.read_bytes())

    def test_art_and_hold(self):
        scan = self.build('scan', '--scan-only')
        self.assertFalse((scan / 'pack.json').exists())
        with (scan / 'inventory.csv').open() as stream:
            key = next(row['hash'] for row in csv.DictReader(stream)
                       if row['name'] == 'wall')
        art = self.root / (key + '.png')
        Image.new('RGB', (128, 128), 'white').save(art)
        out = self.build('flag', '--art-dir', self.root)
        self.assertFalse((out / 'pack.json').exists())
        self.assertIn('palette', (out / 'checks.csv').read_text())
        Image.new('RGB', (30, 30)).save(art)
        self.build('broken', '--art-dir', self.root, success=False)
        self.assertFalse((self.root / 'broken').exists())
        custom = self.root / 'local.csv'
        custom.write_text(f'hash,finish,color,protect\n{key},hold,,\n')
        empty = self.build('held', '--recipes', custom)
        self.assertFalse((empty / 'pack.json').exists())

    def test_bounds(self):
        self.assertEqual(index.zone_ids('299,256,1-2,1'), [1, 2, 256, 299])
        for spec in ('0', '1-300', '2-1', ''):
            with self.assertRaises(ValueError):
                index.zone_ids(spec)
        self.build('game/output', success=False)
        self.assertFalse((self.game / 'output').exists())

    def test_foliage(self):
        sheet = archive(b'leaves', 85)
        for i in range(0, 32 * 32, 2):
            struct.pack_into('<I', sheet, 73 + i * 4, 0)
        with (self.game / 'ROM/0/1.DAT').open('ab') as stream:
            stream.write(sheet)
        scan = self.build('scan', '--scan-only')
        with (scan / 'inventory.csv').open() as stream:
            rows = {r['name']: r for r in csv.DictReader(stream)}
        leaf = rows['leaves']
        self.assertEqual(leaf['alpha'], 'cutout')
        self.assertEqual(leaf['finish'], '')
        custom = self.root / 'leaves.csv'
        custom.write_text('hash,finish,color,protect\n' + ''.join(
            f"{rows[k]['hash']},foliage,source,\n" for k in ('leaves', 'wall')))
        out = self.build('leaf', '--foliage-only', '--recipes', custom)
        with (out / 'checks.csv').open() as stream:
            checks = list(csv.DictReader(stream))
        self.assertEqual([r['hash'] for r in checks], [leaf['hash']])
        self.assertEqual(checks[0]['width'], '128')
        self.assertEqual(checks[0]['flags'], '')
        params = out / 'materials' / (leaf['hash'] + '.mat')
        self.assertIn('foliage=1', params.read_text())
        self.assertIn('keep_alpha=1', params.read_text())

    def test_masked_mortar(self):
        sheet = archive(b'kabe', 120)
        for i in range(32 * 16):
            sheet[73 + i * 4 + 3] = 0
        with (self.game / 'ROM/0/1.DAT').open('ab') as stream:
            stream.write(sheet)
        scan = self.build('scan', '--scan-only')
        with (scan / 'inventory.csv').open() as stream:
            row = next(r for r in csv.DictReader(stream) if r['name'] == 'kabe')
        key = row['hash']
        self.assertEqual(row['finish'], '')
        custom = self.root / 'wall.csv'
        custom.write_text('hash,finish,color,protect\n'
                          f'{key},masked-mortar,source,\n')
        args = ('--recipes', custom, '--no-gallery')
        before = self.build('before', *args)
        after = self.build('after', *args, '--reconstruct-stone')
        name = 'materials/' + key
        params = (after / (name + '.mat')).read_text()
        self.assertIn('keep_alpha=1', params)
        self.assertIn('pom_scale=0.000', params)
        self.assertNotEqual((before / (name + '_orm.dds')).read_bytes(),
                            (after / (name + '_orm.dds')).read_bytes())
        with Image.open(after / (name + '_albedo.dds')) as image:
            mask = image.getchannel('A')
            self.assertLessEqual(mask.crop((0, 0, 256, 128)).getextrema()[1], 1)
            self.assertGreaterEqual(mask.crop((0, 128, 256, 256))
                                    .getextrema()[0], 254)

    def test_comparison(self):
        folders = [self.root / name for name in ('before', 'after')]
        for folder in folders:
            folder.mkdir()
            Image.new('RGB', (16, 16)).save(folder / 'view.png')
            index.write_csv(folder / 'brief.csv', [
                dict(view='test', path='view.png', cam=json.dumps([0] * 9),
                     hour=12, spread=0)])
        world_replay.compare(folders, self.root / 'pairs')
        index.write_csv(folders[0] / 'brief.csv', [
            dict(view='test', path='view.png', cam=json.dumps([1] * 9),
                 hour=12, spread=0)])
        with self.assertRaises(ValueError):
            world_replay.compare(folders, self.root / 'bad')


if __name__ == '__main__':
    unittest.main()
