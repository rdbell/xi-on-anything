"""Rehearse Studio dispatch and shortlist checks without a live fleet."""

from concurrent import futures
import contextlib
import difflib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from studio import batch  # pylint: disable=wrong-import-position
from studio import command  # pylint: disable=wrong-import-position
from studio import integration  # pylint: disable=wrong-import-position
from studio import ledger  # pylint: disable=wrong-import-position
from studio import overlays  # pylint: disable=wrong-import-position
from studio import worker  # pylint: disable=wrong-import-position


class BatchTest(unittest.TestCase):
    """Work with a disposable ledger and real CLI packets."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / 'queue'
        self.db = ledger.connect(self.home)
        self.addCleanup(self.db.close)
        self.plan = self.root / 'plan.json'
        self.ref = self.root / 'views.tsv'
        self.ref.write_text('street', encoding='utf-8')
        self.jobs = [
            dict(id='sun', task='Check shadows', role='implementation',
                 constants=['world'], priority=99),
            dict(id='forest', task='Check moss', role='implementation',
                 constants=['world', 'chars']),
            dict(id='city', task='Check dusk', role='review')]
        self.write_plan()

    def write_plan(self, name='trial'):
        data = dict(id=name, reference=str(self.ref), jobs=self.jobs)
        self.plan.write_text(json.dumps(data), encoding='utf-8')

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            command.main(['--home', str(self.home), *args])
        return out.getvalue()

    def dispatch(self, *args):
        return json.loads(self.cli('dispatch', str(self.plan), *args))

    def start(self, packet):
        words = shlex.split(packet['task'])
        return self.cli(*words[words.index('start'):words.index('and')])

    def test_review_first_preview_and_retry(self):
        preview = self.dispatch('--preview')
        self.assertEqual([p['title'] for p in preview['packets']],
                         ['trial.city', 'trial.sun', 'trial.forest'])
        self.assertFalse(ledger.queue(self.db, 0))
        wave = self.dispatch('--limit', '1')
        packet, = wave['packets']
        self.assertEqual(packet['role'], 'review')
        self.assertEqual(packet['isolation'], 'shared')
        self.assertIn(str(self.ref), self.start(packet))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit):
            self.start(packet)
        self.assertEqual(len(self.dispatch()['packets']), 2)
        self.assertFalse(self.dispatch()['packets'])
        actions = [e['action'] for e in command.snapshot(self.db)['events']]
        self.assertEqual(actions, ['dispatch', 'dispatch', 'start', 'dispatch'])

    def test_concurrent_dispatch_and_constant_namespaces(self):
        def prepare(_):
            # pylint: disable-next=protected-access
            args = command._options().parse_args(
                ['--home', str(self.home), 'dispatch', str(self.plan)])
            with contextlib.closing(ledger.connect(self.home)) as db:
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    return batch.dispatch(db, args)['packets']

        with futures.ThreadPoolExecutor(2) as pool:
            waves = list(pool.map(prepare, range(2)))
        self.assertEqual(sorted(map(len, waves)), [0, 3])
        sun, forest = max(waves, key=len)[1:]
        self.assertEqual(sun['isolation'], 'worktree')
        self.assertIn('metal/world/constant/', self.start(sun))
        self.assertIn('metal/chars/constant/', self.start(forest))
        self.write_plan('second')
        self.dispatch()
        scopes = [s for t in ledger.queue(self.db, 0)
                  for s in t['scope'].split(',') if s.startswith('metal/')]
        self.assertEqual(len(set(scopes)), 6)

    def test_scopes_through_review_and_dependency(self):
        self.jobs[0]['scope'] = 'metal/world/site/canopy'
        self.jobs[1]['scope'] = 'Metal/world/site/canopy/surface'
        self.jobs.append(dict(id='walk', role='test', task='Walk', needs='sun'))
        self.write_plan()
        wave = self.dispatch()
        key = 'trial.sun'
        self.assertEqual(wave['waiting'],
                         {'trial.forest': key, 'trial.walk': key})
        self.start(wave['packets'][1])
        self.cli('submit', key, key, 'Matched')
        self.assertFalse(self.dispatch()['packets'])
        with self.assertRaises(ValueError):
            ledger.act(self.db, 'claim', key, key, review=True)
        self.cli('claim', 'third', key, '--review')
        self.cli('approve', 'third', key, 'Controls passed')
        self.assertEqual(len(self.dispatch()['packets']), 2)

    def test_expiry_and_stale_ticket(self):
        with mock.patch.object(ledger.time, 'time', return_value=1):
            first = self.dispatch('--limit', '1', '--minutes', '1')
        wave = self.dispatch()
        self.assertEqual(wave['waiting']['trial.city'], 'expired lease')
        retry, = self.dispatch('--retry-expired')['packets']
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit):
            self.start(first['packets'][0])
        self.assertIn('rejection criteria', self.start(retry))

    def test_invalid_plan_rolls_back(self):
        self.jobs[1]['constants'] = ['unknown']
        self.write_plan()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit):
            self.dispatch()
        self.assertFalse(ledger.queue(self.db, 0))
        self.ref.unlink()
        self.jobs[1]['constants'] = []
        self.write_plan()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit):
            self.dispatch()
        self.assertFalse(ledger.queue(self.db, 0))

    def test_prototype_defers_pack_motion(self):
        self.jobs[0].update(stage='prototype', pack='pack')
        self.jobs[1].update(pack='pack')
        self.write_plan()
        with mock.patch.object(worker, 'check_tools'):
            _, sun, forest = self.dispatch('--prepare')['packets']
        brief = self.start(sun)
        self.assertIn(str(ledger.ROOT / 'REMASTER_SPRINT.md'), brief)
        self.assertIn('three matched full frames', brief)
        self.assertIn('source_cutout', brief)
        self.assertNotIn('motion_review.py', brief)
        self.assertIn('motion_review.py', self.start(forest))

    def test_invalid_stage_reserves_nothing(self):
        self.jobs[0].update(stage='skip')
        self.write_plan()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit):
            self.dispatch()
        self.assertFalse(ledger.queue(self.db, 0))

    def test_multiple_output_packs(self):
        self.jobs[0]['pack'] = ['river', 'basin']
        self.write_plan()
        _, sun, _ = self.dispatch()['packets']
        brief = self.start(sun)
        folder = ledger.ROOT / 'build/trial/sun'
        expected = [folder / 'river', folder / 'basin']
        for path in expected:
            self.assertIn(f'Save pack at {path}.', brief)
        with mock.patch.object(overlays, 'materials', return_value={}) as scan:
            self.cli('integrate', 'trial', 'sun')
            scan.assert_called_once_with([], expected)

    def test_invalid_output_packs(self):
        for paths in [[], ['one', '../other'], ['one', './one'], [None]]:
            self.jobs[0]['pack'] = paths
            self.write_plan()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                    SystemExit):
                self.dispatch()
            self.assertFalse(ledger.queue(self.db, 0))

    def test_frozen_plan(self):
        self.dispatch('--limit', '1')
        self.jobs[1]['task'] = 'Change'
        self.write_plan()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit):
            self.dispatch()
        self.assertEqual(len(command.snapshot(self.db)['events']), 1)

    def test_tool_check_before_reservations(self):
        with mock.patch.object(worker, 'check_tools',
                               side_effect=ValueError('Missing tools')):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(
                    SystemExit):
                self.dispatch('--prepare')
        self.assertFalse(ledger.queue(self.db, 0))
        with mock.patch.object(worker, 'check_tools'):
            packets = self.dispatch('--prepare')['packets']
        self.assertNotIn('worker.py', self.start(packets[0]))
        brief = self.start(packets[1])
        self.assertIn(sys.executable, brief)
        self.assertIn('worker.py', brief)
        self.assertIn('stages the baseline once', brief)


class IntegrationTest(unittest.TestCase):
    """Apply synthetic changes to the committed source in a private index."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = {}
        integration.freeze(self.plan)

    def patch(self, name, slot, host=True):
        path = 'runtime/portable/gfx/gfx_metal.m'
        text = subprocess.check_output(['git', 'show', 'HEAD:' + path],
                                       cwd=ledger.ROOT, text=True)
        marker = 'static const char WORLD_MSL[] =\n'
        shader = f'"constant bool k_test [[function_constant({slot})]];\\n"\n'
        trial = text.replace(marker, marker + shader)
        if host:
            setter = f'[fc setConstantValue:&flag type:T atIndex:{slot}];\n'
            trial = trial.replace('[fc setConstantValue:&canopy ',
                                  setter + '[fc setConstantValue:&canopy ', 1)
        diff = difflib.unified_diff(text.splitlines(True),
                                    trial.splitlines(True),
                                    'a/' + path, 'b/' + path)
        target = self.root / name
        target.write_text(''.join(diff), encoding='utf-8')
        return target

    def test_shader_and_patch_conflicts(self):
        slot = 'metal/world/constant/101'
        sun = ('sun', self.patch('sun', 101), slot)
        moss = ('moss', self.patch('moss', 102), 'metal/world/constant/102')
        self.assertIn('sun', integration.patches(self.plan, [sun]))
        with self.assertRaisesRegex(ValueError, 'moss after sun'):
            integration.patches(self.plan, [sun, moss])
        with self.assertRaisesRegex(ValueError, 'Unreserved'):
            integration.patches(self.plan, [('bad', sun[1], moss[2])])
        with self.assertRaisesRegex(ValueError, 'host setter'):
            integration.patches(self.plan, [
                ('bad', self.patch('bad', 101, False), slot)])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            integration.patches(self.plan, [('bad', self.patch('zero', 0), '')])

    def test_baseline_drift(self):
        path = self.patch('base', 101)
        plan = dict(patch=path)
        integration.freeze(plan)
        self.assertIn('metal/world/constant/101', integration.occupied(plan))
        path.write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Baseline patch changed'):
            integration.occupied(plan)

    def test_material_fallback(self):
        left, right = self.root / 'left', self.root / 'right'
        left.mkdir()
        right.mkdir()
        key = 'a' * 16
        (left / (key + '.mat')).write_bytes(b'default')
        exact = right / (key + '-' + 'b' * 16 + '.mat')
        exact.write_bytes(b'exact')
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            overlays.materials([], [left, right])
        with self.assertRaisesRegex(ValueError, 'hidden'):
            overlays.materials([left], [right])
        exact.write_bytes(b'default')
        self.assertEqual(overlays.materials([], [left, right])['keys'], 2)

    def test_water_only_packs(self):
        left, right = self.root / 'left', self.root / 'right'
        header = struct.pack('<4sIII', b'XWTR', 1, 241, 1)
        record = struct.pack('<QIIff4sI', 1, 0, 3, 0, 5, b'wt01', 0)
        for root in (left, right):
            folder = root / 'ponds/241'
            folder.mkdir(parents=True)
            (root / 'pack.json').write_text('{"zones_dir":"ponds"}')
            (folder / 'water.bin').write_bytes(header + record + bytes(48))
        check = overlays.materials([], [left, right])
        self.assertEqual(check['checked_slots'], 1)
        with self.assertRaisesRegex(ValueError, 'hidden'):
            overlays.materials([left], [right])
        water = right / 'ponds/241/water.bin'
        water.write_bytes(header + record + bytes(44) + struct.pack('<f', 1))
        with self.assertRaisesRegex(ValueError, 'Conflicting water'):
            overlays.materials([], [left, right])
        water.write_bytes(header + record + bytes(44) + struct.pack('<f', 2))
        with self.assertRaisesRegex(ValueError, 'Invalid water vertex'):
            overlays.materials([], [right])
        water.write_bytes(header + record + bytes(49))
        with self.assertRaisesRegex(ValueError, 'Invalid water vertices'):
            overlays.materials([], [right])

    def test_cutout_rejects_defaults_and_inherited_maps(self):
        base, trial = self.root / 'base', self.root / 'trial'
        base.mkdir()
        trial.mkdir()
        key = 'a' * 16
        pair = key + '-' + 'b' * 16
        settings = trial / (key + '.mat')
        settings.write_text('source_cutout=1\n')
        with self.assertRaisesRegex(ValueError, 'exact mesh'):
            overlays.materials([], [trial])
        settings.rename(trial / (pair + '.mat'))
        (trial / (pair + '_normal.dds')).touch()
        self.assertEqual(overlays.materials([base], [trial])['keys'], 1)
        (base / (key + '_orm.png')).touch()
        with self.assertRaisesRegex(ValueError, 'one exact map'):
            overlays.materials([base], [trial])

    @unittest.skipUnless(importlib.util.find_spec('numpy') and
                         importlib.util.find_spec('PIL'), 'Studio dependencies')
    def test_mesh_payloads(self):
        def write(name, color, normal=1):
            folder = self.root / name
            folder.mkdir()
            header = struct.pack('<8sIIQQI', b'XIGEO001', 1, 1, 2, 3, 1)
            data = b''.join(struct.pack('<6fI2f', x, y, 0, 0, 0, normal,
                                        color, x, y)
                            for x, y in ((0, 0), (1, 0), (0, 1)))
            (folder / '1.xigeo').write_bytes(header + data)
            return folder

        base = write('base', 0)
        left = write('left', 1)
        self.assertEqual(overlays.meshes(base, [left])['changed'], 1)
        with self.assertRaisesRegex(ValueError, 'Conflict'):
            overlays.meshes(base, [left, write('right', 2)])
        with self.assertRaisesRegex(ValueError, 'Invalid vertex'):
            overlays.meshes(base, [write('bad', 0, 0)])


if __name__ == '__main__':
    unittest.main()
