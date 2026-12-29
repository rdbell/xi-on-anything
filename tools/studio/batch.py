"""Prepare one wave of independent Studio tasks and reserve shared resources."""

import json
from pathlib import Path
import re
import shlex
import sys
import time

from studio import integration
from studio import ledger

_ROLES = ('review', 'implementation', 'research', 'test')
_FIELDS = {'id', 'brief', 'reference', 'patch', 'packs', 'geometry', 'jobs'}
_JOB = {'id', 'role', 'task', 'scope', 'needs', 'priority', 'constants',
        'patch', 'pack', 'geometry', 'stage'}
_STAGES = {
    'prototype': 'Compare three matched full frames at play distance. '
                 'Defer motion and timings until shortlisting.',
    'candidate': 'Check contrasting light, movement and controls. '
                 'Request independent visual review.',
    'integration': 'Check the combined build, cross-zone controls, '
                   'client replay, motion, performance and approval.',
}


def _name(value):
    if not isinstance(value, str) or not re.fullmatch('[a-z0-9][a-z0-9_-]*',
                                                       value):
        raise ValueError(f'Invalid batch or job name {value}')
    return value


def _outputs(job, kind):
    if kind not in job:
        return []
    value = job[kind]
    paths = value if kind == 'pack' and isinstance(value, list) else [value]
    if not paths or not all(isinstance(p, str) for p in paths):
        raise ValueError(f'Expected output paths for {kind}')
    result = [Path(p) for p in paths]
    if len(set(result)) != len(paths):
        raise ValueError(f'Duplicate output paths for {kind}')
    for path in result:
        if path.is_absolute() or '..' in path.parts or not path.parts:
            raise ValueError(f'Use a relative output path for {kind}')
    return result


def _validate(plan):
    if not isinstance(plan, dict) or plan.keys() - _FIELDS:
        raise ValueError('Unknown batch fields')
    _name(plan['id'])
    if not isinstance(plan['jobs'], list) or not plan['jobs']:
        raise ValueError('Supply a list of jobs')
    if (not isinstance(plan.get('packs', []), list) or
            not all(isinstance(p, str) and p for p in plan.get('packs', []))):
        raise ValueError('Supply a list of baseline pack paths')
    for field in ('brief', 'reference', 'patch', 'geometry'):
        if field in plan and not (isinstance(plan[field], str) and plan[field]):
            raise ValueError(f'Expected text for {field}')
    seen = set()
    for job in plan['jobs']:
        if not isinstance(job, dict) or job.keys() - _JOB:
            raise ValueError(f'Unknown job fields in {job}')
        _name(job['id'])
        if job['id'] in seen or ('needs' in job and job['needs'] not in seen):
            raise ValueError('Use unique IDs and list dependencies first')
        seen.add(job['id'])
        if job['role'] not in _ROLES or not isinstance(job['task'], str):
            raise ValueError(f'Invalid role or task in {job}')
        if 'stage' in job and (not isinstance(job['stage'], str) or
                               job['stage'] not in _STAGES):
            raise ValueError('Use prototype, candidate or integration')
        if (not isinstance(job.get('priority', 50), int) or
                not -(2**63) <= job.get('priority', 50) < 2**63):
            raise ValueError('Use an integer priority')
        scope = job.get('scope', '')
        if not isinstance(scope, str) or '/constant/' in scope.casefold():
            raise ValueError('Request Metal constants through constants')
        if job['role'] == 'review':
            if (job.get('needs') or scope or not plan.get('reference') or
                    job.keys() & {'patch', 'pack', 'geometry', 'constants'}):
                raise ValueError('Reviewers need independent reference work')
            reference = ledger.ROOT / plan['reference']
            if not (reference.is_file() and reference.stat().st_size or
                    reference.is_dir() and any(reference.iterdir())):
                raise ValueError(f'Missing reference evidence at {reference}')
        for kind in ('patch', 'pack', 'geometry'):
            _outputs(job, kind)


def _order(job):
    return job['role'] != 'review', -job.get('priority', 50)


def _register(db, plan):
    name = plan['id']
    frozen = json.dumps(plan, sort_keys=True)
    row = db.execute('SELECT plan FROM batches WHERE id=?', (name,)).fetchone()
    if row:
        if row[0] != frozen:
            raise ValueError('Batch or baseline changed. Use a fresh batch ID')
        return
    used = integration.occupied(plan)
    for task in ledger.queue(db, int(time.time())):
        if task['state'] != 'done':
            used.update(task['scope'].casefold().split(','))
    db.execute('INSERT INTO batches VALUES(?,?)', (name, frozen))
    for job in plan['jobs']:
        key = name + '.' + job['id']
        scopes = [f"build/{name}/{job['id']}"]
        if job.get('scope'):
            scopes.append(job['scope'])
        constants = job.get('constants', [])
        if not isinstance(constants, list):
            raise ValueError('Supply a list of Metal programs')
        for program in constants:
            if program not in ('world', 'chars'):
                raise ValueError(f'Unknown Metal program {program}')
            prefix = f'metal/{program}/constant/'
            slot = next((prefix + str(i) for i in range(65536)
                         if prefix + str(i) not in used), None)
            if slot is None:
                raise ValueError(f'No free {program} constant')
            used.add(slot)
            scopes.append(slot)
        needs = name + '.' + _name(job['needs']) if job.get('needs') else None
        ledger.add(db, key, job['id'], job.get('priority', 50),
                   ','.join(scopes), job['task'], needs)
        db.execute('INSERT INTO assignments VALUES(?,?,?)',
                   (key, name, job['role']))


def _packet(db, key, role, args):
    ticket = db.execute('SELECT last_insert_rowid()').fetchone()[0]
    cli = shlex.join(['python3', str(ledger.HERE / 'command.py'), '--home',
                      str(args.home.resolve()), 'start', key, str(ticket),
                      '--minutes', str(args.minutes)])
    task = (f'Run {cli} and stop if that start command fails. '
            'Follow the returned brief and recover routine errors.')
    return dict(title=key, role=role, task=task,
                isolation='worktree' if role == 'implementation' else 'shared')


def start(db, args):
    """Issue the full brief once, to the worker holding the current ticket."""
    row = db.execute('SELECT t.*,b.plan FROM tasks t JOIN assignments a '
                     'ON t.id=a.task JOIN batches b ON b.id=a.batch '
                     'WHERE t.id=? AND ?=(SELECT max(id) FROM events '
                     'WHERE task=t.id)', (args.key, args.ticket)).fetchone()
    if not row:
        raise ValueError('Stale or unknown dispatch ticket')
    key = args.key
    ledger.act(db, 'start', key, key, minutes=args.minutes)
    plan = json.loads(row['plan'])
    job = next(j for j in plan['jobs'] if j['id'] == row['title'])
    folder = ledger.ROOT / 'build' / plan['id'] / job['id']
    lines = [f"Verify commit {plan['commit']}.",
             f'Read {ledger.ROOT}/REMASTER.md and '
             f'{ledger.ROOT}/REMASTER_SPRINT.md.',
             f'Write results to {folder}. Preserve existing evidence.',
             'Keep scratch files in your output. Leave shared inputs intact. '
             'No recursive shell cleanup. Load settings before creating '
             'temporary paths.',
             f"Reserved scopes: {row['scope']}.", job['task']]
    if 'stage' in job:
        lines.append(_STAGES[job['stage']])
    if job['role'] != 'implementation':
        lines.append('Keep the shared checkout read-only outside your output.')
    if plan.get('python'):
        python = plan['python']
        lines.append(f'Use {shlex.quote(python)} for Studio and tests.')
        if job['role'] == 'implementation':
            setup = [python, '-B', str(ledger.HERE / 'worker.py'),
                     plan['commit']]
            if plan.get('patch'):
                setup.extend(['--patch', str(ledger.ROOT / plan['patch']),
                              '--sha256', plan['sha256']])
            lines.append('Run this from the isolated checkout before edits. '
                         'It prepares lint and stages the baseline once. '
                         'Do not apply it again.\n' + shlex.join(setup))
        if 'pack' in job:
            lines.append('For cutouts see the shared source_cutout recipe '
                         f'in {ledger.HERE}/README.md.')
            if job.get('stage') != 'prototype':
                lines.append('Use motion_review.py with --check depth.')
    if 'patch' in job:
        lines.append('Save a binary Git diff against the shared baseline. '
                     'Include new files. Leave the baseline out of the diff.')
    if plan.get('brief'):
        lines.append(plan['brief'])
    if plan.get('patch'):
        patch = ledger.ROOT / plan['patch']
        lines.append(f"Baseline patch {patch} (SHA-256 {plan['sha256']}).")
    for path in plan.get('packs', []):
        lines.append(f'Baseline pack {ledger.ROOT / path}')
    if plan.get('geometry'):
        lines.append(f"Baseline geometry {ledger.ROOT / plan['geometry']}")
    if plan.get('reference'):
        lines.append(f"Reference evidence {ledger.ROOT / plan['reference']}")
    if job['role'] == 'review':
        lines.append('Inspect the references now. Record defects, controls '
                     'and rejection criteria before looking at trials. '
                     'Do not wait for other workers.')
    for kind in ('patch', 'pack', 'geometry'):
        for path in _outputs(job, kind):
            lines.append(f'Save {kind} at {folder / path}.')
    lines.append(f'Use the same CLI with renew {key} {key} before expiry '
                 f'and submit {key} {key} "evidence" when finished.')
    return '\n'.join(lines)


def dispatch(db, args):
    """Reserve eligible jobs under the caller's immediate transaction."""
    if args.limit < 1 or args.minutes < 1:
        raise ValueError('Use positive limits and leases')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    _validate(plan)
    if args.prepare:
        from studio import worker  # pylint: disable=import-outside-toplevel
        worker.check_tools()
        plan['python'] = sys.executable
    integration.freeze(plan)
    _register(db, plan)
    packets = []
    waiting = {}
    for job in sorted(plan['jobs'], key=_order):
        key = plan['id'] + '.' + job['id']
        row = next(t for t in ledger.queue(db, int(time.time()))
                   if t['id'] == key)
        if row['state'] != 'ready':
            continue
        reason = row['blocked']
        if row.get('expired') and not args.retry_expired:
            reason = 'expired lease'
        if reason or len(packets) >= args.limit:
            waiting[key] = reason or 'wave limit'
            continue
        ledger.act(db, 'dispatch', key, key, minutes=args.minutes)
        if args.preview:
            packets.append(dict(title=key, role=job['role'], scope=row['scope'],
                                criteria=job['task']))
        else:
            packets.append(_packet(db, key, job['role'], args))
    if args.preview:
        db.rollback()
    return dict(preview=args.preview, packets=packets, waiting=waiting)


def integrate(db, args):
    """Check a shortlist without submitting, approving or applying it."""
    row = db.execute('SELECT plan FROM batches WHERE id=?',
                     (args.batch,)).fetchone()
    if not row:
        raise ValueError(f'Unknown batch {args.batch}')
    plan = json.loads(row[0])
    jobs = {j['id']: j for j in plan['jobs']}
    if len(set(args.jobs)) != len(args.jobs):
        raise ValueError('Select each job once')
    patches, packs, geometry = [], [], []
    for name in args.jobs:
        job = jobs[name]
        key = args.batch + '.' + name
        folder = ledger.ROOT / 'build' / args.batch / name
        if not job.keys() & {'patch', 'pack', 'geometry'}:
            raise ValueError(f'No integration outputs for {name}')
        if 'patch' in job:
            scope = db.execute('SELECT scope FROM tasks WHERE id=?',
                               (key,)).fetchone()[0]
            patches.append((name, folder / job['patch'], scope))
        packs.extend(folder / path for path in _outputs(job, 'pack'))
        if 'geometry' in job:
            geometry.append(folder / job['geometry'])
    report = dict(batch=args.batch, commit=plan['commit'], jobs=args.jobs,
                  patches=integration.patches(plan, patches))
    if packs or geometry:
        from studio import overlays  # pylint: disable=import-outside-toplevel
        if packs:
            base = [ledger.ROOT / p for p in plan.get('packs', [])]
            report['materials'] = overlays.materials(base, packs)
        if geometry:
            folder = plan.get('geometry')
            base = ledger.ROOT / folder if folder else None
            report['geometry'] = overlays.meshes(base, geometry)
    return report
