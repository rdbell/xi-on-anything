"""Build the local Remaster Command Center and coordinate Studio reviews."""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import batch  # pylint: disable=wrong-import-position
from studio import evidence  # pylint: disable=wrong-import-position
from studio import ledger  # pylint: disable=wrong-import-position


def _rows(db, query):
    return [dict(row) for row in db.execute(query)]


def _file(path):
    return path.resolve().as_uri() if path.is_file() else None


def _gallery(db, work):
    issues = {}
    views = []
    resolved = {r['issue']: r['note'] for r in db.execute(
        'SELECT * FROM resolutions')}
    for run in db.execute('SELECT * FROM runs ORDER BY rowid'):
        key = run['experiment']
        for view in json.loads(run['evidence']):
            view['key'] = key
            view['source'] = _file(Path(run['path']))
            for name in ('before', 'after'):
                view[name] = _file(Path(view[name]))
            if work[key]['status'] != 'rejected':
                for alert in view['alerts']:
                    target = (view.get('mesh'), view.get('texture'))
                    group = (view['zone'], target if any(target) else
                             view['name'], alert)
                    issues.setdefault(group, []).append(len(views))
            views.append(view)
    inbox = []
    for group, ids in issues.items():
        # A subsequent observation reopens a resolved regression.
        token = [group, [(views[i]['key'], views[i]['after']) for i in ids]]
        key = hashlib.sha256(json.dumps(token).encode()).hexdigest()[:12]
        inbox.append(dict(id=key, alert=group[-1], ids=ids,
                          resolution=resolved.get(key)))
    return views, inbox


def snapshot(db):
    """Summarize current evidence without claiming visual approval."""
    now = int(time.time())
    work = {}
    for row in _rows(db, 'SELECT * FROM experiments ORDER BY rowid'):
        if row['report']:
            row['report'] = _file(ledger.ROOT / 'build' / row['report'])
        work[row['key']] = row
    for key, field in db.execute('SELECT * FROM disciplines'):
        work[key].setdefault('fields', []).append(field)
    views, inbox = _gallery(db, work)
    versions = {}
    recipes = _rows(db, """
        SELECT r.*,a.model,a.placements,z.digest AS current
        FROM recipes r LEFT JOIN assets a USING(zone,mesh,texture)
        LEFT JOIN zones z USING(zone) ORDER BY r.rowid DESC
    """)
    for row in recipes:
        name = row['recipe']
        if name not in versions:
            versions[name] = ledger.version(name)
        row['state'] = 'current' if row['version'] else 'unversioned'
        if ((row['digest'] and row['digest'] != row['current']) or
                (row['version'] and row['version'] != versions[name])):
            row['state'] = 'regenerate'
        row['path'] = _file(Path(row['path']))
    return dict(stamp=now, work=work, views=views, issues=inbox,
                recipes=recipes, tasks=ledger.queue(db, now),
                events=_rows(db, 'SELECT * FROM events ORDER BY id DESC'),
                decisions=_rows(db, 'SELECT * FROM decisions ORDER BY id DESC'),
                skipped=_rows(db, 'SELECT * FROM exceptions'),
                zones=_rows(db, 'SELECT * FROM zones ORDER BY zone'))


def _write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w',
                                     encoding='utf-8') as temp:
        temp.write(data)
    os.replace(temp.name, path)


def _assets(db, home):
    rows = db.execute("""
        SELECT mesh,texture,min(model),material,decision,sum(placements),
               group_concat(zone)
        FROM assets GROUP BY mesh,texture
        ORDER BY sum(placements) DESC,mesh,texture
    """)
    data = json.dumps([tuple(r) for r in rows], separators=(',', ':'))
    _write(home / 'assets.js', 'const assets=' + data + ';\n')


def publish(db, home, rebuild=False):
    """Serialize publishers so an older snapshot cannot replace a newer one."""
    db.execute('BEGIN IMMEDIATE')
    with db:
        if rebuild or not (home / 'assets.js').is_file():
            _assets(db, home)
        data = snapshot(db)
        template = (ledger.HERE / 'command.html').read_text(encoding='utf-8')
        text = json.dumps(data, ensure_ascii=False, allow_nan=False)
        _write(home / 'index.html',
               template.replace('/*DATA*/', text.replace('<', '\\u003c')))
    return data


def completed(folder):
    """Register finished Studio runs only in an initialized workspace."""
    folder = folder.resolve()
    if (not (ledger.HOME / 'progress.db').is_file() or
            not folder.is_relative_to(ledger.ROOT / 'build')):
        return
    try:
        with contextlib.closing(ledger.connect(ledger.HOME)) as db:
            db.execute('BEGIN IMMEDIATE')
            with db:
                key = os.getenv('XIOA_REMASTER_EXPERIMENT')
                evidence.study(db, folder, key)
            publish(db, ledger.HOME)
    except (sqlite3.Error, ValueError, OSError, KeyError, TypeError,
            IndexError, AttributeError) as exc:
        print(f'Command Center import failed for {folder} ({exc})',
              file=sys.stderr)


def _options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, default=ledger.HOME)
    commands = parser.add_subparsers(dest='action', required=True)
    sync = commands.add_parser('sync')
    sync.add_argument('--catalog', type=Path,
                      default=ledger.ROOT / 'build/atlas/catalog.db')
    sync.add_argument('--names', type=Path, help='Local Windower zones.lua')
    commands.add_parser('status')
    dispatch = commands.add_parser('dispatch', help='Prepare a wave of tasks')
    dispatch.add_argument('plan', type=Path)
    dispatch.add_argument('--minutes', type=int, default=60)
    dispatch.add_argument('--limit', type=int, default=sys.maxsize)
    dispatch.add_argument('--preview', action='store_true')
    dispatch.add_argument('--prepare', action='store_true',
                          help='Check Studio tools and include worker setup')
    dispatch.add_argument('--retry-expired', action='store_true')
    start = commands.add_parser('start', help='Acknowledge a dispatch')
    start.add_argument('key')
    start.add_argument('ticket', type=int)
    start.add_argument('--minutes', type=int, default=60)
    check = commands.add_parser('integrate', help='Check a local shortlist')
    check.add_argument('batch')
    check.add_argument('jobs', nargs='+')
    commands.add_parser('backup').add_argument('out', type=Path)
    study = commands.add_parser('import')
    study.add_argument('folder', type=Path)
    study.add_argument('--experiment')
    commands.add_parser('recipes').add_argument('report', type=Path)
    add = commands.add_parser('add')
    add.add_argument('key')
    add.add_argument('title')
    add.add_argument('--scope', required=True)
    add.add_argument('--criteria', required=True)
    add.add_argument('--priority', type=int, default=50)
    add.add_argument('--needs')
    new = commands.add_parser('record')
    new.add_argument('key')
    new.add_argument('title')
    new.add_argument('--hypothesis', required=True)
    new.add_argument('--method', required=True)
    new.add_argument('--report', type=Path)
    new.add_argument('--field', action='append', default=[],
                     choices=['lighting', 'vegetation', 'geometry', 'textures'])
    for action in ('claim', 'renew', 'release', 'submit', 'approve', 'return',
                   'decide', 'resolve'):
        sub = commands.add_parser(action)
        sub.add_argument('actor')
        sub.add_argument('key', nargs='?' if action == 'claim' else None)
        if action == 'claim':
            sub.add_argument('--review', action='store_true')
        if action in ('claim', 'renew'):
            sub.add_argument('--minutes', type=int, default=30)
        if action == 'decide':
            sub.add_argument('status', choices=['review', 'implemented',
                                                'accepted', 'rejected'])
        if action not in ('claim', 'renew', 'release'):
            sub.add_argument('note')
    return parser


def _update(db, args):
    action = args.action
    if action == 'sync':
        ledger.seed(db)
        evidence.catalog(db, args.catalog, args.names)
        evidence.backfill(db, ledger.ROOT / 'build')
    elif action == 'import':
        evidence.study(db, args.folder.resolve(), args.experiment)
    elif action == 'recipes':
        evidence.recipes(db, args.report)
    elif action == 'add':
        ledger.add(db, args.key, args.title, args.priority, args.scope,
                   args.criteria, args.needs)
    elif action == 'record':
        report = str(args.report.resolve(strict=True)) if args.report else ''
        ledger.record(db, args.key, args.title, args.hypothesis, args.method,
                      report)
        if not db.execute('SELECT changes()').fetchone()[0]:
            raise ValueError('Experiment already exists')
        db.executemany('INSERT INTO disciplines VALUES(?,?)',
                       [(args.key, field) for field in set(args.field)])
    elif action == 'decide':
        ledger.decide(db, args.key, args.actor, args.status, args.note)
    elif action == 'resolve':
        if not args.note.strip() or not any(
                i['id'] == args.key and not i['resolution']
                for i in snapshot(db)['issues']):
            raise ValueError('Supply an open issue ID and resolution')
        db.execute('INSERT INTO resolutions VALUES(?,?,?,?)',
                   (args.key, args.actor, int(time.time()), args.note))
    elif action != 'status':
        return ledger.act(
            db, action, args.actor, args.key, getattr(args, 'note', ''),
            getattr(args, 'minutes', 30), getattr(args, 'review', False))
    return None


def main(argv=None):
    parser = _options()
    args = parser.parse_args(argv)
    home = args.home.resolve()
    try:
        with contextlib.closing(ledger.connect(home)) as db:
            if args.action == 'integrate':
                print(json.dumps(batch.integrate(db, args), indent=2))
                return
            if args.action == 'backup':
                args.out.touch(exist_ok=False)
                with contextlib.closing(sqlite3.connect(args.out)) as backup:
                    db.backup(backup)
                return
            db.execute('BEGIN IMMEDIATE')
            if args.action == 'start':
                with db:
                    brief = batch.start(db, args)
                print(brief)
                return
            if args.action == 'dispatch':
                with db:
                    packets = batch.dispatch(db, args)
                print(json.dumps(packets, indent=2))
                if not args.preview:
                    publish(db, home)
                return
            with db:
                key = _update(db, args)
            data = publish(db, home, args.action == 'sync')
    except (OSError, ValueError, KeyError, TypeError, ImportError,
            sqlite3.Error) as exc:
        parser.error(str(exc))
    if key:
        print(json.dumps(next(t for t in data['tasks'] if t['id'] == key)))
    else:
        print(len(data['zones']), 'zones,', len(data['views']), 'comparisons')
        for task in data['tasks']:
            print(task['id'], task['state'], task['owner'] or '-',
                  task['blocked'] or '-', task['title'])
        for issue in data['issues']:
            if not issue['resolution']:
                view = data['views'][issue['ids'][0]]
                print(issue['id'], issue['alert'], view['name'])
    print(home / 'index.html')


if __name__ == '__main__':
    main()
