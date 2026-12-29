"""Keep the remaster queue and review history in a local SQLite file."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = Path(os.getenv('XIOA_REMASTER_HOME', ROOT / '.remaster')).resolve()
_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks(
    id TEXT PRIMARY KEY, title TEXT NOT NULL, priority INTEGER NOT NULL,
    scope TEXT NOT NULL, criteria TEXT NOT NULL, needs TEXT REFERENCES tasks,
    state TEXT DEFAULT 'ready', owner TEXT, expires INTEGER, author TEXT,
    note TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY, task TEXT REFERENCES tasks, stamp INTEGER,
    actor TEXT, action TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS batches(
    id TEXT PRIMARY KEY, plan TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assignments(
    task TEXT PRIMARY KEY REFERENCES tasks, batch TEXT REFERENCES batches,
    role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS experiments(
    key TEXT PRIMARY KEY, title TEXT, hypothesis TEXT, method TEXT,
    status TEXT, reason TEXT, report TEXT);
CREATE TABLE IF NOT EXISTS disciplines(
    experiment TEXT REFERENCES experiments, field TEXT,
    PRIMARY KEY(experiment, field));
CREATE TABLE IF NOT EXISTS decisions(
    id INTEGER PRIMARY KEY, experiment TEXT REFERENCES experiments,
    stamp INTEGER, actor TEXT, status TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS runs(
    path TEXT PRIMARY KEY, experiment TEXT REFERENCES experiments,
    digest TEXT, evidence TEXT);
CREATE TABLE IF NOT EXISTS zones(
    zone INTEGER PRIMARY KEY, name TEXT, expansion TEXT, status TEXT,
    digest TEXT, textures INTEGER, included INTEGER, draws INTEGER);
CREATE TABLE IF NOT EXISTS assets(
    zone INTEGER, mesh TEXT, texture TEXT, model TEXT, material TEXT,
    decision TEXT, placements INTEGER,
    PRIMARY KEY(zone,mesh,texture)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS recipes(
    path TEXT, zone INTEGER, mesh TEXT, texture TEXT, recipe TEXT,
    version TEXT, match TEXT, digest TEXT, confidence REAL,
    PRIMARY KEY(path,zone,mesh,texture));
CREATE TABLE IF NOT EXISTS exceptions(
    path TEXT, zone INTEGER, model TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS resolutions(
    issue TEXT PRIMARY KEY, actor TEXT, stamp INTEGER, note TEXT);
"""


def connect(home):
    if not (home / 'progress.db').exists() and any(
            (home / file).exists() for file in ('assets.js', 'index.html')):
        raise ValueError('Choose a dedicated Command Center directory')
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / 'progress.db', timeout=45, uri=True)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys = ON')
    db.executescript(_SCHEMA)
    return db


def version(recipe):
    """Hash the generator and shared geometry dependencies for new trials."""
    paths = [HERE / 'expand.py', HERE.parent / 'pbr/pbr_zone_export.py']
    paths.extend(sorted((HERE.parent / 'pbr').glob('geometry*.py')))
    if recipe == 'props':
        paths.append(HERE / 'props.py')
    digest = hashlib.sha256(recipe.encode())
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def add(db, key, title, priority, scope, criteria, needs=None):
    """Only depend on existing tasks, keeping the graph acyclic."""
    paths = set()
    for name in scope.split(','):
        path = Path(name.strip())
        if path.is_absolute() or '..' in path.parts or not path.parts:
            raise ValueError('Use repository paths or named resources')
        paths.add(path.as_posix())
    if not all(s.strip() for s in (key, title, criteria)):
        raise ValueError('Supply a key, title and acceptance criteria')
    db.execute('INSERT INTO tasks(id,title,priority,scope,criteria,needs) '
               'VALUES (?,?,?,?,?,?)',
               (key, title, priority, ','.join(sorted(paths)), criteria, needs))


def _overlap(left, right):
    return any(x == y or x.startswith(y + '/') or y.startswith(x + '/')
               for x in left.casefold().split(',')
               for y in right.casefold().split(','))


def queue(db, now):
    """A submitted change keeps its files reserved during review."""
    rows = [dict(r) for r in db.execute(
        'SELECT t.*,a.batch,a.role FROM tasks t LEFT JOIN assignments a '
        'ON a.task=t.id ORDER BY priority DESC,t.id')]
    done = {r['id'] for r in rows if r['state'] == 'done'}
    for row in rows:
        if row['owner'] and row['expires'] <= now:
            row['expired'] = row['owner']
            row['owner'] = None
            if row['state'] == 'active':
                row['state'] = 'ready'
        row['blocked'] = ''
    for row in rows:
        if row['state'] != 'ready':
            continue
        if row['needs'] and row['needs'] not in done:
            row['blocked'] = row['needs']
        for other in rows:
            if other['state'] in ('active', 'review') and _overlap(
                    row['scope'], other['scope']):
                row['blocked'] = other['id']
                break
    return rows


def act(db, action, actor, key=None, note='', minutes=30, review=False):
    """Call inside BEGIN IMMEDIATE so another claimant cannot race us."""
    now = int(time.time())
    if not actor.strip() or minutes < 1:
        raise ValueError('Supply an owner and a positive lease')
    rows = queue(db, now)
    claiming = action in ('claim', 'dispatch')
    if claiming:
        state = 'review' if review else 'ready'
        rows = [r for r in rows if r['state'] == state and not r['owner']
                and (review or bool(r['batch']) == (action == 'dispatch'))
                and not r['blocked'] and (not review or r['author'] != actor)]
    row = next((r for r in rows if key is None or r['id'] == key), None)
    if not row or (not claiming and row['owner'] != actor):
        raise ValueError('No eligible task or lease for this owner')
    key = row['id']
    state, author = row['state'], row['author']
    owner, expires = None, None
    if row['batch'] and state == 'active' and action != 'release':
        last = db.execute('SELECT action FROM events WHERE task=? '
                          'ORDER BY id DESC LIMIT 1', (key,)).fetchone()
        if (last[0] == 'dispatch') != (action == 'start'):
            raise ValueError('Acknowledge a dispatch exactly once')
    elif action == 'start':
        raise ValueError('Expected a dispatched task')
    if action in ('claim', 'dispatch', 'start', 'renew'):
        owner, expires = actor, now + minutes * 60
        if state == 'ready':
            state = 'active'
    elif action == 'release':
        if state == 'active':
            state = 'ready'
    elif not note.strip():
        raise ValueError('Include evidence or a review decision')
    elif action == 'submit' and state == 'active':
        state, author = 'review', actor
    elif action in ('approve', 'return') and state == 'review':
        state = 'done' if action == 'approve' else 'ready'
    else:
        raise ValueError('Invalid task transition')
    db.execute('UPDATE tasks SET state=?,owner=?,expires=?,author=?,note=? '
               'WHERE id=?', (state, owner, expires, author,
                               note or row['note'], key))
    db.execute('INSERT INTO events(task,stamp,actor,action,note) '
               'VALUES (?,?,?,?,?)', (key, now, actor, action, note))
    return key


def record(db, key, title, hypothesis, method, report=''):
    db.execute('INSERT OR IGNORE INTO experiments VALUES(?,?,?,?,?,?,?)',
               (key, title, hypothesis, method, 'review', '', report))


def decide(db, key, actor, status, reason):
    if not actor.strip() or not reason.strip():
        raise ValueError('Include a reviewer and rationale')
    db.execute('INSERT INTO decisions(experiment,stamp,actor,status,reason) '
               'VALUES(?,?,?,?,?)', (key, int(time.time()), actor,
                                      status, reason))
    db.execute('UPDATE experiments SET status=?, reason=? WHERE key=?',
               (status, reason, key))


def seed(db):
    """Never reset a local decision or task on the next import."""
    data = json.loads((HERE / 'history.json').read_text(encoding='utf-8'))
    for key, title, hypothesis, method, status, reason, report in data['work']:
        record(db, key, title, hypothesis, method, report)
        if db.execute('SELECT changes()').fetchone()[0]:
            decide(db, key, 'Archive', status, reason)
    for task in data['tasks']:
        found = db.execute('SELECT 1 FROM tasks WHERE id=?', task[:1])
        if not found.fetchone():
            add(db, *task)
