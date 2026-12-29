"""Index placed meshes and textures in local zone DATs for Scene Studio.

The instances view has one row per drawable submesh per placement.
Placement numbers come from the MZB. Morphs have a zero mesh hash.
Only copy decoded geometry from an earlier catalog for identical DAT bytes.
Always read material decisions from the requested inventory.
"""

import argparse
from concurrent import futures
import contextlib
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as dat  # pylint: disable=wrong-import-position
from pbr import world_index  # pylint: disable=wrong-import-position


_TABLES = ('textures', 'submeshes', 'placements', 'bounds')
_SCHEMA = """
PRAGMA user_version = 1;
CREATE TABLE zones (
    zone INTEGER PRIMARY KEY, source TEXT, digest TEXT, status TEXT,
    error TEXT, objects INTEGER, skipped INTEGER);
CREATE TABLE textures (
    zone INTEGER, category TEXT, name TEXT, texture TEXT,
    width INTEGER, height INTEGER,
    PRIMARY KEY (zone, category, name)) WITHOUT ROWID;
CREATE TABLE materials (
    texture TEXT PRIMARY KEY, material TEXT, finish TEXT, alpha TEXT,
    decision TEXT) WITHOUT ROWID;
CREATE TABLE submeshes (
    zone INTEGER, model TEXT, submesh INTEGER, mesh TEXT, texture TEXT,
    flags INTEGER, triangles INTEGER, category TEXT, name TEXT,
    PRIMARY KEY (zone, model, submesh)) WITHOUT ROWID;
CREATE TABLE placements (
    zone INTEGER, placement INTEGER, model TEXT, x REAL, y REAL, z REAL,
    PRIMARY KEY (zone, placement)) WITHOUT ROWID;
CREATE TABLE bounds (
    zone INTEGER, model TEXT, submesh INTEGER, placement INTEGER,
    xmin REAL, ymin REAL, zmin REAL, xmax REAL, ymax REAL, zmax REAL,
    PRIMARY KEY (zone, model, submesh, placement)) WITHOUT ROWID;
CREATE VIEW instances AS
    SELECT zone, placement, model, mesh, texture, flags, triangles,
           xmin, ymin, zmin, xmax, ymax, zmax, submesh, category, name,
           width, height, material, finish, alpha
    FROM bounds JOIN submeshes USING (zone, model, submesh)
    JOIN textures USING (zone, category, name, texture)
    LEFT JOIN materials USING (texture);
"""
_INDEXES = """
CREATE INDEX by_mesh ON submeshes(mesh, texture);
CREATE INDEX by_texture ON submeshes(texture);
CREATE INDEX by_placement ON bounds(zone, placement);
CREATE INDEX sheets ON textures(texture);
ANALYZE main;
"""


def _geometry(zone, models, textures):
    """Keep unplaced submeshes and source names for unresolved textures."""
    meshes = []
    points = {}
    for model, data in models.items():
        parts = []
        for i, sub in enumerate(data['subs']):
            key = sub['tex_key']
            texture = f'{textures[key][0]:016x}' if key in textures else None
            count = len(sub['tris'])
            meshes.append((zone, model, i, f"{sub['mesh_hash']:016x}", texture,
                           sub['flags'], count, *key))
            if texture and count:
                used = {v for tri in sub['tris'] for v in tri}
                xyz = np.array([sub['verts'][v][0] for v in used])
                if np.isfinite(xyz).all():
                    parts.append((i, xyz))
        points[model] = parts
    return meshes, points


def _rows(zone, objects, models, textures):
    """Measure transformed vertices. Rotating a local box overstates size."""
    sheets = [(zone, *key, f'{h:016x}', w, height)
              for key, (h, w, height, _) in textures.items()]
    meshes, points = _geometry(zone, models, textures)
    placements, bounds = [], []
    for obj in objects:
        model, index = obj['name'], obj['index']
        placements.append((zone, index, model, *obj['pos']))
        det = dat.mat3_det(obj['world'])
        if not math.isfinite(det) or abs(det) < 1e-8:
            continue
        matrix = np.array(obj['world']).reshape(4, 4)
        if not np.isfinite(matrix).all():
            continue
        for i, xyz in points.get(model, ()):
            world = xyz @ matrix[:3, :3] + matrix[3, :3]
            bounds.append((zone, model, i, index, *world.min(0).tolist(),
                           *world.max(0).tolist()))
    return dict(textures=sheets, submeshes=meshes, placements=placements,
                bounds=bounds)


def _scan(request):
    """Return metadata only. Vertex and pixel buffers stay in the worker."""
    game, zone, previous = request
    source = digest = ''
    try:
        path = dat.resolve_zone_dat(game, zone)
        if not path:
            return (zone, '', '', 'missing', 'No zone DAT', 0, 0), {}
        path = Path(path)
        source = str(path.relative_to(game))
        stamp = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if previous and previous[0] == digest:
            return (zone, source, *previous), None
        objects, models, textures, _ = dat.load_zone_dat(path)
        if path.stat().st_mtime_ns != stamp.st_mtime_ns:
            raise ValueError('Zone DAT changed during scan')
        rows = _rows(zone, objects, models, textures)
    except (OSError, ValueError, ArithmeticError, IndexError,
            struct.error) as exc:
        return (zone, source, digest, 'error', str(exc), 0, 0), {}
    placed = {b[3] for b in rows['bounds']}
    status = 'ok' if placed else 'empty'
    meta = (zone, source, digest, status, '', len(objects),
            len(objects) - len(placed))
    return meta, rows


def _previous(db, reuse):
    if not reuse:
        return {}
    db.execute('ATTACH DATABASE ? AS old',
               (reuse.resolve().as_uri() + '?mode=ro',))
    if db.execute('PRAGMA old.user_version').fetchone() != (1,):
        raise ValueError('Incompatible catalog version')
    return {row[0]: row[1:] for row in db.execute(
        'SELECT zone, digest, status, error, objects, skipped '
        "FROM old.zones WHERE status IN ('ok', 'empty')")}


def _materials(db, inventory):
    with inventory.open(encoding='utf-8', newline='') as stream:
        columns = ('hash', 'class', 'finish', 'alpha', 'decision')
        reader = csv.DictReader(stream)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError('Expected a world pack inventory CSV')
        for row in reader:
            if not re.fullmatch('[a-f0-9]{16}', row['hash'] or ''):
                raise ValueError(f'Bad texture hash on line {reader.line_num}')
            db.execute('INSERT INTO materials VALUES (?,?,?,?,?)',
                       tuple(row[c] for c in columns))


def _store(db, meta, rows):
    db.execute('INSERT INTO zones VALUES (?,?,?,?,?,?,?)', meta)
    for table in _TABLES:
        if rows is None:
            db.execute(f'INSERT INTO {table} SELECT * FROM old.{table} '
                       'WHERE zone=?', (meta[0],))
        elif rows.get(table):
            marks = ','.join('?' * len(rows[table][0]))
            db.executemany(f'INSERT INTO {table} VALUES ({marks})',
                           rows[table])


def build(game, zones, out, jobs=1, inventory=None, reuse=None):
    """Publish a fresh database with coverage reported for each zone."""
    game = game.resolve()
    if not game.is_dir() or not (game / 'VTABLE.DAT').is_file():
        raise ValueError('Expected the game folder containing VTABLE.DAT')
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(game):
        raise ValueError('Choose a new catalog outside the game folder')
    if jobs < 1 or not zones:
        raise ValueError('Expected at least one worker and one zone')
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(ok=0, empty=0, missing=0, error=0, reused=0)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / 'catalog.db'
        with contextlib.closing(sqlite3.connect(path, uri=True)) as db:
            db.executescript(_SCHEMA)
            old = _previous(db, reuse)
            if inventory:
                _materials(db, inventory)
            tasks = [(game, z, old.get(z)) for z in zones]
            with futures.ProcessPoolExecutor(min(jobs, len(tasks))) as pool:
                results = (pool.map(_scan, tasks) if jobs > 1
                           else map(_scan, tasks))
                for i, (meta, rows) in enumerate(results, 1):
                    _store(db, meta, rows)
                    counts[meta[3]] += 1
                    counts['reused'] += int(rows is None)
                    if meta[4]:
                        print(f'Zone {meta[0]}  {meta[4]}', file=sys.stderr)
                    if i % 25 == 0:
                        print(f'Indexed {i}/{len(tasks)} zones', flush=True)
            db.commit()
            db.executescript(_INDEXES)
        os.link(path, out)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, default=os.getenv('FFXI_GAME'))
    parser.add_argument('--zones', default='1-299')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--inventory', type=Path,
                        help='Optional inventory.csv from a world pack')
    parser.add_argument('--reuse', type=Path,
                        help='Read unchanged zones from an earlier catalog')
    args = parser.parse_args()
    if not args.game:
        parser.error('Set --game or FFXI_GAME')
    try:
        counts = build(args.game, world_index.zone_ids(args.zones),
                       args.out, args.jobs, args.inventory, args.reuse)
    except (ValueError, OSError, sqlite3.Error, csv.Error) as exc:
        parser.error(str(exc))
    print(', '.join(f'{v} {k}' for k, v in counts.items()))
    return int(bool(counts['error']) or not counts['ok'])


if __name__ == '__main__':
    sys.exit(main())
