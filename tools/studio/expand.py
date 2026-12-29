"""Bake local trials in zones that reuse reviewed geometry."""

import argparse
import collections
from concurrent import futures
import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import geometry  # pylint: disable=wrong-import-position
from pbr import geometry_trees  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as dat  # pylint: disable=wrong-import-position
from pbr import world_index  # pylint: disable=wrong-import-position
from studio import ledger  # pylint: disable=wrong-import-position
from studio import props  # pylint: disable=wrong-import-position

_PAIRS = {key for keys in geometry_trees.PAIRS.values() for key in keys}


def discover(db):
    """Find zones with placed copies of reviewed mesh and texture pairs."""
    query = 'SELECT DISTINCT zone FROM instances WHERE mesh=? AND texture=?'
    uri = db.resolve().as_uri() + '?mode=ro'
    zones = set()
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as catalog:
        for mesh, texture in _PAIRS:
            pair = f'{mesh:016x}', f'{texture:016x}'
            zones.update(row[0] for row in catalog.execute(query, pair))
    return sorted(zones.difference(geometry_trees.PAIRS))


def _seams(rows):
    """The open rim at ground level gains vertices as the stem rounds."""
    edges = collections.Counter()
    for face in rows[..., :3].astype(np.float32):
        for a, b in zip(face, np.roll(face, 1, axis=0)):
            if max(abs(a[1]), abs(b[1])) > 1e-5:
                edges[tuple(sorted((tuple(a), tuple(b))))] += 1
    return {edge: n for edge, n in edges.items() if n != 2}


def _targets(db, number):
    selected = collections.defaultdict(set)
    for mesh, texture in sorted(_PAIRS):
        query = ('SELECT placement, model, submesh, flags FROM instances '
                 'WHERE zone=? AND mesh=? AND texture=?')
        args = (number, f'{mesh:016x}', f'{texture:016x}')
        for index, model, sub, flags in db.execute(query, args):
            if flags:
                raise ValueError(f'Zone {number} has a nonstatic match')
            selected[model, sub, mesh, texture].add(index)
    if not selected:
        raise ValueError(f'No matching trees in zone {number}')
    return selected


def _zone(db, game, number, out):
    selected = _targets(db, number)
    record = db.execute("SELECT digest FROM zones WHERE status='ok' AND zone=?",
                        (number,)).fetchone()
    source = dat.resolve_zone_dat(game, number)
    if not source or not record:
        raise ValueError(f'Missing zone {number} in game or catalog')
    path = Path(source)
    stamp = path.stat().st_mtime_ns
    if hashlib.sha256(path.read_bytes()).hexdigest() != record[0]:
        raise ValueError(f'Stale catalog for zone {number}')
    objects, models, textures, _ = dat.load_zone_dat(path)
    if path.stat().st_mtime_ns != stamp:
        raise ValueError(f'Zone {number} changed during the bake')
    locations = collections.defaultdict(set)
    for obj in objects:
        locations[obj['name']].add(obj['index'])
    entries = {}
    meshes = []
    placed = set()
    for (model, index, mesh, texture), ids in sorted(selected.items()):
        parts = models.get(model, {}).get('subs', [])
        if not 0 <= index < len(parts) or locations[model] != ids:
            raise ValueError(f'Unexpected placements in zone {number}')
        sub = parts[index]
        sheet = textures.get(sub['tex_key'])
        if (sub['flags'] or sub['mesh_hash'] != mesh or not sheet or
                sheet[0] != texture):
            raise ValueError(f'Unexpected mesh or texture in zone {number}')
        rows = geometry.triangles(sub)
        faces = geometry_trees.generate(rows, mesh)
        blob = geometry.encode(rows, faces)
        if _seams(rows) != _seams(faces):
            raise ValueError(f'Open tree join in zone {number}')
        if entries.setdefault((mesh, texture), blob) != blob:
            raise ValueError(f'Ambiguous replacement in zone {number}')
        placed.update(ids)
        meshes.append(dict(model=model, mesh=f'{mesh:016x}',
                           texture=f'{texture:016x}', placements=len(ids),
                           source=len(rows), output=len(faces)))
    geometry.write_pack(out, number, entries)
    return dict(zone=number, placements=len(placed), entries=len(entries),
                digest=record[0], meshes=meshes)


def _tree(request):
    uri, game, number, folder = request
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as catalog:
        return _zone(catalog, game, number, folder)


def build(game, db, zones, out, recipe='trees', jobs=1):
    """Keep the trial separate from the reviewed zones and game files."""
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(
            game.resolve()):
        raise ValueError('Choose a new output folder outside the game')
    if jobs < 1 or recipe not in ('trees', 'props'):
        raise ValueError('Expected a known recipe and positive job count')
    if recipe == 'trees' and (not zones or
                              set(zones).intersection(geometry_trees.PAIRS)):
        raise ValueError('Choose new zones outside the reviewed tree set')
    out.parent.mkdir(parents=True, exist_ok=True)
    uri = db.resolve().as_uri() + '?mode=ro'
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / 'trial'
        if recipe == 'props':
            report = props.bake(game, db, zones, folder, jobs)
        else:
            tasks = [(uri, game, n, folder) for n in sorted(set(zones))]
            if jobs == 1 or len(tasks) == 1:
                reports = list(map(_tree, tasks))
            else:
                workers = min(jobs, len(tasks))
                with futures.ProcessPoolExecutor(workers) as pool:
                    reports = list(pool.map(_tree, tasks))
            report = dict(recipe='trees', zones=reports,
                          placements=sum(r['placements'] for r in reports))
        report['version'] = ledger.version(recipe)
        (folder / 'report.json').write_text(json.dumps(report, indent=2),
                                            encoding='utf-8')
        folder.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--zones', required=True, help='Zone list or auto')
    parser.add_argument('--jobs', type=int, default=1, help='Zone workers')
    parser.add_argument('--recipe', choices=['trees', 'props'], default='trees')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        zones = None
        if args.zones != 'auto':
            zones = world_index.zone_ids(args.zones)
        elif args.recipe == 'trees':
            zones = discover(args.db)
        report = build(args.game, args.db, zones, args.out, args.recipe,
                       args.jobs)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
