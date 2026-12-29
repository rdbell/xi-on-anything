"""Try reviewed prop shapes on local variants with different materials."""

from collections import Counter
from concurrent import futures
import contextlib
from pathlib import Path
import sqlite3

import numpy as np

from pbr import geometry
from pbr import geometry_columns
from pbr import geometry_sandoria
from pbr import geometry_windurst
from studio import scout


# Each template covers a whole object, including any lid or inset.
_TEMPLATES = {
    'obj_kadan01': (230, geometry_sandoria.PAIRS[:2]),
    'obj_taru': (230, geometry_sandoria.PAIRS[2:]),
    'barrel': (235, geometry_columns.PAIRS[4:5]),
    **{f'wi_k_tubo{i:02}': (239, geometry_windurst.PAIRS[first:last])
       for i, (first, last) in enumerate(((0, 1), (1, 2), (2, 3), (3, 5),
                                         (5, 6)))},
}
_GENERATORS = {230: geometry_sandoria.generate, 235: geometry_columns.columns,
               239: geometry_windurst.generate}
_REVIEWED = {230, 235, 238, 239}


def matches(source, target):
    """Compare oriented faces, allowing cyclic starts and strip reordering."""
    if source.shape != target.shape or not source.size:
        return False
    # The district exports differ by a few millionths of a game unit.
    # Include normals to distinguish coincident vertices at hard edges.
    vertices, labels = np.unique(source[..., :6].reshape(-1, 6), axis=0,
                                 return_inverse=True)
    points = target[..., :6].reshape(-1, 6)
    close = np.all(abs(points[:, None] - vertices) <= 1e-5, axis=2)
    if not np.all(close.sum(axis=1) == 1):
        return False

    def faces(ids):
        return Counter(min((a, b, c), (b, c, a), (c, a, b))
                       for a, b, c in ids.reshape(-1, 3))

    return faces(labels) == faces(close.argmax(axis=1))


def _parts(models, textures, name):
    parts = []
    for sub in models[name]['subs']:
        tex = textures.get(sub['tex_key'])
        if not tex or not sub['mesh_hash'] or sub['flags']:
            return []
        parts.append(((sub['mesh_hash'], tex[0]), geometry.triangles(sub)))
    return parts


def _templates(request):
    game, zone, digest, names = request
    _, models, textures, _ = scout.load_source(game, zone, digest)
    result = {}
    for name in names:
        parts = _parts(models, textures, name)
        if tuple(key for key, _ in parts) != _TEMPLATES[name][1]:
            raise ValueError(f'Unrecognized template in zone {zone} · {name}')
        result[name] = parts
    return result


def reconstruct(name, template, parts):
    """Refit the target's own colors and UVs or decline the entire object."""
    if len(template) != len(parts) or not parts:
        return None
    if any(not matches(source, rows)
           for (_, source), (_, rows) in zip(template, parts)):
        return None
    zone, _ = _TEMPLATES[name]
    output = {}
    report = []
    for (original, _), (key, rows) in zip(template, parts):
        faces = _GENERATORS[zone](rows, original[0])
        if faces is None:
            return None
        output[key] = geometry.encode(rows, faces)
        report.append(dict(model=name, mesh=f'{key[0]:016x}',
                           texture=f'{key[1]:016x}', source=len(rows),
                           output=len(faces), template_zone=zone,
                           exact=key == original))
    return output, report


def _bake(request):
    game, number, digest, templates, out = request
    objects, models, textures, _ = scout.load_source(game, number, digest)
    counts = Counter(o['name'] for o in objects)
    entries, meshes, skipped = {}, [], []
    placed = 0
    for name, template in templates.items():
        parts = _parts(models, textures, name)
        result = reconstruct(name, template, parts)
        if not result:
            skipped.append(dict(zone=number, model=name,
                                reason='Unmatched shape or assembly'))
            continue
        output, report = result
        if entries.keys() & output.keys() or len(output) != len(parts):
            raise ValueError(f'Ambiguous prop in zone {number}')
        entries.update(output)
        placed += counts[name]
        meshes.extend(dict(m, placements=counts[name]) for m in report)
    if not entries:
        return None, skipped
    # Replacements are keyed by mesh and texture across the whole zone.
    matched = {m['model'] for m in meshes}
    for name, model in models.items():
        if name in matched or not counts[name]:
            continue
        for sub in model['subs']:
            tex = textures.get(sub['tex_key'])
            if tex and (sub['mesh_hash'], tex[0]) in entries:
                raise ValueError(f'Unreviewed shared prop in zone {number}')
    geometry.write_pack(out, number, entries)
    return dict(zone=number, digest=digest, meshes=meshes,
                entries=len(entries), placements=placed), skipped


def _plan(db, zones):
    names = ','.join('?' * len(_TEMPLATES))
    query = f"""
        SELECT s.zone, s.model, s.triangles
        FROM submeshes s
        WHERE s.model IN ({names})
          AND EXISTS (SELECT 1 FROM bounds b WHERE b.zone=s.zone
                      AND b.model=s.model AND b.submesh=s.submesh)
        ORDER BY s.zone, s.model, s.submesh
    """
    uri = Path(db).resolve().as_uri() + '?mode=ro'
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        digests = dict(conn.execute(
            "SELECT zone, digest FROM zones WHERE status='ok'"))
        selected, layouts = {}, {}
        for zone, name, count in conn.execute(query, tuple(_TEMPLATES)):
            if zone == _TEMPLATES[name][0]:
                layouts.setdefault((zone, name), []).append(count)
            elif zone not in _REVIEWED and (zones is None or zone in zones):
                models = selected.setdefault(zone, {})
                models.setdefault(name, []).append(count)
    if zones is not None and set(zones) - selected.keys():
        raise ValueError('Choose new zones containing candidate props')
    if not selected:
        raise ValueError('No new prop candidates in the catalog')
    # Avoid decoding zones whose names match but assemblies differ.
    skipped, candidates = [], {}
    for zone, models in selected.items():
        for name, counts in models.items():
            ref = _TEMPLATES[name][0]
            if ref not in digests:
                raise ValueError(f'Include template zone {ref} in the catalog')
            if counts != layouts.get((ref, name)):
                skipped.append(dict(zone=zone, model=name,
                                    reason='Different submesh layout'))
            else:
                candidates.setdefault(zone, []).append(name)
    if not candidates:
        raise ValueError('No matching prop layouts')
    return digests, candidates, skipped


def bake(game, db, zones, out, jobs):
    """Only the small template arrays cross the worker boundary."""
    digests, selected, skipped = _plan(db, zones)
    sources = {}
    for name in sorted({m for models in selected.values() for m in models}):
        number = _TEMPLATES[name][0]
        sources.setdefault(number, []).append(name)
    with futures.ProcessPoolExecutor(min(jobs, len(selected))) as pool:
        refs = [(game, z, digests[z], names) for z, names in sources.items()]
        templates = {}
        for data in pool.map(_templates, refs):
            templates.update(data)
        tasks = [(game, z, digests[z], {m: templates[m] for m in names}, out)
                 for z, names in selected.items()]
        reports = []
        for report, declined in pool.map(_bake, tasks):
            if report:
                reports.append(report)
            skipped.extend(declined)
    if not reports:
        raise ValueError('No complete prop shapes matched')
    return dict(recipe='props', zones=reports, skipped=skipped,
                placements=sum(r['placements'] for r in reports))
