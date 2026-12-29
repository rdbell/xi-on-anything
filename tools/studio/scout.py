"""Choose camera routes around placed assets in a Scene Studio catalog.

The default uses bounds. Pass --game to test the actual triangles and
cutout textures. These are DAT previews. Confirm final lighting in a replay.
"""

import argparse
import contextlib
import csv
import functools
import hashlib
import json
import math
import pathlib
import re
import sqlite3
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pbr import pbr_zone_export as dat  # pylint: disable=wrong-import-position

# Studio's preview projection. Ray zero always samples the center pixel.
_SAMPLES = [(0., 0.)] + [(x / .865, y / 1.458)
                          for y in (-.6, -.3, 0, .3, .6)
                          for x in (-.5, -.2, 0, .2, .5) if x or y]


def _read(db, zone):
    uri = pathlib.Path(db).resolve().as_uri() + '?mode=ro'
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = list(conn.execute(
            'SELECT zone, placement, model, mesh, texture, submesh, '
            'xmin, ymin, zmin, xmax, ymax, zmax FROM instances '
            'WHERE zone = ? ORDER BY placement, submesh', (zone,)))
        info = conn.execute('SELECT digest FROM zones WHERE zone = ?',
                            (zone,)).fetchone()
        if not info:
            raise ValueError('Missing catalog zone metadata')
        digest = info['digest']
    return rows, digest


def load_source(game, zone, digest):
    """Decode a DAT only if it still matches the given catalog entry."""
    path = dat.resolve_zone_dat(game, zone)
    if not path:
        raise ValueError('Cannot resolve the local zone DAT')
    path = pathlib.Path(path)
    stamp = path.stat().st_mtime_ns
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('The local zone does not match the catalog')
    source = dat.load_zone_dat(path)
    if path.stat().st_mtime_ns != stamp:
        raise ValueError('The local zone changed during scouting')
    return source


def _geometry(source, rows):
    objects, models, textures, _ = source
    objects = {obj['index']: obj for obj in objects}

    @functools.lru_cache(maxsize=512)
    def load(i):
        row = rows[i]
        obj = objects[row['placement']]
        sub = models[row['model']]['subs'][row['submesh']]
        indices = np.asarray(sub['tris'])
        mat = np.reshape(obj['world'], (4, 4))
        local = np.array([v[0] for v in sub['verts']])
        if dat.mat3_det(obj['world']) < 0:
            indices = indices[:, ::-1]
        xyz = (local @ mat[:3, :3] + mat[3, :3])[indices]
        alpha = uv = None
        if obj['mode'] == 1:
            _, w, h, pixels = textures[sub['tex_key']]
            alpha = np.frombuffer(pixels, np.uint8).reshape(h, w, 4)[:, :, 3]
            uv = np.array([v[3] for v in sub['verts']])[indices]
        return xyz, bool(sub['flags'] & 0x2000), alpha, uv

    return load


def _depth(geometry, eye, rays):
    """Intersect preview rays with a submesh, including cutouts at mip 0."""
    xyz, two_sided, alpha, uv = geometry
    a, b, c = xyz.transpose(1, 0, 2)
    edge, side = b - a, c - a
    normal = np.cross(edge, side)
    det = normal @ rays.T
    # DAT triangles wind clockwise as seen from the front.
    valid = (abs(det) if two_sided else det) > 1e-9
    det[~valid] = 1
    delta = eye - a
    u = (np.cross(delta, side) @ rays.T) / det
    v = (np.cross(edge, delta) @ rays.T) / det
    t = -np.einsum('ij,ij->i', delta, normal)[:, None] / det
    valid &= (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= .1)
    if alpha is not None:
        k, j = np.nonzero(valid)
        a, b, c = uv[k].transpose(1, 0, 2)
        coords = a + u[k, j, None] * (b - a) + v[k, j, None] * (c - a)
        x, y = np.floor(coords * alpha.shape[::-1]).astype(int).T
        valid[k, j] &= alpha[y % alpha.shape[0], x % alpha.shape[1]] >= 96
    return np.min(np.where(valid, t, np.inf), axis=0)


def _visibility(eye, rays, boxes, ids, target, geometry):
    """Use box intersections to skip geometry behind the target."""
    inv = 1 / np.where(abs(rays) < 1e-10, 1e-10, rays)
    a, b = (boxes[:, :, None, :] - eye) * inv
    near = np.maximum(np.minimum(a, b).max(axis=2), .1)
    far = np.maximum(a, b).min(axis=2)
    entry = np.where(near <= far, near, np.inf)
    hit = np.nonzero(ids == target)[0][0]
    depth = (_depth(geometry(target), eye, rays) if geometry else
             entry[hit].copy())
    if not math.isfinite(depth[0]):
        return 0
    visible = np.isfinite(depth)
    entry[hit] = np.inf
    close = entry < depth - .001
    if not geometry:
        visible &= ~np.any(close, axis=0)
    else:
        for i in np.flatnonzero(close.any(axis=1)):
            test = visible & close[i]
            if np.any(test):
                other = _depth(geometry(ids[i]), eye, rays[test])
                visible[test] &= other >= depth[test] - .001
                if not visible[0]:
                    return 0
    return int(visible.sum()) if visible[0] else 0


def _poses(box, xyz):
    """Alternate a context view with a close view of the lower profile."""
    lo, hi = box
    size = hi - lo
    center = (lo + hi) * .5
    horizontal = max(size[0], size[2])
    if max(size) <= .001:
        return
    tall = size[1] > max(3, 1.4 * horizontal)
    for detail in (True, False):
        focus = center.copy()
        pitch = 36 if size[1] < horizontal * .45 else 12
        if detail and tall:
            # The lowest ring is a better center for leaning trees.
            focus[1] = hi[1] - min(1.8, size[1] * .24)
            if xyz is not None:
                base = xyz[xyz[:, 1] >= hi[1] - .2 * size[1]]
                focus[[0, 2]] = base.mean(axis=0)[[0, 2]]
            pitch = 4
        elif size[1] > max(4, horizontal * .45):
            pitch = -12
        if detail and not tall and xyz is not None:
            # A large arch or an L-shaped wall can have an empty center.
            faces = xyz.reshape(-1, 3, 3).mean(axis=1)
            gaps = np.linalg.norm(faces - focus, axis=1)
            if gaps.min() > .3 * max(size):
                focus = faces[gaps.argmin()]
        framing = 'detail' if detail else 'context'
        tilt = math.radians(pitch)
        for heading in range(0, 256, 32):
            yaw = math.tau * heading / 256
            right = np.array([-math.sin(yaw), 0, -math.cos(yaw)])
            level = np.array([math.cos(yaw), 0, -math.sin(yaw)])
            forward = level * math.cos(tilt) + [0, math.sin(tilt), 0]
            up = level * math.sin(tilt) - [0, math.cos(tilt), 0]
            height = 1.458 * (size @ abs(up))
            width = .865 * (size @ abs(right))
            distance = .62 * max(height, width) + .42 * (size @ abs(forward))
            if detail:
                cap = min(5., .46 * size[1]) if tall else 5.
                # A tight crop on a small prop hides the rim and foot.
                distance = min(cap, distance * (.86 if max(size) < 3 else .59))
            elif max(size) < 3:
                distance *= 1.6
            distance = max(.75, min(distance, 40.))
            eye = focus - distance * forward
            rays = forward + np.array(_SAMPLES) @ np.array([right, up])
            camera = [*eye.round(5).tolist(), heading, pitch]
            yield camera, framing, focus, eye, rays


def _sample(targets, boxes, count):
    """Spread the search across the zone without favoring large clusters."""
    centers = boxes[:, targets].mean(axis=0)
    ids = []
    distances = np.full(len(targets), np.inf)
    index = np.argmin(np.linalg.norm(centers, axis=1))
    for _ in range(min(count, len(targets))):
        ids.append(targets[index])
        delta = np.linalg.norm(centers - centers[index], axis=1)
        distances = np.minimum(distances, delta)
        distances[index] = -1
        index = np.argmax(distances)
    return ids


def _choose(candidates, limit):
    result = []
    cameras = set()
    used = set()
    headings = set()
    framings = set()
    while candidates and len(result) < limit:
        def rank(item):
            return (item['score'] + .4 * (item['placement'] not in used) +
                    .15 * (item['camera'][3] not in headings) +
                    1.6 * (item['framing'] not in framings))

        best = max(candidates, key=rank)
        candidates.remove(best)
        key = tuple(best['camera'])
        if key in cameras:
            continue
        cameras.add(key)
        used.add(best['placement'])
        headings.add(key[3])
        framings.add(best['framing'])
        result.append(best)
    return result


def views(db, zone, mesh=None, texture=None, game=None, limit=8):
    """Rank viewpoints with a clear center ray through a matching surface."""
    if not 1 <= limit <= 128:
        raise ValueError('Choose a limit from 1 to 128')
    groups, _ = routes(db, zone, [(mesh, texture)], game, limit)
    return groups[0]


def routes(db, zone, pairs, game, limit, expected=None):
    """Share one decoded DAT and intersection cache across a camera route."""
    rows, digest = _read(db, zone)
    if expected is not None and expected != digest:
        raise ValueError(f'Outdated bake for zone {zone}')
    decoded = load_source(game, zone, digest) if game else None
    geometry = _geometry(decoded, rows) if decoded else None
    bounds = np.array([row[6:] for row in rows]).reshape((-1, 2, 3))
    boxes = bounds.swapaxes(0, 1)
    if not np.isfinite(boxes).all() or np.any(boxes[0] > boxes[1]):
        raise ValueError('Invalid world bounds')
    groups = [_rank(rows, boxes, geometry, limit, mesh, texture)
              for mesh, texture in pairs]
    return groups, decoded


def _rank(rows, boxes, geometry, limit, mesh, texture):
    if not mesh and not texture:
        raise ValueError('Choose a mesh or texture')
    for key in (mesh, texture):
        if key is not None and not re.fullmatch('[0-9a-fA-F]{16}', key):
            raise ValueError('Expected a 16-digit hexadecimal hash')
    targets = [i for i, row in enumerate(rows)
               if (not mesh or row['mesh'] == mesh.lower()) and
               (not texture or row['texture'] == texture.lower())]
    if not targets:
        raise ValueError('No matching placements in this zone')
    candidates = []
    for i in _sample(targets, boxes, max(16, limit * 3)):
        row = rows[i]
        box = boxes[:, i]
        xyz = geometry(i)[0].reshape(-1, 3) if geometry else None
        for camera, framing, focus, eye, rays in _poses(box, xyz):
            lo = np.minimum(eye, box[0])
            hi = np.maximum(eye, box[1])
            ids = np.flatnonzero(((boxes[1] >= lo) & (boxes[0] <= hi)).all(1))
            hits = _visibility(eye, rays, boxes[:, ids], ids, i, geometry)
            if not hits:
                continue
            item = {k: row[k] for k in row.keys()[:6]}
            item.update(camera=camera, framing=framing,
                        focus=focus.round(5).tolist(),
                        visibility='triangles' if geometry else 'bounds',
                        score=hits / len(_SAMPLES))
            candidates.append(item)
    if not candidates:
        raise ValueError('No clear view of the sampled placements')
    return _choose(candidates, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=pathlib.Path, required=True)
    parser.add_argument('--zone', type=int, required=True)
    parser.add_argument('--mesh')
    parser.add_argument('--texture')
    parser.add_argument('--game', type=pathlib.Path)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    out = args.out
    if out.exists() or out.is_symlink() or (
            args.game and out.resolve().is_relative_to(args.game.resolve())):
        parser.error('Choose a new output folder outside the game')
    try:
        selected = views(args.db, args.zone, args.mesh, args.texture,
                         args.game, args.limit)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            result = pathlib.Path(tmp) / 'route'
            result.mkdir()
            (result / 'views.json').write_text(
                json.dumps(selected, indent=2), encoding='utf-8')
            with (result / 'route.csv').open('w', encoding='utf-8',
                                             newline='') as stream:
                writer = csv.writer(stream, lineterminator='\n')
                writer.writerows(item['camera'] for item in selected)
            result.rename(out)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(f'{len(selected)} candidates written to {out}')


if __name__ == '__main__':
    main()
