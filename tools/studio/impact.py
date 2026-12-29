"""Rank static mesh and texture pairs by distinct placements and zone count.

The model is one matching name. Span is the longest side of the world
bounds in game units. It measures size, not on-screen coverage.
"""

import argparse
import contextlib
import csv
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pbr import world_index  # pylint: disable=wrong-import-position

# One model may submit the same pair several times at one placement.
_QUERY = """
WITH placed AS (
    SELECT zone, placement, mesh, texture, model, material, finish,
           width, height, triangles,
           MAX(MAX(xmax-xmin, ymax-ymin, zmax-zmin)) AS span
    FROM instances
    WHERE {filters}
    GROUP BY mesh, texture, zone, placement
)
SELECT mesh, texture, COUNT(*) AS placements,
       COUNT(DISTINCT zone) AS zone_count, GROUP_CONCAT(DISTINCT zone) AS zones,
       MIN(model) AS model, material, finish, width, height, triangles,
       ROUND(AVG(span), 3) AS mean_span, ROUND(MAX(span), 3) AS max_span
FROM placed
GROUP BY mesh, texture
ORDER BY placements DESC, zone_count DESC, mesh, texture
LIMIT ?
"""


def rank(db, *, zones=None, mesh=None, texture=None, material=None, limit=None):
    """Return sorted CSV rows from a read-only Studio catalog."""
    if limit is not None and limit < 1:
        raise ValueError('Expected a positive limit')
    filters = ["mesh != '0000000000000000'"]
    params = []
    for key, value in (('mesh', mesh), ('texture', texture)):
        if value is not None:
            if not re.fullmatch('[0-9a-fA-F]{16}', value):
                raise ValueError(f'Expected a 16-digit hexadecimal {key} hash')
            if key == 'mesh' and int(value, 16) == 0:
                raise ValueError('Morphs have no stable mesh hash')
            filters.append(f'{key} = ?')
            params.append(value.lower())
    if material is not None:
        filters.append('material = ?')
        params.append(material.lower())
    if zones is not None:
        ids = world_index.zone_ids(zones)
        filters.append('zone IN (' + ','.join('?' * len(ids)) + ')')
        params.extend(ids)
    params.append(limit if limit is not None else -1)
    query = _QUERY.format(filters=' AND '.join(filters))
    uri = db.resolve().as_uri() + '?mode=ro'
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(query, params)]
    for row in rows:
        ids = sorted(row['zones'].split(','), key=int)
        row['zones'] = ' '.join(ids)
    return rows


def report(db, out, **filters):
    """Write the queue to a new CSV. Keep an empty result out of the queue."""
    if out.is_symlink() or out.exists():
        raise ValueError('Choose a new output file')
    rows = rank(db, **filters)
    if not rows:
        raise ValueError('No static pairs. Check filters and inventory')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / 'impact.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.link(path, out)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--zones', help='Zone IDs, e.g. 230,238-239')
    parser.add_argument('--mesh')
    parser.add_argument('--texture')
    parser.add_argument('--material', help='Inventory class, e.g. foliage')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    try:
        count = report(**vars(args))
    except (ValueError, OSError, sqlite3.Error, csv.Error) as exc:
        parser.error(str(exc))
    print(f'{count} pairs written to {args.out}')


if __name__ == '__main__':
    main()
