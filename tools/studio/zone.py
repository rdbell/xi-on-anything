"""Cache a local zone for free flight with editable preview lighting."""

import argparse
import math
import os
from pathlib import Path
import plistlib
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pbr'))
import pbr_zone_export as zones  # pylint: disable=wrong-import-position

# GfxWorldItem uses one-based indices instead of the two resource pointers.
ITEM = struct.Struct('<QQ5I16s4xQ6f')
_VERTEX = struct.Struct('<6fI2f')
_SAMPLE = bytes([1, 1, 1, 2, 2, 2, 1] + [0] * 9)


def _image(tex):
    key, width, height, rgba = tex
    bgra = bytearray(rgba)
    bgra[::4], bgra[2::4] = rgba[2::4], rgba[::4]
    return {'w': width, 'h': height, 'fmt': 21, 'hash': key,
            'levels': [bytes(bgra)]}


def _mesh(sub):
    vertices = [_VERTEX.pack(*p, *n, color, *uv)
                for p, n, color, uv in sub['verts']]
    xyz = list(zip(*(v[0] for v in sub['verts'])))
    center = [(min(a) + max(a)) / 2 for a in xyz]
    extent = [(max(a) - min(a)) / 2 for a in xyz]
    data = b''.join(vertices[k] for tri in sub['tris'] for k in tri)
    return data, center + extent


def cache(zone, source, camera):
    """Keep geometry local to the model so placements can share buffers."""
    return from_dat(zone, zones.load_zone_dat(source), camera)


def from_dat(zone, decoded, camera):
    """Use the same decoded geometry for visibility tests and rendering."""
    objects, models, textures, _ = decoded
    images, buffers, names, matrices = [], [], [], []
    indices = []
    meshes, materials = {}, {}
    draws, blends = bytearray(), bytearray()
    for obj in zones.filter_objects(objects, models, None, None):
        transform = obj['world']
        det = zones.mat3_det(transform)
        if not math.isfinite(det) or abs(det) < 1e-8:
            continue
        instance = len(matrices)
        for i, sub in enumerate(models[obj['name']]['subs']):
            key = sub['tex_key']
            if key not in textures or not sub['tris']:
                continue
            if key not in materials:
                image = _image(textures[key])
                images.append(image)
                materials[key] = len(images)
            tex = materials[key]
            mesh = obj['name'], i
            if mesh not in meshes:
                data, bounds = _mesh(sub)
                buffers.append(data)
                meshes[mesh] = len(buffers), bounds
            buf, bounds = meshes[mesh]
            if instance == len(matrices):
                matrices.append(struct.pack('<16f', *transform))
                names.append(obj['name'])
                indices.append(obj.get('index', instance))
            flags = 4 if det < 0 else 0
            if sub['flags'] & 0x2000:
                flags |= 2
            if sub['flags'] & 0x8000:
                flags |= 1
            if obj['mode'] == 1:
                flags |= 8
            if obj['mode'] == 2:
                flags |= 16
            batch = blends if flags & 1 else draws
            batch.extend(ITEM.pack(buf, tex, 0, len(sub['tris']), 4, instance,
                                    flags, _SAMPLE, sub['mesh_hash'], *bounds))
    if not draws:
        raise ValueError('No textured geometry found')
    return dict(version=1, zone=zone, camera=camera, buffers=buffers,
                textures=images, items=bytes(draws + blends), names=names,
                indices=indices,
                opaque=len(draws) // ITEM.size,
                placements=b''.join(matrices), cluster=b'')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', default=os.getenv('FFXI_GAME'))
    parser.add_argument('--zone', type=int, required=True)
    parser.add_argument('--at', required=True, help='Eye x,y,z,heading,pitch')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    source = zones.resolve_zone_dat(args.game, args.zone)
    if not source:
        parser.error('Cannot resolve zone. Check --game and --zone')
    if args.out.exists():
        parser.error('Choose a new output file')
    data = cache(args.zone, source, args.at)
    with args.out.open('xb') as stream:
        plistlib.dump(data, stream, fmt=plistlib.FMT_BINARY)
    print(f"{len(data['names'])} instances, {len(data['textures'])} textures")


if __name__ == '__main__':
    main()
