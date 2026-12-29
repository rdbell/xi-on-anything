"""Inspect lamp centers and ranges in a Metal client capture.

Run python3 tools/studio/lights.py market.xiscene --near 50 --png lamps.png
to mark nearby light centers on the client image. Rings show the range in
the plane through each center. Use --mesh with a Studio mesh hash to mark
the closest matching mesh center in range with a gold square. These marks
ignore walls, shadows and renderer culling. Weight@2 is the clustered
light's falloff two world units from the source, before scene gain.
"""

import argparse
import json
import math
import pathlib
import plistlib
import struct

try:
    from PIL import Image
    from PIL import ImageDraw
except ModuleNotFoundError:
    HAVE_PILLOW = False
else:
    HAVE_PILLOW = True

# gfx_studio_capture saves the GfxWorldFrame prefix and GfxWorldLight arrays.
WORLD = struct.Struct('<48f6I2fIf2i')
LIGHT = struct.Struct('<16f')
# GfxWorldItem instance index, mesh hash and local bounds center.
ITEM = struct.Struct('<28xI24xQ3f12x')
INSTANCE = struct.Struct('<16f192x')
SOURCES = ('cluster', 'lamps', 'lights')


def camera(scene):
    """Read the original camera. DAT previews have no captured lights."""
    if not isinstance(scene, dict) or scene.get('version') != 1:
        raise ValueError('Unsupported scene version')
    data = scene.get('world')
    if not isinstance(data, bytes) or len(data) != WORLD.size:
        raise ValueError('Expected a client capture with a world frame')
    frame = WORLD.unpack(data)
    x, y, width, height = frame[48:52]
    if x or y or not 0 < width <= 8192 or not 0 < height <= 8192:
        raise ValueError('Invalid viewport')
    if not all(map(math.isfinite, frame)):
        raise ValueError('Invalid camera')
    # Invert the rigid view transform to recover the eye in world space.
    eye = tuple(-sum(frame[12 + i] * frame[4 * j + i] for i in range(3))
                for j in range(3))
    return frame, eye, (width, height)


def project(frame, position, reach=0):
    """Return pixel coordinates and projected range for in-frame centers."""
    point = position + (1,)
    x, y, z, w = (sum(point[j] * frame[32 + 4 * j + i] for j in range(4))
                  for i in range(4))
    if w <= 0 or not 0 <= z <= w:
        return None, None
    # Match the Metal world vertex shader's D3D pixel center adjustment.
    width, height = frame[50:52]
    u = width * (1 + x / w + frame[54]) / 2
    v = height * (1 - y / w + frame[55]) / 2
    if not 0 <= u < width or not 0 <= v < height:
        return None, None
    scale = reach / (2 * w)
    return (u, v), (width * abs(frame[16]) * scale,
                    height * abs(frame[21]) * scale)


def cluster_weight(light, distance):
    """Metal lamp falloff before scene gain, surface angle and shadows."""
    if distance >= light[3]:
        return 0.0
    a, b, c = light[12:15]
    fade = 1 - (distance / light[3]) ** 4
    return fade * fade / max(a + distance * (b + distance * c), 1e-3)


def mesh_centers(scene, mesh):
    """Transform matching mesh bounds centers into world space."""
    items = scene.get('items')
    instances = scene.get('instances')
    if (not isinstance(items, bytes) or len(items) % ITEM.size or
            not isinstance(instances, bytes) or len(instances) % INSTANCE.size):
        raise ValueError('Invalid world draws')
    for index, key, x, y, z in ITEM.iter_unpack(items):
        if key != mesh:
            continue
        if index >= len(instances) // INSTANCE.size:
            raise ValueError('Invalid world instance')
        matrix = INSTANCE.unpack_from(instances, index * INSTANCE.size)
        point = (x, y, z, 1)
        center = tuple(sum(point[j] * matrix[4 * j + i] for j in range(4))
                       for i in range(3))
        if not all(map(math.isfinite, center)):
            raise ValueError('Invalid mesh position')
        yield center


def inspect(scene, source='cluster', near=None, mesh=None):
    """List lights nearest first. IDs are indices in the captured array."""
    frame, eye, size = camera(scene)
    counts = {}
    for key in SOURCES:
        data = scene.get(key)
        if not isinstance(data, bytes) or len(data) % LIGHT.size:
            raise ValueError(f'Invalid light array {key}')
        counts[key] = len(data) // LIGHT.size
    if counts['cluster'] > 256:
        raise ValueError('Too many clustered lights')
    centers = list(mesh_centers(scene, mesh)) if mesh is not None else []
    rows = []
    for index, light in enumerate(LIGHT.iter_unpack(scene[source])):
        if not all(map(math.isfinite, light)) or light[3] <= 0:
            raise ValueError(f'Invalid {source} light {index}')
        position = light[:3]
        distance = math.dist(eye, position)
        if near is not None and distance > near:
            continue
        center, radius = project(frame, position, light[3])
        row = dict(index=index, position=position, distance=distance,
                   range=light[3], diffuse=light[4:7], ambient=light[8:11],
                   attenuation=light[12:15], center=center, radius=radius)
        if source == 'cluster':
            row['weight_at_2'] = cluster_weight(light, 2)
        if centers:
            gap, closest = min((math.dist(p, position), p) for p in centers)
            if gap <= light[3]:
                row['mesh'] = dict(
                    hash=f'{mesh:016x}', center=project(frame, closest)[0],
                    offset=tuple(a - b for a, b in zip(closest, position)))
        rows.append(row)
    rows.sort(key=lambda row: row['distance'])
    return dict(size=size, eye=eye, counts=counts, source=source, lights=rows)


def reference(scene, size):
    """Decode the client's BGRA8 or RGBA16Float image as Studio does."""
    if not HAVE_PILLOW:
        raise ValueError('Install Pillow to use --png')
    raw = scene.get('reference')
    width, height = size
    if isinstance(raw, bytes) and len(raw) == width * height * 4:
        return Image.frombytes('RGB', size, raw, 'raw', 'BGRX')
    if not isinstance(raw, bytes) or len(raw) != width * height * 8:
        raise ValueError('Invalid client image')
    # A lookup table converts every possible half float to a display byte.
    bits = struct.pack('<65536H', *range(65536))
    table = [int(255 * min(1, max(0, v)) + 0.5)
             for v, in struct.iter_unpack('<e', bits)]
    values = Image.frombytes('I', (width * 4, height), raw, 'raw', 'I;16')
    pixels = values.point(table, 'L').tobytes()
    return Image.frombytes('RGB', size, pixels, 'raw', 'RGBX')


def overlay(scene, report, path):
    """Mark projected centers on a copy of the captured client image."""
    if path.suffix.lower() != '.png':
        raise ValueError('Choose a PNG file for the overlay')
    image = reference(scene, report['size'])
    draw = ImageDraw.Draw(image, 'RGBA')
    rows = [row for row in report['lights'] if row['center']]
    for row in rows:
        x, y = row['center']
        rx, ry = row['radius']
        if max(rx, ry) <= 2 * max(image.size):
            draw.ellipse((x - rx, y - ry, x + rx, y + ry),
                         outline=(96, 225, 255, 130), width=2)
    for row in report['lights']:
        marker = row.get('mesh', {}).get('center')
        if marker:
            x, y = marker
            if row['center']:
                draw.line((*marker, *row['center']), fill='gold', width=1)
            draw.rectangle((x - 7, y - 7, x + 7, y + 7), outline='black',
                           width=4)
            draw.rectangle((x - 6, y - 6, x + 6, y + 6), outline='gold',
                           width=2)
    for row in reversed(rows):
        x, y = row['center']
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline='black', width=4)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline='cyan', width=2)
        label = f"#{row['index']}  {row['distance']:.1f}"
        draw.text((min(x + 9, image.width - 90), max(y - 18, 2)),
                  label, fill='white', stroke_fill='black', stroke_width=2)
    with path.open('xb') as output:
        image.save(output, format='PNG')


def display(report):
    """Show world coordinates and top-left pixel coordinates."""
    print(report['source'], report['counts'], 'eye', vector(report['eye']))
    for row in report['lights']:
        pixel = vector(row['center']) if row['center'] else 'offscreen'
        weight = (f" weight@2 {row['weight_at_2']:.4g}"
                  if 'weight_at_2' in row else '')
        print(f"#{row['index']} {vector(row['position'])} "
              f"distance {row['distance']:.2f} range {row['range']:.2f} "
              f"pixel {pixel} RGB {vector(row['diffuse'])} "
              f"attenuation {vector(row['attenuation'])}{weight}")
        if 'mesh' in row:
            print('  Mesh offset', vector(row['mesh']['offset']))


def vector(values):
    return '(' + ', '.join(f'{v:.3f}' for v in values) + ')'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=pathlib.Path)
    parser.add_argument('--source', choices=SOURCES, default='cluster',
                        help='cluster for pixels, lamps for GI, lights for '
                        'world instances')
    parser.add_argument('--near', type=float, help='maximum camera distance')
    parser.add_argument('--mesh', metavar='HEX', type=lambda s: int(s, 16),
                        help='compare with the nearest matching mesh in range')
    parser.add_argument('--png', type=pathlib.Path,
                        help='new overlay PNG (requires Pillow)')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    if args.near is not None and (
            not math.isfinite(args.near) or args.near <= 0):
        parser.error('Expected a positive distance')
    if args.mesh is not None and not 0 < args.mesh < 2**64:
        parser.error('Expected a nonzero 64-bit mesh hash')
    try:
        with args.scene.open('rb') as stream:
            scene = plistlib.load(stream)
        report = inspect(scene, args.source, args.near, args.mesh)
        if args.png:
            overlay(scene, report, args.png)
        if args.json:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            display(report)
    except (OSError, ValueError, plistlib.InvalidFileException) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
