"""Build a Bastok Markets crate and shop door overlay from a local world pack.

Run python3 tools/pbr/joinery.py --game GAME --base WORLD_PACK --out PACK.
Use Pillow and NumPy. For the restored crate guide, add PyTorch and pass
--weights realesr-general-x4v3.pth. The default uses the original boards.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position
from pbr import world_check  # pylint: disable=wrong-import-position


@dataclasses.dataclass(frozen=True)
class Atlas:
    """Identify a reviewed mesh and its rectangle in original texels."""

    texture: int
    mesh: int
    side: int
    box: tuple

    def size(self, skip=0):
        return (self.side * 8) >> skip

    def region(self, skip=0):
        return tuple((v * 8) >> skip for v in self.box)


CRATE = Atlas(0xbed05762455b12cc, 0xc28daed1740a112a, 256, (128, 112, 192, 192))
DOOR = Atlas(0x3b437b1f777bdcbe, 0x57aa801456624aa9, 128, (0, 0, 64, 112))
PACK = dict(name='Bastok joinery', priority=181, version=1,
            materials_dir='materials')
MAPS = {'albedo': (0, 98), 'normal': (1, 83), 'orm': (2, 98)}


def _crate_pixels(path):
    # Pillow rounds BC2 endpoints the same way as the captured client texture.
    side = CRATE.side
    for kind, _, data in zone.mdl.walk_dat_chunks(Path(path).read_bytes()):
        if kind != 0x20 or len(data) < 69 + side * side:
            continue
        if data[57:61] != b'3TXD' or struct.unpack_from(
                '<ii', data, 21) != (side, side):
            continue
        blocks = data[69:69 + side * side]
        fourcc = int.from_bytes(b'DXT3', 'little')
        if zone.mdl.hash_tex(side, side, fourcc, blocks) == CRATE.texture:
            return Image.frombytes('RGBA', (side, side), blocks, 'bcn', 2)
    raise ValueError('Missing crate BC2 texture')


def source(game):
    """Require both reviewed pairs in the local zone before using their UVs."""
    path = zone.resolve_zone_dat(game, 235)
    if not path:
        raise ValueError('Cannot resolve Bastok Markets')
    _, models, textures, _ = zone.load_zone_dat(path)
    targets = {atlas.mesh: atlas for atlas in (CRATE, DOOR)}
    found = {}
    for model in models.values():
        for sub in model['subs']:
            atlas = targets.get(sub['mesh_hash'])
            if not atlas or sub['flags']:
                continue
            texture = textures.get(sub['tex_key'])
            match = (atlas.texture, atlas.side, atlas.side)
            if texture and texture[:3] == match:
                found[atlas] = sub
    if len(found) != len(targets):
        raise ValueError('Missing Bastok crate or door texture and mesh pair')
    return _crate_pixels(path).crop(CRATE.box), found[DOOR]


def merge(base, fresh, side, box, fmt, cropped):
    """Copy complete BC blocks from the top left of a crop or full sheet.

    Stop before a mip mixes an updated block with another part of the sheet.
    The old header, remaining blocks and coarse mips stay byte identical.
    """
    x, y, right, bottom = box
    if (not 0 <= x < right <= side or not 0 <= y < bottom <= side or
            side & (side - 1) or any(v % 4 for v in box)):
        raise ValueError('Expected an aligned rectangle in a square atlas')
    width, height = right - x, bottom - y
    size = (width, height) if cropped else (side, side)
    world_check.check_map(base, (side, side), fmt)
    world_check.check_map(fresh, size, fmt)
    dest = bytearray(base.read_bytes())
    src = fresh.read_bytes()
    dst_off = src_off = 148
    while not any(v % 4 for v in (x, y, width, height)):
        stride, rows = (width, height) if cropped else (side, side)
        for row in range(height // 4):
            start = dst_off + ((y // 4 + row) * (side // 4) + x // 4) * 16
            pos = src_off + row * (stride // 4) * 16
            count = width // 4 * 16
            dest[start:start + count] = src[pos:pos + count]
        dst_off += side * side
        src_off += stride * rows
        x, y = x // 2, y // 2
        width, height, side = width // 2, height // 2, side // 2
    return dest


def _image(data):
    return Image.fromarray(np.uint8(np.clip(data + .5, 0, 255)))


def _ease(value, low=0, high=1):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _warp(data, offset):
    height, width = data.shape
    y = np.arange(height)[:, None] + offset
    i = np.floor(y).astype(int)
    j = np.arange(width)[None, :]
    f = y - i
    return data[i % height, j] * (1 - f) + data[(i + 1) % height, j] * f


def _fibres(size):
    width, height = size
    rng = np.random.default_rng(CRATE.texture)

    def noise(sx, sy):
        field = rng.standard_normal((round(height / sy), round(width / sx)))
        image = Image.fromarray(field.astype(np.float32))
        return np.array(image.resize(size, Image.Resampling.BICUBIC))

    along = noise(105, 30) * 1.5 + noise(52, 13) * .56
    along += noise(22, 6) * .19
    along += .7 * noise(150, 42) * 1.6
    splinters = _warp(noise(17, 1.85), along)
    grain = _warp(noise(54, 4.8), along)
    pits = noise(2, 2)
    tear = _ease((-1.12 - splinters - .21 * pits) * 1.4)
    fine = .64 * splinters + .38 * grain + .25 * pits
    return grain, pits, tear, fine, noise(6, 4)


def crate_maps(base, guide):
    """Follow the painted joints. Match the lid and front colors separately."""
    base = base.crop(CRATE.region()).convert('RGB')
    grain, pits, tear, fine, flecks = _fibres(base.size)
    guide = np.array(guide.resize(base.size, Image.Resampling.LANCZOS),
                     dtype=float)
    value = guide @ np.array([.25, .65, .1])
    y, x = np.indices(value.shape)
    joint_y = np.minimum.reduce([np.abs(y - k) for k in (164, 347, 476, 603)])
    joint_x = np.where(y > 347, np.minimum(np.abs(x - 26), np.abs(x - 484)),
                       1000)
    edge = np.minimum(joint_x, joint_y) + .27 * pits + .3 * grain
    inner = 1 - _ease((edge - .5) / 1.65)
    bevel = 1 - _ease((edge - .95) / 4.7)
    worn = np.exp(-((edge - 4.7) / 2.1)**2) * (1 + .5 * np.tanh(pits))
    dent = _ease((np.maximum(0, 88 - value) - 8) / 35)
    binding = _ease((y - 342) / 8) * (1 - _ease((y - 604) / 6))
    frame = np.maximum(np.minimum(x, base.width - x) - 8, 0)
    rim = np.minimum(frame, np.abs(np.abs((y % 320) - 160) - 152))
    lip = np.exp(-((rim - 3.4) / 2.8)**2) * binding
    chipped = _ease((-pits - .74 * flecks - .5 * grain - .7) / 1.55)
    edge_wear = (lip * (.11 + .26 * chipped) +
                 worn * (.085 + .18 * chipped) + inner * .165)
    fibre = .096 * fine - .094 * tear + .7 * (.029 * pits + .035 * flecks)
    gain = 1 + 1.24 * (fibre - .43 * inner - .12 * bevel + .085 * worn)
    gain += .7 * edge_wear
    color = np.array(base, dtype=float)
    rgb = (.18 * color + .82 * guide) * gain[:, :, None]
    for panel in (slice(0, 320), slice(320, 640)):
        target = color[panel].mean(axis=(0, 1))
        rgb[panel] *= target / np.maximum(rgb[panel].mean(axis=(0, 1)), 1e-6)
    height = (fibre * 1.95 - .18 * tear - .86 * bevel - .53 * inner +
              .11 * worn - .18 * dent)
    height -= .7 * (.52 * lip + .3 * chipped * bevel)
    dy, dx = np.gradient(height)
    normal = np.stack([-dx, dy, np.ones_like(dy)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    ao = np.clip(.996 - .27 * inner - .13 * bevel - .065 * tear -
                 .03 * dent, .5, 1.)
    rough = np.clip(.648 - .038 * fine + .14 * bevel - .035 * worn +
                    .055 * dent + .022 * grain, .46, .89)
    orm = np.stack([ao, rough, np.zeros_like(rough)], axis=-1)
    return dict(albedo=_image(rgb), normal=_image(127.5 + 127.5 * normal),
                orm=_image(orm * 255))


def _blur(data, radius, axis):
    width = 2 * radius + 1
    lines = np.moveaxis(data, axis, 0)
    pad = [(radius + 1, radius), (0, 0)]
    sums = np.pad(lines, pad, mode='reflect').cumsum(0, dtype='float64')
    return np.moveaxis((sums[width:] - sums[:-width]) / width, 0, axis)


def _soft(data, rx, ry=None, passes=2):
    ry = rx if ry is None else ry
    for _ in range(passes):
        data = _blur(_blur(data, rx, 1), ry, 0)
    return data.astype(np.float32)


def _mirror(data, x, y):
    def coord(v, size):
        k = v.astype(int) % (size * 2)
        return np.minimum(k, 2 * size - 1 - k)

    height, width = data.shape
    return data[coord(y, height), coord(x, width)]


def _door_grain(light, x, y, horizontal):
    # Sample the leaf's own fibres at two scales. Rotate them on the rails.
    detail = light - _soft(light, 6, 2)
    local = np.clip(detail, -10, 10)
    fibres = _soft(local, 1, 5)[160:422, 132:264]
    fibres = (fibres - fibres.mean()) / max(fibres.std(), 1)
    warp = _soft(light, 6, 10) - _soft(light, 16, 24)
    cross = np.clip(warp * .21, -2.5, 2.5)
    u = x * (1 - horizontal) + y * horizontal
    v = y * (1 - horizontal) + x * horizontal
    g1 = _mirror(fibres, 2.13 * u + cross, 1.07 * v + 60)
    g2 = _mirror(fibres, 3.38 * u - cross, 1.68 * v - 4)
    return _soft(np.clip(.77 * g1 + .56 * g2, -2, 2), 1, 1, 1)


def _door_masks(light):
    y, x = np.indices(light.shape, dtype=np.float32)

    def rect(left, top, right, bottom, width=4):
        return (_ease(x, left - width, left) * _ease(x, right + width, right) *
                _ease(y, top - width, top) * _ease(y, bottom + width, bottom))

    # These rectangles follow the painted fittings at 8x scale.
    valid = rect(2, 3, 506, 891)
    panels = rect(116, 77, 433, 448) + rect(123, 563, 440, 762)
    trim = rect(96, 58, 456, 470, 6) + rect(100, 531, 457, 798, 6)
    filtered = _soft(light, 1)
    rim = trim * _ease(filtered, 131, 170)
    iron = (rect(64, 159, 97, 243) + rect(64, 594, 97, 679) +
            rect(464, 409, 508, 465) + rect(67, 859, 491, 887) +
            rect(73, 0, 95, 26) + rect(483, 0, 505, 29) +
            rect(9, 69, 58, 126))
    ring_area = rect(239, 308, 325, 384)
    dark = _ease(filtered, 114, 65)
    ring = _soft(ring_area * np.maximum(dark, _ease(light, 153, 184)), 1)
    hardware = np.clip(iron + ring, 0, 1)
    center = rect(277, 78, 287, 448) + rect(277, 562, 287, 765)
    seam = np.clip(center * dark * (1 - ring_area), 0, 1)
    exclude = np.maximum.reduce([hardware, ring_area, seam, rim])
    wood = valid * (1 - exclude) * _ease(light, 16, 58)
    rails = rect(78, 471, 448, 538) + rect(65, 796, 451, 855)
    grain = _door_grain(light, x, y, rails) * wood * (.8 + .26 * panels)
    return grain, wood, hardware, iron, ring, seam, rim


def _door_pixels(path):
    side = DOOR.size()
    with Image.open(path) as source_map:
        image = source_map.convert('RGB').resize((side, side),
                                                 Image.Resampling.BICUBIC)
    return np.array(image, dtype=np.float32)


def door_maps(base):
    """Separate wood, raised fittings and inset seams on the original doors."""
    albedo = _door_pixels(base['albedo'])
    light = albedo @ np.array([.26, .65, .09], np.float32)
    grain, wood, hardware, iron, ring, seam, rim = _door_masks(light)
    broad = light - _soft(light, 7)
    clean = np.clip(light - _soft(light, 2), -15, 15)
    boost = wood * np.clip(clean * .90 + .34 * broad, -15, 15)
    boost += hardware * np.clip(.6 * broad, -20, 18)
    edge = _soft(hardware, 4)
    boost += np.clip(edge - _soft(hardware, 10), -.6, .6) * 24
    albedo *= 1 + (.75 * (.084 * grain + boost / 128))[:, :, None]

    # Estimate relief independently of the painted edge highlights.
    height = .17 * grain + .014 * wood * np.clip(broad, -16, 16)
    height += 1.45 * _soft(rim, 2) + .8 * _soft(iron, 2)
    height += 2.80 * _soft(ring, 2) - 1.40 * _soft(seam, 1)
    height += .013 * clean * hardware
    dy, dx = np.gradient(height)
    xy = _door_pixels(base['normal'])[:, :, :2] / 127.5 - 1
    xy *= 1 - (.38 * .74 * hardware)[:, :, None]
    xy += .74 * np.stack([-dx, dy], axis=2)
    vectors = np.dstack([xy, np.ones_like(dx)])
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)

    orm = _door_pixels(base['orm'])
    ao = orm[:, :, 0] / 255
    rough = orm[:, :, 1] / 255
    cavity = np.clip(edge - hardware, 0, 1)
    ao *= 1 - .74 * (.55 * cavity + .19 * seam)
    rough += .72 * wood * (.67 - .042 * grain - rough)
    rough += rim * (.57 - rough)
    rough += hardware * (.47 - .10 * _ease(light, 59, 175) - rough)
    plate = .24 * hardware * (.64 + .36 * _ease(light, 50, 170))
    return dict(albedo=_image(albedo), normal=_image((vectors + 1) * 127.5),
                orm=_image(np.dstack([ao, rough, plate]) * 255))


def bevel_mask(data, mesh):
    """Mark the upper panel bevel on both sides of the animated leaves."""
    faces = set()
    for a, b, c, d in (((61, 51), (8, 51), (63, 53), (6, 53)),
                       ((8, 52), (56, 52), (6, 53), (59, 54))):
        faces.add(frozenset((a, b, c)))
        faces.add(frozenset((b, c, d)))
    for tri in mesh['tris']:
        uv = (mesh['verts'][i][3] for i in tri)
        faces.discard(frozenset((u * DOOR.side, v * DOOR.side) for u, v in uv))
    if faces:
        raise ValueError('Missing door bevel triangles')

    # Each mode 6 block covers two original texels. Pad the bevel to
    # whole blocks. Only the top mip supplies the mask.
    side = DOOR.size(MAPS['orm'][0])
    for y in range(96, 112, 4):
        for x in range(8, 128, 4):
            offset = 148 + (y // 4 * (side // 4) + x // 4) * 16
            word, = struct.unpack_from('<Q', data, offset)
            if word & 0x7f != 0x40:
                raise ValueError('Expected a BC7 mode 6 door block')
            # Two 7-bit alpha endpoints follow the mode and RGB endpoints.
            # Re-encoding can shift RGB through the shared palette indices.
            word &= ~(0x3fff << 49)
            struct.pack_into('<Q', data, offset, word)


def _base(folder, atlas):
    key = f'{atlas.texture:016x}'
    params = (folder / f'{key}.mat').read_text(encoding='utf-8')
    alpha = [s for s in params.splitlines() if s.startswith('keep_alpha=')]
    if alpha != ['keep_alpha=1']:
        raise ValueError(f'Expected original alpha in {key}.mat')
    maps = {}
    for kind, (skip, fmt) in MAPS.items():
        size = atlas.size(skip)
        path = folder / f'{key}_{kind}.dds'
        world_check.check_map(path, (size, size), fmt)
        maps[kind] = path
    return params, maps


def _encode(cooker, atlas, kind, base, image, dest, mesh):
    skip, fmt = MAPS[kind]
    with tempfile.TemporaryDirectory() as work:
        fresh = Path(work) / 'patch.dds'
        steps.encode(cooker, image, kind, fresh, skip)
        data = merge(base, fresh, atlas.size(skip), atlas.region(skip), fmt,
                     atlas == CRATE)
        if mesh and kind == 'orm':
            bevel_mask(data, mesh)
        dest.write_bytes(data)


def _write(folder, cooker, atlas, base, images, params, mesh=None):
    # Only the static crate has a per-mesh binding. The game draws both leaves.
    key = f'{atlas.texture:016x}'
    if atlas == CRATE:
        key += f'-{atlas.mesh:016x}'
        setting = 'face_normal=0.78'
    else:
        setting = 'door_bevel_mask=1'
    prefix = setting.partition('=')[0] + '='
    lines = [s for s in params.splitlines() if not s.startswith(prefix)]
    params = '\n'.join(lines + [setting, ''])
    (folder / f'{key}.mat').write_text(params, encoding='utf-8')
    for kind, image in images.items():
        dest = folder / f'{key}_{kind}.dds'
        _encode(cooker, atlas, kind, base[kind], image, dest, mesh)


def build(game, base, out, cooker, weights=None):
    """Publish a complete overlay in a new folder outside both inputs."""
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, base, out = game.resolve(), base.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game) or out.is_relative_to(base):
        raise ValueError('Choose a new output outside the game and world pack')
    crate_params, crate_base = _base(base / 'materials', CRATE)
    door_params, door_base = _base(base / 'materials', DOOR)
    boards, door = source(game)
    guide = boards.convert('RGB')
    if weights:
        from pbr import world_guide  # pylint: disable=import-outside-toplevel
        row = dict(finish='wood', tileable='0', protect='')
        params = world_guide.load(weights, 'cpu')
        guide = world_guide.restore(boards, row, params)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        result = Path(work) / 'pack'
        folder = result / 'materials'
        folder.mkdir(parents=True)
        with Image.open(crate_base['albedo']) as image:
            images = crate_maps(image, guide)
        _write(folder, cooker, CRATE, crate_base, images, crate_params)
        _write(folder, cooker, DOOR, door_base, door_maps(door_base),
               door_params, door)
        (result / 'pack.json').write_text(json.dumps(PACK, indent=2),
                                          encoding='utf-8')
        result.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True,
                        help='Root of the compact world pack')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--cooker', type=Path, help='Prebuilt texture cooker')
    args = parser.parse_args()
    cooker = args.cooker.resolve() if args.cooker else pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.game, args.base, args.out, cooker, args.weights)
    except (ImportError, OSError, ValueError,
            subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
