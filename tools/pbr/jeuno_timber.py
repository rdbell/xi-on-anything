"""Restore the wooden leaves and iron fittings on Jeuno's doors.

The world pack protects these two sheets. Read the originals from the
local game with --game or FFXI_GAME.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pbr_cook  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position
from pbr import steps  # pylint: disable=wrong-import-position

_SCALE = 8
_UPPER = '82a2cf9ff4be9740'
_LOWER = '85b8dbbec5a66f58'
_SHOP = '28c98d1084182739'
SHEETS = {_UPPER: (256, 128), _LOWER: (128, 256)}
_LEAVES = {
    _UPPER: ('door_cho', 'door_ins', 'door_min', 'door_ksr', 'door_shp'),
    _LOWER: ('door01', 'door02'),
}
_PACK = dict(name='Jeuno doors', version=1, priority=224,
             materials_dir='materials')
_SETTINGS = """normal_scale=1.00
roughness_scale=0.94
metallic_scale=1.00
spec_boost=0.58
pom_scale=0.000
wet_zone=0.00
antitile=0
keep_alpha=1
fixed_albedo=1
"""


def _smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _image(values):
    return Image.fromarray(np.uint8(np.clip(values + .5, 0, 255)))


def _noise(rng, shape, sx, sy):
    h, w = shape
    grid = (max(2, round(h / sy)), max(2, round(w / sx)))
    data = rng.standard_normal(grid, dtype=np.float32)
    image = Image.fromarray(data).resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(image)


def _grain(shape, seed, width=1.):
    """Bend fine fibres and wider growth rings around the same knot."""
    h, w = shape
    rng = np.random.default_rng(seed)

    def field(sx, sy):
        return _noise(rng, shape, sx, sy)

    y, x = np.indices(shape, np.float32)
    warp = x + 3.2 * field(76, 143) + .87 * field(34, 68)
    cx, cy = rng.uniform(.22, .78, 2) * (w, h)
    knot = np.exp(-((x - cx) / 23)**2 - ((y - cy) / 59)**2)
    warp += (x - cx) * .72 * knot
    index = np.floor(warp).astype(int)
    t = warp - index
    row = np.arange(h)[:, None]

    def sample(sx, sy):
        data = field(sx, sy)
        a = data[row, index % w]
        return a + t * (data[row, (index + 1) % w] - a)

    early = sample(7 * width, 157)
    fine = sample(1.7 * width, 30)
    band = np.sin(.54 * warp / width + .93 * early + 2.2 * field(39, 250))
    pores = _smooth(-fine - .32 * field(2, 3) - .93)
    dark = _smooth((-band - .82) * 5) + .66 * knot**3
    return .55 * early + .49 * fine + .2 * band - .55 * dark, pores


def _rect(x, y, left, top, right, bottom):
    """Return the distance inside a fitting in original texels."""
    return np.minimum(np.minimum(x - left, right - x),
                      np.minimum(y - top, bottom - y))


def _nearest(value, lines):
    return np.minimum.reduce([abs(value - line) for line in lines])


def _upper(x, y, left):
    """Follow the painted panels, glazed lights and the inn's meeting stile."""
    joint = 100.
    metal = np.full_like(x, -100.)
    pane, rail, tone = -100., False, 1.
    if left == 52:
        joint = _nearest(x, (58, 67, 77, 84))
    elif left == 92:
        joint = abs(x - 123.65)
        metal = _rect(x, y, 102, 54, 116, 67)
        pane = _rect(x, y, 105, 57, 113, 64)
        tone = .95
    elif left == 132:
        joint = abs(_rect(x, y, 138.8, 33.5, 165.2, 121.5))
        for top, bottom in ((39.5, 69.5), (74.5, 81.5), (86.5, 116.5)):
            d = _rect(x, y, 143.5, top, 160.5, bottom)
            joint = np.minimum(joint, abs(d + .7))
        rail = ((y < 34) | (y > 121) | (abs(y - 72) < 2) |
                (abs(y - 84) < 2)) & (abs(x - 152) < 14)
        tone = 1.26
    elif left == 172:
        metal = _rect(x, y, 182, 42, 200, 55.5)
        pane = _rect(x, y, 185.5, 44.7, 196.5, 52.4)
        joint = abs(y - 118)
    else:
        joint = abs(_rect(x, y, 216.8, 32.4, 247, 123.5))
        metal = _rect(x, y, 225, 36.7, 238, 76.5)
        pane = _rect(x, y, 228, 39.8, 235.2, 72.7)
        rail = (y < 32) | (y > 124)
        tone = .89
    return joint, metal, pane, rail, tone


def _lower(x, y, left, top):
    """Keep the iron straps and both halves of each lock clear of grain."""
    if top == 0:
        joints = (13.5, 22.5, 30.5)
        metal = -_rect(x, y, 5.5, 5.8, 38.5, 123.5)
        corner = np.maximum(0, x - 5.6)
        chamfer = np.minimum(y - 61.6 - corner, 88.9 - y - 1.2 * corner)
        lock = np.minimum(9.6 - x, chamfer)
        metal = np.maximum(np.maximum(metal, 3 - abs(y - 92)), lock)
        pane, tone = -100., .96
    elif left == 0:
        joints = (5.5, 13.5, 22.5, 34.5, 41.5)
        hinge = np.minimum(4.25 - x, abs(y - 208.5) - 20)
        hinge = np.minimum(hinge, 31 - abs(y - 208.5))
        lock = x - 41.5 - abs(y - 224) / 3
        metal = np.maximum(hinge, np.maximum(x - 43.6, lock))
        row = _nearest(y, (184.5, 208.5, 232.5))
        peep = np.maximum(abs(x - 22.5), row)
        metal = np.maximum(metal, 4.5 - peep)
        pane = 2.7 - peep
        tone = .79
    else:
        joints = (69.5, 77.5, 86.5, 98.5, 106.5, 113.5)
        strap = _nearest(y, (138.5, 186.5, 233.5))
        cross = np.maximum(2.9 - strap, 5.6 - np.hypot(x - 88.5, strap))
        end = np.maximum(69.4 - x, x - 109.1)
        metal = np.maximum(cross, np.minimum(end, 5.6 - strap))
        metal = np.maximum(metal, np.maximum(y - 243.5, x - 121.4))
        metal = np.maximum(metal, _rect(x, y, 77.7, 146.8, 100, 164))
        pane = _rect(x, y, 81.1, 149.5, 96.8, 161.1)
        tone = .77
    return _nearest(x, joints), metal, pane, False, tone


def _stud_distance(x, y, left, top):
    """Use the paired light and dark dots to locate each rivet."""
    if top == 0:
        v = _nearest(y, (5, 13, 22, 31, 40, 49, 58, 67, 76, 85, 94,
                         103, 113, 122))
        d = np.hypot(_nearest(x, (2.5, 41.5)), v)
        d = np.where((x < 5) & (abs(y - 75) < 13), 20., d)
        ends = np.hypot(_nearest(x, (5.5, 14.5, 22.5, 30.5, 38.5)),
                        _nearest(y, (2, 125)))
        bar = np.hypot(_nearest(x, (10.5, 21.5, 32.5)), y - 91)
        d = np.minimum(np.minimum(d, ends), bar)
    elif left == 0:
        d = np.hypot(x - 45.5, _nearest(y, (167, 176, 185, 194, 203, 212,
                                           239, 248)))
        hinge = np.hypot(x - 2.5, _nearest(y, (180, 187, 230, 237)))
        d = np.minimum(d, hinge)
    else:
        d = np.hypot(_nearest(x, (66.5, 88.5, 111.5)),
                     _nearest(y, (135, 142, 182, 189, 229, 236)))
        foot = np.hypot(_nearest(x, (66.5, 77.5, 88.5, 99.5, 111.5)),
                        _nearest(y, (245, 253)))
        d = np.minimum(d, foot)
    return d


def _inn_glass(rgb, color, x, y):
    """Keep the tint and the slant of the highlight in the tiny panes."""
    u, v = x - 109, y - 60.5
    side, end = 5 - abs(u), 4.5 - abs(v)
    inside = np.minimum(side, end)
    tint = rgb[inside > 1.6].mean(axis=0)
    trim = rgb[(inside < -.7) & (inside > -1.55)].mean(axis=0)
    shade = np.where(side < end, -.65 * np.sign(u), -np.sign(v))
    joint = np.exp(-((side - end) / .14)**2)
    bevel = np.exp(-((inside - .27) / .18)**2)
    edge = .59 - .16 * shade + bevel * (.73 - .35 * shade) - .18 * joint
    edge += .34 * np.exp(-((inside + .86) / .28)**2) * (.92 + .73 * shade)
    edge += .50 * _smooth(-inside * 2)
    edge -= .26 * np.exp(-((inside + .23) / .22)**2)
    frame = edge[..., None] * trim

    ripple = _noise(np.random.default_rng(int(_UPPER, 16)), x.shape, 6, 5)
    wave = v + .27 * u - .35 + .11 * ripple
    glint = .29 * np.exp(-(wave / .95)**2)
    glint += .23 * np.exp(-((wave + .48) / .22)**2)
    glass = .86 + .018 * v + .037 * ripple
    glass += glint * np.exp(-((u + 1) / 2.6)**2)
    glass += .27 * np.exp(-((inside - 1.4) / .18)**2) * (1 - .65 * shade)
    glass -= .32 * np.exp(-((inside - 1.02) / .40)**2)
    pane = (tint * .90 + .10 * rgb) * glass[..., None]
    mask = _smooth((inside - .84) * 3.8)[..., None]
    inset = frame + (pane - frame) * mask
    return color + (inset - color) * _smooth((inside + 1.77) * 5)[..., None]


def _ridge(d, width):
    return np.exp(-(d / width)**2)


def _rivet(d):
    """Catch light on the crown and keep a dark seat around the pin."""
    crown = _ridge(d, .61)
    slope = np.gradient(crown, axis=0) * _SCALE
    cap = (.42 + .98 * crown + .57 * slope) * _smooth((1.06 - d) * 5)
    return cap - .54 * _ridge(d - 1.08, .33)


def _peepholes(rgb, color, x, y, pane, wear):
    """The sloping sills pick up light below the three square openings."""
    u = x - 22.5
    v = (y - 184.5 + 12) % 24 - 12
    side = np.where(abs(u) > abs(v), .38 * np.sign(u), np.sign(v))
    joint = _ridge(abs(u) - abs(v), .15)
    edge = pane + 1.8 + .055 * wear
    tone = .82 + .34 * side + .073 * wear - .27 * joint
    tone += (.84 - .36 * side) * _ridge(edge - .24, .18)
    tone += (.60 + .46 * side) * _ridge(edge - 1.32, .27)
    tone -= .40 * _ridge(edge - .61, .20) + .33 * _ridge(pane + .1, .18)
    trim = rgb[(pane < -.3) & (pane > -1.6)].mean(axis=0)
    rim = (.49 * rgb + .51 * trim) * tone[..., None]
    mask = _smooth((pane + 1.97) * 5) * _smooth((.12 - pane) * 5)
    return color + .94 * (rim - color) * mask[..., None]


def _latch(x, y, wear):
    """Follow the chamfer of the split lock right up to the meeting edge."""
    v = y - 224
    edge = np.minimum(x - 41.5 - abs(v) / 3, 6.4 - abs(v)) + .05 * wear
    tone = .24 * _smooth((edge + .1) * 4)
    tone += (.67 - .46 * np.sign(v)) * _ridge(edge - .40, .26)
    tone -= .39 * _ridge(edge - .88, .21) + .43 * _ridge(edge + .18, .3)
    tone += .19 * _ridge(edge - 1.22, .17)
    tone += .41 * _ridge(x - 47.26, .18)
    return tone - .57 * _smooth((x - 47.35) * 2)


def _straps(x, y, pins):
    """The broad opening has smaller nails than the three strap bosses."""
    side = _nearest(x, (79.5, 98.5))
    end = np.minimum(side, _nearest(x, (85.5, 92.5)))
    u = np.where(abs(y - 155.65) > 3, end, side)
    nail = np.hypot(u, _nearest(y, (148.75, 155.65, 162.55)))
    boss = 5.6 - np.hypot(x - 88.5, _nearest(y, (138.5, 186.5, 233.5)))
    slot = _rect(x, _nearest(y, (139, 186, 233)), 85, -1, 92, 1)
    tone = .33 * _ridge(boss - .28, .25) - .32 * _ridge(boss + .13, .24)
    tone += .44 * _ridge(slot + .24, .23) - .54 * _smooth((slot + .02) * 4)
    return tone + _rivet(np.minimum(pins, nail * 1.32))


def _pull(rgb, color, x, y):
    """Both faces of the ring reuse one narrow strip for every segment."""
    u, v = x - 124.8, y - 150.5
    slot = _rect(x, y, 123.9, 144.3, 125.8, 148.7)
    pins = np.hypot(abs(u) - 1.49, abs(v) - 10)
    mount = 1.10 + .56 * _ridge(abs(v) - 12.25, .54) + _rivet(pins * 1.19)
    mount += .77 * _ridge(abs(u) - 2.55, .36)
    mount -= .32 * _ridge(abs(u) - 1.92, .32)
    mount += .48 * _ridge(slot + .29, .23) - .90 * _smooth((slot + .14) * 4)
    ring = 1.04 + 1.03 * _ridge(u - .43, .81) + .31 * _ridge(u + .72, .55)
    gleam = np.where(y < 177, mount, ring)
    tint = rgb[(x > 123) & (y > 198) & (y < 213)].mean(axis=0)
    steel = (.61 * rgb + .39 * tint) * [1.05, 1., .93]
    steel *= gleam[..., None]
    along = _smooth((y - 190) / 8) * _smooth((222 - y) / 9)
    mask = _smooth((x - 121.6) * 4) * (along + _smooth((177 - y) / 7))
    return color + .85 * (steel - color) * mask[..., None]


def _ironwork(rgb, color, x, y, left, metal, pane, pins):
    """Bake worn highlights into the colour sampled by the moving leaves."""
    rng = np.random.default_rng((int(_LOWER, 16), left))
    wear = _noise(rng, x.shape, 3, 4)
    patina = _noise(rng, x.shape, 11, 9)
    if left:
        color = _pull(rgb, color, x, y)
        tone = _straps(x, y, pins)
        metal = np.minimum(metal, -pane)
        mask = x < 121
    else:
        color = _peepholes(rgb, color, x, y, pane, wear)
        tone = _latch(x, y, wear) + _rivet(pins)
        mask = pane < -2
    dy, dx = np.gradient(metal)
    edge = metal + .064 * wear
    tone += (.51 + 4.6 * dy + 1.6 * dx) * _ridge(edge - .27, .26)
    tone -= .24 * _ridge(edge - .67, .20)
    tone += .11 * _ridge(edge - .96, .16)
    tone += .051 * wear + .057 * patina - .13 * _smooth(-wear - .8)
    tint = rgb[mask & (metal > .8)].mean(axis=0)
    steel = (.61 * rgb + .39 * tint) * [1.08, 1., .92]
    iron = steel * (.834 + tone)[..., None]
    blend = .82 * _smooth((metal + .12) * 5) * mask
    return color + (iron - color) * blend[..., None]


def _surface(key, guide, box):
    left, top = box[:2]
    rgb = np.asarray(guide.crop(tuple(v * _SCALE for v in box)), np.float32)
    y, x = (np.indices(rgb.shape[:2], dtype=np.float32) + .5) / _SCALE
    x += left
    y += top
    if key == _UPPER:
        joint, metal, pane, rail, tone = _upper(x, y, left)
        studs = 0.
    else:
        joint, metal, pane, rail, tone = _lower(x, y, left, top)
        pins = _stud_distance(x, y - .8, left, top)
        studs = _ridge(pins, .82) - .35 * _ridge(pins - 1.1, .33)
    seed = int(key, 16), left, top
    width = 1.87 if key == _LOWER and top else 1.
    grain, pores = _grain(x.shape, seed, width)
    if width > 1:
        grain *= .79
        pores *= .67
    if np.any(rail):
        along, pits = _grain(x.T.shape, seed)
        grain = np.where(rail, along.T, grain)
        pores = np.where(rail, pits.T, pores)

    iron = _smooth(.5 + metal * 3)
    face = 1 - _smooth(.5 + pane * 3)
    wood = (1 - iron) * face
    seam = np.exp(-(joint / .31)**2) * wood
    bevel = np.exp(-(joint / .77)**2) * wood
    lip = np.exp(-((joint - .65) / .27)**2) * wood
    rim = np.exp(-((metal - .28) / .28)**2) * face
    dirt = np.exp(-((metal + .3) / .43)**2) * wood
    height = wood * (.18 * grain - .24 * pores)
    height += (2.7 + 2.9 * studs) * iron * face - 1.75 * bevel - .82 * seam
    height += .51 * lip + .46 * rim - .58 * dirt
    dy, dx = np.gradient(height)
    normal = np.dstack((-dx, dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    ao = .99 - .14 * pores * wood - .27 * seam - .12 * bevel - .18 * dirt
    rough = .66 - .042 * grain * wood + .14 * seam - .22 * iron - .09 * rim
    orm = np.dstack((ao, rough, .53 * iron * face))

    # Moving leaves share the colour map. Only the stationary shop can
    # bind its own normal and ORM maps without relighting the wall notices.
    trim = .16 if key == _UPPER or top == 0 else -.18
    if key == _LOWER and left == 64:
        # The right strip wraps around both the ring and its mount.
        polish = np.exp(-((x - 125.3) / .68)**2)
        trim += _smooth((x - 121.4) * 2) * (.30 + .31 * polish)
    gain = 1 + wood * (tone - 1 + .165 * grain - .125 * pores + .028)
    gain += .22 * lip - .26 * seam - .095 * bevel - .22 * dirt
    gain += (trim + .41 * studs) * iron * face + .34 * rim
    gain += (.19 * dy + .085 * dx) * face
    color = rgb * gain[..., None] * (1 + wood[..., None] * [.05, 0., -.09])
    color += (iron * face)[..., None] * [6., 2., -3.]
    if key == _UPPER and left == 92:
        color = _inn_glass(rgb, color, x, y)
    elif key == _LOWER and top:
        color = _ironwork(rgb, color, x, y, left, metal, pane, pins)
    return _image(color), _image((normal + 1) * 127.5), _image(orm * 255)


def maps(key, source):
    """Follow only the door panels on the original RGBA sheet."""
    if source.size != SHEETS.get(key) or source.mode != 'RGBA':
        raise ValueError('Unexpected Jeuno door sheet')
    size = tuple(d * _SCALE for d in source.size)
    guide = source.convert('RGB').resize(size, Image.Resampling.BICUBIC)
    result = dict(albedo=guide.copy(),
                  normal=Image.new('RGB', size, (128, 128, 255)),
                  orm=Image.new('RGB', size, (255, 179, 0)))
    if key == _UPPER:
        panels = [(x, 28, x + 40, 128) for x in range(52, 252, 40)]
    else:
        panels = [(0, 0, 44, 128), (0, 160, 48, 256), (64, 128, 128, 256)]
    for box in panels:
        dest = (box[0] * _SCALE, box[1] * _SCALE)
        for image, patch in zip(result.values(), _surface(key, guide, box)):
            image.paste(patch, dest)
    alpha = source.getchannel('A').resize(size, Image.Resampling.NEAREST)
    result['albedo'].putalpha(alpha)
    return result


def _source(game, key):
    """Find every static mesh that borrows the moving doors' texture."""
    number, name = (244, 'doors') if key == _UPPER else (245, 'door')
    path = zone.resolve_zone_dat(game, number)
    if not path:
        raise ValueError(f'Cannot resolve zone {number}')
    _, models, textures, _ = zone.load_zone_dat(path)
    sheet = ('model', name)
    texture = textures.get(sheet)
    if not texture or texture[:3] != (int(key, 16), *SHEETS[key]):
        raise ValueError(f'Unexpected {name} texture in zone {number}')
    meshes = {model: {f"{s['mesh_hash']:016x}" for s in data['subs']
                      if s['tex_key'] == sheet}
              for model, data in models.items()}
    if not all(meshes.get(m) for m in _LEAVES[key]):
        raise ValueError(f'Missing door leaves in zone {number}')
    shared = {mesh for model, ids in meshes.items()
              if model not in _LEAVES[key] for mesh in ids}
    if key == _LOWER:
        if _SHOP not in meshes.get('block03', ()):
            raise ValueError('Missing Lower Jeuno shop')
        shared.remove(_SHOP)
    return Image.frombytes('RGBA', SHEETS[key], texture[3]), sorted(shared)


def build(base, out, cooker, *, game=None):
    """Publish the two sheets together outside the game and world pack."""
    game = game or os.environ.get('FFXI_GAME')
    if not game:
        raise ValueError('Set FFXI_GAME or pass --game for the original doors')
    if (out.is_symlink() or out.exists() or
            any(out.resolve().is_relative_to(p.resolve())
                for p in (base, Path(game)))):
        raise ValueError('Choose a new folder outside the game and world pack')
    materials = base / 'materials'
    if not materials.is_dir() or any(
            path for key in SHEETS for path in materials.glob(key + '*')):
        raise ValueError('Expected a world pack with protected door sheets')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        pack = Path(temp) / 'pack'
        folder = pack / 'materials'
        folder.mkdir(parents=True)
        for key in SHEETS:
            source, shared = _source(game, key)
            result = maps(key, source)
            dest = folder / f'{key}_albedo.dds'
            steps.encode(cooker, result['albedo'], 'albedo', dest)
            (folder / f'{key}.mat').write_text(_SETTINGS, 'utf-8')
            if key == _LOWER:
                for kind, skip in (('normal', 1), ('orm', 2)):
                    dest = folder / f'{key}-{_SHOP}_{kind}.dds'
                    steps.encode(cooker, result[kind], kind, dest, skip)
            # These draws need the game's single level and alpha sampler.
            for mesh in shared:
                pair = f'{key}-{mesh}'
                source.save(folder / f'{pair}_albedo.png')
                (folder / f'{pair}.mat').write_text('source_cutout=1\n',
                                                   'utf-8')
        (pack / 'pack.json').write_text(json.dumps(_PACK) + '\n', 'utf-8')
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--game', type=Path)
    parser.add_argument('--cooker', type=Path)
    args = parser.parse_args()
    cooker = args.cooker or pbr_cook.binary_path()
    if (not args.cooker and pbr_cook.needs_build(cooker) and
            not pbr_cook.build_cooker(cooker)):
        parser.error('Could not build the texture cooker')
    try:
        build(args.base, args.out, cooker, game=args.game)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
