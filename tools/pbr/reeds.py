"""Trace Windurst's animated reeds from a local copy of the zone.

Run python3 tools/pbr/reeds.py --game GAME --out PACK with Pillow and NumPy.
Pass --textures PACK to the client. The game still moves the original cards.
"""

import argparse
import heapq
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np
from PIL import Image
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_texpack  # pylint: disable=wrong-import-position
from pbr import pbr_zone_export as zone  # pylint: disable=wrong-import-position

# --textures uses the hash of the uploaded blocks without the PBR header.
UPLOAD = 0x2d69f3a93a619e0b
SIZE = (128, 64)
SCALE = 8
# The stems are still separate on this row of win_k02c.
ROOT = 47


def source(game):
    """Require the reviewed DXT3 image before using its layout."""
    path = zone.resolve_zone_dat(game, 238)
    if not path:
        raise ValueError('Cannot resolve Windurst Waters')
    length = SIZE[0] * SIZE[1]
    for kind, _, data in zone.mdl.walk_dat_chunks(Path(path).read_bytes()):
        if kind != 0x20 or data[1:17] != b'model   win_k02c':
            continue
        if (len(data) < 69 + length or data[57:61] != b'3TXD' or
                struct.unpack_from('<ii', data, 21) != SIZE):
            raise ValueError('Expected a 128 by 64 DXT3 reed texture')
        blocks = data[69:69 + length]
        if zone.mdl.fnv1a(blocks) != UPLOAD:
            raise ValueError('Unrecognized Windurst reed texture')
        return Image.frombytes('RGBA', SIZE, blocks, 'bcn', 2)
    raise ValueError('Missing model/win_k02c in Windurst Waters')


def _runs(row):
    edges = np.flatnonzero(np.diff(np.r_[0, row, 0]))
    return zip(edges[::2], edges[1::2])


def _center(run):
    return (run[1] + run[2]) * .5


def _blades(mask):
    """Follow each tip down to its stem, sharing the base at forks."""
    below = {}
    tips = []
    previous = []
    for y, row in enumerate(mask[:ROOT + 5]):
        runs = [(y, a, b) for a, b in _runs(row)]
        for run in runs:
            below[run] = []
            above = [r for r in previous if r[1] <= run[2] and r[2] >= run[1]]
            if not above:
                tips.append(run)
            for parent in above:
                below[parent].append(run)
        previous = runs

    paths = []
    for tip in tips:
        path = [tip]
        while below[path[-1]]:
            x = _center(path[-1])
            options = below[path[-1]]
            path.append(min(options, key=lambda r, x=x: abs(x - _center(r))))
        if len(path) > 3 and path[-1][0] > ROOT:
            paths.append(path)
    used = set()
    for path in sorted(paths, key=len, reverse=True):
        fork = next((i for i, run in enumerate(path) if run in used), len(path))
        if fork >= 3:
            used.update(path)
            yield path[:fork + 4], fork


def _smooth(values, radius):
    half = 3 * int(radius)
    offsets = np.arange(-half, half + 1)
    weights = np.exp(-.5 * (offsets / radius)**2)
    padded = np.pad(values, half, 'edge')
    return np.convolve(padded, weights / weights.sum(), 'valid')


def _blade(dest, pixels, mask, index, path, fork):
    # Extend a stem into the roots before blending the two contours.
    if fork == len(path):
        y0 = path[-1][0] + 1
        for y in range(y0, y0 + 3):
            cols = np.flatnonzero(mask[y])
            if len(cols):
                gap = abs(cols + .5 - _center(path[-1]))
                x = cols[gap.argmin()]
                if gap.min() < 1.7:
                    path.append((y, x, x + 1))
        fork = len(path)
    ys = np.array([y + .5 for y, _, _ in path])
    centers = np.array([_center(r) for r in path])
    widths = [b - a if y <= ROOT + 4 else 1.5 for y, a, b in path]
    colors = np.array([pixels[y, a:b, :3].mean(0) for y, a, b in path])
    left = int(max(0, centers.min() - 4) * SCALE)
    right = int(min(mask.shape[1], centers.max() + 4) * SCALE)
    top = int(max(0, ys.min() - 1.5) * SCALE)
    bottom = int((ys.max() + .5) * SCALE)
    area = dest[top:bottom, left:right]
    y = (np.arange(top, bottom)[:, None] + .5) / SCALE
    x = (np.arange(left, right)[None, :] + .5) / SCALE
    center = np.interp(y, ys, _smooth(centers, 2.45))
    radius = np.interp(y, ys, _smooth(np.clip(widths, .8, 3.1), 2.1)) * .56
    rise = y - ys.min() + .7
    tip = (rise / np.clip(fork * .36, 3., 8.)).clip(0, 1)
    branch = fork < len(path)
    bend = centers[0] - centers[min(fork, 6, len(path) - 1)]
    center += bend * (.29 if branch else .17) * (1 - tip)**2
    radius *= .84 if branch else 1.03
    radius *= .04 + .96 * tip**.76
    radius *= np.clip((ys.max() + .5 - y) / max(1, len(path) - fork), .05, 1)
    alpha = (SCALE * (radius - abs(x - center)) + .5).clip(0, 1)
    alpha *= (SCALE * rise).clip(0, 1)

    # Follow the original green gradient along each blade. A narrow rib
    # across its width catches light even where the source was one pixel.
    cross = np.clip((x - center) / np.maximum(.03, radius), -1, 1)
    tone = np.stack([np.interp(y, ys, _smooth(c, 1.5)) for c in colors.T], -1)
    profile = 1.09 - .30 * cross**2 + .16 * (1 - 2 * (index % 2)) * cross
    profile += .14 * np.exp(-((cross - .25) / .15)**2)
    profile += .055 * np.sin(cross * 15 + np.sin(y * .42))
    profile += .025 * np.cos(cross * 9 + y * .5)
    profile *= 1.03 - .03 * tip
    profile *= 1 - .09 * (1 - tip)
    rgb = tone * profile[:, :, None]
    weight = alpha[:, :, None]
    area[:, :, :3] = np.where(area[:, :, 3:4] == 0, rgb,
                              rgb * weight + area[:, :, :3] * (1 - weight))
    area[:, :, 3] = np.maximum(area[:, :, 3], alpha * 128)


def _trim(stems):
    # Orphaned pixels between the roots can widen the join after filtering.
    alpha = stems[(ROOT - 1) * SCALE:, :, 3]
    mask = alpha >= 55
    connected = mask.copy()
    connected[2 * SCALE:] = False
    spread = ImageFilter.MaxFilter(5)
    while True:
        image = Image.fromarray(connected.astype(np.uint8))
        grown = np.asarray(image.filter(spread)) & mask
        if np.array_equal(grown, connected):
            break
        connected = grown
    alpha *= np.asarray(image.filter(ImageFilter.MaxFilter(3)))


def _parents(mask):
    """Find the shortest painted path back to a stem for each root pixel."""
    costs = {}
    parents = {}
    pending = []
    for left, right in _runs(mask[ROOT]):
        point = (int((left + right - 1) // 2), ROOT)
        costs[point] = 0.
        parents[point] = None
        heapq.heappush(pending, (0., point))
    while pending:
        cost, point = heapq.heappop(pending)
        if cost > costs[point]:
            continue
        for dx in range(-1, 2):
            for dy in range(-1, 3):
                x, y = point[0] + dx, point[1] + dy
                if not (0 <= x < mask.shape[1] and ROOT <= y < mask.shape[0]):
                    continue
                if not mask[y, x]:
                    continue
                # Prefer downward growth. Allow one missing row in thin roots.
                score = cost + (1.41 if dx and dy else 1.)
                score += max(0, -dy) * 4.5 + max(0, dy - 1) * 3.
                if score < costs.get((x, y), float('inf')):
                    costs[x, y] = score
                    parents[x, y] = point
                    heapq.heappush(pending, (score, (x, y)))
    return costs, parents


def _roots(mask):
    costs, parents = _parents(mask)
    used = set()
    for end in sorted(costs, key=lambda p: (p[1], costs[p]), reverse=True):
        point = end
        path = []
        while point is not None and point not in used:
            path.append(point)
            point = parents[point]
        if len(path) < 3 or end[1] < ROOT + 5:
            continue
        if point:
            if point[1] > end[1] + 1:
                continue
            path.append(point)
            if parents[point]:
                path.append(parents[point])
        used.update(path)
        yield np.array(path[::-1]), point is None


def _curve(values, sigma):
    x = np.arange(len(values))
    weights = np.exp(-.5 * ((x[:, None] - x[None, :]) / sigma)**2)
    return weights @ values / weights.sum(axis=1, keepdims=True)


def _segment(dest, points, colors, radii):
    start, end = points
    left, top = np.maximum(0, (np.minimum(start, end) - 2) * SCALE).astype(int)
    limit = (np.maximum(start, end) + 2) * SCALE
    right, bottom = np.minimum(dest.shape[:2][::-1], limit).astype(int)
    area = dest[top:bottom, left:right]
    y, x = np.mgrid[top:bottom, left:right]
    uv = (np.stack((x, y), 2) + .5) / SCALE
    axis = end - start
    t = np.clip(((uv - start) @ axis) / max(1e-6, axis @ axis), 0, 1)
    pos = start + axis * t[:, :, None]
    dist = np.linalg.norm(uv - pos, axis=2)
    radius = radii[0] + (radii[1] - radii[0]) * t
    alpha = np.clip(.5 + (radius - dist) * SCALE, 0, 1) * 128
    shade = 1.26 - .36 * np.clip(dist / radius, 0, 1)**2
    rgb = colors[0] + (colors[1] - colors[0]) * t[:, :, None]
    higher = alpha > area[:, :, 3]
    area[higher, :3] = (rgb * shade[:, :, None])[higher]
    area[:, :, 3] = np.maximum(area[:, :, 3], alpha)


def _root(dest, pixels, path, trunk):
    colors = pixels[path[:, 1], path[:, 0], :3]
    ctrl = path + .5
    curve = _curve(ctrl, .96)
    curve[0] = ctrl[0]
    curve[-1] = ctrl[-1] * .72 + curve[-1] * .28
    s = np.linspace(0, 1, len(path))
    t = np.linspace(0, 1, len(path) * 2)
    points = np.stack([np.interp(t, s, c) for c in curve.T], 1)
    colors = np.stack([np.interp(t, s, c) for c in _curve(colors, 1).T], 1)
    radii = (.10 + .90 * (1 - t)**.69) * .86 * (1.12 if trunk else .84)
    if not trunk:
        radii *= np.minimum(1., t * 4 + .6)
    for i in range(1, len(points)):
        pair = slice(i - 1, i + 1)
        _segment(dest, points[pair], colors[pair], radii[pair])


def _blur(data):
    image = Image.fromarray(data.astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(.51 * SCALE)),
                      dtype=float)


def _join(stems, roots):
    """Blend the contours where each stalk divides into roots."""
    y = (np.arange(len(roots)) + .5)[:, None] / SCALE
    mix = np.clip((y - ROOT - .6) / 4., 0, 1)
    mix = mix * mix * (3 - 2 * mix)
    soft = _blur(roots[:, :, 3]) * mix + _blur(stems[:, :, 3]) * (1 - mix)
    weight = np.clip(np.minimum(y - ROOT + 1, ROOT + 6 - y) / 1.4, 0, 1)
    a = roots[:, :, 3:4] * mix[:, :, None]
    b = stems[:, :, 3:4] * (1 - mix[:, :, None])
    alpha = (a + b)[:, :, 0]
    roots[:, :, :3] = ((roots[:, :, :3] * a + stems[:, :, :3] * b) /
                       np.maximum(.0001, a + b))
    roots[:, :, 3] = (alpha * (1 - weight) +
                      ((soft - 38) * 3.2).clip(0, 128) * weight)
    missing = alpha < .2
    norm = np.maximum(1, _blur(alpha)[missing])
    for i in range(3):
        channel = roots[:, :, i]
        weighted = _blur(np.clip(channel * alpha / 128, 0, 255))
        channel[missing] = 128 * weighted[missing] / norm
    roots[:(ROOT - 2) * SCALE] = stems[:(ROOT - 2) * SCALE]
    return np.clip(np.rint(roots), 0, 255).astype(np.uint8)


def reconstruct(image):
    """Keep the original colors and half alpha used by the client."""
    if image.size != SIZE or image.mode != 'RGBA':
        raise ValueError('Expected a 128 by 64 RGBA image')
    pixels = np.asarray(image, dtype=float)
    mask = pixels[:, :, 3] > 64
    guide = image.resize(tuple(s * SCALE for s in SIZE),
                         Image.Resampling.BICUBIC)
    guide = guide.convert('RGBa').filter(ImageFilter.GaussianBlur(.42 * SCALE))
    stems = np.array(guide.convert('RGBA'), dtype=float)
    stems[:(ROOT + 1) * SCALE] = 0
    stems[:, :, 3] = ((stems[:, :, 3] - 39) * 3.3).clip(0, 128)
    for index, (path, fork) in enumerate(_blades(mask)):
        _blade(stems, pixels, mask, index, path, fork)
    _trim(stems)
    roots = np.zeros_like(stems)
    for path, trunk in _roots(mask):
        _root(roots, pixels, path, trunk)
    return _join(stems.clip(0, 255).round(), roots)


def build(game, out):
    """Write a complete texture pack outside the game folder."""
    if out.is_symlink():
        raise ValueError('Choose a new output folder')
    game, out = game.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(game):
        raise ValueError('Choose a new output folder outside the game')
    image = reconstruct(source(game))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        pack = Path(work) / 'textures'
        pack.mkdir()
        name = f'{UPLOAD:016x}_{SIZE[0]}x{SIZE[1]}.dds'
        make_texpack.write_dds(pack / name, make_texpack.mip_chain(image))
        pack.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.game, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
