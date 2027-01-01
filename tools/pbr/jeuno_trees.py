"""Paint the two moving tree crowns and their bark in Ru'Lude Gardens."""

import numpy as np
from PIL import Image
from PIL import ImageFilter

import make_texpack

_SHEET = ('model', 'ju_w05c')
_TEXTURE = 0xdabd017d6f7913db
_TREES = {'_ju_w06_h': (422, 278), '_ju_w07_h': (243, 152)}
_SCALE = 4
_CROWNS = ((0, 128, 128, 256), (128, 160, 224, 256))


def _source(models, textures):
    sheet = textures.get(_SHEET)
    if not sheet or sheet[:3] != (_TEXTURE, 256, 256):
        raise ValueError("Unexpected Ru'Lude tree sheet")
    # Static hedges have their own mesh keys. Every moving draw on this
    # sheet shares the zone's cutout, so check the whole set.
    missing = _TREES.copy()
    for name, model in models.items():
        for part in model['subs']:
            if part['tex_key'] != _SHEET or part['mesh_hash']:
                continue
            counts = len(part['verts']), len(part['tris'])
            if (part['stride'] != 48 or part['flags'] != 0x2000 or
                    counts != missing.pop(name, None)):
                raise ValueError(f'Unexpected moving tree {name}')
    if missing:
        raise ValueError(f'Missing moving tree {min(missing)}')
    return Image.frombytes('RGBA', (256, 256), sheet[3])


def _noise(rng, shape, width, height):
    rows, cols = shape
    size = max(2, round(rows / height)), max(2, round(cols / width))
    tile = rng.standard_normal(size, dtype=np.float32)
    return np.asarray(Image.fromarray(tile).resize((cols, rows)))


def _blur(values, radius):
    image = Image.fromarray(np.uint8(values))
    soft = image.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(soft, np.float32)


def _blend(a, b, weight):
    delta = np.asarray(b) - a
    return np.asarray(a) + delta * np.clip(weight, 0, 1)[..., None]


def _bark(image, rng):
    """Bend long furrows across the short horizontal marks on the trunk."""
    light = np.asarray(image, np.float32).mean(axis=2)

    def field(width, height):
        return _noise(rng, light.shape, width * _SCALE, height * _SCALE)

    warp = 1.62 * field(8, 22) + .54 * field(3.8, 7) + .12 * field(1, 2)
    u = np.arange(image.width) + _SCALE * warp
    col = np.floor(u).astype(int)
    row = np.arange(image.height)[:, None]

    def grain(width, height):
        layer = field(width, height)
        left = layer[row, col % image.width]
        right = layer[row, (col + 1) % image.width]
        return left + (right - left) * (u - col)

    furrow = grain(.63, 12)
    ridge = grain(2.2, 28)
    fiber = grain(.3, 5)
    speck = field(.45, .75)
    cut = np.clip(-furrow - .54 * ridge - .36 * field(2, 6) - .7, 0, 1)
    lip = np.roll(cut, 2, axis=1) - cut
    relief = 8.3 * ridge + 6.5 * furrow + 5 * fiber + 3.2 * speck
    relief += 13 * lip - 14 * cut
    stain = field(6, 12) - relief / 30
    tone = .6 * (light - 74) + .14 * (light - _blur(light, 2.4 * _SCALE))
    tone += relief + 5 * np.clip(-stain - 1.4, 0, 1)
    wood = [95, 79, 62] + tone[..., None] * [1., .97, .85]
    moss = (stain - .86) * .5 + .19 * speck
    return _blend(wood, wood * [.9, 1.08, .95], moss)


def _blade(x, y, angle, rng):
    """Shade the fold, midrib and paired veins of a pointed leaf."""
    c, s = np.cos(angle), np.sin(angle)
    along = (x * c + y * s) / rng.uniform(2.1, 4.2)
    side = (y * c - x * s) / rng.uniform(1., 2.) + .16 * np.sin(2.8 * along)
    shape = 1 - along**2 - abs(side)**1.4
    midrib = np.exp(-95 * side**2)
    veins = np.cos(13 * (along - .55 * abs(side)))
    light = 5 + 8 * np.tanh(side * 8) + 13 * midrib + 4 * veins
    light += 11 * along + 8 * shape + rng.uniform(-8, 8)
    return light, np.clip(4 * shape, 0, 1)


def _folds(image, rng):
    """Place a leaf on each bright green patch, clear of the woody stems."""
    red, green, _, alpha = np.asarray(image, np.float32).transpose(2, 0, 1)
    leaves = (alpha > 0) & (green > red + 3)
    light = .7 * _blur(green * leaves, 1.2) + .3 * green
    relief = np.zeros((image.height * _SCALE, image.width * _SCALE))
    y, x = (np.indices(relief.shape, np.float32) + .5) / _SCALE
    for index in np.argsort(-light.ravel(), kind='stable'):
        cy, cx = divmod(index, image.width)
        if light[cy, cx] < 26:
            break
        if not leaves[cy, cx]:
            continue
        leaves[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] = False
        # Each branch grows out of the lower left corner of its own card.
        angle = np.arctan2(cy - image.height + 2, cx + 1)
        angle += rng.uniform(-1.25, 1.25)
        box = np.s_[max(0, cy - 6) * _SCALE:(cy + 7) * _SCALE,
                    max(0, cx - 6) * _SCALE:(cx + 7) * _SCALE]
        shade, weight = _blade(x[box] - cx - .5, y[box] - cy - .5, angle, rng)
        relief[box] += weight * (shade - relief[box])
    return relief


def _crown(image, rng):
    size = tuple(n * _SCALE for n in image.size)
    opaque = image.getchannel('A').point(lambda a: 255 if a else 0)
    image.putalpha(opaque)
    rgb = np.asarray(image.resize(size).convert('RGB'), np.float32)
    red, green, _ = rgb.transpose(2, 0, 1)
    fleck = _noise(rng, green.shape, 2.2, 2)
    tone = .9 * (green - 76) + _folds(image, rng) + 1.8 * fleck
    shade = _blend([25, 46, 34], [67, 93, 46], (tone + 44) / 44)
    leaf = _blend(shade, [164, 174, 77], tone / 72)
    return _blend(rgb * [1.12, 1.05, .96], leaf, (green - red + 1) / 9)


def paint(source):
    """Keep the hedge and shrub regions and the game's dithered alpha."""
    rng = np.random.default_rng(_TEXTURE)
    result = source.resize((256 * _SCALE,) * 2, Image.Resampling.NEAREST)
    alpha = result.getchannel('A')
    foot = (224, 192, 256, 256)
    for box in ((0, 0, 128, 128), foot, *_CROWNS):
        tile = source.crop(box)
        dest = tuple(v * _SCALE for v in box)
        if box in _CROWNS:
            color = _crown(tile, rng)
        else:
            size = tuple(n * _SCALE for n in tile.size)
            wood = tile.convert('RGB').resize(size)
            # The root collar wraps around V instead of U.
            if box == foot:
                wood = wood.transpose(Image.Transpose.TRANSPOSE)
            color = _bark(wood, rng)
            if box == foot:
                color = color.transpose(1, 0, 2)
        result.paste(Image.fromarray(np.uint8(np.clip(color + .5, 0, 255))),
                     dest)
    result.putalpha(alpha)
    return result


def write_zone(folder, models, textures):
    """Write a zone-local cutout. Both Dynamis maps share this texture."""
    if folder.name != '243':
        raise ValueError("Expected the Ru'Lude Gardens folder")
    image = paint(_source(models, textures))
    key = f'{_TEXTURE:016x}'
    # A BC3 block holds one source texel's alpha. Stop at the original
    # resolution so distant cutouts keep the gaps between branches.
    levels = make_texpack.mip_chain(np.array(image))
    make_texpack.write_dds(folder / f'{key}.dds', levels[:3])
    return key
