"""Check compact DDS materials against the local game's decoded pixels."""

import struct

from PIL import Image, ImageChops, ImageStat


def check_map(path, size, fmt):
    """Validate BC5/BC7 format, dimensions and all mip payload lengths."""
    with path.open('rb') as stream:
        header = stream.read(148)
    if (len(header) != 148 or header[:4] != b'DDS ' or
            header[84:88] != b'DX10' or
            struct.unpack_from('<I', header, 128)[0] != fmt):
        raise ValueError(f'Unexpected DDS format in {path}')
    height, width = struct.unpack_from('<II', header, 12)
    levels, = struct.unpack_from('<I', header, 28)
    if size != (width, height) or levels != max(width, height).bit_length():
        raise ValueError(f'Unexpected dimensions or mip count in {path}')
    length = 148
    for _ in range(levels):
        length += 16 * ((width + 3) // 4) * ((height + 3) // 4)
        width, height = max(1, width // 2), max(1, height // 2)
    if path.stat().st_size != length:
        raise ValueError(f'Unexpected payload length in {path}')


def border(image):
    """Measure mean channel differences across the two wrap boundaries."""
    w, h = image.size

    def difference(a, b):
        delta = ImageChops.difference(image.crop(a), image.crop(b))
        return sum(ImageStat.Stat(delta).mean) / 3

    return (difference((0, 0, w, 1), (0, h - 1, w, h)),
            difference((0, 0, 1, h), (w - 1, 0, w, h)))


def check(folder, row, raw):
    """Reject a broken map and flag unusual colors, masks and seams."""
    key = row['hash']
    params = (folder / (key + '.mat')).read_text(encoding='utf-8')
    values = dict(s.split('=', 1) for s in params.splitlines()
                  if s and not s.startswith('#'))
    if values.get('keep_alpha') != '1':
        raise ValueError(f'Missing mask flag for {key}')
    parallax = float(values['pom_scale']) > 0.001
    cobble = row['class'] == 'cobble' and row['finish'].endswith('mortar')
    leaf = row['finish'] == 'foliage'
    scale = 4 if leaf or row['finish'] == 'surface' else 8
    while max(raw.size) * scale > 4096:
        scale //= 2

    def size(divisor):
        return tuple(max(1, n * scale // divisor) for n in raw.size)

    path = folder / (key + '_albedo.dds')
    check_map(path, size(1), 98)
    check_map(folder / (key + '_normal.dds'),
              size(1 if parallax or cobble else 2), 98 if parallax else 83)
    check_map(folder / (key + '_orm.dds'), size(1 if cobble else 4), 98)
    with Image.open(path) as image:
        alpha = image.getchannel('A')
        if row['alpha'] == 'opaque':
            error = 255 - alpha.getextrema()[0]
        else:
            reduced = alpha.resize(raw.size, Image.Resampling.BOX)
            delta = ImageChops.difference(reduced, raw.getchannel('A'))
            error = delta.getextrema()[1]
        cooked = image.convert('RGB').resize(raw.size, Image.Resampling.BOX)
    rgb = raw.convert('RGB')
    # Edge extension intentionally changes the invisible background.
    mask = None
    if leaf:
        mask = raw.getchannel('A').point(lambda a: 255 if a >= 28 else 0)
        if not mask.getbbox() or values.get('foliage') != '1':
            raise ValueError(f'Invalid leaf cutout for {key}')
    before = ImageStat.Stat(rgb, mask).mean
    after = ImageStat.Stat(cooked, mask).mean
    shift = max(abs(a - b) for a, b in zip(before, after))
    seam = max(b - a for a, b in zip(border(rgb), border(cooked)))
    reasons = []
    if error > 3:
        reasons.append('alpha')
    if shift > 2:
        reasons.append('palette')
    if row['tileable'] == '1' and seam > 4:
        reasons.append('seam')
    return dict(width=size(1)[0], height=size(1)[1], alpha_error=error,
                shift=round(shift, 3), seam=round(seam, 3),
                flags=' '.join(reasons))
