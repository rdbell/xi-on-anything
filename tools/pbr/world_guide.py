"""Reconstruct color from a local Real-ESRGAN general x4v3 checkpoint."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
from torch.nn import functional as ops


def load(weights, device):
    """Load the 32-convolution SRVGG model without executing pickled code."""
    state = torch.load(weights, map_location='cpu', weights_only=True)
    params = state.get('params_ema', state.get('params', state))
    if 'body.66.weight' not in params:
        raise ValueError('Expected Real-ESRGAN general x4v3 weights')
    torch.set_num_threads(2)
    return {name: value.to(device) for name, value in params.items()}


def predict(image, params, wrap):
    """Pad with neighboring tiles to avoid inventing seams at the edges."""
    pixels = np.asarray(image, dtype=np.float32) / 255
    padded = np.pad(pixels, ((20, 20), (20, 20), (0, 0)),
                    mode='wrap' if wrap else 'reflect')
    device = params['body.0.weight'].device
    src = torch.from_numpy(padded).permute(2, 0, 1)[None].to(device)
    result = src
    for layer in range(0, 67, 2):
        name = f'body.{layer}'
        result = ops.conv2d(result, params[name + '.weight'],
                            params[name + '.bias'], padding=1)
        if layer < 66:
            result = ops.prelu(result, params[f'body.{layer + 1}.weight'])
    result = ops.pixel_shuffle(result, 4) + ops.interpolate(src, scale_factor=4)
    rgb = result[0, :, 80:-80, 80:-80].permute(1, 2, 0)
    return rgb.clamp(0, 1).cpu().numpy() * 255


def quantize(pixels):
    """Round before converting the corrected RGB values to bytes."""
    return Image.fromarray(np.clip(pixels + 0.5, 0, 255).astype('uint8'))


def blur(pixels, wrap):
    """Extract the painted palette and broad gradients."""
    padded = np.pad(pixels, ((30, 30), (30, 30), (0, 0)),
                    mode='wrap' if wrap else 'edge')
    low = quantize(padded).filter(ImageFilter.GaussianBlur(8))
    return np.asarray(low, dtype=np.float32)[30:-30, 30:-30]


def extend_leaves(raw):
    """Fill hidden pixels from progressively wider visible neighborhoods."""
    alpha = raw.getchannel('A').point(lambda a: 255 if a >= 28 else 0)
    rgb = raw.convert('RGB')
    layer = raw.copy()
    layer.putalpha(alpha)
    while 0 in alpha.getextrema() and max(layer.size) > 1:
        size = tuple(max(1, n // 2) for n in layer.size)
        layer = layer.resize(size, Image.Resampling.BOX)
        spread = layer.resize(raw.size, Image.Resampling.BILINEAR)
        rgb = Image.composite(rgb, spread.convert('RGB'), alpha)
        mask = spread.getchannel('A').point(lambda a: 255 if a >= 8 else 0)
        alpha.paste(255, mask=mask)
    return rgb


@torch.inference_mode()
def restore(raw, row, params):
    """Keep the original low frequencies and any marked artwork."""
    visible = None
    if row['finish'] == 'foliage':
        visible = np.asarray(raw.getchannel('A')) >= 28
        raw = extend_leaves(raw)
    else:
        raw = raw.convert('RGB')
    size = (raw.width * 4, raw.height * 4)
    ref = np.asarray(raw.resize(size, Image.Resampling.BICUBIC),
                     dtype=np.float32)
    wrap = row['tileable'] == '1'
    keep = 0.30 if row['finish'] in ('trim', 'surface') else 0.12
    mix = predict(raw, params, wrap) * (1 - keep) + ref * keep
    guide = quantize(mix + blur(ref, wrap) - blur(mix, wrap))
    if visible is not None and visible.any():
        # Dilated colors outside the cutout should not bias the palette.
        preview = guide.resize(raw.size, Image.Resampling.BOX)
        shift = (np.asarray(raw)[visible].mean(axis=0) -
                 np.asarray(preview)[visible].mean(axis=0))
        guide = quantize(np.asarray(guide, dtype=np.float32) + shift)
    if row['protect']:
        box = tuple(map(int, row['protect'].split()))
        mask = Image.new('L', raw.size)
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        mask = mask.resize(size, Image.Resampling.BILINEAR)
        mask = mask.filter(ImageFilter.GaussianBlur(2))
        return Image.composite(raw.resize(size, Image.Resampling.LANCZOS),
                               guide, mask)
    return guide
