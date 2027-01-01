"""Bring out the pale mosaic joints in Ru'Lude Gardens."""

import numpy as np
from PIL import Image

from pbr import cobbles
from pbr import jeuno_paving
from pbr import steps
from pbr import world_check


def albedo(guide):
    """Follow the worn edges of the normal map used in all three zones."""
    maps = jeuno_paving.maps(jeuno_paving.GARDENS, guide)
    color = np.asarray(maps['albedo'].convert('RGB'), np.float32)
    height = np.asarray(maps['normal'].getchannel('A'), np.float32)
    # The height drops from 203 on the face to 67 in the joint.
    joint = np.clip((200 - height) / 135, 0, 1)
    shoulder = np.maximum(cobbles.blur(joint, 3.8) - joint, 0)

    light = color.mean(2)
    soft = cobbles.blur(light, 6)
    vein = np.tanh((soft - cobbles.blur(light, 37)) / 22)
    grain = np.tanh((light - soft) / 16)
    gain = 1.012 + .05 * vein - .013 * grain - .163 * joint
    gain += .057 * shoulder
    # Sunlit slabs already approach white at noon.
    face = np.minimum(color * gain[:, :, None], np.maximum(172, color - .8))
    image = Image.fromarray(np.uint8(np.clip(face + .5, 0, 255)))
    image.putalpha(guide.getchannel('A'))
    return image


def write_zone(folder, base, cooker):
    """Keep the shared paving in both Dynamis zones intact."""
    if folder.name != '243':
        raise ValueError("Expected the Ru'Lude Gardens folder")
    key = jeuno_paving.GARDENS
    path = base / 'materials' / f'{key}_albedo.dds'
    world_check.check_map(path, (1024, 1024), 98)
    with Image.open(path) as guide:
        steps.encode(cooker, albedo(guide), 'albedo', folder / f'{key}.dds')
    return key
