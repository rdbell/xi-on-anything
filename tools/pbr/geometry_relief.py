"""Add shallow relief to upright masonry from the pack's normal maps."""

import numpy as np
from PIL import Image


def height_from_normal(path):
    """Integrate wrapped normal slopes, suppressing drift and fine grain."""
    with Image.open(path) as image:
        channels = np.asarray(image.convert("RGB"), dtype=float)
    rows, cols = channels.shape[:2]
    # pbr_synth.h encodes image-space gradients as (-dx, dy).
    dx = 127.5 - channels[:, :, 0]
    dy = channels[:, :, 1] - 127.5
    if not np.ptp(dx) and not np.ptp(dy):
        return np.full((rows, cols), .5)
    kx = 2 * np.pi * np.fft.rfftfreq(cols)
    ky = 2 * np.pi * np.fft.fftfreq(rows)[:, None]
    k2 = kx * kx + ky * ky
    # Regularized Poisson integration. Leave small detail to the normal map.
    divergence = kx * np.fft.rfft2(dx) + ky * np.fft.rfft2(dy)
    spectrum = -1j * divergence * np.exp(-8 * k2) / (k2 + .025**2)
    field = np.fft.irfft2(spectrum, s=(rows, cols), axes=(0, 1))
    scale = np.percentile(np.abs(field), 98)
    if scale < 1e-6:
        return np.full_like(field, .5)
    return np.clip(.5 + .5 * field / scale, 0, 1)


def _sample(height, uv):
    """Sample a repeating texture at texel centers."""
    xy = uv * height.shape[::-1] - .5
    base = np.floor(xy)
    u, v = np.moveaxis(xy - base, -1, 0)
    x, y = np.moveaxis(base.astype(int), -1, 0)
    x0, x1 = x % height.shape[1], (x + 1) % height.shape[1]
    y0, y1 = y % height.shape[0], (y + 1) % height.shape[0]
    upper = (1 - u) * height[y0, x0] + u * height[y0, x1]
    lower = (1 - u) * height[y1, x0] + u * height[y1, x1]
    return (1 - v) * upper + v * lower


def lattice(steps):
    """Use the same edge samples on every face, including UV seams."""
    coords = []
    faces = []
    for i in range(steps + 1):
        for j in range(steps - i + 1):
            a = len(coords)
            b = a + steps - i + 1
            coords.append((steps - i - j, i, j))
            if i + j < steps:
                faces.append((a, b, a + 1))
            if i + j < steps - 1:
                faces.append((a + 1, b, b + 1))
    return np.array(coords) / steps, np.array(faces)


def interpolate(vertices, weights):
    """Blend packed colors per channel."""
    result = weights @ vertices
    shifts = np.arange(4, dtype=np.uint32) * 8
    channels = (vertices[:, :, 6:7].astype(np.uint32) >> shifts) & 255
    colors = np.rint(weights @ channels).astype(np.uint32)
    result[:, :, 6] = (colors << shifts).sum(axis=2)
    return result


def _tilt_normals(grid, faces, axis, sign, changed):
    """Apply the change in surface angle to the authored smooth normals."""
    a, b, c = np.moveaxis(grid[:, faces, :3], 2, 0)
    cross = np.cross(b - a, c - a)
    total = np.zeros_like(grid[:, :, :3])
    for corners in faces.T:
        np.add.at(total, (np.arange(len(grid))[:, None], corners), cross)
    lengths = np.linalg.norm(total, axis=2, keepdims=True)
    tilted = sign * total / np.maximum(lengths, 1e-12)
    normals = grid[:, :, 3:6]
    adjusted = normals + .65 * (tilted - axis)
    size = np.linalg.norm(adjusted, axis=2, keepdims=True)
    normals[changed] = (adjusted / np.maximum(size, 1e-12))[changed]


def relief(vertices, height):
    """Subdivide a triangle list and displace wall interiors by up to 2 cm."""
    vertices = np.asarray(vertices, dtype=float)
    height = np.asarray(height, dtype=float)
    if (vertices.shape[1:] != (3, 9) or not 0 < len(vertices) <= 640
            or height.ndim != 2 or not height.size
            or not np.isfinite(vertices).all() or not np.isfinite(height).all()
            or height.min() < 0 or height.max() > 1 or np.ptp(height) < 1e-6):
        return None
    colors = vertices[:, :, 6]
    if np.any((colors < 0) | (colors > 0xffffffff) | (colors % 1 != 0)):
        return None
    points = vertices[:, :, :3]
    edges = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    cross = np.cross(edges[:, 0], edges[:, 1])
    area2 = np.linalg.norm(cross, axis=1)
    if np.any(area2 < 1e-8):
        return None
    axis = cross / area2[:, None]
    sign = np.sign((axis * vertices[:, :, 3:6].mean(axis=1)).sum(axis=1))
    axis *= sign[:, None]
    altitudes = area2[:, None] / np.linalg.norm(edges, axis=2)
    upright = (np.abs(axis[:, 1]) < .65) & (sign != 0)
    if not upright.any():
        return None

    steps = min(16, int(np.sqrt(16000 / len(vertices))))
    weights, faces = lattice(steps)
    grid = interpolate(vertices, weights)
    # Pin the perimeter and limit slopes on thin triangles.
    distance = (weights * altitudes[:, None, :]).min(axis=2)
    strength = np.minimum(.04, .32 * distance) * upright[:, None]
    offset = strength * (_sample(height, grid[:, :, 7:9]) - .5)
    if np.max(np.abs(offset)) < 1e-6:
        return None
    grid[:, :, :3] += offset[:, :, None] * axis[:, None, :]
    _tilt_normals(grid, faces, axis[:, None, :], sign[:, None, None],
                  strength > 0)
    return grid[:, faces].reshape(-1, 3, 9)
