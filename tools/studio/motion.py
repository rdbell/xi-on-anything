"""Generate short client camera paths and measure local motion."""

import math

import numpy as np

from studio import lights


def poses(scene, kind):
    """Step a quarter pixel, 15 mm or a thirtieth of a second per pose."""
    world, _, (width, _) = lights.camera(scene)
    steps = (-4, *range(-4, 5), 4)
    if kind == 'wind':
        clock = scene['time']
        if not 0 <= clock <= 3600:
            raise ValueError('Expected wind time from 0 to 3600 seconds')
        # Keep the captured instant in the path at either clock limit.
        shift = 4 if clock < 4 / 30 else -4 if clock > 3600 - 4 / 30 else 0
        return [(clock + (i + shift) / 30,) for i in steps]
    try:
        eye = np.linalg.inv(np.reshape(world[:16], (4, 4)))
    except np.linalg.LinAlgError as exc:
        raise ValueError('Singular view matrix') from exc
    pitch = -math.asin(eye[2, 1])
    yaw = math.atan2(eye[2, 2], -eye[2, 0])
    focal = width / 2 * abs(world[16]) * math.cos(pitch)
    right = np.array([-math.sin(yaw), 0, -math.cos(yaw)])
    if focal < 1e-5 or not np.allclose(right, eye[0, :3], atol=1e-6):
        raise ValueError('Supply a manual route for this projection')
    result = []
    for i in steps:
        pos = eye[3, :3] + right * (.015 * i if kind == 'strafe' else 0)
        angle = yaw + (.25 * i / focal if kind == 'pan' else 0)
        result.append((*pos, angle * 128 / math.pi, math.degrees(pitch)))
    return result


def regions(specs):
    """Parse named, half-open pixel rectangles."""
    boxes = {}
    for spec in specs:
        key, _, coords = spec.partition('=')
        if not key or key in boxes or not key.isidentifier():
            raise ValueError(f'Expected a unique region name in {spec}')
        x, y, u, v = map(int, coords.split(','))
        if min(x, y) < 0 or u - x < 2 or v - y < 2:
            raise ValueError(f'Need two rows and columns in {spec}')
        boxes[key] = (x, y, u, v)
    return boxes


class Sample:
    """Keep two luma steps per crop, independent of route length."""

    def __init__(self, box):
        self.box = box
        self.previous = None
        self.delta = None
        self.energy = []
        self.rates = []

    def add(self, image):
        x, y, u, v = self.box
        if u > image.shape[1] or v > image.shape[0]:
            raise ValueError(f'Region {self.box} outside the frame')
        light = image[y:v, x:u] @ [.2126, .7152, .0722]
        self.energy.append(sum(np.mean(np.diff(light, axis=d)**2)
                               for d in (0, 1)) / 2)
        if self.previous is not None:
            step = light - self.previous
            if self.delta is not None:
                flips = ((step * self.delta < 0) & (abs(step) >= 8) &
                         (abs(self.delta) >= 8))
                self.rates.append(float(flips.mean()) * 100)
            self.delta = step
        self.previous = light

    def metrics(self):
        return dict(gradient_rms=math.sqrt(float(np.mean(self.energy))),
                    triples=len(self.rates),
                    reversal_pct=(float(np.mean(self.rates))
                                  if self.rates else None),
                    worst_pct=max(self.rates, default=None))


def summarize(samples):
    """Flag tradeoffs for visual inspection without approving any trial."""
    results = {}
    for key, (a, b) in samples.items():
        left, right = a.metrics(), b.metrics()
        alerts = []
        if not left['triples']:
            alerts.append('Too few moving poses')
        elif right['reversal_pct'] > left['reversal_pct']:
            alerts.append('More brightness reversals')
        if right['gradient_rms'] < left['gradient_rms']:
            alerts.append('Lower local contrast')
        results[key] = dict(box=a.box, a=left, b=right, alerts=alerts)
    return results
