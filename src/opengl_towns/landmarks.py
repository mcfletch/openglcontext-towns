"""Town landmarks: market stalls, the cross, the well."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.parts import EYE, beam, prism
from opengl_towns.props import barrel, blob, crate
from opengl_towns.rng import Stream
from opengl_towns.yard import well

__all__ = ['market_stall', 'market_cross', 'market_square']

UP = np.array([0.0, 1.0, 0.0])


def market_stall(frame: Frame, x: float, y: float, z: float, yaw: float, stream: Stream) -> None:
    """A trestle table under a striped awning on four poles, with its goods set out."""
    c, s = math.cos(yaw), math.sin(yaw)
    u = np.array([c, 0.0, -s])
    n = np.array([s, 0.0, c])
    base = np.array([x, y, z])
    w, d = stream.uniform(2.2, 3.0), stream.uniform(1.4, 1.8)
    axes = np.stack([u, UP, n])
    awning = stream.choice(('awning_red', 'awning_blue', 'awning_green', 'awning_ochre'))
    for sx in (-1, 1):
        for sz in (-1, 1):
            p = base + u * sx * w / 2 + n * sz * d / 2
            beam(frame, 'oak_dark', p, p + UP * (2.35 if sz > 0 else 2.0), 0.08, 0.08, n)
    # a sloping cloth roof over the poles, and a valance at the front
    frame.quad(awning, tuple(base - u * (w / 2 + 0.2) + n * (d / 2 + 0.25) + UP * 2.0),
               tuple(base + u * (w / 2 + 0.2) + n * (d / 2 + 0.25) + UP * 2.0),
               tuple(base + u * (w / 2 + 0.2) - n * (d / 2 + 0.1) + UP * 2.4),
               tuple(base - u * (w / 2 + 0.2) - n * (d / 2 + 0.1) + UP * 2.4), cell=0.6, u_axis=u)
    frame.quad(awning, tuple(base - u * (w / 2 + 0.2) + n * (d / 2 + 0.25) + UP * 1.8),
               tuple(base + u * (w / 2 + 0.2) + n * (d / 2 + 0.25) + UP * 1.8),
               tuple(base + u * (w / 2 + 0.2) + n * (d / 2 + 0.25) + UP * 2.0),
               tuple(base - u * (w / 2 + 0.2) + n * (d / 2 + 0.25) + UP * 2.0), cell=0.6, u_axis=u)
    frame.box('oak_mid', base - u * w / 2 + n * 0.1 - n * d / 2 + UP * 0.85, axes, (w, 0.06, d * 0.8), long_axis=0)
    for sx in (-0.4, 0.4):
        beam(frame, 'oak_dark', base + u * sx * w + n * 0.1 + UP * 0.0, base + u * sx * w + n * 0.1 + UP * 0.85, 0.07, 0.07, n)
    goods = stream.choice(('fruit', 'cloth', 'barrels', 'pots', 'bread'))
    for k in range(int(w / 0.28)):
        px = base + u * (-w / 2 + 0.2 + k * 0.28) + n * 0.1 + UP * 0.9
        if goods == 'fruit':
            blob(frame, stream.choice(('flower_red', 'flower_yellow', 'leaf_light')), tuple(px + UP * 0.1), 0.1)
        elif goods == 'pots':
            prism(frame, 'clay_pot', tuple(px), 0.1, 0.2, sides=8, radius_top=0.12)
        elif goods == 'bread':
            blob(frame, 'sack', tuple(px + UP * 0.07), 0.12, squash=0.6)
        elif goods == 'cloth':
            frame.box(stream.choice(('awning_red', 'awning_blue', 'curtain')), px - u * 0.1, axes, (0.28, 0.1 + 0.05 * (k % 3), 0.5))
    if goods == 'barrels':
        barrel(frame, tuple(base + u * (w / 2 + 0.4) - n * 0.3), 0.3, 0.8)
        barrel(frame, tuple(base - u * (w / 2 + 0.4) - n * 0.3), 0.3, 0.8)


def market_cross(frame: Frame, x: float, y: float, z: float) -> None:
    """A stepped market cross: three octagonal steps, a shaft, and a small carved head."""
    for k, r in enumerate((2.0, 1.55, 1.1)):
        prism(frame, 'stone_blocks', (x, y + 0.22 * k, z), r, 0.22, sides=8)
    prism(frame, 'stone_blocks', (x, y + 0.66, z), 0.32, 2.6, sides=8, radius_top=0.22)
    frame.box('stone_blocks', np.array([x - 0.42, y + 3.2, z - 0.42]), EYE, (0.84, 0.84, 0.84))
    frame.box('stone_blocks', np.array([x - 0.1, y + 4.0, z - 0.1]), EYE, (0.2, 0.7, 0.2))
    frame.box('stone_blocks', np.array([x - 0.35, y + 4.35, z - 0.1]), EYE, (0.7, 0.18, 0.2))


def market_square(frame: Frame, centre: tuple[float, float], size: tuple[float, float], angle: float, height,
                  stream: Stream) -> None:
    """A square with a cross at its middle and stalls in rows along its sides."""
    cx, cz = centre
    market_cross(frame, cx, float(height(cx, cz)), cz)
    c, s = math.cos(angle), math.sin(angle)
    rows = max(2, int(size[1] / 7.0))
    for row in range(rows):
        for k in range(max(2, int(size[0] / 5.5))):
            px = (-size[0] / 2 + 3.5 + k * 5.5) if k * 5.5 + 7 < size[0] else None
            if px is None or abs(px) < 5.0 and abs(row - (rows - 1) / 2) < 0.6:
                continue
            pz = -size[1] / 2 + 3.5 + row * 7.0
            if stream.child('stall', row, k).chance(0.3):
                continue
            wx, wz = cx + px * c - pz * s, cz + px * s + pz * c
            market_stall(frame, wx, float(height(wx, wz)), wz, angle + (math.pi if row >= rows / 2 else 0.0),
                         stream.child('s', row, k))
