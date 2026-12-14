"""The things kept at the shop's hearth: a fender, a stand of fire irons and a basket of logs.

Each is a piece of :mod:`openglcontext_towns.heroes.furnishings_shop` standing on the floor with its front toward +z.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, massing, revolve
from openglcontext_towns.heroes.furnishings_shop import piece
from openglcontext_towns.heroes.furnishings_workshop_shapes import lathe, tube

__all__ = ['FENDER_WIDTH']

#: The fender's length across the hearth, metres.
FENDER_WIDTH = 1.0


@piece('hearth_fender', (FENDER_WIDTH + 0.04, 0.14, 0.3), 'a low wrought-iron fender: a front rail on rounded posts with a return at each end, along the hearth in front of the fire')
def hearth_fender(f: Frame) -> None:
    w, d, h = FENDER_WIDTH, 0.26, 0.12
    if f.detail >= 2:
        massing(f, ('iron', (-w / 2, 0.0, -d / 2), (w / 2, h + 0.02, d / 2)))
        return
    # the front rail and the two returns toward the breast (the model's -z), each on posts
    for a, b in (((-w / 2, h, d / 2), (w / 2, h, d / 2)), ((-w / 2, h, d / 2), (-w / 2, h, -d / 2)), ((w / 2, h, d / 2), (w / 2, h, -d / 2))):
        bar(f, 'iron', a, b, 0.014, 0.014)
    posts = [(-w / 2, d / 2), (w / 2, d / 2), (-w / 2, -d / 2), (w / 2, -d / 2)] + [(-w / 2 + k * w / 6, d / 2) for k in range(1, 6)]
    for x, z in posts:
        big = abs(x) > w / 2 - 0.01
        bar(f, 'iron', (x, 0.0, z), (x, h, z), 0.016 if big else 0.01, 0.016 if big else 0.01)
        if f.detail == 0 and big:
            revolve(f, 'brass', (x, h + 0.004, z), [(0.0, 0.0), (0.014, 0.004), (0.012, 0.014), (0.0, 0.02)], 8)
    if f.detail == 0:
        for k in range(1, 6):
            x = -w / 2 + k * w / 6
            bar(f, 'iron', (x - w / 12 + 0.01, 0.03, d / 2), (x + w / 12 - 0.01, 0.03, d / 2), 0.008, 0.008)


@piece('hearth_irons', (0.22, 0.66, 0.22), 'a stand of fire irons: a poker, tongs, a shovel and a brush hanging from a ring on a turned iron post, on a weighted foot')
def hearth_irons(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.1, 0.0, -0.1), (0.1, 0.66, 0.1)))
        return
    n = 12 if f.detail == 0 else 7
    revolve(f, 'iron', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.1, 0.014), (0.05, 0.03), (0.012, 0.045), (0.0, 0.045)], n)
    bar(f, 'iron', (0.0, 0.03, 0.0), (0.0, 0.62, 0.0), 0.016, 0.016)
    revolve(f, 'brass', (0.0, 0.62, 0.0), [(0.0, 0.0), (0.016, 0.0), (0.022, 0.02), (0.0, 0.04)], 8)
    bar(f, 'iron', (-0.07, 0.56, 0.0), (0.07, 0.56, 0.0), 0.012, 0.012)
    for dx, length, kind in ((-0.065, 0.5, 'poker'), (-0.022, 0.48, 'tongs'), (0.022, 0.46, 'shovel'), (0.065, 0.44, 'brush')):
        x, top = dx, 0.56
        bar(f, 'iron', (x, top - length, 0.0), (x, top, 0.0), 0.007, 0.007)
        if f.detail > 0:
            continue
        if kind == 'shovel':
            box(f, 'iron', (x - 0.025, top - length - 0.01, -0.006), (x + 0.025, top - length + 0.07, 0.006), bevel=0.002)
        elif kind == 'brush':
            box(f, 'hay', (x - 0.02, top - length - 0.01, -0.012), (x + 0.02, top - length + 0.06, 0.012))
        elif kind == 'tongs':
            bar(f, 'iron', (x - 0.01, top - length, 0.0), (x + 0.012, top - length - 0.02, 0.0), 0.008, 0.008)
        else:
            revolve(f, 'iron', (x, top - length - 0.012, 0.0), [(0.0, 0.0), (0.009, 0.0), (0.0, 0.024)], 6)


@piece('log_basket', (0.4, 0.42, 0.4), 'a round wicker basket of split logs for the fire')
def log_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('sack', (-0.2, 0.0, -0.2), (0.2, 0.3, 0.2)), ('oak_dark', (-0.15, 0.3, -0.15), (0.15, 0.42, 0.15)))
        return
    n = 18 if f.detail == 0 else 9
    r = 0.19
    lathe(f, 'sack', (0.0, 0.0, 0.0), [(0.0, 0.0), (r * 0.86, 0.0), (r * 0.95, 0.04), (r, 0.16), (r, 0.3), (r * 0.97, 0.305), (r * 0.9, 0.3), (r * 0.9, 0.04), (0.0, 0.012)], count=n)
    if f.detail == 0:
        for k in range(5):
            y = 0.05 + k * 0.05
            lathe(f, 'oak_weathered', (0.0, y, 0.0), [(r * 1.0, -0.004), (r * 1.012, 0.0), (r * 1.0, 0.004)], count=n)
        # the handles
        for sx in (-1.0, 1.0):
            tube(f, 'sack', [(sx * r, 0.3, 0.0), (sx * (r + 0.03), 0.37, 0.0), (sx * (r - 0.02), 0.41, 0.0)], 0.008, count=5)
    rng = np.random.default_rng(13)
    for k in range(7 if f.detail == 0 else 4):
        a = 2.0 * math.pi * k / 7
        x, z = 0.08 * math.cos(a) * (0.5 + rng.uniform(0, 1)), 0.08 * math.sin(a) * (0.5 + rng.uniform(0, 1))
        tilt = (rng.uniform(-0.25, 0.25), 1.0, rng.uniform(-0.25, 0.25))
        revolve(f, 'oak_dark', (x, 0.04, z), [(0.0, 0.0), (0.034, 0.0), (0.036, 0.3 + 0.1 * rng.uniform(0, 1)), (0.0, 0.31 + 0.1 * rng.uniform(0, 1))], 7 if f.detail == 0 else 5, axis=tilt)
