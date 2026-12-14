"""The cathedral's stone and cloth: white marble with blue veins, the marble floor, the painted vault webs, the leaded glass seen from outside and the carpet of the processional.

The marble is laid in slabs 1.5 m long and 0.75 m high with joints a pixel wide; blue-grey veins run through every slab on a line of their own.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    blur,
    cavity,
    fbm,
    mix,
    seeded,
    smoothstep,
    streaks,
)

__all__ = ['marble_white', 'marble_floor', 'vault_plaster', 'glass_leaded', 'carpet_runner']

Array = np.ndarray

WHITE = np.array([0.93, 0.935, 0.95], dtype='f4')
VEIN = np.array([0.46, 0.55, 0.72], dtype='f4')


def _veins(size: int, rng: np.random.Generator, slab: Array, count: int) -> tuple[Array, Array]:
    """Vein strength 0 to 1 and a second field for the colour of the stone around the veins: veins wander on a field of their own in each slab and tile at the picture's edges."""
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    strength = np.zeros((size, size), dtype='f4')
    # a warp that is smooth over a slab and different from slab to slab
    warp_a = fbm(size, rng, 1.5, 6.0, 1.2)
    warp_b = fbm(size, rng, 6.0, 24.0, 1.0)
    shift = rng.uniform(0.0, 40.0, count)[slab]
    for harmonic, (a, b), amount, thin in ((1, (1, 2), 1.0, 0.045), (2, (2, -1), 0.6, 0.03), (3, (3, 5), 0.35, 0.018), (4, (5, -4), 0.2, 0.012)):
        phase = 2.0 * np.pi * (a * x + b * y) + (1.5 * warp_a + 0.35 * warp_b) * (1.0 + 0.3 * harmonic) + shift * harmonic
        width = thin * (3.0 + 2.5 * np.clip(warp_b, -1.0, 1.0))
        line = 1.0 - smoothstep(0.0, np.maximum(width, 0.01), np.abs(np.sin(phase * 0.5)))
        fade = smoothstep(-0.4, 0.8, fbm(size, rng, 2.0, 7.0, 1.0) + 0.3 * harmonic)
        strength = np.maximum(strength, line * fade * amount)
    cloud = blur(fbm(size, rng, 1.0, 5.0, 1.0), 6.0)
    return np.clip(strength, 0.0, 1.0), cloud


def _slabs(size: int, rng: np.random.Generator, courses: int, per_row: int) -> tuple[Array, Array, int]:
    """Slab number of each pixel and the distance in pixels to the nearest joint; alternate courses are shifted half a slab."""
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    course_h = size / courses
    row = np.floor(y / course_h).astype(int)
    width = size / per_row
    xs = (x + (row % 2) * width / 2.0) % size
    column = np.floor(xs / width).astype(int)
    slab = row * per_row + column
    dx = np.minimum(xs % width, width - xs % width)
    dy = np.minimum(y % course_h, course_h - y % course_h)
    return slab, np.minimum(dx, dy), courses * per_row


def marble_white(size: int) -> Picture:
    """White marble in slabs 1.5 m by 0.75 m, 3 m to the tile: tightly fitted, blue-grey veins of four thicknesses wandering through each slab, a faint cloudiness, a polished sheen."""
    rng = seeded('marble_white')
    slab, d_joint, count = _slabs(size, rng, 4, 2)
    veins, cloud = _veins(size, rng, slab, count)
    tone = rng.uniform(0.985, 1.01, count)[slab] + 0.012 * fbm(size, rng, 40.0, size / 3.0, 0.3)
    warm = rng.uniform(-0.012, 0.012, count)[slab]
    base = WHITE[None, None, :] * tone[..., None] + np.array([warm, 0.0 * warm, -warm], dtype='f4').transpose(1, 2, 0)
    base = base * (1.0 - 0.035 * np.clip(cloud, -1, 1)[..., None]) + 0.02 * np.clip(cloud, -1, 1)[..., None] * np.array([-0.4, 0.0, 0.5], dtype='f4')
    colour = mix(base, VEIN[None, None, :] * (0.9 + 0.2 * fbm(size, rng, 8.0, 40.0, 0.8))[..., None], (0.62 * veins)[..., None])
    joint = 1.0 - smoothstep(0.0, 1.4 * size / 1024.0, d_joint)
    colour = colour * (1.0 - 0.1 * joint[..., None]) * (1.0 + 0.012 * fbm(size, rng, 60.0, size / 2.0, 0.2)[..., None])
    height = 0.5 * blur(fbm(size, rng, 1.5, 6.0, 1.0), 3.0) - 0.15 * joint - 0.05 * veins
    height = blur(height, 1.0)
    ao = 1.0 - 0.18 * joint
    rough = np.clip(0.26 + 0.06 * fbm(size, rng, 3.0, 30.0, 0.8) + 0.12 * veins + 0.25 * joint, 0.1, 0.9)
    return Picture(np.clip(colour, 0, 1), height, strength=0.25, ao=ao, roughness=rough)


def marble_floor(size: int) -> Picture:
    """A floor of white marble squares 1.5 m across, 3 m to the tile, in two tones laid as a chequer with a thin blue-grey inlaid line round each square, polished and veined."""
    rng = seeded('marble_floor')
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    cell = size / 2.0
    column = np.floor(x / cell).astype(int)
    row = np.floor(y / cell).astype(int)
    slab = (row % 2) * 2 + (column % 2)
    d_joint = np.minimum(np.minimum(x % cell, cell - x % cell), np.minimum(y % cell, cell - y % cell))
    veins, cloud = _veins(size, rng, slab, 4)
    checker = ((column + row) % 2).astype('f4')
    base = mix(np.array([0.94, 0.945, 0.955], dtype='f4'), np.array([0.82, 0.85, 0.9], dtype='f4'), (0.55 * checker)[..., None])
    base = base * (1.0 - 0.04 * np.clip(cloud, -1, 1)[..., None])
    colour = mix(base, VEIN[None, None, :], (0.55 * veins)[..., None])
    inlay = 1.0 - smoothstep(size * 0.003, size * 0.007, np.abs(d_joint - size * 0.04))
    colour = mix(colour, np.array([0.42, 0.5, 0.68], dtype='f4'), (0.8 * inlay)[..., None])
    joint = 1.0 - smoothstep(0.0, 1.4 * size / 1024.0, d_joint)
    colour = colour * (1.0 - 0.14 * joint[..., None]) * (1.0 + 0.012 * fbm(size, rng, 60.0, size / 2.0, 0.2)[..., None])
    # feet wear the polish off toward the middle of each square, a little
    wear = blur(fbm(size, rng, 2.0, 9.0, 1.0), 4.0)
    rough = np.clip(0.2 + 0.05 * wear + 0.15 * smoothstep(0.1, 1.0, wear) + 0.3 * joint, 0.1, 0.9)
    height = blur(0.5 * blur(fbm(size, rng, 1.5, 6.0, 1.0), 3.0) - 0.15 * joint - 0.05 * inlay, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=0.25, ao=1.0 - 0.15 * joint, roughness=rough)


def vault_plaster(size: int) -> Picture:
    """The painted webs of the vault, 2 m to the tile: pale blue-grey plaster with soft clouds, brush marks and small gilt stars of five sizes."""
    rng = seeded('vault_plaster')
    cloud = blur(fbm(size, rng, 1.5, 7.0, 1.1), 3.0)
    brush = streaks(size, rng, 8.0, 80.0, 'x')
    base = mix(np.array([0.62, 0.7, 0.82], dtype='f4'), np.array([0.78, 0.83, 0.9], dtype='f4'), (0.5 + 0.35 * cloud)[..., None])
    colour = base * (0.97 + 0.03 * brush)[..., None]
    star = np.zeros((size, size), dtype='f4')
    yy, xx = np.mgrid[0:size, 0:size].astype('f4')
    for _ in range(26):
        cx, cy = rng.uniform(0, size, 2)
        r = rng.choice([0.012, 0.016, 0.022, 0.03]) * size
        for k in range(4):
            a = k * np.pi / 4.0 + 0.3
            dx, dy = np.cos(a), np.sin(a)
            along = np.abs((xx - cx) * dx + (yy - cy) * dy)
            across = np.abs(-(xx - cx) * dy + (yy - cy) * dx)
            taper = np.clip(1.0 - along / (r * (1.0 if k % 2 == 0 else 0.62)), 0.0, 1.0)
            star = np.maximum(star, (across < r * 0.16 * taper + 0.6) * (taper > 0))
    star = blur(star, 0.7)
    gilt = np.array([0.88, 0.7, 0.28], dtype='f4')
    colour = mix(colour, gilt, np.clip(star, 0, 1)[..., None])
    height = 0.02 * fbm(size, rng, 6.0, 60.0, 0.7) + 0.05 * star
    rough = np.clip(0.85 - 0.45 * star + 0.05 * brush, 0.2, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=0.4, ao=1.0, roughness=rough, metallic=np.clip(star * 0.8, 0, 1))


def glass_leaded(size: int) -> Picture:
    """The stained glass seen from outside, 0.5 m to the tile: dark blue-green quarries in a diamond lattice of lead, each pane faintly its own shade, with a hint of the colours behind them."""
    rng = seeded('glass_leaded')
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    d = 8.0
    u, v = (x + y) * d, (x - y) * d
    cu, cv = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - cu, v - cv
    edge = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv)) / d * size
    lead = 1.0 - smoothstep(size * 0.003, size * 0.011, edge)
    pane = np.random.default_rng(5).uniform(0.0, 1.0, (4 * int(d) + 4, 4 * int(d) + 4))[(cu % int(2 * d)) % (4 * int(d)), (cv % int(2 * d)) % (4 * int(d))]
    glass = mix(np.array([0.045, 0.075, 0.11], dtype='f4'), np.array([0.07, 0.11, 0.17], dtype='f4'), pane[..., None])
    glass = glass * (0.85 + 0.3 * fbm(size, rng, 2.0, 16.0, 1.0)[..., None])
    colour = mix(glass, np.array([0.05, 0.05, 0.055], dtype='f4'), (0.95 * lead)[..., None])
    height = blur(lead * 0.8 + 0.05 * pane, 0.7)
    return Picture(np.clip(colour, 0, 1), height, strength=0.9, ao=1.0 - 0.3 * lead, roughness=np.clip(0.12 + 0.55 * lead, 0, 1), metallic=0.7 * lead)


def carpet_runner(size: int) -> Picture:
    """The runner of the processional, one repeat 2.4 m long and 2.2 m wide: deep blue wool with a silver border, a row of crescents and stars down the middle, worn at the pile."""
    rng = seeded('carpet_runner')
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    blue = np.array([0.1, 0.2, 0.55], dtype='f4')
    wool = 0.88 + 0.12 * fbm(size, rng, 40.0, size / 3.0, 0.4)
    field = blue[None, None, :] * wool[..., None]
    edge = np.minimum(x, 1.0 - x)
    silver = np.array([0.72, 0.76, 0.84], dtype='f4')
    band = smoothstep(0.045, 0.05, edge) * (1.0 - smoothstep(0.085, 0.09, edge))
    thin = smoothstep(0.11, 0.115, edge) * (1.0 - smoothstep(0.125, 0.13, edge))
    colour = mix(field, silver, np.clip(band + thin, 0, 1)[..., None] * 0.9)
    # a crescent and a star in turn down the middle
    for cy, kind in ((0.25, 'crescent'), (0.75, 'star')):
        dx, dy = (x - 0.5) / 0.2, (y - cy) / 0.2
        r = np.hypot(dx, dy)
        if kind == 'crescent':
            motif = (r < 1.0) & (np.hypot(dx - 0.35, dy) > 0.85)
        else:
            theta = np.arctan2(dy, dx)
            motif = r < 0.42 + 0.58 * np.abs(np.cos(2.5 * theta)) ** 3
        colour = mix(colour, silver * 0.95, (0.85 * motif.astype('f4'))[..., None])
    pile = 0.5 + 0.5 * fbm(size, rng, 60.0, size / 2.0, 0.3)
    colour = colour * (0.9 + 0.1 * pile[..., None])
    worn = blur(fbm(size, rng, 1.0, 4.0, 1.0), 8.0)
    colour = colour * (1.0 - 0.1 * smoothstep(0.1, 0.9, 0.5 + 0.4 * worn))[..., None]
    height = 0.05 * pile
    return Picture(np.clip(colour, 0, 1), height, strength=0.5, ao=cavity(height, size / 80.0, 1.0), roughness=0.95, metallic=0.0)
