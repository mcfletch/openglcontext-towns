"""The cellar's pictures: old brick with damp and salt, dark sewer water, a floor with a chalk ring, and the four sigils painted and burnt on the crates.

:mod:`~openglcontext_towns.heroes.artwork` makes an :class:`~openglcontext_towns.heroes.artwork.Art` of each entry of :data:`CELLAR_SPECS` and draws it with the painter of
the same name in :data:`CELLAR_PAINTERS`.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    Sketch,
    blur,
    cavity,
    fbm,
    mix,
    ramp,
    rune_strokes,
    seeded,
    smoothstep,
    streaks,
)
from openglcontext_towns.heroes.artwork_relief import _to_square
from openglcontext_towns.heroes.artwork_surfaces import oak_grain

__all__ = ['CELLAR_SPECS', 'CELLAR_PAINTERS', 'SIGILS', 'CRATE_ASPECT']

Array = np.ndarray

#: Width over height of the face of a sigil crate, and the names of the four sigils.
CRATE_ASPECT = 5.0 / 3.0
SIGILS = ('a', 'b', 'c', 'd')


def cellar_brick(size: int) -> Picture:
    """Old hand-made brick, 0.9 m to the tile in courses of 7 cm: each brick its own red, brown or grey, dark mortar, a rising damp that darkens the foot and a white bloom of salt."""
    rng = seeded('cellar_brick')
    courses = 13
    course_h = size / courses
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    row = np.floor(y / course_h).astype(int)
    per_row = 6
    brick_w = size / per_row
    shift = (row % 2) * brick_w / 2.0
    xs = (x + shift) % size
    col = np.floor(xs / brick_w).astype(int)
    ident = row * per_row + col
    dx = np.minimum(xs % brick_w, brick_w - xs % brick_w)
    dy = np.minimum(y % course_h, course_h - y % course_h)
    d_joint = np.minimum(dx, dy)
    mortar = 1.0 - smoothstep(size * 0.003, size * 0.011, d_joint)
    tone = rng.uniform(0.7, 1.15, courses * per_row + per_row)[ident]
    hue = rng.uniform(0.0, 1.0, courses * per_row + per_row)[ident]
    brick = mix(np.array([0.46, 0.2, 0.14], dtype='f4'), np.array([0.36, 0.26, 0.2], dtype='f4'), hue[..., None]) * tone[..., None]
    grime = fbm(size, rng, 3, 40, 0.9)
    brick = brick * (0.85 + 0.12 * grime[..., None])
    damp = np.clip(1.0 - y / size * 1.4, 0.0, 1.0) ** 1.5 * (0.7 + 0.3 * fbm(size, rng, 2, 8, 1.1))
    brick = brick * (1.0 - 0.45 * damp[..., None])
    bloom = smoothstep(0.7, 1.4, fbm(size, rng, 6, 70, 0.7) + 0.9 * (damp - 0.4))
    brick = mix(brick, np.array([0.7, 0.68, 0.62], dtype='f4'), 0.5 * bloom[..., None])
    mortar_rgb = np.array([0.2, 0.19, 0.17], dtype='f4') * (0.8 + 0.3 * fbm(size, rng, 8, 100, 0.8)[..., None])
    colour = mix(brick, mortar_rgb, mortar[..., None])
    height = 0.7 - 0.5 * mortar + 0.05 * fbm(size, rng, 8, 120, 0.6) - 0.1 * bloom
    ao = 0.55 + 0.45 * (1.0 - mortar)
    rough = np.clip(0.8 - 0.35 * damp + 0.12 * bloom, 0.25, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=1.2, ao=ao, roughness=rough)


def sewer_water(size: int) -> Picture:
    """Slow dark water, 1.5 m to the tile: black-green with long ripples, a skin of scum and a faint green glow in the scum."""
    rng = seeded('sewer_water')
    ripples = streaks(size, rng, 6.0, 1.8, 'x')
    fine = fbm(size, rng, 6, 60, 0.9)
    scum = smoothstep(0.5, 1.4, fbm(size, rng, 4, 40, 0.8) + 0.4 * ripples)
    deep = np.array([0.012, 0.03, 0.026], dtype='f4')
    skin = np.array([0.06, 0.12, 0.07], dtype='f4')
    colour = mix(deep + 0.01 * ripples[..., None], skin, scum[..., None])
    height = 0.5 + 0.08 * ripples + 0.03 * fine + 0.1 * scum
    emissive = scum[..., None] * np.array([0.02, 0.1, 0.045], dtype='f4')
    return Picture(np.clip(colour, 0, 1), height, strength=0.7, ao=1.0, roughness=np.clip(0.06 + 0.5 * scum, 0.04, 0.8), emissive=emissive)


def cellar_chalk(size: int) -> Picture:
    """A 2 m square of cellar flags with a chalk ring, a six-pointed star inside it and a rune between each point, rubbed by feet at the edges."""
    rng = seeded('cellar_chalk')
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    px, py = x / size, y / size
    cells = 4
    gx, gy = np.floor(px * cells), np.floor(py * cells)
    ident = (gy * cells + gx).astype(int)
    d_joint = np.minimum(np.minimum(px * cells % 1, 1 - px * cells % 1), np.minimum(py * cells % 1, 1 - py * cells % 1)) * size / cells
    seam = 1.0 - smoothstep(1.0, 4.0, d_joint)
    tone = rng.uniform(0.7, 1.1, cells * cells)[ident]
    base = mix(np.array([0.2, 0.21, 0.2], dtype='f4'), np.array([0.3, 0.3, 0.28], dtype='f4'), fbm(size, rng, 4, 40, 0.9)[..., None] * 0.4 + 0.5) * tone[..., None]
    flags = mix(base, np.array([0.07, 0.07, 0.065], dtype='f4'), seam[..., None])
    sketch = Sketch(size, 1.0)
    chalk = sketch.mask()
    steps = 72
    for r, w in ((0.44, 0.012), (0.39, 0.008)):
        ring = [(0.5 + r * math.cos(2 * math.pi * k / steps), 0.5 + r * math.sin(2 * math.pi * k / steps)) for k in range(steps + 1)]
        sketch.line(chalk, ring, w)
    for tri in range(2):
        pts = [(0.5 + 0.39 * math.cos(math.pi / 2 + tri * math.pi / 3 + k * 2 * math.pi / 3), 0.5 - 0.39 * math.sin(math.pi / 2 + tri * math.pi / 3 + k * 2 * math.pi / 3)) for k in range(3)]
        sketch.line(chalk, [*pts, pts[0]], 0.009)
    for k in range(6):
        a = math.pi / 6 + k * math.pi / 3
        for stroke in rune_strokes(k * 2):
            pts = [(0.5 + 0.415 * math.cos(a) + (sx - 0.5) * 0.05, 0.5 - 0.415 * math.sin(a) + (sy - 0.5) * 0.05) for sx, sy in stroke]
            sketch.line(chalk, pts, 0.005)
    marks = _to_square(np.asarray(chalk, dtype='f4') / 255.0, size)
    scuff = smoothstep(0.2, 0.9, fbm(size, rng, 6, 80, 0.8) + 0.5)
    wear = marks * (0.55 + 0.45 * scuff)
    wear *= 1.0 - 0.7 * smoothstep(0.38, 0.5, np.hypot(px - 0.5, py - 0.5))
    chalk_rgb = np.array([0.8, 0.79, 0.74], dtype='f4')
    colour = mix(flags, chalk_rgb, np.clip(wear * 1.1, 0, 1)[..., None])
    height = 0.55 - 0.3 * seam + 0.1 * fbm(size, rng, 6, 80, 0.7) + 0.06 * wear
    return Picture(np.clip(colour, 0, 1), height, strength=0.9, ao=0.7 + 0.3 * (1 - seam), roughness=np.clip(0.55 + 0.3 * wear, 0.3, 0.95), wrap=False)


def _sigil_strokes(name: str) -> tuple[list[list[tuple[float, float]]], list[tuple[float, float, float]]]:
    """The strokes of a sigil as polylines about the origin in picture units (the picture is 1 high), and its filled discs as ``(x, y, radius)``."""
    lines: list[list[tuple[float, float]]] = []
    discs: list[tuple[float, float, float]] = []

    def ring(r: float, steps: int = 48, start: float = 0.0, span: float = 2 * math.pi) -> list[tuple[float, float]]:
        return [(r * math.cos(start + span * k / steps), r * math.sin(start + span * k / steps)) for k in range(steps + 1)]

    if name == 'a':
        lines += [ring(0.33), ring(0.27)]
        for tri in range(2):
            pts = [(0.27 * math.cos(math.pi / 2 + tri * math.pi / 3 + k * 2 * math.pi / 3), -0.27 * math.sin(math.pi / 2 + tri * math.pi / 3 + k * 2 * math.pi / 3)) for k in range(3)]
            lines.append([*pts, pts[0]])
        discs += [(0.0, 0.0, 0.03)]
        for k in range(6):
            discs.append((0.33 * math.cos(k * math.pi / 3), 0.33 * math.sin(k * math.pi / 3), 0.018))
    elif name == 'b':
        outer = [(0.0, -0.3), (0.28, 0.2), (-0.28, 0.2)]
        lines += [[*outer, outer[0]]]
        inner = [(0.0, -0.19), (0.17, 0.12), (-0.17, 0.12)]
        lines += [[*inner, inner[0]]]
        lines.append([(-0.13, 0.0), (-0.06, -0.05), (0.0, -0.06), (0.06, -0.05), (0.13, 0.0), (0.06, 0.05), (0.0, 0.06), (-0.06, 0.05), (-0.13, 0.0)])
        discs += [(0.0, 0.0, 0.026)]
        for k in range(7):
            a = -math.pi / 2 + (k - 3) * 0.2
            lines.append([(0.36 * math.cos(a), 0.36 * math.sin(a)), (0.42 * math.cos(a), 0.42 * math.sin(a))])
    elif name == 'c':
        moon = ring(0.28, 40, 0.9, 4.4)
        lines += [moon, ring(0.2, 36, 1.0, 4.2)[::-1]]
        discs += [(0.2, 0.0, 0.035)]
        for k in range(3):
            for stroke in rune_strokes(k * 3 + 1):
                lines.append([(-0.34 + (sx - 0.5) * 0.07, -0.1 + k * 0.1 + (sy - 0.5) * 0.07) for sx, sy in stroke])
    else:
        lines += [ring(0.31, 56, 0.4, 5.6), [(0.31 * math.cos(0.4), 0.31 * math.sin(0.4)), (0.36 * math.cos(0.25), 0.36 * math.sin(0.25)), (0.34 * math.cos(0.05), 0.34 * math.sin(0.05))]]
        lines += [[(0.0, -0.22), (0.0, 0.22)], [(-0.22, 0.0), (0.22, 0.0)], [(-0.15, -0.15), (0.15, 0.15)], [(-0.15, 0.15), (0.15, -0.15)]]
        discs += [(0.0, 0.0, 0.025), (0.31 * math.cos(0.4), 0.31 * math.sin(0.4), 0.02)]
    return lines, discs


#: How each sigil is made: burnt into the wood with an iron, or painted through a stencil in a colour.
_SIGIL_INK = {'a': ('paint', (0.62, 0.1, 0.08)), 'b': ('burnt', (0.03, 0.02, 0.015)), 'c': ('paint', (0.78, 0.76, 0.68)), 'd': ('burnt', (0.04, 0.025, 0.02))}


def _crate_face(size: int, name: str) -> Picture:
    """The front of a crate, 0.5 m wide by 0.3 m high: three planks and a sigil, with a stencilled line of text under it."""
    rng = seeded('crate_sigil_' + name)
    aspect = CRATE_ASPECT
    sketch = Sketch(size, aspect)
    mark = sketch.mask()
    lines, discs = _sigil_strokes(name)
    cx, cy, scale = aspect * 0.5, 0.45, 0.78
    for pts in lines:
        sketch.line(mark, [(cx + px * scale, cy + py * scale) for px, py in pts], 0.011)
    for dx, dy, radius in discs:
        sketch.ellipse(mark, (cx + dx * scale, cy + dy * scale), radius * scale, radius * scale)
    for k in range(9):
        x = cx - 0.55 + k * 0.14
        for stroke in rune_strokes(int(rng.integers(0, 12))):
            sketch.line(mark, [(x + (sx - 0.5) * 0.05, 0.9 + (sy - 0.5) * 0.06) for sx, sy in stroke], 0.006)
    ink = _to_square(np.asarray(mark, dtype='f4') / 255.0, size)
    v, u = np.mgrid[0:size, 0:size].astype('f4')
    px, py = u / size * aspect, v / size
    planks = 3
    row = np.floor(py * planks).astype(int)
    across = py * planks - row
    plank = row * 2 + (px > rng.random(planks)[row] * aspect).astype(int)
    tone, ridges = oak_grain(size, rng, plank, across, 5.0, 'x')
    seam = np.minimum(across, 1 - across) * (1.0 / planks) * size
    gap = smoothstep(1.0, 4.5, seam)
    wood = ramp(np.clip(tone + 0.06 * fbm(size, rng, 3, 30, 1.0), 0, 1), [(0.0, (40, 28, 18)), (0.5, (96, 70, 44)), (1.0, (140, 108, 70))])
    wood = wood * (0.5 + 0.5 * gap)[..., None]
    kind, rgb = _SIGIL_INK[name]
    flake = smoothstep(0.3, 0.9, fbm(size, rng, 6, 80, 0.8) + 0.3)
    strength = ink * (0.6 + 0.4 * flake) if kind == 'paint' else ink * (0.9 - 0.2 * flake)
    colour = mix(wood, np.array(rgb, dtype='f4'), np.clip(strength, 0, 1)[..., None])
    height = 0.5 + 0.03 * ridges + 0.25 * gap + (0.05 * ink if kind == 'paint' else -0.1 * ink)
    height = blur(height, 0.7, False)
    ao = cavity(height, size / 60.0, 2.0, False)
    return Picture(np.clip(colour * (0.7 + 0.3 * ao)[..., None], 0, 1), height, strength=1.2, ao=ao, roughness=0.8, wrap=False)


def _crate_painter(name: str) -> Callable[[int], Picture]:
    return lambda size: _crate_face(size, name)


def _spec(size: int, scale: float, *, tiled: bool, colour: tuple[int, int, int], **named: Any) -> dict[str, Any]:
    return {'size': size, 'scale': scale, 'tiled': tiled, 'colour': colour, **named}


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
CELLAR_SPECS: dict[str, dict[str, Any]] = {
    'cellar_brick': _spec(512, 0.9, tiled=True, colour=(104, 58, 40), roughness=0.9),
    'sewer_water': _spec(256, 1.5, tiled=True, colour=(14, 30, 26), glows=True, roughness=0.1, double_sided=True),
    'cellar_chalk': _spec(512, 2.0, tiled=False, colour=(60, 60, 56), roughness=0.8),
    **{'crate_sigil_' + name: _spec(256, 0.5, tiled=False, colour=(96, 70, 44), roughness=0.85, aspect=CRATE_ASPECT) for name in SIGILS},
}

#: The function that draws each picture, taking its side in pixels.
CELLAR_PAINTERS: dict[str, Callable[[int], Picture]] = {
    'cellar_brick': cellar_brick, 'sewer_water': sewer_water, 'cellar_chalk': cellar_chalk,
    **{'crate_sigil_' + name: _crate_painter(name) for name in SIGILS},
}
