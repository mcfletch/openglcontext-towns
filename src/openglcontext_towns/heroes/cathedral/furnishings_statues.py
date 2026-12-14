"""The statues of the Silver Huntress and her attendants, carved in white marble.

The goddess is tall and slender, her ears long and pointed, her hair loose to the knee, a crescent of gilt in her crown; she holds a flowering bough in one hand and
a bow in the other, and a white deer stands at her feet on the great statue's plinth. Her attendants are plainer figures in long robes with their hands together.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.furnishings_base import box, massing
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, skin, tube

__all__ = ['elf_statue']

STONE, CARVED, GILT = 'marble_statue', 'marble_carved', 'gilt'


def _plinth(f: Frame, width: float, height: float, depth: float) -> None:
    box(f, CARVED, (-width / 2.0, 0.0, -depth / 2.0), (width / 2.0, height, depth / 2.0), grain=1)
    if f.detail < 2:
        box(f, CARVED, (-width / 2.0 - 0.05, height - 0.1, -depth / 2.0 - 0.05), (width / 2.0 + 0.05, height, depth / 2.0 + 0.05), grain=0)
        box(f, CARVED, (-width / 2.0 - 0.05, 0.0, -depth / 2.0 - 0.05), (width / 2.0 + 0.05, 0.12, depth / 2.0 + 0.05), grain=0)


def _fine(f: Frame, base: int) -> int:
    return base if f.detail == 0 else max(6, base // 2)


def elf_statue(f: Frame, height: float, *, plinth: tuple[float, float, float], bow: bool = False, bough: bool = False, deer: bool = False, hands_together: bool = False) -> None:
    """A standing elf of ``height`` metres in a long robe on a plinth ``(width, height, depth)``; its front is toward +z."""
    p_w, p_h, p_d = plinth
    _plinth(f, p_w, p_h, p_d)
    h = height
    y0 = p_h
    if f.detail >= 2:
        massing(f, (STONE, (-0.25 * h / 3.4, y0, -0.2 * h / 3.4), (0.25 * h / 3.4, y0 + h * 0.86, 0.2 * h / 3.4)))
        return
    sides = _fine(f, 20)
    # the robe, flaring to the hem, with a girdle and a hem band
    robe = [(0.0, 0.0), (0.15 * h, 0.0), (0.145 * h, 0.03 * h), (0.12 * h, 0.2 * h), (0.075 * h, 0.4 * h), (0.055 * h, 0.55 * h), (0.062 * h, 0.66 * h), (0.07 * h, 0.76 * h),
            (0.068 * h, 0.8 * h), (0.03 * h, 0.835 * h), (0.025 * h, 0.86 * h), (0.0, 0.86 * h)]
    lathe(f, STONE, (0.0, y0, 0.0), [(r, y) for r, y in robe], count=sides)
    lathe(f, GILT, (0.0, y0 + 0.545 * h, 0.0), [(0.0575 * h, 0.0), (0.0615 * h, 0.01 * h), (0.0615 * h, 0.03 * h), (0.0575 * h, 0.04 * h)], count=sides)
    # a cloak falling from the shoulders behind her
    back = [(0.0, 0.0, -0.05 * h), (0.0, 0.26 * h, -0.09 * h), (0.0, 0.7 * h, -0.075 * h), (0.0, 0.8 * h, -0.05 * h)]
    cloak = [np.array([x, y0 + y, z]) for x, y, z in back]
    grid = np.zeros((7, len(cloak), 3))
    for i, s in enumerate(np.linspace(-1.0, 1.0, 7)):
        for j, base in enumerate(cloak):
            width = (0.07 + 0.09 * (1.0 - j / (len(cloak) - 1.0))) * h
            grid[i, j] = base + np.array([s * width, 0.0, 0.01 * h * math.sin(s * 5.0 + j)])
    skin(f, STONE, grid, around=(0.0, y0 + 0.4 * h, 0.1 * h), away=False)
    # the head with its pointed ears, loose hair and a gilt crescent
    head_y = y0 + 0.905 * h
    ellipsoid(f, STONE, (0.0, head_y, 0.0), (0.03 * h, 0.04 * h, 0.034 * h), count=_fine(f, 14), rows=_fine(f, 10))
    ellipsoid(f, STONE, (0.0, head_y + 0.004 * h, -0.006 * h), (0.034 * h, 0.044 * h, 0.034 * h), count=_fine(f, 14), rows=_fine(f, 10), cut=(0.18, 1.0))
    ellipsoid(f, STONE, (0.0, head_y - 0.008 * h, 0.03 * h), (0.006 * h, 0.012 * h, 0.01 * h), count=6, rows=5)
    for side in (-1.0, 1.0):
        tube(f, STONE, [(side * 0.029 * h, head_y + 0.004 * h, 0.0), (side * 0.048 * h, head_y + 0.016 * h, -0.004 * h), (side * 0.068 * h, head_y + 0.038 * h, -0.008 * h)], [0.009 * h, 0.006 * h, 0.0], count=6)
    for side in (-1.0, 1.0):
        tube(f, STONE, [(side * 0.02 * h, head_y + 0.03 * h, -0.02 * h), (side * 0.036 * h, head_y - 0.02 * h, -0.032 * h), (side * 0.05 * h, y0 + 0.62 * h, -0.05 * h), (side * 0.045 * h, y0 + 0.4 * h, -0.075 * h)],
             [0.012 * h, 0.016 * h, 0.018 * h, 0.01 * h], count=6)
    arc = [(0.034 * h * math.cos(a), head_y + 0.044 * h + 0.016 * h * math.sin(a), 0.01 * h) for a in np.linspace(math.pi * 0.15, math.pi * 0.85, 9)]
    tube(f, GILT, arc, 0.004 * h, count=5)
    # arms: the bough raised on one side and the bow held on the other, or the hands together
    shoulder_y = y0 + 0.78 * h
    if hands_together:
        for side in (-1.0, 1.0):
            tube(f, STONE, [(side * 0.075 * h, shoulder_y, 0.0), (side * 0.095 * h, shoulder_y - 0.1 * h, 0.03 * h), (side * 0.03 * h, shoulder_y - 0.14 * h, 0.07 * h)], [0.018 * h, 0.016 * h, 0.012 * h], count=6)
    else:
        tube(f, STONE, [(-0.075 * h, shoulder_y, 0.0), (-0.12 * h, shoulder_y - 0.08 * h, 0.04 * h), (-0.15 * h, shoulder_y + 0.0 * h, 0.07 * h)], [0.018 * h, 0.016 * h, 0.012 * h], count=6)
        tube(f, STONE, [(0.075 * h, shoulder_y, 0.0), (0.115 * h, shoulder_y - 0.09 * h, 0.03 * h), (0.14 * h, shoulder_y - 0.17 * h, 0.06 * h)], [0.018 * h, 0.016 * h, 0.012 * h], count=6)
    if bough:
        stem = [(-0.15 * h, shoulder_y + 0.0 * h, 0.07 * h), (-0.17 * h, shoulder_y + 0.12 * h, 0.06 * h), (-0.15 * h, shoulder_y + 0.25 * h, 0.04 * h)]
        tube(f, STONE, stem, [0.006 * h, 0.005 * h, 0.002 * h], count=5)
        for x, y, z in ((-0.17 * h, shoulder_y + 0.12 * h, 0.06 * h), (-0.16 * h, shoulder_y + 0.18 * h, 0.05 * h), (-0.15 * h, shoulder_y + 0.24 * h, 0.04 * h)):
            for side in (-1.0, 1.0):
                ellipsoid(f, STONE, (x + side * 0.025 * h, y, z), (0.022 * h, 0.006 * h, 0.01 * h), count=6, rows=4)
    if bow:
        arc = [(0.145 * h + 0.03 * h * math.sin(a), shoulder_y - 0.17 * h + 0.26 * h * (a / math.pi - 0.5), 0.06 * h) for a in np.linspace(0.0, math.pi, 9)]
        tube(f, GILT, arc, 0.006 * h, count=6)
        tube(f, STONE, [arc[0], arc[-1]], 0.0015 * h, count=4, ends=False)
    if deer:
        _deer(f, p_h, h, p_w)


def _deer(f: Frame, base: float, h: float, plinth_width: float) -> None:
    """A white deer standing at the goddess's side on the plinth, its head turned up toward her."""
    x = -0.42 * h / 3.6
    scale = 0.42 * h / 3.6
    y = base + 0.62 * scale * 3.4 / 3.4
    sides = _fine(f, 12)
    ellipsoid(f, STONE, (x, y + 0.1, 0.1), (0.5 * scale, 0.22 * scale, 0.2 * scale), count=sides, rows=8, axes=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))
    for dx, dz in ((-0.14, 0.4), (0.14, 0.4), (-0.14, -0.22), (0.14, -0.22)):
        tube(f, STONE, [(x + dx * scale, y - 0.0 * scale, 0.1 + dz * scale * 0.7), (x + dx * scale, base + 0.0, 0.1 + dz * scale * 0.7)], [0.05 * scale, 0.03 * scale], count=6)
    tube(f, STONE, [(x, y + 0.2 * scale, 0.1 + 0.42 * scale), (x, y + 0.5 * scale, 0.1 + 0.56 * scale), (x, y + 0.7 * scale, 0.1 + 0.62 * scale)], [0.09 * scale, 0.07 * scale, 0.06 * scale], count=8)
    ellipsoid(f, STONE, (x, y + 0.74 * scale, 0.1 + 0.68 * scale), (0.07 * scale, 0.09 * scale, 0.13 * scale), count=8, rows=6)
    for side in (-1.0, 1.0):
        tube(f, STONE, [(x + side * 0.05 * scale, y + 0.82 * scale, 0.1 + 0.6 * scale), (x + side * 0.1 * scale, y + 1.05 * scale, 0.1 + 0.58 * scale), (x + side * 0.2 * scale, y + 1.3 * scale, 0.1 + 0.55 * scale)],
             [0.015 * scale, 0.012 * scale, 0.006 * scale], count=5)


@piece('cath_statue_goddess_high', (1.52, 4.89, 1.2), 'the Silver Huntress 3.5 m high on a plinth, a flowering bough in one hand and a bow in the other, a white deer at her feet', kind='statue', budget=9000,
       tags=('deity', 'goddess'))
def goddess_high(f: Frame) -> None:
    elf_statue(f, 3.6, plinth=(1.4, 1.2, 1.1), bow=True, bough=True, deer=True)


@piece('statue_goddess_small', (0.5, 1.18, 0.42), 'the Silver Huntress 1.0 m high on a low plinth, with her bough and her bow, small enough for a niche', kind='statue', budget=5000, tags=('deity', 'goddess'))
def goddess_small(f: Frame) -> None:
    elf_statue(f, 1.0, plinth=(0.4, 0.15, 0.32), bow=True, bough=True)


@piece('cath_statue_attendant', (0.69, 2.38, 0.64), 'an elf of her train, tall and veiled, hands together, on a plinth 0.3 m high', kind='statue', budget=3500, tags=('deity', 'attendant'))
def attendant(f: Frame) -> None:
    elf_statue(f, 2.15, plinth=(0.44, 0.3, 0.34), hands_together=True)
