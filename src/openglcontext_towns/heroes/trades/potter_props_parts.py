"""Parts shared by the potter's props: unfired pots on boards and racks, timber helpers and a draped cloth."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, sheet
from openglcontext_towns.heroes.trades.shapes import lathe

__all__ = ['bevel', 'greenware', 'draped_cloth', 'GREENWARE_KINDS']

#: The unfired pots a potter dries: name to (radius of the belly, height).
GREENWARE_KINDS = {'jar': (0.07, 0.14), 'jug': (0.06, 0.17), 'bowl': (0.1, 0.07), 'pot': (0.085, 0.11), 'cup': (0.045, 0.08)}


def bevel(f: Frame, amount: float = 0.004) -> float:
    """The chamfer for a timber edge at this detail: ``amount`` at detail 0, none beyond."""
    return amount if f.detail == 0 else 0.0


def greenware(f: Frame, base: Point, kind: str, *, scale: float = 1.0, material: str = 'clay_green') -> None:
    """An unfired pot of ``kind`` (a key of :data:`GREENWARE_KINDS`) standing on ``base``, drawn in grey dry clay; open at the mouth, with a short inside.

    Detail 1 draws a closed solid of three surfaces and detail 2 a cone.
    """
    b = np.asarray(base, dtype='f8')
    r, h = GREENWARE_KINDS[kind]
    r, h = r * scale, h * scale
    if f.detail >= 2:
        lathe(f, material, b, [(r * 0.6, 0.0), (r, h * 0.45), (r * 0.6, h), (0.0, h)], 4)
        return
    cols = 10 if f.detail == 0 else 6
    if kind == 'bowl':
        outline = [(r * 0.45, 0.0), (r * 0.6, h * 0.25), (r * 0.88, h * 0.65), (r, h), (r * 0.9, h), (r * 0.5, h * 0.3), (0.0, h * 0.25)]
    elif kind == 'cup':
        outline = [(r * 0.7, 0.0), (r * 0.95, h * 0.3), (r, h), (r * 0.88, h), (r * 0.82, h * 0.3), (0.0, h * 0.25)]
    elif kind == 'pot':
        outline = [(r * 0.6, 0.0), (r * 0.95, h * 0.3), (r, h * 0.55), (r * 0.82, h * 0.92), (r * 0.9, h), (r * 0.72, h), (r * 0.7, h * 0.85), (0.0, h * 0.85)]
    else:
        outline = [(r * 0.58, 0.0), (r * 0.95, h * 0.28), (r, h * 0.52), (r * 0.7, h * 0.85), (r * 0.56, h * 0.93), (r * 0.66, h), (r * 0.5, h), (r * 0.48, h * 0.86), (0.0, h * 0.86)]
    if f.detail == 1:
        outline = [outline[0], outline[len(outline) // 2], outline[-3], outline[-1]] if kind != 'bowl' else outline
    lathe(f, material, b, outline, cols)


def draped_cloth(f: Frame, material: str, lo: Point, hi: Point, *, sag: float = 0.05, rows: int = 5, fall: float = 0.14) -> None:
    """A cloth laid over a box from ``lo`` to ``hi`` and hanging ``fall`` metres over its front edge (the +z side), a little loose over the top."""
    x0, y0, z0 = (float(v) for v in lo)
    x1, y1, z1 = (float(v) for v in hi)
    n = 6 if f.detail == 0 else 3
    grid = np.zeros((n + 1, rows + 1, 3))
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        for j in range(rows + 1):
            t = j / rows
            # runs from the back edge over the top, then down the front
            if t < 0.7:
                u = t / 0.7
                z = z0 + (z1 - z0) * u
                y = y1 + 0.006 + sag * math.sin(math.pi * u) * (0.4 + 0.6 * math.sin(math.pi * i / n))
            else:
                u = (t - 0.7) / 0.3
                z = z1 + 0.012 + 0.02 * math.sin(math.pi * u) * (1 + math.sin(3 * i))
                y = y1 - fall * u
            grid[i, j] = (x + 0.01 * math.sin(2 * math.pi * j / rows + i), y, z)
    sheet(f, material, grid, facing=(0.0, 1.0, 0.3))
