"""Bakery goods: loaves in their shapes, a basket of rolls, trenchers, buns and pies."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.trades.containers import wicker_basket
from opengl_towns.heroes.trades.goods import good
from opengl_towns.heroes.trades.shapes import blob, spindle, tube
from opengl_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()

CRUST = 'bread_crust'


def _score(f: Frame, centre: np.ndarray, radii: tuple[float, float, float], cuts: list[list[tuple[float, float]]], *, width: float = 0.006) -> None:
    """Pale cuts laid on the top of an ellipsoid loaf: each cut is a path of ``(x, z)`` offsets from the centre, lifted onto the crust."""
    if f.detail > 0:
        return
    rx, ry, rz = radii
    for path in cuts:
        # sampled finely so the cut follows the dome and does not cut across it
        fine = [(a[0] + (b[0] - a[0]) * t / 5, a[1] + (b[1] - a[1]) * t / 5) for a, b in zip(path, path[1:], strict=False) for t in range(5)] + [path[-1]]
        points = [centre + np.array([x, ry * math.sqrt(max(0.0, 1.0 - (x / rx) ** 2 - (z / rz) ** 2)) + 0.001, z]) for x, z in fine]
        tube(f, 'crumb', points, width, 4, squash=0.3, caps=False)


@good('loaf_round', 'bakery', (0.196, 0.108, 0.19), 'a round loaf with its crown cut crosswise', weight=2.0, circular=True, triangles=400)
def loaf_round(f: Frame) -> None:
    radii = (0.098, 0.068, 0.098)
    c = np.array([0.0, radii[1] * 0.5, 0.0])
    if f.detail >= 2:
        blob(f, CRUST, c, radii, columns=6, rows=3, flat=0.25, base=0.0)
        return
    blob(f, CRUST, c, radii, columns=14 if f.detail == 0 else 8, rows=8 if f.detail == 0 else 4, flat=0.25, base=0.0, stream=Stream('loaf_round'), lump=0.04)
    _score(f, c, radii, [[(-0.05, -0.05), (0.0, 0.0), (0.05, 0.05)], [(-0.05, 0.05), (0.0, 0.0), (0.05, -0.05)]])


@good('loaf_long', 'bakery', (0.34, 0.078, 0.11), 'a long loaf slashed on the diagonal', weight=2.0, aligned=True, triangles=650)
def loaf_long(f: Frame) -> None:
    c = np.array([0.0, 0.0, 0.0])
    if f.detail >= 2:
        spindle(f, CRUST, c, (0.17, 0.05, 0.054), columns=6, rows=4, flat=0.3, base=0.0)
        return
    spindle(f, CRUST, c, (0.17, 0.05, 0.054), columns=12 if f.detail == 0 else 8, rows=12 if f.detail == 0 else 6, flat=0.3, base=0.0, stream=Stream('loaf_long'), lump=0.04)
    if f.detail == 0:
        for k in range(5):
            x = -0.095 + 0.0475 * k
            points = [np.array([x + 0.016 * s, 0.0, 0.021 * s]) for s in np.linspace(-1.0, 1.0, 9)]
            for p in points:
                p[1] = 0.02 + 0.05 * math.sqrt(max(0.0, 1.0 - (p[0] / 0.17) ** 2)) * math.sqrt(max(0.0, 1.0 - (p[2] / 0.054) ** 2)) + 0.001
            tube(f, 'crumb', points, 0.0045, 4, squash=0.3, caps=False)


@good('loaf_plait', 'bakery', (0.31, 0.077, 0.104), 'a plaited loaf of three strands, glazed', weight=1.0, aligned=True, triangles=850)
def loaf_plait(f: Frame) -> None:
    length = 0.15
    steps = 16 if f.detail == 0 else 9 if f.detail == 1 else 3
    sides = 8 if f.detail == 0 else 5 if f.detail == 1 else 3
    waves = 3.0 if f.detail < 2 else 1.5
    for strand in range(3):
        phase = strand * 2 * math.pi / 3
        pts, radii = [], []
        for k in range(steps + 1):
            t = k / steps
            x = -length + 2 * length * t
            a = waves * 2 * math.pi * t + phase
            taper = math.sin(math.pi * min(max(t, 0.02), 0.98)) ** 0.6
            pts.append(np.array([x, 0.04 + 0.012 * math.cos(a) * taper, 0.03 * math.sin(a) * taper]))
            radii.append(max(0.008, 0.026 * taper))
        tube(f, CRUST, pts, radii, sides)


@good('loaf_flat', 'bakery', (0.258, 0.067, 0.25), 'a flat round trencher loaf', weight=1.0, circular=True, stack=4, triangles=200)
def loaf_flat(f: Frame) -> None:
    blob(f, CRUST, (0.0, 0.0, 0.0), (0.128, 0.045, 0.128), columns=14 if f.detail == 0 else 8 if f.detail == 1 else 6, rows=6 if f.detail == 0 else 3 if f.detail == 1 else 2,
         flat=0.3, base=0.0, stream=Stream('loaf_flat'), lump=0.03)


@good('rolls_basket', 'bakery', (0.31, 0.12, 0.31), 'a wicker basket of rolls under a linen cloth', weight=1.5, circular=True, triangles=1300)
def rolls_basket(f: Frame) -> None:
    wicker_basket(f, (0.0, 0.0, 0.0), 0.15, 0.11, 0.1, handle=False, lining='linen', fill=0.4)
    stream = Stream('rolls_basket')
    spots = [(0.0, 0.0), (0.075, 0.03), (-0.07, 0.04), (0.02, -0.08), (-0.04, -0.07), (0.08, -0.05), (-0.09, -0.02), (0.0, 0.075)]
    if f.detail >= 2:
        blob(f, CRUST, (0.0, 0.07, 0.0), (0.1, 0.03, 0.1), columns=5, rows=2, flat=0.3, base=0.06)
        return
    levels = len(spots) if f.detail == 0 else 6
    for x, z in spots[:levels]:
        blob(f, CRUST, (x, 0.07, z), (0.036, 0.026, 0.036), columns=8 if f.detail == 0 else 6 if f.detail == 1 else 4, rows=4 if f.detail == 0 else 3 if f.detail == 1 else 2,
             stream=stream.child(x, z), lump=0.06, turn=stream.uniform(0, 3))
