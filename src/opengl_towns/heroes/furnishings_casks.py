"""Casks: staved barrels with iron hoops, the cradles they lie on and the racks that hold them."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import (
    Point,
    bar,
    box,
    extrude,
    face,
    furnishing,
    massing,
    nail,
    revolve,
    unit,
)
from opengl_towns.vecmath import cross

__all__ = ['cask', 'chock']

STAVE_WOODS = ('oak_mid', 'oak_weathered', 'oak_dark')


def cask(f: Frame, centre: Point, length: float, belly: float, end: float, *, axis: Point = (0.0, 1.0, 0.0),
         staves: int = 14, hoops: Point = (0.08, 0.2), hoop_width: float = 0.035, iron: str = 'iron', wood: str = 'oak_mid',
         open_top: bool = False, rows: int = 8) -> None:
    """A cask of ``length`` along ``axis`` through ``centre``: ``belly`` the radius at the middle, ``end`` the radius at the heads.

    ``hoops`` are distances from each end, a hoop at each side of the middle. At detail 0 the staves are separate strips
    with a groove between them over a dark core; at detail 1 the body is a single surface. ``open_top`` leaves the far end open
    with a lip and a bottom ``0.03`` inside (a bucket).
    """
    c = np.asarray(centre, dtype='f8')
    a = unit(axis)
    o = c - a * length / 2

    def radius(s: float) -> float:
        t = 2 * s / length - 1
        return end + (belly - end) * (1 - t * t)

    inset = 0.02
    r_in = end * 0.92
    samples = [length * k / rows for k in range(rows + 1)]
    near = [(0.0, inset), (r_in, inset), (r_in, 0.0), (end + 0.004, 0.0)]
    far = [(end + 0.004, length), (r_in, length), (r_in, length - inset), (0.0, length - inset)]
    if open_top:
        far = [(end + 0.004, length), (end - 0.012, length), (end - 0.012, 0.05), (0.0, 0.05)]
    revolve(f, 'oak_dark', o, near, 12 if f.detail == 0 else 8, axis=a)
    revolve(f, 'oak_dark', o, far, 12 if f.detail == 0 else 8, axis=a)
    if f.detail > 0:
        revolve(f, wood, o, [(end + 0.004, 0.0), *[(radius(s), s) for s in samples[1:-1]], (end + 0.004, length)], 10, axis=a)
    else:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        u = unit(ref - a * float(np.dot(ref, a)))
        w = cross(a, u)
        revolve(f, 'plain_dark', o, [(end * 0.97, 0.0), *[(radius(s) * 0.975, s) for s in samples[1:-1]], (end * 0.97, length)], staves, axis=a)
        gap = 0.06 * 2 * math.pi / staves
        for k in range(staves):
            t0 = 2 * math.pi * k / staves + gap / 2
            t1 = 2 * math.pi * (k + 1) / staves - gap / 2
            tm = (t0 + t1) / 2
            material = STAVE_WOODS[(k * 7 + 3) % 3] if k % 5 else wood
            for i in range(len(samples) - 1):
                s0, s1 = samples[i], samples[i + 1]
                ring_rows = []
                for s in (s0, s1):
                    r = radius(s)
                    ring_rows.append([o + a * s + (u * math.cos(t) + w * math.sin(t)) * (r + (0.004 if abs(t - tm) < 1e-9 else 0.0))
                                 for t in (t0, tm, t1)])
                for j in range(2):
                    quad = [ring_rows[0][j], ring_rows[0][j + 1], ring_rows[1][j + 1], ring_rows[1][j]]
                    want = (u * math.cos(tm) + w * math.sin(tm))
                    face(f, material, quad, want, u_axis=tuple(unit(cross(a, want))), v_up=tuple(a))
    sides_around = 2 * staves if f.detail == 0 else 10
    for h in hoops:
        for s0 in (h, length - h - hoop_width):
            s1 = s0 + hoop_width
            r0, r1 = radius(s0) + 0.012, radius(s1) + 0.012
            revolve(f, iron, o, [(r0 - 0.012, s0), (r0, s0), (r1, s1), (r1 - 0.012, s1)], sides_around, axis=a)


def chock(f: Frame, x: float, z: float, thickness: float, width: float = 0.58, height: float = 0.2, valley: float = 0.11, material: str = 'oak_dark') -> None:
    """A cradle block a cask lies in: a base ``width`` wide with a V-shaped dish in its top, ``thickness`` along z, centred on ``x`` and ``z``."""
    h = width / 2
    section = [(0.0, 0.0), (h, 0.0), (h, height * 0.7), (h * 0.76, height), (h * 0.34, valley + 0.04), (0.0, valley), (-h * 0.34, valley + 0.04),
               (-h * 0.76, height), (-h, height * 0.7), (-h, 0.0)]
    if f.detail > 0:
        section = [(0.0, 0.0), (h, 0.0), (h * 0.76, height), (0.0, valley), (-h * 0.76, height), (-h, 0.0)]
    extrude(f, material, section, (x, 0.0, z - thickness / 2), (1, 0, 0), (0, 1, 0), (0, 0, thickness))


@furnishing('barrel_big', (0.9, 1.1, 0.9), 'a standing barrel of staves and iron hoops')
def barrel_big(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.4, 0.0, -0.4), (0.4, 1.1, 0.4)))
        return
    cask(f, (0.0, 0.55, 0.0), 1.1, 0.45, 0.38, staves=18, hoops=(0.1, 0.27), hoop_width=0.045, rows=8)


@furnishing('keg_on_cradle', (0.58, 0.62, 0.85), 'a keg lying on a timber cradle with a brass tap toward +z; the origin is on the bar top')
def keg_on_cradle(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.29, 0.0, -0.2), (0.29, 0.2, 0.2)), ('oak_mid', (-0.25, 0.1, -0.41), (0.25, 0.62, 0.31)))
        return
    axis_y, z0, length = 0.355, -0.41, 0.72
    cask(f, (0.0, axis_y, z0 + length / 2), length, 0.25, 0.2, axis=(0.0, 0.0, 1.0), staves=16, hoops=(0.045, 0.13), hoop_width=0.03)
    for z in (-0.18, 0.2):
        chock(f, 0.0, z, 0.09)
    box(f, 'oak_dark', (-0.27, 0.0, -0.3), (-0.2, 0.05, 0.32), bevel=0.01, grain=2)
    box(f, 'oak_dark', (0.2, 0.0, -0.3), (0.27, 0.05, 0.32), bevel=0.01, grain=2)
    # bung
    revolve(f, 'oak_mid', (0.0, axis_y + 0.245, z0 + length / 2), [(0.03, 0.0), (0.03, 0.03), (0.022, 0.036), (0.0, 0.036)], 8 if f.detail == 0 else 6)
    # tap: flange, body, spigot, handle
    head = z0 + length - 0.02
    revolve(f, 'brass', (0.0, axis_y - 0.07, head), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.012), (0.0, 0.012)], 10 if f.detail == 0 else 6, axis=(0, 0, 1))
    revolve(f, 'brass', (0.0, axis_y - 0.07, head), [(0.02, 0.0), (0.02, 0.1), (0.016, 0.115), (0.0, 0.115)], 8 if f.detail == 0 else 6, axis=(0, 0, 1))
    revolve(f, 'brass', (0.0, axis_y - 0.07, head + 0.1), [(0.016, 0.0), (0.016, -0.08), (0.011, -0.095), (0.0, -0.095)], 8 if f.detail == 0 else 6)
    box(f, 'brass', (-0.04, axis_y - 0.07 + 0.016, head + 0.07), (0.04, axis_y - 0.07 + 0.03, head + 0.085), bevel=0.004, grain=0)
    nail(f, (-0.18, axis_y + 0.0, z0 + 0.3), size=0.01)


@furnishing('cask_rack', (1.8, 1.5, 0.8), 'a timber rack with three casks lying on it, two below and one above')
def cask_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.92, 0.0, -0.4), (0.92, 0.1, 0.4)), ('oak_mid', (-0.92, 0.1, -0.34), (-0.34, 0.65, 0.34)),
                ('oak_mid', (0.34, 0.1, -0.34), (0.92, 0.65, 0.34)), ('oak_mid', (-0.3, 0.9, -0.34), (0.3, 1.45, 0.34)),
                ('oak_dark', (-0.92, 0.0, -0.4), (0.92, 1.5, -0.32)))
        return
    for x in (-0.46, 0.46):
        cask(f, (x, 0.38, 0.0), 0.68, 0.27, 0.22, axis=(0.0, 0.0, 1.0), staves=8, hoops=(0.06, 0.17), hoop_width=0.03, rows=6)
        chock(f, x, -0.2, 0.08, width=0.5, height=0.14, valley=0.07)
        chock(f, x, 0.2, 0.08, width=0.5, height=0.14, valley=0.07)
    cask(f, (0.0, 1.17, 0.0), 0.68, 0.27, 0.22, axis=(0.0, 0.0, 1.0), staves=8, hoops=(0.06, 0.17), hoop_width=0.03, rows=6)
    for z in (-0.2, 0.2):
        box(f, 'oak_dark', (-0.92, 0.0, z - 0.05), (0.92, 0.07, z + 0.05), bevel=0.012, grain=0)
        box(f, 'oak_dark', (-0.92, 0.84, z - 0.06), (0.92, 0.93, z + 0.06), bevel=0.012, grain=0)
        for x in (-0.28, 0.28):
            box(f, 'oak_dark', (x - 0.05, 0.93, z - 0.04), (x + 0.05, 1.04, z + 0.04), bevel=0.01, grain=1)
    for x in (-0.92, 0.0, 0.92):
        for z in (-0.38, 0.38):
            box(f, 'oak_dark', (x - 0.05, 0.0, z - 0.04), (x + 0.05, 1.5, z + 0.04), bevel=0.012, grain=1)
            nail(f, (x, 0.75, z + math.copysign(0.041, z)), size=0.016)
    for z in (-0.38, 0.38):
        box(f, 'oak_dark', (-0.92, 1.38, z - 0.05), (0.92, 1.5, z + 0.05), bevel=0.012, grain=0)
        bar(f, 'oak_dark', (-0.86, 0.1, z), (-0.1, 0.8, z), 0.08, 0.06, bevel=0.01)
        bar(f, 'oak_dark', (0.86, 0.1, z), (0.1, 0.8, z), 0.08, 0.06, bevel=0.01)
