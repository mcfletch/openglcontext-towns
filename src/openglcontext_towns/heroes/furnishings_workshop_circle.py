"""The summoning circle and what stands about it: the floor decal with its runes and glow, a bronze bowl, a curved knife, a sealed jar, and a chair with leather straps."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    bar,
    box,
    face,
    massing,
    nail,
    obox,
    revolve,
    turned_leg,
)
from openglcontext_towns.heroes.furnishings_workshop_curios import spin_y
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    ellipsoid,
    glass_jar,
    lathe,
    rough,
    tube,
    workshop,
)

__all__ = ['CIRCLE_RADIUS']

#: The radius of the decal: the plan's summoning circle.
CIRCLE_RADIUS = 1.5


@workshop('ws_circle', (3, 0, 3), 'a summoning circle drawn on the floor over scorched and scrubbed planks: three rings, a five-pointed star, runes between the rings, marks for five candles, a dark stain, and a faint violet glow along every line',
          kind='circle', budget=120, tags=('circle', 'glow'))
def circle(f: Frame) -> None:
    count = 64 if f.detail == 0 else 24 if f.detail == 1 else 10
    points = [np.array([CIRCLE_RADIUS * math.cos(2 * math.pi * k / count), 0.003, CIRCLE_RADIUS * math.sin(2 * math.pi * k / count)]) for k in range(count)]
    face(f, 'ws_circle', points, np.array([0.0, 1.0, 0.0]), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), offset=(0.5, 0.5))


@workshop('ws_ritual_bowl', (0.26, 0.09, 0.27), 'a wide bronze bowl blackened inside, with a crust of something dark dried on its rim and a glint of violet in the bottom', kind='ritual',
          budget=500, tags=('ritual',))
def ritual_bowl(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'copper', (0.24, 0.09, 0.24))
        return
    n = 16 if f.detail == 0 else 8
    lathe(f, 'copper', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.1, 0.03), (0.125, 0.08), (0.13, 0.095)], count=n)
    lathe(f, 'ws_iron_black', (0.0, 0.0, 0.0), [(0.13, 0.095), (0.12, 0.09), (0.095, 0.045), (0.0, 0.02)], count=n, inside=True)
    if f.detail == 0:
        revolve(f, 'ws_blood', (0.0, 0.022, 0.0), [(0.0, 0.0), (0.07, 0.0)], 12)
        ellipsoid(f, 'ws_gem_violet', (0.0, 0.03, 0.0), (0.018, 0.012, 0.018), count=7, rows=4)
        for k in range(3):
            a = 0.7 + k * 2.0
            tube(f, 'ws_blood', [(0.126 * math.cos(a), 0.092, 0.126 * math.sin(a)), (0.133 * math.cos(a), 0.06, 0.133 * math.sin(a))], [0.007, 0.003], count=4)


@workshop('ws_ritual_knife', (0.29, 0.02, 0.06), 'a curved dagger with a blackened blade, a bone grip and a brass guard, lying on its side', kind='ritual', budget=250, tags=('ritual',))
def ritual_knife(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_iron_black', (0.3, 0.02, 0.06))
        return
    blade = [(0.0, 0.0), (0.08, 0.012), (0.17, 0.0), (0.12, -0.02), (0.0, -0.012)]
    for a, b in zip(blade, blade[1:], strict=False):
        bar(f, 'ws_iron_black', (a[0] - 0.05, 0.01, a[1]), (b[0] - 0.05, 0.01, b[1]), 0.012, 0.008)
    obox(f, 'ws_brass_dark', (-0.055, 0.012, 0.0), spin_y(0.0), (0.006, 0.012, 0.025))
    obox(f, 'bone', (-0.11, 0.012, 0.0), spin_y(0.0), (0.05, 0.011, 0.011), bevel=0.003)
    if f.detail == 0:
        ellipsoid(f, 'ws_brass_dark', (-0.165, 0.012, 0.0), (0.011, 0.011, 0.011), count=6, rows=4)


@workshop('ws_jar_sealed', (0.12, 0.25, 0.12), 'a stoppered jar sealed over with black wax, a dim violet ember turning in its murk', kind='ritual', budget=500, tags=('ritual', 'jar'))
def jar_sealed(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_glass_smoke', (0.11, 0.2, 0.11))
        return
    glass_jar(f, 0.0, 0.0, 0.0, radius=0.06, height=0.21, glass='ws_glass_smoke', lid='ws_wax_black')
    if f.detail == 0:
        ellipsoid(f, 'ws_gem_violet', (0.0, 0.09, 0.0), (0.03, 0.036, 0.03), count=8, rows=5)
        lathe(f, 'ws_wax_black', (0.0, 0.195, 0.0), [(0.05, 0.0), (0.06, 0.01), (0.062, 0.03), (0.05, 0.045), (0.0, 0.05)], count=12)


@workshop('ws_chair_strapped', (0.62, 0.95, 0.61), 'a stout oak armchair with worn leather straps nailed to each arm and a bar across the front legs, its arm ends scored with tooth marks', kind='chair',
          budget=1900, tags=('chair', 'hint'))
def chair_strapped(f: Frame) -> None:
    wood = 'ws_oak_stained'
    if f.detail >= 2:
        massing(f, (wood, (-0.28, 0.0, -0.28), (0.28, 0.46, 0.28)), (wood, (-0.28, 0.46, -0.28), (0.28, 0.95, -0.2)), (wood, (-0.3, 0.46, -0.28), (-0.22, 0.7, 0.28)),
                (wood, (0.22, 0.46, -0.28), (0.3, 0.7, 0.28)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            turned_leg(f, wood, sx * 0.25, sz * 0.25, 0.0, 0.46, 0.036, count=8 if f.detail == 0 else 5)
        bar(f, wood, (sx * 0.27, 0.46, -0.27), (sx * 0.27, 0.95, -0.27), 0.05, 0.05, bevel=0.006)
        bar(f, wood, (sx * 0.27, 0.7, -0.27), (sx * 0.27, 0.72, 0.31), 0.065, 0.04, bevel=0.012)
        box(f, wood, (sx * 0.27 - 0.02, 0.46, 0.0), (sx * 0.27 + 0.02, 0.7, 0.04))
        box(f, wood, (sx * 0.27 - 0.02, 0.46, 0.26), (sx * 0.27 + 0.02, 0.72, 0.3))
        # the strap across each arm, buckled
        box(f, 'leather_black', (sx * 0.27 - 0.04, 0.72, 0.02), (sx * 0.27 + 0.04, 0.735, 0.18), bevel=0.003)
        box(f, 'leather_black', (sx * 0.27 - 0.04, 0.72, 0.02), (sx * 0.27 - 0.03, 0.735, 0.07))
        box(f, 'ws_brass_dark', (sx * 0.27 - 0.025, 0.735, 0.085), (sx * 0.27 + 0.025, 0.742, 0.1))
        nail(f, (sx * 0.27, 0.738, 0.15), size=0.012)
    box(f, wood, (-0.27, 0.42, -0.27), (0.27, 0.48, 0.28), bevel=0.01, grain=0)
    box(f, wood, (-0.27, 0.55, -0.29), (0.27, 0.9, -0.25), bevel=0.01, grain=1)
    box(f, wood, (-0.28, 0.9, -0.3), (0.28, 0.95, -0.24), bevel=0.01, grain=0)
    box(f, wood, (-0.25, 0.14, 0.23), (0.25, 0.18, 0.27), grain=0)
    box(f, 'leather_black', (-0.25, 0.14, 0.27), (-0.1, 0.17, 0.3))
    box(f, 'leather_black', (0.1, 0.14, 0.27), (0.25, 0.17, 0.3))
    if f.detail == 0:
        for sx in (-1, 1):
            for k in range(3):
                box(f, 'oak_weathered', (sx * 0.27 - 0.034, 0.718, 0.19 + 0.03 * k), (sx * 0.27 + 0.034, 0.726, 0.2 + 0.03 * k))
        ellipsoid(f, 'leather_black', (0.0, 0.5, 0.0), (0.22, 0.02, 0.22), count=10, rows=4)
