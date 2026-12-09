"""The common room's heavy furniture: trestle tables, benches, stools."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar, box, furnishing, massing, nail, plank, revolve, wedge

PEG = 'oak_mid'


def peg(f: Frame, x: float, y: float, z: float, size: float = 0.024) -> None:
    """The pale end of a wooden peg standing a few millimetres proud of a face looking up."""
    if f.detail > 0:
        return
    box(f, PEG, (x - size / 2, y, z - size / 2), (x + size / 2, y + 0.007, z + size / 2), bevel=0.002, grain=1)


def trestle(f: Frame, x: float) -> None:
    """One trestle of a table: a head beam under the top, a post, two splayed legs and a foot beam."""
    box(f, 'oak_dark', (x - 0.06, 0.62, -0.32), (x + 0.06, 0.72, 0.32), bevel=0.012, grain=2)
    box(f, 'oak_dark', (x - 0.06, 0.0, -0.37), (x + 0.06, 0.09, 0.37), bevel=0.014, grain=2)
    box(f, 'oak_dark', (x - 0.05, 0.09, -0.06), (x + 0.05, 0.62, 0.06), bevel=0.01, grain=1)
    for side in (-1, 1):
        bar(f, 'oak_dark', (x, 0.08, side * 0.335), (x, 0.63, side * 0.25), 0.1, 0.07, bevel=0.01, up=(1.0, 0.0, 0.0))
        nail(f, (x + 0.056, 0.58, side * 0.255), size=0.016)
        nail(f, (x + 0.056, 0.14, side * 0.325), size=0.016)
        peg(f, x - 0.03, 0.72, side * 0.28, 0.026)
        peg(f, x + 0.03, 0.72, side * 0.12, 0.026)
    nail(f, (x + 0.061, 0.5, 0.0), size=0.016)


@furnishing('trestle_table', (2.4, 0.78, 0.8), 'two plank tops pegged to two trestles, a stretcher wedged through the posts')
def trestle_table(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-1.2, 0.72, -0.4), (1.2, 0.78, 0.4)), ('oak_dark', (-0.87, 0.0, -0.37), (-0.73, 0.72, 0.37)),
                ('oak_dark', (0.73, 0.0, -0.37), (0.87, 0.72, 0.37)))
        return
    plank(f, 'oak_dark', -1.2, 1.2, 0.72, 0.78, -0.4, -0.004, worn_front=False, worn_back=True,
          worn=[(-1.05, -0.62), (-0.2, 0.45), (0.85, 1.1)], notches=[(-0.5, 0.05, 0.02)], patch=(0.3, 0.95, 'oak_weathered'))
    plank(f, 'oak_dark', -1.2, 1.2, 0.72, 0.78, 0.004, 0.4, worn=[(-1.1, -0.7), (-0.3, 0.35), (0.8, 1.15)],
          notches=[(0.9, 0.05, 0.02), (-0.75, 0.035, 0.015)])
    for x in (-0.8, 0.8):
        trestle(f, x)
    for x in (-0.46, 0.46):
        box(f, 'oak_dark', (x - 0.035, 0.665, -0.34), (x + 0.035, 0.72, 0.34), bevel=0.008, grain=2)
        peg(f, x, 0.78, -0.2, 0.02)
        peg(f, x, 0.78, 0.18, 0.02)
    box(f, 'oak_dark', (-1.05, 0.255, -0.04), (1.05, 0.33, 0.04), bevel=0.01, grain=0)
    for x in (-0.93, 0.93):
        wedge(f, 'oak_mid', (x, 0.33, 0.0), 0.07)


@furnishing('bench', (2.4, 0.46, 0.3), 'a thick sawn seat plank on two board ends, worn pale along both edges')
def bench(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-1.2, 0.39, -0.15), (1.2, 0.46, 0.15)), ('oak_dark', (-1.06, 0.0, -0.13), (-0.96, 0.39, 0.13)),
                ('oak_dark', (0.96, 0.0, -0.13), (1.06, 0.39, 0.13)))
        return
    plank(f, 'oak_dark', -1.2, 1.2, 0.39, 0.455, -0.15, 0.15, cup=0.006, chamfer=0.014, worn_back=True,
          worn=[(-1.12, -0.7), (-0.5, 0.1), (0.3, 0.8), (0.95, 1.15)], notches=[(0.55, 0.045, 0.014), (-0.9, 0.03, 0.01)],
          patch=(-0.12, 0.42, 'oak_weathered'))
    for x in (-1.0, 1.0):
        box(f, 'oak_dark', (x - 0.03, 0.33, -0.135), (x + 0.03, 0.39, 0.135), bevel=0.008, grain=2)
        for side in (-1, 1):
            bar(f, 'oak_dark', (x, 0.005, side * 0.135), (x, 0.34, side * 0.1), 0.06, 0.075, bevel=0.01, up=(1.0, 0.0, 0.0))
        peg(f, x, 0.455, -0.06, 0.02)
        peg(f, x, 0.455, 0.06, 0.02)
        nail(f, (x + 0.031, 0.36, 0.0), size=0.014)
    box(f, 'oak_dark', (-1.07, 0.17, -0.025), (1.07, 0.23, 0.025), bevel=0.007, grain=0)
    for x in (-1.0, 1.0):
        wedge(f, 'oak_mid', (x * 1.05, 0.23, 0.0), 0.05)


@furnishing('stool', (0.34, 0.46, 0.34), 'a three-legged stool with a dished seat worn pale')
def stool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.17, 0.4, -0.17), (0.17, 0.46, 0.17)), ('oak_dark', (-0.14, 0.0, -0.14), (0.14, 0.4, 0.14)))
        return
    n = 12 if f.detail == 0 else 8
    seat = [(0.0, 0.405), (0.15, 0.405), (0.17, 0.42), (0.17, 0.442), (0.152, 0.455), (0.12, 0.45), (0.06, 0.444), (0.0, 0.441)]
    revolve(f, 'oak_dark', (0.0, 0.0, 0.0), seat, n, materials=['oak_dark', 'oak_dark', 'oak_dark', 'oak_dark', 'oak_mid', 'oak_mid', 'oak_mid'])
    legs = []
    for k in range(3):
        a = math.pi / 2 + 2 * math.pi * k / 3
        top = np.array([0.095 * math.cos(a), 0.415, 0.095 * math.sin(a)])
        foot = np.array([0.15 * math.cos(a), 0.006, 0.15 * math.sin(a)])
        legs.append((top, foot))
        axis = top - foot
        length = float(np.linalg.norm(axis))
        revolve(f, 'oak_dark', foot, [(0.021, 0.0), (0.024, length * 0.2), (0.03, length), (0.0, length + 0.002)], 8 if f.detail == 0 else 5,
                axis=axis)
        if f.detail == 0:
            revolve(f, 'oak_mid', (top[0], 0.455 - 0.01, top[2]), [(0.017, 0.0), (0.017, 0.012), (0.0, 0.012)], 6)
    if f.detail == 0:
        for (top_a, foot_a), (top_b, foot_b) in zip(legs, legs[1:] + legs[:1], strict=True):
            bar(f, 'oak_dark', foot_a * 0.6 + top_a * 0.4, foot_b * 0.6 + top_b * 0.4, 0.026, 0.026, bevel=0.005)
