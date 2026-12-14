"""The common room's heavy furniture: trestle tables, benches, stools and tableware."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    bar,
    box,
    disc,
    furnishing,
    massing,
    nail,
    plank,
    revolve,
    sheet,
    wedge,
)
from openglcontext_towns.heroes.furnishings_vessels import boule, bowl, jug, loaf, mug

PEG = 'oak_mid'


def peg(f: Frame, x: float, y: float, z: float, size: float = 0.024) -> None:
    """The pale end of a wooden peg standing a few millimetres proud of a face looking up."""
    if f.detail > 0:
        return
    box(f, PEG, (x - size / 2, y - 0.001, z - size / 2), (x + size / 2, y + 0.007, z + size / 2), bevel=0.002, grain=1)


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
    plank(f, 'oak_dark', -1.2, 1.2, 0.72, 0.78, -0.4, -0.004, cup=0.002, worn_front=False, worn_back=True,
          worn=[(-1.05, -0.62), (-0.2, 0.45), (0.85, 1.1)], notches=[(-0.5, 0.05, 0.02)], patch=(0.3, 0.95, 'oak_weathered'))
    plank(f, 'oak_dark', -1.2, 1.2, 0.72, 0.78, 0.004, 0.4, cup=0.002, worn=[(-1.1, -0.7), (-0.3, 0.35), (0.8, 1.15)],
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
          worn=[(-0.6, 0.15), (0.5, 1.1)], notches=[(0.55, 0.045, 0.014)])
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


def three_legged_stool(f: Frame, height: float, radius: float, *, ring: bool = False) -> None:
    """A stool of ``height`` with a dished seat of ``radius`` on three splayed legs, the seat worn pale; ``ring`` adds a foot rest."""
    top_y = height - 0.005
    n = 10 if f.detail == 0 else 7
    seat = [(0.0, top_y - 0.055), (radius * 0.88, top_y - 0.055), (radius, top_y - 0.04), (radius, top_y - 0.018), (radius * 0.9, top_y),
            (radius * 0.7, top_y - 0.005), (radius * 0.35, top_y - 0.011), (0.0, top_y - 0.014)]
    revolve(f, 'oak_dark', (0.0, 0.0, 0.0), seat, n, materials=['oak_dark'] * 4 + ['oak_mid'] * 3)
    legs = []
    for k in range(3):
        a = math.pi / 2 + 2 * math.pi * k / 3
        top = np.array([0.56 * radius * math.cos(a), top_y - 0.045, 0.56 * radius * math.sin(a)])
        foot = np.array([0.88 * radius * math.cos(a) * (1 + 0.25 * (height - 0.46)), 0.006, 0.88 * radius * math.sin(a) * (1 + 0.25 * (height - 0.46))])
        legs.append((top, foot))
        axis = top - foot
        length = float(np.linalg.norm(axis))
        revolve(f, 'oak_dark', foot, [(0.021, 0.0), (0.024, length * 0.2), (0.03, length), (0.0, length + 0.002)], 6 if f.detail == 0 else 4, axis=axis)
        if f.detail == 0:
            revolve(f, 'oak_mid', (top[0], top_y - 0.015 - 0.01, top[2]), [(0.017, 0.0), (0.017, 0.012), (0.0, 0.012)], 5)
    if f.detail == 0:
        level = 0.4 if not ring else 0.3
        for (top_a, foot_a), (top_b, foot_b) in zip(legs, legs[1:] + legs[:1], strict=True):
            bar(f, 'oak_dark', foot_a * (1 - level) + top_a * level, foot_b * (1 - level) + top_b * level, 0.026, 0.026)


@furnishing('stool', (0.34, 0.46, 0.34), 'a three-legged stool with a dished seat worn pale')
def stool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.17, 0.4, -0.17), (0.17, 0.46, 0.17)), ('oak_dark', (-0.14, 0.0, -0.14), (0.14, 0.4, 0.14)))
        return
    three_legged_stool(f, 0.46, 0.17)


@furnishing('bar_stool', (0.4, 0.72, 0.4), 'a tall three-legged stool for the counter, seat worn pale')
def bar_stool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.18, 0.66, -0.18), (0.18, 0.72, 0.18)), ('oak_dark', (-0.15, 0.0, -0.15), (0.15, 0.66, 0.15)))
        return
    three_legged_stool(f, 0.72, 0.18, ring=True)


@furnishing('trenchers', (0.5, 0.025, 0.39), 'four square wooden trenchers with a spoon and a knife')
def trenchers(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.25, 0.0, -0.17), (0.25, 0.04, 0.17)))
        return
    for x, z, w in ((-0.12, -0.08, 0.2), (0.12, -0.06, 0.2), (-0.1, 0.1, 0.2), (0.14, 0.11, 0.2)):
        box(f, 'oak_mid', (x - w / 2, 0.0, z - w / 2), (x + w / 2, 0.022, z + w / 2), bevel=0.005, grain=0)
        disc(f, 'oak_dark', (x, 0.0225, z), 0.07, 10 if f.detail == 0 else 6)
    box(f, 'oak_dark', (0.17, 0.0, -0.17), (0.25, 0.015, -0.15), bevel=0.004, grain=0)
    box(f, 'iron', (-0.25, 0.0, 0.0), (-0.12, 0.004, 0.012), bevel=0.0, grain=0)


@furnishing('dice_and_cups', (0.3, 0.08, 0.3), 'two leather dice cups, three dice and a scatter of coins')
def dice_and_cups(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('leather', (-0.14, 0.0, -0.12), (0.0, 0.08, 0.02)), ('brass', (0.0, 0.0, 0.0), (0.14, 0.01, 0.14)))
        return
    for x, z, tip in ((-0.09, -0.06, 0.0), (0.02, -0.1, 1.0)):
        if tip:
            revolve(f, 'leather', (x - 0.04, 0.05, z), [(0.0, 0.0), (0.045, 0.0), (0.04, 0.09), (0.0, 0.09)], 10 if f.detail == 0 else 6, axis=(1.0, 0.0, 0.0))
        else:
            revolve(f, 'leather', (x, 0.0, z), [(0.04, 0.0), (0.047, 0.08), (0.04, 0.08)], 10 if f.detail == 0 else 6)
    for x, z in ((0.06, 0.06), (0.1, 0.1), (-0.04, 0.09)):
        box(f, 'linen', (x - 0.009, 0.0, z - 0.009), (x + 0.009, 0.018, z + 0.009), bevel=0.003)
    for k in range(7 if f.detail == 0 else 0):
        x, z = 0.08 * math.cos(k * 2.1) + 0.04, 0.06 * math.sin(k * 3.3) + 0.03
        revolve(f, 'brass', (x, 0.002 * (k % 3), z), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.002), (0.0, 0.002)], 6)
@furnishing('tankards', (0.5, 0.2, 0.3), 'five pewter mugs and two clay jugs for the bar top')
def tankards(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('pewter', (-0.22, 0.0, -0.1), (0.22, 0.12, 0.12)), ('clay_pot', (-0.25, 0.0, -0.12), (-0.1, 0.2, 0.03)))
        return
    for x, z, yaw, full in ((-0.17, 0.07, 0.4, True), (-0.04, 0.1, 2.6, True), (0.07, -0.02, 5.0, True), (0.19, 0.08, 1.2, False), (0.12, -0.1, 3.9, True)):
        mug(f, x, 0.0, z, yaw, full=full)
    jug(f, -0.19, 0.0, -0.08, 0.8)
    jug(f, 0.0, 0.0, -0.09, 3.3, height=0.17, radius=0.06)


@furnishing('bowls_stack', (0.24, 0.2, 0.24), 'five clay bowls nested, the rims chipped')
def bowls_stack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('clay_pot', (-0.11, 0.0, -0.11), (0.11, 0.2, 0.11)))
        return
    for k in range(5):
        bowl(f, 0.0, 0.03 * k, 0.0, 0.11 - 0.002 * k, 0.065)


@furnishing('bread_board', (0.7, 0.12, 0.35), 'a board with six loaves and a knife')
def bread_board(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.35, 0.0, -0.175), (0.35, 0.025, 0.175)), ('loaf', (-0.3, 0.025, -0.12), (0.3, 0.1, 0.1)))
        return
    box(f, 'oak_mid', (-0.35, 0.0, -0.175), (0.35, 0.025, 0.175), bevel=0.008, grain=0)
    boule(f, -0.25, 0.025, 0.08)
    boule(f, -0.1, 0.025, 0.11, 0.08)
    boule(f, 0.06, 0.025, 0.09)
    loaf(f, -0.2, 0.025, -0.09, 0.2)
    loaf(f, 0.02, 0.025, -0.1, -0.15)
    loaf(f, 0.22, 0.025, 0.0, 1.5, 0.22, 0.045)
    box(f, 'iron', (0.12, 0.025, 0.1), (0.3, 0.029, 0.118), bevel=0.001, grain=0)
    box(f, 'oak_dark', (0.3, 0.025, 0.098), (0.35, 0.045, 0.12), bevel=0.004, grain=0)


@furnishing('bread_basket', (0.45, 0.23, 0.44), 'a wicker basket of loaves under a linen cloth')
def bread_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('hay', (-0.225, 0.0, -0.175), (0.225, 0.2, 0.175)))
        return
    n = 14 if f.detail == 0 else 8
    basket = [(0.14, 0.0), (0.19, 0.03), (0.215, 0.14), (0.225, 0.16), (0.205, 0.16), (0.195, 0.14)]
    revolve(f, 'hay', (0.0, 0.0, 0.0), basket, n)
    if f.detail == 0:
        for k in range(2):
            r = 0.2 + 0.012 * k
            revolve(f, 'oak_weathered', (0.0, 0.05 + 0.05 * k, 0.0), [(r + 0.006, 0.0), (r + 0.006, 0.012)], n)
    boule(f, -0.07, 0.04, 0.03)
    boule(f, 0.08, 0.04, -0.02)
    cloth = np.zeros((7, 7, 3))
    for i in range(7):
        for j in range(7):
            x, z = -0.21 + 0.07 * i, -0.19 + 0.0633 * j
            rr = math.hypot(x / 0.21, z / 0.19)
            height = max(0.05, 0.16 + 0.07 * max(0.0, 1.0 - rr * rr) - 0.36 * max(0.0, rr - 0.9) ** 1.2)
            cloth[i, j] = (x * (1.04 if rr > 1.0 else 1.0), height + 0.008 * math.sin(7 * x + 3 * z), z)
    sheet(f, 'linen', cloth, facing=(0.0, 1.0, 0.0))
