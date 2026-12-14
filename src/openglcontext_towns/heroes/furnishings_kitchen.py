"""The kitchen ring around the hearth: the stew crane, pots, the butcher table, spits, tools, buckets and baskets."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    Pose,
    bar,
    box,
    chain,
    disc,
    face,
    furnishing,
    massing,
    nail,
    plank,
    revolve,
)
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.furnishings_vessels import bowl, onion

__all__ = ['copper_pot', 'ladle', 'POT_RACK_CHAIN_TOP']

#: The height of the top of the pot rack's chains above its origin.
POT_RACK_CHAIN_TOP = 5.1


def copper_pot(f: Frame, x: float, y: float, z: float, radius: float, height: float, *, material: str = 'copper', lugs: bool = True,
               lid: bool = False) -> None:
    """A round-bellied pot standing on ``(x, y, z)``, with a rolled rim and two ear handles; ``lid`` closes it with a knobbed lid."""
    n = 12 if f.detail == 0 else 7
    r, h = radius, height
    profile = [(0.0, 0.0), (r * 0.7, 0.0), (r * 0.95, h * 0.08), (r * 1.05, h * 0.45), (r * 0.97, h * 0.85), (r * 0.9, h), (r * 0.95, h), (r * 0.99, h * 0.98),
               (r * 0.9, h * 0.97), (r * 0.86, h * 0.9), (r * 0.9, h * 0.55), (r * 0.7, h * 0.12), (0.0, h * 0.1)]
    revolve(f, material, (x, y, z), profile, n)
    if lugs and f.detail == 0:
        for side in (-1, 1):
            bar(f, 'iron', (x + side * r * 0.96, y + h * 0.9, z), (x + side * r * 1.22, y + h * 0.82, z), 0.024, 0.012)
            bar(f, 'iron', (x + side * r * 1.22, y + h * 0.84, z), (x + side * r * 1.02, y + h * 0.62, z), 0.024, 0.012)
    if lid:
        revolve(f, material, (x, y + h, z), [(r * 0.92, 0.0), (r * 0.7, h * 0.18), (r * 0.12, h * 0.26), (r * 0.12, h * 0.3), (0.0, h * 0.3)], n)


def ladle(f: Frame, x: float, y: float, z: float, length: float = 0.4, *, material: str = 'copper') -> None:
    """A ladle hanging from the point ``(x, y, z)`` by the hook of its handle: the bowl is ``length`` below it."""
    bar(f, 'iron', (x, y - 0.04, z), (x, y - length + 0.03, z), 0.014, 0.01, bevel=0.002)
    if f.detail == 0:
        bar(f, 'iron', (x, y - 0.015, z), (x, y - 0.015, z + 0.05), 0.014, 0.01)
    bowl(f, x, y - length, z + 0.0, 0.05, 0.04, material=material, count=10 if f.detail == 0 else 6)


@furnishing('stew_crane', (1.8, 1.9, 0.78), 'an iron swing crane on a stone post holding a cauldron of stew; the origin is the stone post')
def stew_crane(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('stone_blocks', (-0.15, 0.0, -0.15), (0.15, 1.9, 0.15)), ('iron', (0.2, 1.72, -0.03), (1.6, 1.78, 0.03)),
                ('iron', (0.86, 0.6, -0.38), (1.58, 1.06, 0.38)))
        return
    box(f, 'stone_blocks', (-0.15, 0.0, -0.15), (0.15, 1.9, 0.15), bevel=0.012, grain=1)
    box(f, 'stone_blocks', (-0.18, 0.0, -0.18), (0.18, 0.12, 0.18), bevel=0.015, grain=1)
    box(f, 'stone_blocks', (-0.18, 1.82, -0.18), (0.18, 1.9, 0.18), bevel=0.015, grain=1)
    pivot = 0.215
    box(f, 'iron', (pivot - 0.022, 0.4, -0.022), (pivot + 0.022, 1.84, 0.022), bevel=0.005)
    for y in (0.55, 1.62):
        box(f, 'iron', (0.14, y - 0.035, -0.03), (pivot + 0.03, y + 0.035, 0.03), bevel=0.005, grain=0)
        nail(f, (0.15, y + 0.012, 0.0), size=0.022)
        nail(f, (0.15, y - 0.014, 0.0), size=0.022)
    bar(f, 'iron', (pivot, 1.74, 0.0), (1.62, 1.74, 0.0), 0.04, 0.04, bevel=0.006)
    bar(f, 'iron', (pivot, 1.2, 0.0), (1.12, 1.72, 0.0), 0.032, 0.03, bevel=0.005)
    cx, base = 1.22, 0.6
    rim = base + 0.46
    chain(f, (cx, 1.72, 0.0), (cx, rim + 0.37, 0.0), link=0.05)
    n = 20 if f.detail == 0 else 10
    profile = [(0.0, 0.0), (0.18, 0.0), (0.3, 0.05), (0.365, 0.17), (0.375, 0.3), (0.355, 0.41), (0.345, 0.455), (0.36, 0.462), (0.362, 0.476),
               (0.338, 0.478), (0.332, 0.45), (0.34, 0.42)]
    revolve(f, 'iron', (cx, base, 0.0), profile, n)
    disc(f, 'stew', (cx, base + 0.426, 0.0), 0.339, n)
    if f.detail == 0:
        for bx, bz in ((-0.1, 0.05), (0.08, -0.12), (0.15, 0.1), (-0.05, -0.2), (0.0, 0.22), (-0.2, -0.05)):
            revolve(f, 'stew', (cx + bx, base + 0.424, bz), [(0.028, 0.0), (0.024, 0.012), (0.0, 0.018)], 6)
        revolve(f, 'iron', (cx, base + 0.35, 0.0), [(0.373, 0.0), (0.38, 0.0), (0.38, 0.03), (0.373, 0.03)], 20)
    # bail with its two lugs
    steps = 10 if f.detail == 0 else 5
    pts = [(cx + 0.37 * math.cos(math.pi * k / steps), rim - 0.03 + 0.4 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
        bar(f, 'iron', (x0, y0, 0.0), (x1, y1, 0.0), 0.02, 0.018)
    # the ladle on the rim and a trivet on the floor
    a = 0.6
    ladle_pts = (cx + 0.2 * math.cos(a), rim - 0.04, 0.2 * math.sin(a)), (cx + 0.342 * math.cos(a), rim + 0.045, 0.342 * math.sin(a))
    bar(f, 'iron', ladle_pts[0], ladle_pts[1], 0.016, 0.012, bevel=0.002)
    bar(f, 'iron', ladle_pts[1], (ladle_pts[1][0] + 0.02 * math.cos(a), rim - 0.03, ladle_pts[1][2] + 0.02 * math.sin(a)), 0.016, 0.012)
    bowl(f, ladle_pts[0][0], ladle_pts[0][1] - 0.03, ladle_pts[0][2], 0.05, 0.04, material='iron', count=10 if f.detail == 0 else 6)
    revolve(f, 'iron', (0.5, 0.2, 0.0), [(0.1, 0.0), (0.13, 0.0), (0.13, 0.02), (0.1, 0.02)], 14 if f.detail == 0 else 8)
    for k in range(3):
        t = 2 * math.pi * k / 3
        bar(f, 'iron', (0.5 + 0.115 * math.cos(t), 0.01, 0.115 * math.sin(t)), (0.5 + 0.115 * math.cos(t), 0.21, 0.115 * math.sin(t)), 0.02, 0.02)


@furnishing('tripod_pot', (0.5, 0.7, 0.5), 'a copper pot with a lid on an iron tripod')
def tripod_pot(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('copper', (-0.22, 0.3, -0.22), (0.22, 0.68, 0.22)), ('iron', (-0.2, 0.0, -0.2), (0.2, 0.3, 0.2)))
        return
    for k in range(3):
        t = 2 * math.pi * k / 3 + 0.5
        top = (0.13 * math.cos(t), 0.34, 0.13 * math.sin(t))
        foot = (0.22 * math.cos(t), 0.008, 0.22 * math.sin(t))
        bar(f, 'iron', foot, top, 0.028, 0.028)
    revolve(f, 'iron', (0.0, 0.325, 0.0), [(0.12, 0.0), (0.16, 0.0), (0.16, 0.025), (0.12, 0.025)], 10 if f.detail == 0 else 6)
    copper_pot(f, 0.0, 0.35, 0.0, 0.2, 0.24, lid=True)


@furnishing('prep_table', (1.8, 0.9, 0.8), 'a scrubbed butcher table with a chopping block, a cleaver, onions and bowls')
def prep_table(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.9, 0.82, -0.4), (0.9, 0.9, 0.4)), ('oak_dark', (-0.85, 0.0, -0.38), (0.85, 0.82, 0.38)))
        return
    for z0, z1, patch in ((-0.4, -0.136, None), (-0.133, 0.133, (0.2, 0.75, 'oak_dark')), (0.136, 0.4, None)):
        plank(f, 'oak_weathered', -0.9, 0.9, 0.82, 0.9, z0, z1, cup=0.002, worn=[(-0.85, -0.3), (0.2, 0.6)], worn_front=z1 > 0, worn_back=z0 < 0,
              patch=patch, notches=[(0.5, 0.04, 0.012)] if z1 > 0.3 else [])
    for x in (-0.8, 0.8):
        for z in (-0.33, 0.33):
            box(f, 'oak_dark', (x - 0.05, 0.0, z - 0.05), (x + 0.05, 0.82, z + 0.05), bevel=0.012, grain=1)
        box(f, 'oak_dark', (x - 0.035, 0.72, -0.33), (x + 0.035, 0.82, 0.33), bevel=0.01, grain=2)
        box(f, 'oak_dark', (x - 0.035, 0.15, -0.33), (x + 0.035, 0.22, 0.33), bevel=0.01, grain=2)
    for z in (-0.33, 0.33):
        box(f, 'oak_dark', (-0.8, 0.72, z - 0.03), (0.8, 0.82, z + 0.03), bevel=0.01, grain=0)
        box(f, 'oak_dark', (-0.8, 0.15, z - 0.03), (0.8, 0.22, z + 0.03), bevel=0.01, grain=0)
    plank(f, 'oak_dark', -0.84, 0.84, 0.19, 0.22, -0.3, 0.3, cup=0.0, chamfer=0.006, worn_front=False)
    for x, r in ((-0.45, 0.07), (0.1, 0.08)):
        revolve(f, 'clay_pot', (x, 0.22, 0.0), [(0.0, 0.0), (r * 0.8, 0.0), (r, r * 1.1), (r * 0.82, r * 2.2), (r * 0.9, r * 2.3), (r * 0.7, r * 2.3), (0.0, r * 2.3)],
               10 if f.detail == 0 else 6)
    revolve(f, 'sack', (0.6, 0.22, -0.05), [(0.0, 0.0), (0.16, 0.0), (0.2, 0.12), (0.17, 0.28), (0.1, 0.36), (0.07, 0.4), (0.0, 0.4)], 10 if f.detail == 0 else 6)
    # chopping block and cleaver
    revolve(f, 'oak_mid', (-0.6, 0.9, 0.05), [(0.0, 0.0), (0.15, 0.0), (0.15, 0.11), (0.135, 0.125), (0.07, 0.115), (0.0, 0.11)], 14 if f.detail == 0 else 8)
    if f.detail == 0:
        for k in range(4):
            a = 0.4 * k
            box(f, 'oak_dark', (-0.6 - 0.1 * math.cos(a) - 0.004, 1.0, 0.05 - 0.1 * math.sin(a)), (-0.6 + 0.1 * math.cos(a) + 0.004, 1.0005, 0.05 + 0.1 * math.sin(a)))
    pose = Pose.about((0.0, 1.0, 0.0), 0.5, (-0.2, 0.9, 0.28))
    pose.box(f, 'iron', (0.0, 0.0, -0.05), (0.17, 0.012, 0.05), bevel=0.002, grain=0)
    pose.box(f, 'oak_dark', (-0.14, 0.0, -0.016), (0.0, 0.026, 0.016), bevel=0.004, grain=0)
    for x, z in ((0.28, 0.2), (0.34, 0.1), (0.3, 0.02), (0.2, -0.1), (0.36, -0.12)):
        onion(f, x, 0.9, z, 0.035)
    bowl(f, 0.25, 0.9, -0.2, 0.1, 0.06)
    bowl(f, 0.5, 0.9, 0.18, 0.09, 0.05, material='oak_mid')
    for k in range(2):
        onion(f, 0.25 + 0.03 * k, 0.9 + 0.025, -0.2 + 0.02 * k, 0.03)


@furnishing('pot_rack', (1.6, 3.15, 0.4), 'an iron rack hung by two chains from y = 5.1 with copper pots, pans and ladles; the bar is at y = 2.5')
def pot_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.8, 2.46, -0.2), (0.8, 2.52, 0.2)), ('copper', (-0.55, 2.0, -0.2), (0.6, 2.46, 0.2)),
                ('iron', (-0.72, 2.52, -0.02), (-0.68, POT_RACK_CHAIN_TOP, 0.02)), ('iron', (0.68, 2.52, -0.02), (0.72, POT_RACK_CHAIN_TOP, 0.02)))
        return
    bar_y = 2.5
    for z in (-0.07, 0.07):
        bar(f, 'iron', (-0.8, bar_y, z), (0.8, bar_y, z), 0.034, 0.034, bevel=0.005)
    for x in (-0.78, 0.0, 0.78):
        bar(f, 'iron', (x, bar_y, -0.07), (x, bar_y, 0.07), 0.034, 0.034, bevel=0.005)
    for x in (-0.7, 0.7):
        chain(f, (x, bar_y + 0.015, 0.0), (x * 0.55, POT_RACK_CHAIN_TOP, 0.0), link=0.05)
    items = (
        (-0.62, 0.07, 'pot', 0.12, 0.22), (-0.4, -0.07, 'ladle', 0, 0), (-0.2, 0.07, 'pan', 0.11, 0), (0.0, -0.07, 'pot', 0.13, 0.25),
        (0.22, 0.07, 'ladle', 0, 0), (0.42, -0.07, 'pan', 0.11, 0), (0.58, 0.07, 'pot', 0.11, 0.18), (0.7, -0.07, 'ladle', 0, 0),
    )
    for x, z, kind, r, h in items:
        if kind == 'pot':
            top = bar_y - 0.1 - h
            bar(f, 'iron', (x, bar_y - 0.02, z), (x, bar_y - 0.1, z), 0.012, 0.012)
            copper_pot(f, x, top, z, r, h, lugs=False)
            bar(f, 'iron', (x - r, top + h * 0.9, z), (x, bar_y - 0.095, z), 0.012, 0.01)
            bar(f, 'iron', (x + r, top + h * 0.9, z), (x, bar_y - 0.095, z), 0.012, 0.01)
        elif kind == 'ladle':
            bar(f, 'iron', (x, bar_y - 0.02, z), (x, bar_y - 0.07, z), 0.012, 0.012)
            ladle(f, x, bar_y - 0.07, z, 0.4)
        else:
            handle_top = bar_y - 0.08
            bar(f, 'iron', (x, bar_y - 0.02, z), (x, handle_top, z), 0.012, 0.012)
            bar(f, 'iron', (x, handle_top, z), (x, handle_top - 0.2, z), 0.026, 0.012, bevel=0.003)
            _pan(f, x, handle_top - 0.2 - r, z, r)


def _pan(f: Frame, x: float, y: float, z: float, r: float) -> None:
    """A frying pan hanging flat against its handle: the pan's disc faces +z."""
    revolve(f, 'iron', (x, y, z - 0.012), [(0.0, 0.0), (r * 0.88, 0.0), (r, 0.03), (r * 0.94, 0.032), (r * 0.84, 0.006), (0.0, 0.006)], 14 if f.detail == 0 else 8,
            axis=(0.0, 0.0, 1.0))


@furnishing('spit_rack', (1.4, 1.3, 0.5), 'two iron uprights holding a spit with a roast, a crank and a drip pan')
def spit_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.72, 0.0, -0.25), (-0.6, 1.3, 0.25)), ('iron', (0.6, 0.0, -0.25), (0.72, 1.3, 0.25)), ('meat', (-0.34, 0.9, -0.12), (0.34, 1.14, 0.12)))
        return
    for x in (-0.65, 0.65):
        box(f, 'iron', (x - 0.025, 0.04, -0.02), (x + 0.025, 1.12, 0.02), bevel=0.004, grain=1)
        box(f, 'iron', (x - 0.03, 0.0, -0.25), (x + 0.03, 0.04, 0.25), bevel=0.006, grain=2)
        bar(f, 'iron', (x, 1.1, 0.0), (x - 0.06, 1.3, 0.0), 0.024, 0.02, bevel=0.003)
        bar(f, 'iron', (x, 1.1, 0.0), (x + 0.06, 1.3, 0.0), 0.024, 0.02, bevel=0.003)
        bar(f, 'iron', (x, 0.04, -0.23), (x, 0.7, -0.01), 0.02, 0.02)
        bar(f, 'iron', (x, 0.04, 0.23), (x, 0.7, 0.01), 0.02, 0.02)
    revolve(f, 'iron', (-0.7, 1.15, 0.0), [(0.012, 0.0), (0.012, 1.46), (0.0, 1.46)], 6 if f.detail == 0 else 4, axis=(1.0, 0.0, 0.0))
    n = 14 if f.detail == 0 else 8
    revolve(f, 'loaf', (-0.34, 1.15, 0.0), [(0.0, 0.0), (0.06, 0.02), (0.11, 0.12), (0.13, 0.3), (0.11, 0.5), (0.06, 0.64), (0.0, 0.68)], n, axis=(1.0, 0.0, 0.0),
            materials=['meat', 'loaf', 'loaf', 'loaf', 'loaf', 'meat'])
    if f.detail == 0:
        for x in (-0.38, 0.34):
            bar(f, 'iron', (x, 1.15, -0.1), (x, 1.15, 0.1), 0.014, 0.014)
        bar(f, 'iron', (0.76, 1.15, 0.0), (0.76, 0.98, 0.0), 0.02, 0.02, bevel=0.003)
        bar(f, 'iron', (0.76, 0.98, 0.0), (0.76, 0.98, 0.12), 0.02, 0.02, bevel=0.003)
        box(f, 'oak_dark', (0.73, 0.96, 0.12), (0.79, 1.0, 0.2), bevel=0.006, grain=2)
        for x0, x1, z0, z1 in ((-0.4, 0.4, -0.13, -0.12), (-0.4, 0.4, 0.12, 0.13)):
            box(f, 'iron', (x0, 0.0, z0), (x1, 0.07, z1), grain=0)
        box(f, 'iron', (-0.4, 0.0, -0.13), (-0.39, 0.07, 0.13), grain=2)
        box(f, 'iron', (0.39, 0.0, -0.13), (0.4, 0.07, 0.13), grain=2)
    box(f, 'iron', (-0.4, 0.0, -0.13), (0.4, 0.012, 0.13), grain=0)
    box(f, 'meat', (-0.39, 0.012, -0.12), (0.39, 0.016, 0.12), grain=0, faces='Y')


@furnishing('bellows_and_tools', (0.75, 1.1, 0.32), 'bellows leaning on the hearth, fire irons on a stand, a besom')
def bellows_and_tools(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.45, 0.0, -0.1), (-0.1, 0.55, 0.15)), ('iron', (0.1, 0.0, -0.15), (0.3, 0.95, 0.15)), ('hay', (0.32, 0.0, -0.15), (0.45, 1.1, 0.05)))
        return
    # bellows leaning: two boards hinged at the nozzle end, leather between them
    top = Pose.about((0.0, 0.0, 1.0), math.radians(74), (-0.18, 0.2, 0.05))
    bottom = Pose.about((0.0, 0.0, 1.0), math.radians(50), (-0.18, 0.2, 0.05))
    for pose in (top, bottom):
        pose.box(f, 'oak_dark', (0.04, -0.012, -0.15), (0.56, 0.012, 0.15), bevel=0.006, grain=0)
        pose.box(f, 'oak_dark', (0.54, -0.012, -0.04), (0.64, 0.012, 0.04), bevel=0.006, grain=0)
    for z in (-0.15, 0.15):
        side = [top.point((0.06, 0.0, z)), top.point((0.54, 0.0, z)), bottom.point((0.54, 0.0, z)), bottom.point((0.06, 0.0, z))]
        face(f, 'leather', side, np.array([0.0, 0.0, z]))
    for x in (0.2, 0.38):
        for z in (-0.15, 0.15):
            bar(f, 'leather', top.point((x, 0.0, z)), bottom.point((x, 0.0, z)), 0.01, 0.01)
    bar(f, 'iron', (-0.18, 0.2, 0.05), (-0.255, 0.065, 0.05), 0.04, 0.04, bevel=0.004)
    # fire irons hanging from a small stand
    for dx in (-0.12, 0.12):
        bar(f, 'iron', (0.2 + dx, 0.0, 0.0), (0.2 + dx * 0.2, 0.95, 0.0), 0.02, 0.02)
    bar(f, 'iron', (0.14, 0.95, 0.0), (0.26, 0.95, 0.0), 0.02, 0.02)
    bar(f, 'iron', (0.14, 0.9, 0.04), (0.14, 0.2, 0.06), 0.018, 0.018)
    bar(f, 'iron', (0.2, 0.9, 0.04), (0.2, 0.15, 0.06), 0.03, 0.01)
    box(f, 'iron', (0.18, 0.08, 0.05), (0.22, 0.2, 0.065), bevel=0.003)
    bar(f, 'iron', (0.26, 0.9, 0.04), (0.26, 0.3, 0.05), 0.016, 0.016)
    # besom
    foot = np.array([0.38, 0.0, 0.0])
    tip = np.array([0.4, 1.08, -0.06])
    bar(f, 'oak_weathered', foot + (tip - foot) * 0.3, tip, 0.03, 0.03, bevel=0.004)
    revolve(f, 'hay', foot, [(0.07, 0.0), (0.07, 0.04), (0.045, 0.34), (0.03, 0.42), (0.0, 0.42)], 9 if f.detail == 0 else 6, axis=tip - foot)


@furnishing('bucket', (0.33, 0.385, 0.31), 'a staved bucket with two hoops, a rope handle and water in it')
def bucket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.15, 0.0, -0.15), (0.15, 0.28, 0.15)))
        return
    cask(f, (0.0, 0.14, 0.0), 0.28, 0.155, 0.135, staves=10, hoops=(0.03,), hoop_width=0.025, open_top=True, rows=3)
    disc(f, 'water', (0.0, 0.24, 0.0), 0.14, 12 if f.detail == 0 else 8)
    if f.detail == 0:
        steps = 8
        pts = [(0.16 * math.cos(math.pi * k / steps), 0.27 + 0.1 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
            bar(f, 'iron', (x0, y0, 0.0), (x1, y1, 0.0), 0.012, 0.012)
        box(f, 'oak_dark', (-0.05, 0.365, -0.012), (0.05, 0.385, 0.012), bevel=0.004, grain=0)


@furnishing('kindling_basket', (0.45, 0.45, 0.45), 'a wicker basket of kindling sticks')
def kindling_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('hay', (-0.2, 0.0, -0.2), (0.2, 0.32, 0.2)), ('oak_weathered', (-0.2, 0.32, -0.15), (0.2, 0.45, 0.15)))
        return
    n = 14 if f.detail == 0 else 8
    revolve(f, 'hay', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.14, 0.0), (0.18, 0.04), (0.205, 0.28), (0.215, 0.32), (0.195, 0.32), (0.185, 0.28), (0.15, 0.05), (0.0, 0.04)], n,
            materials=['hay', 'hay', 'hay', 'oak_weathered', 'hay', 'hay', 'hay', 'hay'])
    if f.detail == 0:
        for k in range(3):
            r = 0.18 + 0.01 * k
            revolve(f, 'oak_weathered', (0.0, 0.07 + 0.08 * k, 0.0), [(r - 0.005, 0.0), (r + 0.008, 0.0), (r + 0.008, 0.012), (r - 0.005, 0.012)], n)
    count = 16 if f.detail == 0 else 7
    for k in range(count):
        a = 2.4 * k + 0.5
        r = 0.04 + 0.1 * ((k * 37) % 11) / 11
        lean = 0.05 + 0.12 * ((k * 17) % 7) / 7
        base = np.array([r * math.cos(a), 0.12, r * math.sin(a)])
        tip = base + np.array([math.cos(a) * lean, 0.3 + 0.03 * (k % 3), math.sin(a) * lean])
        bar(f, 'oak_weathered', base, tip, 0.016, 0.014)


@furnishing('log_stack', (0.9, 0.42, 0.45), 'a stack of six split logs for the hearth: three, two and one')
def log_stack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.45, 0.0, -0.225), (0.45, 0.16, 0.225)), ('oak_weathered', (-0.45, 0.16, -0.15), (0.45, 0.42, 0.15)))
        return
    n = 8 if f.detail == 0 else 5
    layout = [(-0.15, 0.075), (0.0, 0.075), (0.15, 0.075), (-0.075, 0.205), (0.075, 0.205), (0.0, 0.335)]
    for k, (z, y) in enumerate(layout):
        length = 0.88 - 0.04 * (k % 3)
        radius = 0.072 + 0.004 * (k % 2)
        start = np.array([-length / 2 + 0.015 * (k % 3 - 1), y, z])
        wood = ('oak_weathered', 'oak_dark', 'oak_mid')[k % 3]
        revolve(f, wood, start, [(0.0, 0.0), (radius, 0.0), (radius * 1.02, length * 0.5), (radius, length), (0.0, length)], n, axis=(1.0, 0.0, 0.0))
        if f.detail == 0:
            revolve(f, 'oak_mid', start + np.array([length + 0.001, 0.0, 0.0]), [(radius * 0.97, 0.0), (0.0, 0.0)], n, axis=(1.0, 0.0, 0.0))
