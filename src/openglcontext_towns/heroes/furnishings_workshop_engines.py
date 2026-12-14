"""More apparatus for the workshop: a half-built clockwork homunculus with its chest open, a tall clock with its works bare and no face, a jar holding a preserved hand wired to a box of dials, a brass telescope on a tripod, a vice with a half-carved bone rune, a pair of bellows, a tray of strange weights and a brass speaking tube.

Brass gears are drawn with :func:`~openglcontext_towns.heroes.furnishings_workshop_machines.gear`; the jar's liquid and the automaton's eye are emissive.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, chain, massing, obox
from openglcontext_towns.heroes.furnishings_shop_glass import vessel
from openglcontext_towns.heroes.furnishings_workshop_curios import skull, spin_y
from openglcontext_towns.heroes.furnishings_workshop_machines import dial, gear
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    ellipsoid,
    lathe,
    ring,
    rough,
    skin,
    tube,
    workshop,
)

BRASS, DARK, COPPER, IRON = 'brass', 'ws_brass_dark', 'copper', 'ws_iron_black'


@workshop('ws_automaton', (0.44, 0.5, 0.3), 'a half-built clockwork man seated on a board, his brass chest standing open on gears and a coiled spring, one amber glass eye lit and one socket empty, an arm detached beside him and a heap of spare gears',
          kind='apparatus', budget=6600, tags=('apparatus', 'glow', 'automaton'))
def automaton(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-0.22, 0.0, -0.15), (0.22, 0.02, 0.15)), (BRASS, (-0.08, 0.02, -0.08), (0.08, 0.5, 0.08)))
        return
    n = 12 if f.detail == 0 else 7
    box(f, 'ws_oak_stained', (-0.22, 0.0, -0.15), (0.22, 0.02, 0.15), bevel=0.004, grain=0)
    cx = -0.06
    box(f, BRASS, (cx - 0.06, 0.1, -0.05), (cx + 0.06, 0.17, 0.05), bevel=0.004)
    for sx in (-1, 1):
        tube(f, BRASS, [(cx + sx * 0.035, 0.13, 0.02), (cx + sx * 0.035, 0.13, 0.12), (cx + sx * 0.035, 0.06, 0.13), (cx + sx * 0.035, 0.03, 0.14)], 0.016, count=n)
        box(f, DARK, (cx + sx * 0.035 - 0.02, 0.02, 0.12), (cx + sx * 0.035 + 0.02, 0.035, 0.2), bevel=0.003)
    # the torso: a back plate, two side ribs and a floor, open at the front where the door has swung wide
    box(f, BRASS, (cx - 0.065, 0.17, -0.05), (cx + 0.065, 0.36, -0.035), bevel=0.003)
    for sx in (-1, 1):
        box(f, BRASS, (cx + sx * 0.062 - 0.004, 0.17, -0.05), (cx + sx * 0.062 + 0.004, 0.36, 0.04), bevel=0.002)
    for k in range(5):
        y = 0.2 + 0.035 * k
        ring(f, DARK, (cx, y, -0.005), 0.052 - 0.0 * k, 0.003, axis=(0.0, 1.0, 0.0), count=16 if f.detail == 0 else 8, sides=3)
    box(f, BRASS, (cx + 0.07, 0.17, 0.03), (cx + 0.074, 0.36, 0.13), bevel=0.002)
    gear(f.split('gear_big', (cx - 0.02, 0.29, -0.02)), DARK, (cx - 0.02, 0.29, -0.02), 0.04, 14)
    gear(f.split('gear_mid', (cx + 0.035, 0.25, -0.02)), BRASS, (cx + 0.035, 0.25, -0.02), 0.028, 10)
    gear(f.split('gear_small', (cx - 0.03, 0.21, -0.02)), COPPER, (cx - 0.03, 0.21, -0.02), 0.026, 10, spokes=4)
    lathe(f, 'steel_blued', (cx + 0.01, 0.31, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.03), (0.0, 0.03)], count=n, axis=(0.0, 0.0, 1.0))
    tube(f, 'steel_blued', [(cx + 0.01, 0.325, 0.0), (cx + 0.01, 0.325, 0.03)], 0.02, count=n)
    # the neck and the head: a brass sphere with a jaw hanging on a hinge
    tube(f, DARK, [(cx, 0.36, -0.01), (cx, 0.4, -0.01)], 0.015, count=n)
    head = f.split('head', (cx, 0.4, -0.01))
    ellipsoid(head, BRASS, (cx, 0.44, 0.0), (0.048, 0.055, 0.05), count=n + 4, rows=8)
    ellipsoid(head, 'ws_eye_amber', (cx - 0.02, 0.455, 0.044), (0.012, 0.012, 0.01), count=7, rows=5)
    ellipsoid(head, 'plain_dark', (cx + 0.02, 0.455, 0.044), (0.012, 0.012, 0.01), count=7, rows=5)
    box(head, DARK, (cx - 0.03, 0.385, 0.015), (cx + 0.03, 0.4, 0.05), bevel=0.003)
    if f.detail == 0:
        tube(head, DARK, [(cx + 0.045, 0.45, 0.0), (cx + 0.07, 0.46, 0.0)], 0.006, count=5)
        box(f, DARK, (cx - 0.012, 0.3, -0.07), (cx + 0.012, 0.34, -0.05))
        tube(f, BRASS, [(cx, 0.32, -0.07), (cx, 0.32, -0.1)], 0.006, count=5)
        ring(f, BRASS, (cx, 0.32, -0.115), 0.018, 0.004, axis=(0.0, 0.0, 1.0), count=10, sides=3)
    # the left arm jointed and attached, the right laid on the board with its hand open
    tube(f, BRASS, [(cx - 0.065, 0.33, 0.0), (cx - 0.1, 0.27, 0.02), (cx - 0.12, 0.2, 0.06), (cx - 0.12, 0.17, 0.12)], 0.011, count=8 if f.detail == 0 else 5)
    ellipsoid(f, DARK, (cx - 0.1, 0.27, 0.02), (0.016, 0.016, 0.016), count=7, rows=5)
    tube(f, BRASS, [(0.1, 0.03, -0.1), (0.15, 0.03, -0.05), (0.18, 0.03, 0.02)], 0.011, count=8 if f.detail == 0 else 5)
    gear(f, DARK, (0.115, 0.032, -0.09), 0.022, 8, axis=(0.0, 1.0, 0.0), spokes=3)
    if f.detail == 0:
        for k in range(4):
            bar(f, BRASS, (0.18, 0.03, 0.02), (0.2 + 0.01 * k, 0.03, 0.05 + 0.025 * k - 0.04), 0.006, 0.006)
        for k, (x, z) in enumerate(((0.06, 0.1), (0.1, 0.08), (0.14, 0.12), (0.05, 0.06), (0.17, 0.09))):
            gear(f, DARK if k % 2 else BRASS, (x, 0.024 + 0.004 * (k % 2), z), 0.014 + 0.004 * (k % 3), 7, axis=(0.0, 1.0, 0.0), spokes=3)
        for k in range(6):
            ellipsoid(f, 'steel_bright', (0.0 + 0.03 * k, 0.025, -0.1 - 0.01 * (k % 2)), (0.003, 0.003, 0.003), count=4, rows=3)
        obox(f, IRON, (-0.17, 0.035, 0.07), spin_y(0.5), (0.04, 0.012, 0.006))
        tube(f, IRON, [(-0.2, 0.03, 0.05), (-0.17, 0.03, 0.06)], 0.004, count=4)


@workshop('ws_clock_bare', (0.46, 1.77, 0.43), 'a tall clock with no face: an oak trunk open at the front with its door swung wide on the pendulum and two weights, above it a hood of four turned columns round the brass works bare, eight gears and an anchor, under an arched pediment',
          kind='apparatus', budget=7000, tags=('apparatus', 'clock', 'tall'))
def clock_bare(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-0.19, 0.0, -0.14), (0.19, 0.12, 0.14)), ('ws_oak_stained', (-0.15, 0.12, -0.1), (0.15, 1.0, 0.1)), (BRASS, (-0.13, 1.02, -0.08), (0.13, 1.6, 0.08)),
                ('oak_dark', (-0.18, 1.6, -0.12), (0.18, 1.74, 0.12)))
        return
    n = 12 if f.detail == 0 else 7
    box(f, 'ws_oak_stained', (-0.19, 0.0, -0.14), (0.19, 0.08, 0.14), bevel=0.01, grain=0)
    box(f, 'oak_dark', (-0.17, 0.08, -0.12), (0.17, 0.13, 0.12), bevel=0.006, grain=0)
    # the trunk: a back and two sides with the front left open, and the door standing out at the left on its hinge
    box(f, 'oak_dark', (-0.14, 0.13, -0.1), (0.14, 1.0, -0.08), grain=1)
    for sx in (-1, 1):
        box(f, 'ws_oak_stained', (sx * 0.14 - (0.0 if sx > 0 else 0.02), 0.13, -0.1), (sx * 0.14 + (0.02 if sx > 0 else 0.0), 1.0, 0.1), bevel=0.003, grain=1)
    obox(f, 'ws_oak_stained', (-0.22, 0.56, 0.17), spin_y(math.radians(-72.0)), (0.12, 0.4, 0.01), bevel=0.003, grain=1)
    box(f, 'oak_mid', (-0.18, 0.99, -0.12), (0.18, 1.04, 0.12), bevel=0.008, grain=0)
    # the pendulum inside the trunk and two weights behind it
    pivot = np.array([0.0, 1.22, 0.0])
    rod = f.split('pendulum', tuple(pivot))
    tip = pivot + np.array([0.0, -1.0, 0.0]) * 0.72
    tube(rod, 'steel_bright', [tuple(pivot), tuple((pivot + tip) / 2), tuple(tip)], 0.0045, count=5)
    lathe(rod, BRASS, tuple(tip + np.array([0.0, -0.01, 0.0])), [(0.0, -0.012), (0.07, -0.007), (0.09, 0.0), (0.07, 0.007), (0.0, 0.012)], count=18 if f.detail == 0 else 10, axis=(0.0, 0.0, 1.0))
    ellipsoid(rod, 'ws_glow_amber', tuple(tip + np.array([0.0, -0.01, 0.0])), (0.018, 0.018, 0.022), count=8, rows=5)
    for x, drop, h in ((-0.075, 0.5, 0.16), (0.075, 0.28, 0.18)):
        top = np.array([x, 1.3, -0.04])
        bottom = np.array([x, 1.3 - drop - h, -0.04])
        chain(f, tuple(top), tuple(bottom + np.array([0.0, h + 0.02, 0.0])), link=0.025, material=IRON)
        lathe(f, IRON, tuple(bottom), [(0.0, 0.0), (0.035, 0.0), (0.037, 0.01), (0.037, h - 0.015), (0.027, h), (0.0, h)], count=n)
    # the hood: four turned columns round bare works, a back plate and an arched pediment
    for sx in (-1, 1):
        for sz in (-1, 1):
            lathe(f, 'ws_oak_stained', (sx * 0.145, 1.04, sz * 0.085), [(0.0, 0.0), (0.022, 0.0), (0.016, 0.02), (0.02, 0.1), (0.014, 0.2), (0.022, 0.3), (0.016, 0.45), (0.022, 0.56), (0.0, 0.57)], count=n)
    box(f, DARK, (-0.13, 1.1, -0.095), (0.13, 1.58, -0.085), bevel=0.003)
    for z in (-0.03, 0.04):
        box(f, DARK, (-0.11, 1.18, z - 0.003), (0.11, 1.55, z + 0.003), bevel=0.002)
    for k, (x, y, r, t) in enumerate(((-0.04, 1.42, 0.062, 24), (0.05, 1.34, 0.045, 18), (-0.045, 1.3, 0.035, 14), (0.0, 1.51, 0.04, 16), (0.06, 1.48, 0.03, 12), (-0.07, 1.52, 0.025, 10), (0.065, 1.25, 0.03, 12))):
        wheel = f.split('gear%d' % k, (x, y, 0.0))
        gear(wheel, BRASS if k % 2 == 0 else DARK, (x, y, 0.0), r, t // 2, width=0.008, spokes=4)
        tube(wheel, 'steel_bright', [(x, y, -0.05), (x, y, 0.06)], 0.0045, count=4)
    ring(f, 'steel_bright', (0.0, 1.22, 0.0), 0.03, 0.004, axis=(0.0, 0.0, 1.0), count=14, sides=3)
    box(f, 'oak_dark', (-0.17, 1.6, -0.12), (0.17, 1.64, 0.11), bevel=0.006, grain=0)
    lathe(f, 'oak_dark', (0.0, 1.64, 0.0), [(0.14, 0.0), (0.14, 0.02), (0.12, 0.06), (0.08, 0.09), (0.0, 0.1)], count=n, axis=(0.0, 1.0, 0.0))
    lathe(f, BRASS, (0.0, 1.74, 0.0), [(0.0, -0.01), (0.012, 0.0), (0.0, 0.03)], count=8)
    ellipsoid(f, BRASS, (0.0, 1.735, 0.0), (0.014, 0.014, 0.014), count=8, rows=5)


@workshop('ws_specimen_jar', (0.6, 0.5, 0.3), 'a tall jar of glowing amber fluid holding a preserved hand with a brass lid and two terminals, copper wires running from it to a wooden box of three dials and a switch', kind='apparatus',
          budget=5000, tags=('apparatus', 'glow', 'specimen'))
def specimen_jar(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_gem_amber', (0.26, 0.42, 0.26), centre=(-0.14, 0.0))
        rough(f, 'ws_oak_stained', (0.22, 0.18, 0.15), centre=(0.2, 0.0))
        return
    jx = -0.14
    v = vessel(f, jx, 0.02, 0.0, shape='squat', radius=0.12, height=0.4, glass='ws_glass', liquid='ws_gem_amber', fill=0.88, closure='none')
    box(f, 'ws_oak_stained', (jx - 0.14, 0.0, -0.14), (jx + 0.14, 0.02, 0.14), bevel=0.004, grain=0)
    n = 14 if f.detail == 0 else 8
    lathe(f, DARK, (jx, v.y + 0.385, 0.0), [(0.0, 0.0), (0.085, 0.0), (0.09, 0.012), (0.085, 0.03), (0.0, 0.034)], count=n)
    for s in (-1, 1):
        lathe(f, BRASS, (jx + s * 0.035, v.y + 0.419, 0.0), [(0.0, 0.0), (0.011, 0.0), (0.011, 0.024), (0.0, 0.024)], count=8)
        tube(f, COPPER, [(jx + s * 0.035, v.y + 0.38, 0.0), (jx + s * 0.03, v.y + 0.3, 0.0), (jx + s * 0.02, v.y + 0.2, 0.0)], 0.0025, count=4)
    # the hand, floating palm up and fingers curled: a palm, four fingers in three joints and a thumb
    hy = v.y + 0.2
    if f.detail == 0:
        obox(f, 'ws_flesh', (jx, hy, 0.0), spin_y(0.4), (0.036, 0.012, 0.04), bevel=0.006)
        for k in range(4):
            x = -0.027 + 0.018 * k
            tube(f, 'ws_flesh', [(jx + x, hy + 0.0, 0.04), (jx + x * 1.1, hy + 0.012, 0.075 + 0.005 * (k % 2)), (jx + x * 1.15, hy + 0.04, 0.09), (jx + x * 1.1, hy + 0.06, 0.07)], 0.0065, count=6)
        tube(f, 'ws_flesh', [(jx - 0.036, hy, 0.0), (jx - 0.06, hy + 0.012, 0.03), (jx - 0.065, hy + 0.04, 0.045)], 0.008, count=6)
        tube(f, 'ws_flesh', [(jx, hy, -0.04), (jx + 0.01, hy - 0.02, -0.08), (jx + 0.03, hy - 0.06, -0.11)], 0.015, count=6)
    else:
        ellipsoid(f, 'ws_flesh', (jx, hy, 0.02), (0.05, 0.02, 0.07), count=7, rows=4)
    # the box: a wooden case on feet with a lid slanted back, three dials, a toggle and two binding posts
    bx = 0.2
    box(f, 'ws_oak_stained', (bx - 0.11, 0.0, -0.075), (bx + 0.11, 0.1, 0.075), bevel=0.006, grain=0)
    box(f, 'oak_dark', (bx - 0.11, 0.1, -0.075), (bx + 0.11, 0.18, -0.01), bevel=0.004, grain=0)
    for k, needle in enumerate((0.3, 1.1, -0.5)):
        dial(f, (bx - 0.07 + 0.07 * k, 0.15, -0.007), 0.026, facing=(0.0, 0.34, 0.94), needle=needle, glow='ws_glow_green' if k == 1 else 'ws_glow_amber')
    box(f, DARK, (bx - 0.02, 0.105, -0.01), (bx + 0.02, 0.115, 0.03), bevel=0.002)
    bar(f, 'bone', (bx, 0.112, 0.005), (bx + 0.012, 0.15, 0.015), 0.008, 0.008)
    for s in (-1, 1):
        lathe(f, BRASS, (bx + s * 0.08, 0.1, 0.045), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.03), (0.0, 0.03)], count=8)
    if f.detail == 0:
        tube(f, COPPER, [(jx + 0.035, v.y + 0.44, 0.0), (jx + 0.12, v.y + 0.5, 0.0), (bx + 0.1, 0.2, 0.02), (bx + 0.08, 0.14, 0.045)], 0.0028, count=4, ends=False)


@workshop('ws_telescope', (0.41, 1.01, 0.93), 'a brass telescope on a wooden tripod, raised about thirty degrees toward the front of the room with a finder scope riding on it and a lens cap hung on a cord', kind='apparatus', budget=3800,
          tags=('apparatus', 'telescope'))
def telescope(f: Frame) -> None:
    n = 16 if f.detail == 0 else 9
    pitch = math.radians(28.0)
    axis = np.array([0.0, math.sin(pitch), math.cos(pitch)])
    head = np.array([0.0, 0.58, 0.0])
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-0.2, 0.0, -0.2), (0.2, 0.58, 0.2)), (BRASS, (-0.07, 0.5, -0.38), (0.07, 0.78, 0.5)))
        return
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 2
        tube(f, 'ws_oak_stained', [(0.0, 0.56, 0.0), (0.12 * math.cos(a), 0.32, 0.12 * math.sin(a)), (0.22 * math.cos(a), 0.0, 0.22 * math.sin(a))], 0.014, count=6)
        lathe(f, IRON, (0.22 * math.cos(a), 0.0, 0.22 * math.sin(a)), [(0.0, 0.0), (0.016, 0.0), (0.012, 0.03), (0.0, 0.03)], count=6)
    lathe(f, DARK, tuple(head - np.array([0.0, 0.05, 0.0])), [(0.0, 0.0), (0.05, 0.0), (0.056, 0.02), (0.04, 0.06), (0.0, 0.06)], count=n)
    for s in (-1, 1):
        bar(f, DARK, tuple(head + np.array([s * 0.05, 0.0, 0.0])), tuple(head + np.array([s * 0.05, 0.12, 0.0])), 0.014, 0.02)
    # the tube in sections of falling radius, back to front, with brass rings at the joins
    sections = ((-0.4, -0.25, 0.026), (-0.25, -0.0, 0.034), (0.0, 0.3, 0.046), (0.3, 0.5, 0.058))
    base = head + np.array([0.0, 0.12, 0.0])
    for a, b, r in sections:
        lathe(f, BRASS, tuple(base + axis * a), [(r, 0.0), (r, b - a)], count=n, axis=tuple(axis))
        ring(f, DARK, tuple(base + axis * b), r * 1.04, 0.005, axis=tuple(axis), count=16 if f.detail == 0 else 9, sides=4)
    lathe(f, DARK, tuple(base + axis * 0.5), [(0.058, 0.0), (0.07, 0.03), (0.07, 0.036), (0.0, 0.0)], count=n, axis=tuple(axis))
    lathe(f, 'ws_glass', tuple(base + axis * 0.52), [(0.0, 0.0), (0.056, 0.0)], count=n, axis=tuple(axis))
    lathe(f, DARK, tuple(base - axis * 0.4), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.06), (0.026, 0.07), (0.0, 0.07)], count=n, axis=tuple(-axis))
    # the finder: a thin tube on two stays, aligned with the main tube
    off = np.array([0.0, 0.08, 0.0])
    lathe(f, BRASS, tuple(base + off + axis * -0.05), [(0.014, 0.0), (0.014, 0.34)], count=10, axis=tuple(axis))
    for a in (-0.0, 0.2):
        bar(f, DARK, tuple(base + axis * a), tuple(base + off + axis * a), 0.006, 0.006)
    if f.detail == 0:
        chain(f, tuple(base + axis * 0.5 + np.array([0.0, -0.05, 0.0])), tuple(base + axis * 0.46 + np.array([0.0, -0.2, 0.0])), link=0.02, material='ws_cord')
        lathe(f, 'leather', tuple(base + axis * 0.46 + np.array([0.0, -0.22, 0.0])), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.02), (0.0, 0.02)], count=10)


@workshop('ws_vice_bone', (0.33, 0.19, 0.23), 'an iron bench vice on a plate gripping a rod of bone with a rune half cut into it, a chisel and a small mallet on the plate and a scatter of white dust', kind='apparatus', budget=2600,
          tags=('apparatus', 'vice'))
def vice_bone(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, IRON, (0.28, 0.24, 0.2))
        return
    box(f, 'ws_oak_stained', (-0.15, 0.0, -0.11), (0.15, 0.02, 0.11), bevel=0.004, grain=0)
    box(f, IRON, (-0.12, 0.02, -0.035), (-0.04, 0.12, 0.035), bevel=0.004)
    box(f, IRON, (0.02, 0.02, -0.03), (0.06, 0.1, 0.03), bevel=0.004)
    box(f, IRON, (-0.12, 0.02, -0.025), (0.12, 0.05, 0.025), bevel=0.003)
    tube(f, 'steel_blued', [(0.06, 0.07, 0.0), (0.16, 0.07, 0.0)], 0.008, count=8)
    bar(f, IRON, (0.16, 0.07, -0.05), (0.16, 0.07, 0.05), 0.01, 0.01)
    ellipsoid(f, IRON, (0.16, 0.07, 0.055), (0.012, 0.012, 0.012), count=6, rows=4)
    box(f, 'steel_blued', (-0.04, 0.05, -0.028), (-0.035, 0.1, 0.028))
    box(f, 'steel_blued', (0.015, 0.05, -0.028), (0.02, 0.1, 0.028))
    # the bone: a rod standing out of the jaws toward the room with a rune of three cuts on its face
    tube(f, 'bone', [(-0.03, 0.075, 0.0), (0.0, 0.075, 0.0), (0.03, 0.075, 0.0)], 0.016, count=9 if f.detail == 0 else 5)
    tube(f, 'bone', [(-0.03, 0.075, 0.0), (-0.03, 0.17, 0.0)], [0.016, 0.017], count=9 if f.detail == 0 else 5)
    ellipsoid(f, 'bone', (-0.03, 0.18, 0.0), (0.018, 0.012, 0.018), count=8, rows=4)
    if f.detail == 0:
        for pts in (((-0.03, 0.09, 0.0165), (-0.03, 0.15, 0.0165)), ((-0.03, 0.12, 0.0165), (-0.016, 0.145, 0.0165)), ((-0.03, 0.12, 0.0165), (-0.044, 0.145, 0.0165))):
            tube(f, 'plain_dark', list(pts), 0.0022, count=3, ends=False)
        obox(f, 'steel_bright', (-0.11, 0.0125, 0.085), spin_y(0.3), (0.045, 0.0035, 0.007))
        obox(f, 'oak_mid', (-0.04, 0.0125, 0.085), spin_y(0.3), (0.014, 0.012, 0.012))
        obox(f, 'oak_mid', (0.03, 0.0125, 0.08), spin_y(0.8), (0.05, 0.007, 0.007))
        for k in range(8):
            ellipsoid(f, 'bone', (-0.06 + 0.018 * k, 0.022, 0.0 + 0.012 * math.sin(k * 2.0)), (0.005, 0.0012, 0.004), count=4, rows=3)


@workshop('ws_bellows', (0.62, 0.14, 0.22), 'a pair of bellows with studded leather sides between oak boards, brass nozzles and wooden handles, the second propped open on the first', kind='apparatus', budget=2400,
          tags=('apparatus', 'bellows'))
def bellows(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'leather_studded', (0.5, 0.1, 0.2), lift=0.0)
        return
    _bellows(f, 0.0, 0.0, 0.012)
    _bellows(f, 0.0, 0.05, 0.06)


def _bellows(f: Frame, cx: float, y0: float, gap: float) -> None:
    """One bellows with its back at ``-0.21`` and its nozzle at ``+0.28``, the boards ``gap`` apart at the nozzle, standing on ``y0``."""
    boards = (y0, y0 + 0.012 + gap)
    cols, rows = (9, 3) if f.detail == 0 else (4, 2)
    for yy in boards:
        # a teardrop board: narrow at the nozzle, wide at the back
        outline = [(-0.2, -0.085), (-0.2, 0.085), (0.0, 0.1), (0.15, 0.05), (0.2, 0.02), (0.2, -0.02), (0.15, -0.05), (0.0, -0.1)]
        pts = [(cx + x, z) for x, z in outline]
        f.polygon('ws_oak_stained', [(x, yy + 0.012, z) for x, z in pts])
        f.polygon('ws_oak_stained', [(x, yy, z) for x, z in reversed(pts)])
        for a, b in zip(pts, pts[1:] + pts[:1]):
            f.quad('ws_oak_stained', (a[0], yy, a[1]), (b[0], yy, b[1]), (b[0], yy + 0.012, b[1]), (a[0], yy + 0.012, a[1]))
    lo, hi = y0 + 0.012, y0 + 0.012 + gap
    ring_pts = [(cx + x, z) for x, z in [(-0.2, -0.085), (-0.2, 0.085), (0.0, 0.1), (0.15, 0.05), (0.2, 0.02), (0.2, -0.02), (0.15, -0.05), (0.0, -0.1)]]
    for a, b in zip(ring_pts, ring_pts[1:] + ring_pts[:1]):
        grid = np.zeros((cols + 1, rows + 1, 3))
        for i in range(cols + 1):
            s = i / cols
            for j in range(rows + 1):
                t = j / rows
                pleat = 0.012 * math.sin(math.pi * 2 * t * 2)
                grid[i, j] = (a[0] + (b[0] - a[0]) * s, lo + (hi - lo) * t + 0.0, a[1] + (b[1] - a[1]) * s)
                grid[i, j, 0] += pleat * (b[1] - a[1]) * 4.0
                grid[i, j, 2] -= pleat * (b[0] - a[0]) * 4.0
        skin(f, 'leather_studded', grid, around=np.array([cx, (lo + hi) / 2, 0.0]))
    nozzle = [(cx + 0.2, lo + gap / 2, 0.0), (cx + 0.3, lo + gap / 2 - 0.004, 0.0)]
    lathe(f, BRASS, nozzle[0], [(0.014, 0.0), (0.011, 0.06), (0.007, 0.1)], count=10 if f.detail == 0 else 6, axis=(1.0, 0.0, 0.0))
    bar(f, 'oak_mid', (cx - 0.2, lo - 0.006, 0.0), (cx - 0.31, lo + gap / 2, 0.0), 0.02, 0.02)
    ellipsoid(f, 'oak_mid', (cx - 0.31, lo + gap / 2, 0.0), (0.014, 0.014, 0.014), count=7, rows=4)


@workshop('ws_weights_set', (0.34, 0.1, 0.18), 'a velvet-lined tray of weights of unusual kinds: brass drums, a black pyramid, a tooth, a hollow glass drop with a light in it, a tiny skull and an iron ring, and a pair of tweezers',
          kind='apparatus', budget=2000, tags=('apparatus', 'glow', 'weights'))
def weights_set(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_oak_stained', (0.34, 0.06, 0.18))
        return
    box(f, 'ws_oak_stained', (-0.17, 0.0, -0.09), (0.17, 0.05, 0.09), bevel=0.004, grain=0)
    box(f, 'velvet_wine', (-0.16, 0.046, -0.08), (0.16, 0.052, 0.08))
    n = 10 if f.detail == 0 else 6
    cells = [(-0.12 + 0.08 * (k % 4), -0.04 + 0.08 * (k // 4)) for k in range(8)]
    for k, (x, z) in enumerate(cells):
        if k < 3:
            lathe(f, BRASS, (x, 0.05, z), [(0.0, 0.0), (0.024 + 0.003 * k, 0.0), (0.024 + 0.003 * k, 0.02 + 0.004 * k), (0.012, 0.026 + 0.004 * k), (0.0, 0.028 + 0.004 * k)], count=n)
        elif k == 3:
            lathe(f, 'plain_dark', (x, 0.05, z), [(0.0, 0.0), (0.03, 0.0), (0.0, 0.05)], count=4)
        elif k == 4:
            lathe(f, 'bone', (x, 0.05, z), [(0.0, 0.0), (0.02, 0.0), (0.016, 0.02), (0.006, 0.04), (0.0, 0.044)], count=7)
        elif k == 5:
            ellipsoid(f, 'ws_glow_amber', (x, 0.075, z), (0.02, 0.028, 0.02), count=n, rows=6)
        elif k == 6:
            skull(f, x, 0.05, z, 0.5, 0.24, jaw=False)
        else:
            ring(f, IRON, (x, 0.06, z), 0.022, 0.007, axis=(0.0, 1.0, 0.0), count=14, sides=5)
    if f.detail == 0:
        bar(f, 'steel_bright', (-0.14, 0.056, 0.075), (0.04, 0.056, 0.05), 0.004, 0.003)
        bar(f, 'steel_bright', (-0.14, 0.056, 0.08), (0.04, 0.056, 0.055), 0.004, 0.003)


@workshop('ws_speaking_tube', (0.24, 1.5, 0.3), 'a brass speaking tube fixed to a wall: a flared mouth with a cork stopper on a chain, a pipe rising in clamps to the ceiling', kind='apparatus', budget=1500, rests='wall',
          tags=('apparatus', 'tube', 'wall'))
def speaking_tube(f: Frame) -> None:
    n = 14 if f.detail == 0 else 8
    if f.detail >= 2:
        massing(f, (BRASS, (-0.03, 0.0, 0.0), (0.03, 1.5, 0.06)), (BRASS, (-0.08, 0.0, 0.0), (0.08, 0.3, 0.28)))
        return
    box(f, 'oak_dark', (-0.1, 0.0, 0.0), (0.1, 0.32, 0.02), bevel=0.004, grain=1)
    lathe(f, BRASS, (0.0, 0.16, 0.03), [(0.028, 0.0), (0.03, 0.06), (0.05, 0.14), (0.085, 0.22), (0.09, 0.25), (0.08, 0.245)], count=n, axis=(0.0, 0.0, 1.0))
    tube(f, BRASS, [(0.0, 0.16, 0.0), (0.0, 0.3, 0.035), (0.0, 0.5, 0.045), (0.0, 1.5, 0.045)], 0.026, count=n)
    for y in (0.55, 0.95, 1.35):
        ring(f, DARK, (0.0, y, 0.045), 0.03, 0.006, axis=(0.0, 1.0, 0.0), count=12 if f.detail == 0 else 7, sides=4)
        bar(f, DARK, (0.0, y, 0.0), (0.0, y, 0.045), 0.016, 0.012)
    if f.detail == 0:
        chain(f, (0.07, 0.2, 0.2), (0.12, 0.08, 0.14), link=0.02, material=IRON)
        lathe(f, 'cork', (0.12, 0.03, 0.14), [(0.0, 0.0), (0.02, 0.0), (0.025, 0.05), (0.0, 0.05)], count=8)
