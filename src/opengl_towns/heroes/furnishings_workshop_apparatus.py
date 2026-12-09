"""The workshop's apparatus: stills and flasks with bubbling liquids, an armillary sphere, an orrery, a glowing crystal, a smoking mortar, an hourglass, a scale, a bound skull and a coil."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar, box, nail, obox
from opengl_towns.heroes.furnishings_workshop_curios import skull, spin_y, witch_candle
from opengl_towns.heroes.furnishings_workshop_shapes import (
    ellipsoid,
    lathe,
    ring,
    rough,
    spiral,
    tube,
    workshop,
)

__all__ = ['flask']

BRASS = 'brass'
DARK_BRASS = 'ws_brass_dark'


def flask(f: Frame, x: float, y: float, z: float, scale: float, liquid: str, *, fill: float = 0.5, bubbles: int = 0, seed: int = 1) -> None:
    """A round-bottomed glass flask standing on ``(x, y, z)``, 0.2 m tall at ``scale`` 1, filled to ``fill`` of its belly with a glowing liquid and ``bubbles`` rising in it."""
    n = 14 if f.detail == 0 else 8
    s = scale
    profile = [(0.0, 0.0), (0.03 * s, 0.004 * s), (0.058 * s, 0.025 * s), (0.073 * s, 0.065 * s), (0.068 * s, 0.108 * s), (0.04 * s, 0.14 * s), (0.02 * s, 0.17 * s),
               (0.019 * s, 0.2 * s), (0.026 * s, 0.205 * s)]
    lathe(f, 'ws_glass', (x, y, z), profile, count=n)
    belly = 0.065 * s + 0.06 * s * fill
    liquid_profile = [(0.0, 0.003 * s), (0.028 * s, 0.006 * s), (0.055 * s, 0.026 * s), (0.071 * s, 0.065 * s), (0.071 * s * (1.0 - max(0.0, fill - 0.6)), belly), (0.0, belly)]
    lathe(f, liquid, (x, y, z), liquid_profile, count=n)
    if f.detail > 0:
        return
    rng = np.random.default_rng(seed)
    for _ in range(bubbles):
        r = rng.uniform(0.004, 0.011) * s
        ellipsoid(f, liquid.replace('liquid', 'gem'), (x + rng.uniform(-0.03, 0.03) * s, y + belly + rng.uniform(0.005, 0.07) * s, z + rng.uniform(-0.03, 0.03) * s), (r, r, r), count=6, rows=4)


@workshop('ws_alembic', (0.41, 0.41, 0.18), 'a still: a round flask of bubbling green liquid on an iron ring over a spirit lamp with a violet flame, a glass neck bending over to a receiving flask dripping teal',
          kind='apparatus', budget=2600, tags=('apparatus', 'glow'))
def alembic(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_liquid_green', (0.18, 0.36, 0.18), centre=(-0.12, 0.0))
        rough(f, 'ws_liquid_teal', (0.1, 0.14, 0.1), centre=(0.17, 0.0))
        return
    cx = -0.12
    n = 8 if f.detail == 0 else 5
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.5
        bar(f, 'ws_iron_black', (cx + 0.09 * math.cos(a), 0.0, 0.09 * math.sin(a)), (cx + 0.075 * math.cos(a), 0.14, 0.075 * math.sin(a)), 0.012, 0.012)
    ring(f, 'ws_iron_black', (cx, 0.145, 0.0), 0.075, 0.007, count=12 if f.detail == 0 else 8, sides=4)
    lathe(f, DARK_BRASS, (cx, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.05, 0.015), (0.045, 0.04), (0.02, 0.05), (0.018, 0.055)], count=n + 4)
    if f.detail == 0:
        ellipsoid(f, 'ws_flame_violet', (cx, 0.068, 0.0), (0.012, 0.022, 0.012), count=6, rows=4)
    flask(f, cx, 0.152, 0.0, 1.0, 'ws_liquid_green', fill=0.8, bubbles=9, seed=7)
    neck = [(cx, 0.35, 0.0), (cx + 0.05, 0.4, 0.0), (cx + 0.18, 0.38, 0.0), (cx + 0.27, 0.3, 0.0), (cx + 0.29, 0.22, 0.0)]
    tube(f, 'ws_glass_smoke', neck, 0.009, count=6 if f.detail == 0 else 4)
    flask(f, 0.17, 0.0, 0.0, 0.55, 'ws_liquid_teal', fill=0.35)
    if f.detail == 0:
        tube(f, 'ws_gem_teal', [(cx + 0.29, 0.2, 0.0), (cx + 0.29, 0.17, 0.0), (cx + 0.29, 0.14, 0.0)], 0.004, count=4)


@workshop('ws_flask_rack', (0.42, 0.26, 0.14), 'a wooden rack holding four flasks and a long vial of red, violet, teal and amber liquids, stoppered with wax', kind='apparatus', budget=2200,
          tags=('apparatus', 'glow'))
def flask_rack(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_oak_stained', (0.42, 0.06, 0.14))
        rough(f, 'ws_liquid_violet', (0.38, 0.17, 0.08), lift=0.06)
        return
    box(f, 'ws_oak_stained', (-0.21, 0.0, -0.06), (0.21, 0.04, 0.06), bevel=0.005, grain=0)
    box(f, 'ws_oak_stained', (-0.21, 0.04, -0.06), (0.21, 0.07, -0.04), grain=0)
    for k, (colour, scale, fill) in enumerate((('red', 0.8, 0.6), ('violet', 1.0, 0.5), ('teal', 0.9, 0.7), ('amber', 0.75, 0.4))):
        x = -0.15 + k * 0.1
        flask(f, x, 0.04, 0.01, scale, 'ws_liquid_' + colour, fill=fill, bubbles=2 if k == 1 else 0, seed=k)
        if f.detail == 0:
            lathe(f, 'ws_wax_black', (x, 0.04 + 0.2 * scale, 0.01), [(0.0, 0.0), (0.026 * scale, 0.0), (0.026 * scale, 0.012), (0.0, 0.016)], count=8)
    # a long vial lying across the front
    tube(f, 'ws_glass', [(-0.18, 0.082, 0.065), (0.0, 0.082, 0.065), (0.18, 0.082, 0.065)], 0.014, count=8 if f.detail == 0 else 5)
    tube(f, 'ws_liquid_red', [(-0.16, 0.082, 0.065), (0.0, 0.082, 0.065), (0.1, 0.082, 0.065)], 0.011, count=8 if f.detail == 0 else 5)


@workshop('ws_armillary', (0.32, 0.47, 0.32), 'a brass armillary sphere of five tilted rings round a small pitted earth, on a turned stand with three feet', kind='apparatus', budget=1700,
          tags=('apparatus',))
def armillary(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, BRASS, (0.34, 0.34, 0.34), lift=0.12)
        return
    count, sides = (20, 4) if f.detail == 0 else (10, 3)
    centre = (0.0, 0.3, 0.0)
    lathe(f, DARK_BRASS, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.1, 0.012), (0.04, 0.03), (0.028, 0.06), (0.04, 0.09), (0.022, 0.11), (0.0, 0.12)], count=12 if f.detail == 0 else 7)
    for k in range(3):
        a = 2 * math.pi * k / 3
        bar(f, DARK_BRASS, (0.04 * math.cos(a), 0.12, 0.04 * math.sin(a)), (0.1 * math.cos(a), 0.0, 0.1 * math.sin(a)), 0.012, 0.012)
    tilt = math.radians(23.5)
    axes = [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (math.sin(tilt), math.cos(tilt), 0.0), (0.0, math.cos(tilt), math.sin(tilt))]
    # the rings turn together about the polar axis, round the earth
    rings = f.split('rings', centre)
    for k, axis in enumerate(axes):
        ring(rings, BRASS, centre, 0.15 - 0.012 * k, 0.005 + 0.002 * (k == 0), axis=axis, count=count, sides=sides)
    tube(f, BRASS, [(0.0, 0.12, 0.0), (0.0, 0.3, 0.0), (0.0, 0.48, 0.0)], 0.004, count=5)
    ellipsoid(f, 'stone_grey', centre, (0.032, 0.032, 0.032), count=10 if f.detail == 0 else 6, rows=6 if f.detail == 0 else 4, bumps=lambda n: 1.0 + 0.1 * np.sin(n[:, 0] * 9.0) * np.cos(n[:, 2] * 7.0))
    ellipsoid(rings, 'ws_gem_amber', (0.1, 0.3 + 0.07, 0.1), (0.012, 0.012, 0.012), count=6, rows=4)


@workshop('ws_orrery', (0.44, 0.3, 0.44), 'a brass orrery: a glowing amber sun on a pillar, three arms carrying a copper, a blued-steel and a teal planet, geared to a round base', kind='apparatus',
          budget=1500, tags=('apparatus', 'glow'))
def orrery(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, BRASS, (0.44, 0.3, 0.44))
        return
    n = 16 if f.detail == 0 else 8
    lathe(f, DARK_BRASS, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.22, 0.0), (0.225, 0.02), (0.2, 0.035), (0.04, 0.045), (0.03, 0.12), (0.0, 0.12)], count=n)
    if f.detail == 0:
        for k in range(24):
            a = 2 * math.pi * k / 24
            obox(f, BRASS, (0.21 * math.cos(a), 0.03, 0.21 * math.sin(a)), spin_y(-a), (0.006, 0.012, 0.01))
    ellipsoid(f, 'ws_glow_amber', (0.0, 0.21, 0.0), (0.05, 0.05, 0.05), count=12 if f.detail == 0 else 6, rows=8 if f.detail == 0 else 4)
    tube(f, BRASS, [(0.0, 0.12, 0.0), (0.0, 0.16, 0.0), (0.0, 0.3, 0.0)], 0.01, count=6)
    for k, (r, mat, size, height, yaw) in enumerate(((0.1, 'copper', 0.018, 0.255, 0.4), (0.17, 'steel_blued', 0.028, 0.24, 2.4), (0.24 - 0.02, 'ws_gem_teal', 0.022, 0.225, -1.0))):
        a = yaw
        tip = (r * math.cos(a), height, r * math.sin(a))
        arm = f.split('arm%d' % k, (0.0, height, 0.0))
        tube(arm, BRASS, [(0.0, height, 0.0), (tip[0] / 2, height + 0.005, tip[2] / 2), tip], 0.005, count=5)
        ellipsoid(arm, mat, (tip[0], height - size * 0.4, tip[2]), (size, size, size), count=10 if f.detail == 0 else 6, rows=6 if f.detail == 0 else 4)
        if f.detail == 0 and k == 1:
            ring(arm, 'bone', (tip[0], height - size * 0.4, tip[2]), size * 1.6, 0.003, axis=(0.3, 1.0, 0.1), count=12, sides=3)


@workshop('ws_crystal', (0.2, 0.33, 0.2), 'a cluster of violet crystal that glows from within, held in three brass claws on a round foot', kind='apparatus', budget=600, tags=('apparatus', 'glow'))
def crystal(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_gem_violet', (0.16, 0.34, 0.16))
        return
    lathe(f, DARK_BRASS, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.105, 0.012), (0.06, 0.03), (0.0, 0.035)], count=12 if f.detail == 0 else 7)
    for height, tilt, yaw, radius in ((0.3, 0.0, 0.0, 0.05), (0.22, 0.4, 0.8, 0.036), (0.2, -0.45, -1.2, 0.034), (0.16, 0.5, 2.6, 0.026)):
        axis = (math.sin(tilt) * math.cos(yaw), math.cos(tilt), math.sin(tilt) * math.sin(yaw))
        base = np.array([0.03 * math.sin(tilt) * math.cos(yaw), 0.032, 0.03 * math.sin(tilt) * math.sin(yaw)])
        lathe(f, 'ws_gem_violet', base, [(0.0, 0.0), (radius, 0.0), (radius, height * 0.72), (0.0, height)], count=6, axis=axis)
    if f.detail == 0:
        for k in range(3):
            a = 2 * math.pi * k / 3 + 0.4
            tube(f, DARK_BRASS, [(0.1 * math.cos(a), 0.02, 0.1 * math.sin(a)), (0.07 * math.cos(a), 0.12, 0.07 * math.sin(a)), (0.05 * math.cos(a), 0.2, 0.05 * math.sin(a))], 0.007, count=5)


@workshop('ws_mortar', (0.28, 0.39, 0.2), 'a stone mortar of green glowing paste with the pestle leaning in it and three curls of grey smoke rising', kind='apparatus', budget=900,
          tags=('apparatus', 'glow'))
def mortar(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'stone_dark', (0.2, 0.12, 0.2), centre=(-0.04, 0.0))
        return
    n = 14 if f.detail == 0 else 8
    cx = -0.04
    lathe(f, 'stone_dark', (cx, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.09, 0.03), (0.1, 0.08), (0.105, 0.11)], count=n)
    lathe(f, 'stone_dark', (cx, 0.0, 0.0), [(0.105, 0.11), (0.09, 0.105), (0.08, 0.06), (0.0, 0.03)], count=n, inside=True)
    ellipsoid(f, 'ws_glow_green', (cx, 0.07, 0.0), (0.074, 0.03, 0.074), count=n, rows=6, cut=(0.5, 1.0), bumps=lambda d: 1.0 + 0.08 * np.sin(d[:, 0] * 11.0) * np.cos(d[:, 2] * 9.0))
    tube(f, 'stone_grey', [(cx + 0.02, 0.06, 0.01), (cx + 0.1, 0.14, 0.02), (cx + 0.17, 0.2, 0.03)], [0.014, 0.02, 0.028], count=8 if f.detail == 0 else 5)
    if f.detail == 0:
        for k in range(3):
            path = [(cx + 0.03 * math.sin(t * 3.0 + k * 2.0), 0.1 + t * 0.28, 0.03 * math.cos(t * 4.0 + k)) for t in np.linspace(0.0, 1.0, 8)]
            tube(f, 'ws_smoke', path, [0.004 + 0.012 * t for t in np.linspace(0.0, 1.0, 8)], count=5)


@workshop('ws_hourglass', (0.12, 0.24, 0.12), 'an hourglass on brass plates and three posts whose amber sand lies in the upper bulb and falls upward', kind='apparatus', budget=700, tags=('apparatus',))
def hourglass(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, DARK_BRASS, (0.12, 0.24, 0.12))
        return
    n = 12 if f.detail == 0 else 7
    for y in (0.0, 0.23):
        lathe(f, DARK_BRASS, (0.0, y, 0.0), [(0.0, 0.0), (0.065, 0.0), (0.065, 0.014), (0.0, 0.014)], count=n)
    bulb = [(0.0, 0.0), (0.052, 0.012), (0.056, 0.05), (0.03, 0.09), (0.006, 0.108)]
    lathe(f, 'ws_glass', (0.0, 0.014, 0.0), bulb, count=n)
    lathe(f, 'ws_glass', (0.0, 0.226, 0.0), [(r, -y) for r, y in bulb], count=n)
    ellipsoid(f, 'ws_gem_amber', (0.0, 0.17, 0.0), (0.042, 0.04, 0.042), count=n, rows=5, cut=(0.0, 0.75))
    tube(f, 'ws_gem_amber', [(0.0, 0.125, 0.0), (0.0, 0.14, 0.0), (0.0, 0.16, 0.0)], 0.002, count=4)
    ellipsoid(f, 'ws_gem_amber', (0.0, 0.03, 0.0), (0.02, 0.012, 0.02), count=7, rows=4)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.3
        bar(f, DARK_BRASS, (0.06 * math.cos(a), 0.014, 0.06 * math.sin(a)), (0.06 * math.cos(a), 0.23, 0.06 * math.sin(a)), 0.008, 0.008)


@workshop('ws_scale', (0.4, 0.36, 0.12), 'a brass balance on a post: a small bone in one pan, a glowing violet stone in the other, tipping toward the stone', kind='apparatus', budget=1000, tags=('apparatus',))
def scale(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, BRASS, (0.34, 0.36, 0.06))
        return
    n = 10 if f.detail == 0 else 6
    lathe(f, DARK_BRASS, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.065, 0.012), (0.03, 0.03), (0.015, 0.05), (0.012, 0.34), (0.0, 0.345)], count=n)
    tilt = math.radians(7.0)
    left = np.array([-0.15 * math.cos(tilt), 0.34 + 0.15 * math.sin(tilt), 0.0])
    right = np.array([0.15 * math.cos(tilt), 0.34 - 0.15 * math.sin(tilt), 0.0])
    bar(f, BRASS, left, right, 0.012, 0.012)
    for end, stuff in ((left, 'bone'), (right, 'stone')):
        pan = end[1] - 0.22
        for sz in (-1, 1):
            for sx in (-1, 1):
                bar(f, 'iron', (end[0], end[1], 0.0), (end[0] + sx * 0.045, pan + 0.012, sz * 0.03), 0.003, 0.003)
        lathe(f, BRASS, (end[0], pan, 0.0), [(0.0, 0.0), (0.05, 0.012), (0.056, 0.022), (0.05, 0.02), (0.0, 0.006)], count=n)
        if stuff == 'bone':
            obox(f, 'bone', (end[0], pan + 0.02, 0.0), spin_y(0.5), (0.03, 0.007, 0.007))
        else:
            ellipsoid(f, 'ws_gem_violet', (end[0], pan + 0.03, 0.0), (0.024, 0.024, 0.02), count=8 if f.detail == 0 else 5, rows=5 if f.detail == 0 else 3)


@workshop('ws_skull_candles', (0.22, 0.34, 0.22), 'a human skull bound with iron wire on a stone slab, three black candles melted onto its crown and runs of black wax down its face', kind='apparatus',
          budget=1800, tags=('apparatus', 'candle'))
def skull_candles(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'bone', (0.17, 0.2, 0.17))
        return
    box(f, 'stone_dark', (-0.11, 0.0, -0.11), (0.11, 0.025, 0.11), bevel=0.006)
    skull(f, 0.0, 0.025, 0.0, 0.3, 1.1, jaw=True)
    if f.detail == 0:
        for y in (0.07, 0.12):
            ring(f, 'ws_iron_black', (0.0, 0.025 + y + 0.04, 0.0), 0.085 - 0.01 * (y > 0.1), 0.003, axis=(0.0, 1.0, 0.1), count=14, sides=3)
        tube(f, 'ws_wax_black', [(0.03, 0.2, 0.04), (0.045, 0.16, 0.07), (0.04, 0.12, 0.09)], [0.01, 0.007, 0.004], count=5)
        tube(f, 'ws_wax_black', [(-0.04, 0.2, 0.03), (-0.05, 0.15, 0.06), (-0.045, 0.1, 0.09)], [0.01, 0.006, 0.004], count=5)
    for x, z, h, colour in ((0.0, 0.0, 0.1, 'violet'), (-0.05, 0.03, 0.07, 'green'), (0.05, -0.03, 0.06, 'violet')):
        witch_candle(f, x, 0.19, z, colour=colour, height=h, radius=0.014)


@workshop('ws_coil', (0.22, 0.53, 0.2), 'a brass and glass coil: a tube of copper winding round a violet glowing core between a brass crown and a foot, with two brass balls and a thin blue arc between them',
          kind='apparatus', budget=2000, tags=('apparatus', 'glow'))
def coil(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, BRASS, (0.12, 0.5, 0.12))
        return
    n = 14 if f.detail == 0 else 8
    lathe(f, DARK_BRASS, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.105, 0.015), (0.06, 0.04), (0.05, 0.07), (0.0, 0.07)], count=n)
    lathe(f, 'ws_glass', (0.0, 0.07, 0.0), [(0.045, 0.0), (0.045, 0.34)], count=n)
    tube(f, 'ws_glow_violet', [(0.0, 0.08, 0.0), (0.0, 0.25, 0.0), (0.0, 0.4, 0.0)], 0.012, count=6)
    turns = 11 if f.detail == 0 else 6
    path = spiral((0.0, 0.08, 0.0), 0.052, turns, 0.32, turns * (7 if f.detail == 0 else 4))
    tube(f, 'copper', list(path), 0.0032, count=4 if f.detail == 0 else 3, ends=False)
    ring(f, DARK_BRASS, (0.0, 0.43, 0.0), 0.075, 0.016, count=16 if f.detail == 0 else 10, sides=6 if f.detail == 0 else 4)
    lathe(f, DARK_BRASS, (0.0, 0.41, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.05, 0.02), (0.0, 0.02)], count=n)
    if f.detail == 0:
        tube(f, DARK_BRASS, [(0.09, 0.2, 0.0), (0.095, 0.3, 0.0), (0.09, 0.4, 0.0)], 0.006, count=5)
        ellipsoid(f, BRASS, (0.09, 0.41, 0.0), (0.028, 0.028, 0.028), count=10, rows=6)
        ellipsoid(f, BRASS, (-0.0, 0.5, 0.0), (0.03, 0.03, 0.03), count=10, rows=6)
        tube(f, 'ws_gem_teal', [(0.07, 0.43, 0.0), (0.05, 0.46, 0.01), (0.035, 0.475, -0.005), (0.015, 0.49, 0.0)], 0.0025, count=3)
        nail(f, (0.0, 0.03, 0.1), size=0.02)
