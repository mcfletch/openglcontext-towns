"""Strange apparatus for the workshop's tables: a copper still with a glass worm, a coil that throws a Jacob's ladder, a globe of captured smoke, a gimbal gyroscope, a crystal in a cradle, a glowing runestone, a pump with a manometer and a rack of flasks over spirit burners.

Glass and liquid are separate surfaces: the glass is translucent, the liquid inside it glows from its own picture or colour, and bubbles are small spheres at different heights in a turned vessel. Pieces that
belong to one experiment end in a brass nipple or a coupling so a hose or wire (:mod:`~opengl_towns.heroes.furnishings_workshop_spans`) can be run between them.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar, box, massing, obox
from opengl_towns.heroes.furnishings_workshop_apparatus import flask
from opengl_towns.heroes.furnishings_workshop_curios import spin_y
from opengl_towns.heroes.furnishings_workshop_shapes import (
    ellipsoid,
    lathe,
    ring,
    rough,
    spiral,
    tube,
    workshop,
)

__all__ = ['bubbles', 'gear', 'dial']

BRASS, DARK, COPPER, IRON = 'brass', 'ws_brass_dark', 'copper', 'ws_iron_black'


def bubbles(f: Frame, material: str, centre: tuple[float, float, float], radius: float, y0: float, y1: float, count: int, seed: int) -> None:
    """``count`` small spheres of ``material`` at varied heights between ``y0`` and ``y1`` inside a vessel of ``radius`` about ``centre`` (drawn at detail 0 only)."""
    if f.detail > 0:
        return
    rng = np.random.default_rng(seed)
    for _ in range(count):
        a, d = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.uniform(0.0, 0.8))
        r = float(rng.uniform(0.003, 0.0085))
        ellipsoid(f, material, (centre[0] + d * math.cos(a), float(rng.uniform(y0, y1)), centre[2] + d * math.sin(a)), (r, r, r), count=6, rows=4)


def gear(f: Frame, material: str, centre: tuple[float, float, float], radius: float, teeth: int, *, axis: tuple[float, float, float] = (0.0, 0.0, 1.0), width: float = 0.006, spokes: int = 5) -> None:
    """A toothed wheel about ``axis`` through ``centre``: a rim, ``spokes`` spokes, a hub and ``teeth`` teeth (the teeth at detail 0 only)."""
    n = 14 if f.detail == 0 else 8
    a = np.asarray(axis, dtype='f8')
    c = np.asarray(centre, dtype='f8')
    ring(f, material, c, radius * 0.92, width * 0.55, axis=tuple(a), count=n + 6, sides=4 if f.detail == 0 else 3)
    lathe(f, material, c - a * width / 2, [(0.0, 0.0), (radius * 0.16, 0.0), (radius * 0.16, width), (0.0, width)], count=8, axis=tuple(a))
    if f.detail > 0:
        return
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - a * float(np.dot(ref, a))
    u = u / np.linalg.norm(u)
    w = np.cross(a, u)
    for k in range(spokes):
        t = 2 * math.pi * k / spokes
        d = u * math.cos(t) + w * math.sin(t)
        bar(f, material, c + d * radius * 0.14, c + d * radius * 0.9, width * 0.5, width * 0.6)
    for k in range(teeth):
        t = 2 * math.pi * k / teeth
        d = u * math.cos(t) + w * math.sin(t)
        obox(f, material, c + d * radius * 1.03, np.stack([d, np.cross(a, d), a]), (radius * 0.09, radius * 0.07, width * 0.5), faces='zZ')


def dial(f: Frame, centre: tuple[float, float, float], radius: float, *, facing: tuple[float, float, float] = (0.0, 0.0, 1.0), needle: float = 0.7, glow: str = 'ws_glow_amber') -> None:
    """A round gauge on a panel facing ``facing``: a brass bezel, a pale face with ticks and a needle turned ``needle`` radians, a lit jewel at its centre."""
    a = np.asarray(facing, dtype='f8')
    c = np.asarray(centre, dtype='f8')
    n = 14 if f.detail == 0 else 8
    lathe(f, DARK, c, [(radius, 0.0), (radius * 1.1, 0.0), (radius * 1.1, 0.01), (radius * 0.96, 0.01)], count=n, axis=tuple(a))
    lathe(f, 'ws_porcelain', c, [(0.0, 0.0), (radius * 0.96, 0.0)], count=n, axis=tuple(a))
    if f.detail > 0:
        return
    ref = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = ref - a * float(np.dot(ref, a))
    u = u / np.linalg.norm(u)
    w = np.cross(a, u)
    for k in range(9):
        t = -2.2 + 4.4 * k / 8
        d = u * math.cos(t) + w * math.sin(t)
        bar(f, 'ws_iron_black', c + d * radius * 0.78 + a * 0.002, c + d * radius * 0.92 + a * 0.002, 0.003, 0.002)
    d = u * math.cos(needle) + w * math.sin(needle)
    bar(f, 'ws_wax_red', c + a * 0.004, c + d * radius * 0.82 + a * 0.004, 0.004, 0.002)
    ellipsoid(f, glow, tuple(c + a * 0.006), (0.006, 0.006, 0.006), count=6, rows=4)


@workshop('ws_still_copper', (0.66, 0.62, 0.34), 'a copper still: an onion-shaped pot on an iron firebox with a red glow, a swan neck over to a worm tub with a glass worm coiled in blue water, and a receiver of bubbling green liquid',
          kind='apparatus', budget=4200, tags=('apparatus', 'glow', 'still'))
def still_copper(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, COPPER, (0.26, 0.5, 0.26), centre=(-0.2, 0.0))
        rough(f, 'ws_glass', (0.22, 0.4, 0.22), centre=(0.05, 0.0), lift=0.0)
        rough(f, 'ws_liquid_green', (0.14, 0.2, 0.14), centre=(0.27, 0.0))
        return
    n = 16 if f.detail == 0 else 9
    cx = -0.2
    box(f, IRON, (cx - 0.13, 0.0, -0.13), (cx + 0.13, 0.13, 0.13), bevel=0.008)
    box(f, 'ws_flame_red', (cx - 0.04, 0.03, 0.128), (cx + 0.04, 0.09, 0.131))
    box(f, 'ws_iron_black', (cx - 0.055, 0.025, 0.13), (cx + 0.055, 0.1, 0.136), bevel=0.003)
    lathe(f, COPPER, (cx, 0.13, 0.0), [(0.0, 0.0), (0.07, 0.0), (0.12, 0.04), (0.145, 0.1), (0.14, 0.17), (0.1, 0.23), (0.05, 0.27), (0.035, 0.31), (0.04, 0.34)], count=n)
    lathe(f, DARK, (cx, 0.13, 0.0), [(0.141, 0.1), (0.15, 0.101), (0.15, 0.108), (0.141, 0.109)], count=n)
    neck = [(cx, 0.47, 0.0), (cx + 0.04, 0.52, 0.0), (cx + 0.14, 0.53, 0.0), (cx + 0.22, 0.47, 0.0), (cx + 0.25, 0.4, 0.0)]
    tube(f, COPPER, neck, 0.016, count=8 if f.detail == 0 else 5)
    # the worm tub: a wooden-banded glass cylinder of blue water with the worm coiled in it
    tx = 0.05
    lathe(f, 'ws_glass', (tx, 0.0, 0.0), [(0.0, 0.0), (0.105, 0.0), (0.11, 0.01), (0.11, 0.42), (0.106, 0.43)], count=n)
    lathe(f, 'ws_liquid_teal', (tx, 0.0, 0.0), [(0.0, 0.02), (0.1, 0.02), (0.1, 0.34), (0.0, 0.34)], count=n)
    for y in (0.0, 0.2, 0.42):
        ring(f, DARK, (tx, y + 0.005, 0.0), 0.112, 0.006, count=14 if f.detail == 0 else 8, sides=4)
    for k in range(4):
        a = math.pi / 2 * k + 0.4
        bar(f, DARK, (tx + 0.111 * math.cos(a), 0.0, 0.111 * math.sin(a)), (tx + 0.111 * math.cos(a), 0.42, 0.111 * math.sin(a)), 0.008, 0.006)
    worm = spiral((tx, 0.06, 0.0), 0.06, 5 if f.detail == 0 else 3, 0.3, 60 if f.detail == 0 else 24, taper=0.8)
    tube(f, 'ws_glass_smoke', [(cx + 0.25, 0.4, 0.0), (tx + 0.1, 0.4, 0.0), *[tuple(p) for p in worm[::-1]]], 0.007, count=6 if f.detail == 0 else 4, ends=False)
    tube(f, COPPER, [(tx, 0.06, 0.0), (tx + 0.03, 0.04, 0.0), (tx + 0.11, 0.03, 0.0), (0.2, 0.025, 0.0)], 0.0095, count=6 if f.detail == 0 else 4)
    # the receiver: a flask of glowing liquid and rising bubbles
    flask(f, 0.27, 0.0, 0.0, 1.0, 'ws_liquid_green', fill=0.7, bubbles=9, seed=5)
    if f.detail == 0:
        bubbles(f.split('bubbles', (tx, 0.0, 0.0)), 'ws_gem_teal', (tx, 0.0, 0.0), 0.07, 0.06, 0.34, 7, 6)
        tube(f, 'ws_gem_green', [(0.2, 0.025, 0.0), (0.24, 0.026, 0.0), (0.27, 0.04, 0.0)], 0.0045, count=4)


@workshop('ws_tesla_coil', (0.34, 0.92, 0.34), 'a coil on a wooden plinth: a tall copper helix round a glass core that glows violet, glass insulators, a brass toroid on top and two brass rods under it with a jagged blue arc climbing between them',
          kind='apparatus', budget=3600, tags=('apparatus', 'glow', 'coil'))
def tesla_coil(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-0.15, 0.0, -0.15), (0.15, 0.1, 0.15)), (COPPER, (-0.07, 0.1, -0.07), (0.07, 0.55, 0.07)), (DARK, (-0.11, 0.7, -0.11), (0.11, 0.92, 0.11)))
        return
    n = 14 if f.detail == 0 else 8
    box(f, 'ws_oak_stained', (-0.15, 0.0, -0.15), (0.15, 0.08, 0.15), bevel=0.008, grain=0)
    box(f, 'oak_dark', (-0.12, 0.08, -0.12), (0.12, 0.1, 0.12), bevel=0.004, grain=0)
    dial(f, (0.0, 0.045, 0.152), 0.03, needle=1.1)
    for x in (-0.09, 0.09):
        lathe(f, 'ws_glass', (x, 0.1, -0.04), [(0.0, 0.0), (0.024, 0.0), (0.016, 0.03), (0.026, 0.05), (0.016, 0.07), (0.01, 0.09), (0.0, 0.09)], count=n)
    lathe(f, 'ws_glass', (0.0, 0.1, 0.0), [(0.0, 0.0), (0.075, 0.0), (0.07, 0.02), (0.045, 0.05), (0.045, 0.52), (0.0, 0.52)], count=n)
    tube(f, 'ws_glow_violet', [(0.0, 0.12, 0.0), (0.0, 0.35, 0.0), (0.0, 0.58, 0.0)], 0.013, count=6)
    turns = 16 if f.detail == 0 else 8
    helix = spiral((0.0, 0.14, 0.0), 0.052, turns, 0.42, turns * (8 if f.detail == 0 else 4))
    tube(f, COPPER, [tuple(p) for p in helix], 0.0032, count=4 if f.detail == 0 else 3, ends=False)
    lathe(f, DARK, (0.0, 0.6, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.064, 0.01), (0.06, 0.02), (0.0, 0.02)], count=n)
    ring(f, BRASS, (0.0, 0.69, 0.0), 0.1, 0.03, count=18 if f.detail == 0 else 10, sides=8 if f.detail == 0 else 5)
    tube(f, DARK, [(0.0, 0.62, 0.0), (0.0, 0.66, 0.0)], 0.012, count=6)
    for s in (-1, 1):
        bar(f, BRASS, (s * 0.12, 0.66, 0.0), (s * 0.03, 0.9, 0.0), 0.012, 0.012)
        ellipsoid(f, DARK, (s * 0.12, 0.65, 0.0), (0.02, 0.02, 0.02), count=8, rows=5)
    if f.detail == 0:
        rungs = []
        for k in range(9):
            y = 0.68 + 0.022 * k
            gap = 0.11 - 0.09 * (y - 0.66) / 0.24
            rungs.append((gap * (1.0 if k % 2 else -1.0), y, 0.0))
        arc = f.split('arc', (0.0, 0.68, 0.0))
        tube(arc, 'ws_glow_teal', rungs, 0.0035, count=4, ends=False)
        tube(arc, 'ws_halo_violet', [(0.0, 0.7, 0.0), (0.0, 0.8, 0.0)], 0.03, count=8)
        ellipsoid(f, DARK, (0.0, 0.94, 0.0), (0.018, 0.018, 0.018), count=6, rows=4)


@workshop('ws_smoke_globe', (0.24, 0.42, 0.24), 'a glass sphere on a brass tripod holding captured smoke and light, a violet core with pale curls spiralling round it and a green mote', kind='apparatus', budget=2400,
          tags=('apparatus', 'glow', 'globe'))
def smoke_globe(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_glass', (0.23, 0.24, 0.23), lift=0.18)
        rough(f, DARK, (0.2, 0.14, 0.2))
        return
    n = 16 if f.detail == 0 else 9
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.3
        tube(f, DARK, [(0.11 * math.cos(a), 0.0, 0.11 * math.sin(a)), (0.07 * math.cos(a), 0.08, 0.07 * math.sin(a)), (0.045 * math.cos(a), 0.17, 0.045 * math.sin(a))], 0.009, count=5)
    ring(f, DARK, (0.0, 0.17, 0.0), 0.055, 0.008, count=14, sides=4)
    ellipsoid(f, 'ws_glass', (0.0, 0.3, 0.0), (0.12, 0.12, 0.12), count=n, rows=n // 2 + 1)
    ellipsoid(f, 'ws_glow_violet', (0.0, 0.3, 0.0), (0.034, 0.034, 0.034), count=10, rows=6)
    ring(f, DARK, (0.0, 0.3, 0.0), 0.121, 0.004, axis=(0.0, 1.0, 0.0), count=18, sides=4)
    if f.detail > 0:
        return
    swirl = f.split('swirl', (0.0, 0.3, 0.0))
    for k in range(4):
        path = [(0.07 * math.sin(t * 2.6 + k * 1.6), 0.3 + 0.09 * math.cos(t * 1.7 + k) * (1.0 - 0.5 * t), 0.07 * math.cos(t * 2.6 + k * 1.6)) for t in np.linspace(0.0, 1.0, 14)]
        tube(swirl, 'ws_glow_violet' if k % 2 else 'ws_halo_violet', path, [0.004 + 0.012 * math.sin(math.pi * t) for t in np.linspace(0.0, 1.0, 14)], count=6)
    ellipsoid(swirl, 'ws_glow_green', (0.06, 0.34, -0.03), (0.008, 0.008, 0.008), count=6, rows=4)


@workshop('ws_gyroscope', (0.31, 0.43, 0.27), 'a brass gimbal on a pedestal: three rings nested at different tilts about a heavy disc on an axle, an amber bead at one end of the axle', kind='apparatus', budget=2600,
          tags=('apparatus', 'gyro'))
def gyroscope(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, BRASS, (0.34, 0.3, 0.34), lift=0.12)
        return
    n = 14 if f.detail == 0 else 8
    lathe(f, DARK, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.105, 0.015), (0.045, 0.04), (0.03, 0.08), (0.04, 0.12), (0.025, 0.14), (0.0, 0.15)], count=n)
    c = (0.0, 0.27, 0.0)
    # the outer ring turns about the vertical, the two inside it and the disc on its axle about the axle, +x
    outer, inner = f.split('outer', c), f.split('inner', c)
    for k, (axis, r) in enumerate((((0.0, 0.0, 1.0), 0.15), ((0.0, 1.0, 0.0), 0.128), ((math.sin(0.5), 0.0, math.cos(0.5)), 0.106))):
        ring(outer if k == 0 else inner, BRASS if k != 1 else DARK, c, r, 0.0055, axis=axis, count=24 if f.detail == 0 else 12, sides=5 if f.detail == 0 else 3)
    bar(f, DARK, (c[0], 0.15, c[2]), (c[0], c[1] - 0.15, c[2]), 0.012, 0.012)
    tube(inner, 'steel_bright', [(-0.1, c[1], 0.0), (0.0, c[1], 0.0), (0.1, c[1], 0.0)], 0.004, count=5)
    lathe(inner, IRON, c, [(0.0, -0.012), (0.065, -0.008), (0.08, -0.003), (0.08, 0.003), (0.065, 0.008), (0.0, 0.012)], count=n, axis=(1.0, 0.0, 0.0))
    ellipsoid(inner, 'ws_glow_amber', (0.108, c[1], 0.0), (0.012, 0.012, 0.012), count=6, rows=4)
    if f.detail == 0:
        for sx in (-1, 1):
            bar(outer, DARK, (sx * 0.15, c[1], 0.0), (sx * 0.15, 0.15, 0.0), 0.007, 0.007)


@workshop('ws_crystal_cradle', (0.28, 0.42, 0.28), 'a cluster of violet crystal cradled in a ring of brass on three legs, copper wire wound round the foot of each crystal and running down to two terminals', kind='apparatus',
          budget=2400, tags=('apparatus', 'glow', 'crystal'))
def crystal_cradle(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_gem_violet', (0.16, 0.34, 0.16), lift=0.08)
        rough(f, DARK, (0.26, 0.1, 0.26))
        return
    n = 14 if f.detail == 0 else 8
    lathe(f, DARK, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.12, 0.0), (0.125, 0.014), (0.1, 0.03), (0.0, 0.034)], count=n)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.2
        tube(f, BRASS, [(0.1 * math.cos(a), 0.02, 0.1 * math.sin(a)), (0.115 * math.cos(a), 0.1, 0.115 * math.sin(a)), (0.09 * math.cos(a), 0.17, 0.09 * math.sin(a))], 0.008, count=5)
    ring(f, BRASS, (0.0, 0.17, 0.0), 0.09, 0.008, count=18 if f.detail == 0 else 10, sides=5 if f.detail == 0 else 3)
    cluster = f.split('crystals', (0.0, 0.09, 0.0))
    for height, tilt, yaw, radius in ((0.34, 0.0, 0.0, 0.05), (0.26, 0.4, 0.8, 0.036), (0.24, -0.45, -1.2, 0.034), (0.2, 0.5, 2.6, 0.03), (0.18, -0.4, 4.0, 0.026)):
        axis = (math.sin(tilt) * math.cos(yaw), math.cos(tilt), math.sin(tilt) * math.sin(yaw))
        base = np.array([0.04 * math.sin(tilt) * math.cos(yaw), 0.09, 0.04 * math.sin(tilt) * math.sin(yaw)])
        lathe(cluster, 'ws_gem_violet', base, [(0.0, 0.0), (radius, 0.0), (radius, height * 0.7), (0.0, height)], count=6, axis=axis)
    ellipsoid(cluster, 'ws_glow_violet', (0.0, 0.22, 0.0), (0.02, 0.07, 0.02), count=6, rows=4)
    if f.detail == 0:
        for k in range(3):
            a = 2 * math.pi * k / 3 + 1.0
            helix = spiral((0.03 * math.cos(a), 0.1, 0.03 * math.sin(a)), 0.012, 4, 0.05, 20)
            tube(f, COPPER, [tuple(p) for p in helix], 0.0015, count=3, ends=False)
        for s in (-1, 1):
            tube(f, COPPER, [(s * 0.02, 0.12, 0.03), (s * 0.08, 0.06, 0.1), (s * 0.12, 0.04, 0.12)], 0.0025, count=3)
            lathe(f, BRASS, (s * 0.12, 0.034, 0.12), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.02), (0.0, 0.02)], count=8)


@workshop('ws_runestone', (0.26, 0.5, 0.18), 'a standing slab of black stone in a brass stand, rows of runes cut in its face and burning orange and green from inside', kind='apparatus', budget=1200,
          tags=('apparatus', 'glow', 'runes'))
def runestone(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_runestone', (0.22, 0.46, 0.08), lift=0.04)
        return
    box(f, DARK, (-0.13, 0.0, -0.09), (0.13, 0.04, 0.09), bevel=0.008, grain=0)
    for sx in (-1, 1):
        bar(f, DARK, (sx * 0.1, 0.04, -0.015), (sx * 0.1, 0.18, -0.015), 0.016, 0.02)
    obox(f, 'stone_dark', (0.0, 0.25, 0.0), spin_y(0.0), (0.108, 0.21, 0.035), bevel=0.01)
    f.quad('ws_runestone', (-0.1, 0.07, 0.0375), (0.1, 0.07, 0.0375), (0.1, 0.43, 0.0375), (-0.1, 0.43, 0.0375))


@workshop('ws_pump_rig', (0.72, 0.42, 0.3), 'a hand pump of brass with a lever, a glass bell jar with a bubbling liquid, a U-shaped manometer of quicksilver and a round gauge, all joined by black rubber hoses', kind='apparatus',
          budget=4000, tags=('apparatus', 'glow', 'pump'))
def pump_rig(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, BRASS, (0.14, 0.34, 0.14), centre=(-0.26, 0.0))
        rough(f, 'ws_glass', (0.2, 0.3, 0.2), centre=(0.05, 0.0))
        rough(f, 'ws_glass', (0.14, 0.3, 0.1), centre=(0.28, 0.0))
        return
    n = 14 if f.detail == 0 else 8
    box(f, 'ws_oak_stained', (-0.36, 0.0, -0.13), (0.36, 0.03, 0.13), bevel=0.005, grain=0)
    px = -0.26
    lathe(f, BRASS, (px, 0.03, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.05, 0.22), (0.045, 0.23), (0.0, 0.23)], count=n)
    lathe(f, DARK, (px, 0.25, 0.0), [(0.0, 0.0), (0.056, 0.0), (0.056, 0.02), (0.0, 0.02)], count=n)
    tube(f, 'steel_bright', [(px, 0.27, 0.0), (px, 0.34, 0.0)], 0.006, count=5)
    bar(f, 'oak_dark', (px - 0.12, 0.32, 0.0), (px + 0.16, 0.4, 0.0), 0.022, 0.022)
    ellipsoid(f, DARK, (px - 0.12, 0.32, 0.0), (0.018, 0.018, 0.018), count=8, rows=5)
    # the bell jar over a dish, its liquid bubbling
    bx = 0.05
    lathe(f, DARK, (bx, 0.03, 0.0), [(0.0, 0.0), (0.12, 0.0), (0.125, 0.01), (0.0, 0.014)], count=n)
    lathe(f, 'ws_glass', (bx, 0.044, 0.0), [(0.0, 0.3), (0.045, 0.29), (0.095, 0.22), (0.1, 0.1), (0.1, 0.0)], count=n)
    lathe(f, 'ws_liquid_teal', (bx, 0.044, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.092, 0.07), (0.0, 0.07)], count=n)
    bubbles(f, 'ws_gem_teal', (bx, 0.0, 0.0), 0.07, 0.1, 0.25, 8, 9)
    lathe(f, BRASS, (bx, 0.34, 0.0), [(0.0, 0.0), (0.014, 0.0), (0.014, 0.02), (0.0, 0.02)], count=8)
    # the manometer: a U of glass on a board with quicksilver in its foot, and a gauge above
    mx = 0.28
    box(f, 'oak_dark', (mx - 0.07, 0.03, -0.05), (mx + 0.07, 0.36, -0.035), bevel=0.003)
    tube(f, 'ws_glass', [(mx - 0.035, 0.34, -0.02), (mx - 0.035, 0.08, -0.02), (mx - 0.02, 0.05, -0.02), (mx + 0.02, 0.05, -0.02), (mx + 0.035, 0.08, -0.02), (mx + 0.035, 0.34, -0.02)], 0.008, count=8)
    tube(f, 'steel_bright', [(mx - 0.035, 0.12, -0.02), (mx - 0.035, 0.08, -0.02), (mx - 0.02, 0.05, -0.02), (mx + 0.02, 0.05, -0.02), (mx + 0.035, 0.08, -0.02), (mx + 0.035, 0.17, -0.02)], 0.0055, count=6)
    dial(f, (mx, 0.3, -0.032), 0.04, facing=(0.0, 0.0, 1.0), needle=-0.4)
    if f.detail == 0:
        for a, b in (((px, 0.14, 0.05), (bx - 0.1, 0.1, 0.06)), ((bx, 0.35, 0.0), (mx - 0.035, 0.36, -0.02))):
            tube(f, 'ws_rubber', [a, ((a[0] + b[0]) / 2, min(a[1], b[1]) - 0.06 if a[1] < 0.2 else a[1] + 0.05, (a[2] + b[2]) / 2 + 0.03), b], 0.009, count=6)


@workshop('ws_burner_rack', (0.74, 0.52, 0.24), 'an iron rack of four round flasks of red, violet, teal and amber liquid over four spirit burners with small flames, a glass pipe along the top joining their necks', kind='apparatus',
          budget=4800, tags=('apparatus', 'glow', 'burners'))
def burner_rack(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, IRON, (0.74, 0.1, 0.2))
        rough(f, 'ws_liquid_violet', (0.66, 0.3, 0.14), lift=0.16)
        return
    box(f, 'ws_oak_stained', (-0.37, 0.0, -0.1), (0.37, 0.025, 0.1), bevel=0.004, grain=0)
    for sx in (-0.34, 0.34):
        bar(f, IRON, (sx, 0.025, 0.0), (sx, 0.5, 0.0), 0.016, 0.016)
    bar(f, IRON, (-0.34, 0.5, 0.0), (0.34, 0.5, 0.0), 0.014, 0.014)
    bar(f, IRON, (-0.34, 0.16, 0.0), (0.34, 0.16, 0.0), 0.014, 0.014)
    for k, (colour, potion) in enumerate((('red', 'ws_liquid_red'), ('violet', 'ws_liquid_violet'), ('teal', 'ws_liquid_teal'), ('amber', 'ws_liquid_amber'))):
        x = -0.24 + 0.16 * k
        lathe(f, DARK, (x, 0.025, 0.0), [(0.0, 0.0), (0.035, 0.0), (0.03, 0.02), (0.012, 0.035), (0.0, 0.036)], count=10)
        lathe(f, 'ws_wax_black', (x, 0.06, 0.0), [(0.0, 0.0), (0.022, 0.0), (0.02, 0.02), (0.0, 0.02)], count=8)
        lathe(f, 'ws_flame_' + colour, (x, 0.08, 0.0), [(0.0, 0.0), (0.006, 0.004), (0.008, 0.016), (0.0035, 0.032), (0.0, 0.04)], count=6)
        flask(f, x, 0.175, 0.0, 0.95 + 0.1 * (k % 2), potion, fill=0.5 + 0.1 * k, bubbles=3 + k % 2, seed=20 + k)
        tube(f, 'ws_glass', [(x, 0.4, 0.0), (x, 0.47, 0.0)], 0.007, count=5, ends=False)
    tube(f, 'ws_glass_smoke', [(-0.24, 0.47, 0.0), (-0.1, 0.5, 0.0), (0.0, 0.5, 0.0), (0.12, 0.5, 0.0), (0.24, 0.47, 0.0)], 0.008, count=6 if f.detail == 0 else 4)
    ring(f, DARK, (0.0, 0.5, 0.0), 0.012, 0.004, axis=(1.0, 0.0, 0.0), count=8, sides=3)
