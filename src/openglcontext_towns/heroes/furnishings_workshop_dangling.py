"""What hangs in the workshop and what is stacked in it: a half-assembled skeleton on a hook, bats, herbs and fish dried on strings, a constellation of wire and glass beads, and a frame of stacked cages.

A hanging piece has its highest point on the ceiling (its chain, cord or hook runs up to the board) and nothing lower than 0.9 m below it, so a standing person walks under it.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, chain, massing, obox
from openglcontext_towns.heroes.furnishings_workshop_cages import box_cage
from openglcontext_towns.heroes.furnishings_workshop_creatures import bat, spider, toad
from openglcontext_towns.heroes.furnishings_workshop_curios import skull, spin_y
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    cloth_over,
    ellipsoid,
    lathe,
    lowered,
    ring,
    tube,
    workshop,
)
from openglcontext_towns.heroes.organics import place_organic

__all__ = ['HANGING_DROP']

IRON = 'ws_iron_black'
#: The length of the hanging pieces: their highest point is this far above their lowest.
HANGING_DROP = 0.9


@workshop('ws_skeleton_hung', (0.2, 0.88, 0.19), 'half a skeleton hung from an iron hook by a chain: skull, spine, a ribcage wired together, one arm, a pelvis with loose wires and no legs, the missing bones on a shelf below', kind='skeleton',
          budget=3800, rests='hanging', tags=('skeleton', 'hanging', 'bone'))
def skeleton_hung(f: Frame) -> None:
    top = 0.88
    if f.detail >= 2:
        massing(f, ('bone', (-0.12, 0.0, -0.08), (0.12, 0.6, 0.08)), (IRON, (-0.01, 0.6, -0.01), (0.01, top, 0.01)))
        return
    n = 8 if f.detail == 0 else 5
    chain(f, (0.0, top, 0.0), (0.0, 0.64, 0.0), link=0.03, material=IRON)
    lathe(f, IRON, (0.0, 0.62, 0.0), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.02), (0.0, 0.02)], count=8)
    skull(f, 0.0, 0.46, 0.0, math.pi, 1.0, jaw=True)
    # the spine: a column of small vertebrae on a wire
    for k in range(10 if f.detail == 0 else 5):
        y = 0.1 + k * (0.34 / (9 if f.detail == 0 else 4))
        obox(f, 'bone', (0.0, y, -0.01), spin_y(0.3 * k), (0.016, 0.0095, 0.014), bevel=0.003)
    tube(f, 'ws_iron_black', [(0.0, 0.1, -0.01), (0.0, 0.3, -0.01), (0.0, 0.46, -0.01)], 0.0015, count=3)
    # the ribs: ten curved bones in pairs, the lowest pair shortest, and the breastbone in front
    for k in range(4 if f.detail == 0 else 3):
        y = 0.38 - 0.055 * k
        r = 0.075 - 0.006 * abs(k - 1.5)
        for s in (-1, 1):
            tube(f, 'bone', [(s * 0.012, y, -0.015), (s * r, y - 0.008, 0.0), (s * r * 0.9, y - 0.02, 0.05), (s * 0.015, y - 0.03, 0.07)], 0.0045, count=4)
    obox(f, 'bone', (0.0, 0.31, 0.07), spin_y(0.0), (0.01, 0.07, 0.004), bevel=0.002)
    if f.detail == 0:
        # a shoulder, an arm hanging with its hand open, wired at the elbow
        tube(f, 'bone', [(0.012, 0.4, -0.01), (0.09, 0.41, -0.01)], 0.007, count=5)
        tube(f, 'bone', [(0.09, 0.41, -0.01), (0.1, 0.3, 0.0), (0.105, 0.2, 0.01)], 0.007, count=5)
        tube(f, 'bone', [(0.105, 0.2, 0.01), (0.11, 0.12, 0.02), (0.11, 0.06, 0.03)], 0.006, count=5)
        for k in range(4):
            bar(f, 'bone', (0.105 + 0.007 * (k - 1.5), 0.06, 0.03), (0.105 + 0.008 * (k - 1.5), 0.01 + 0.004 * (k % 2), 0.04), 0.004, 0.004)
        for y in (0.3, 0.2):
            ring(f, IRON, (0.1, y, 0.005), 0.009, 0.0016, axis=(0.0, 1.0, 0.0), count=8, sides=3)
    # the pelvis, with wires for legs that are not there
    obox(f, 'bone', (0.0, 0.065, 0.0), spin_y(0.0), (0.055, 0.03, 0.035), bevel=0.01)
    for s in (-1, 1):
        ellipsoid(f, 'bone', (s * 0.055, 0.055, 0.0), (0.02, 0.045, 0.03), count=n, rows=5)
        tube(f, 'ws_iron_black', [(s * 0.05, 0.03, 0.0), (s * 0.06, 0.0, 0.01), (s * 0.05, -0.0, 0.02)], 0.0015, count=3, ends=False)


@workshop('ws_dried_bats', (0.4, 0.51, 0.17), 'a bundle of four bats hung by their feet from a split stick on strings of different lengths, their wings wrapped, shrivelled and black', kind='dried', budget=5200, rests='hanging',
          tags=('dried', 'hanging', 'bats'))
def dried_bats(f: Frame) -> None:
    top = 0.9
    f = lowered(f, 0.39)
    if f.detail >= 2:
        massing(f, ('ws_dried', (-0.18, 0.4, -0.1), (0.18, top, 0.1)))
        return
    bar(f, 'oak_mid', (-0.19, 0.74, 0.0), (0.19, 0.74, 0.0), 0.014, 0.014)
    for s in (-1, 1):
        tube(f, 'ws_cord', [(s * 0.17, 0.74, 0.0), (s * 0.12, 0.82, 0.0), (s * 0.02, top, 0.0)], 0.0025, count=4, ends=False)
    for k, (x, z, drop) in enumerate(((-0.15, 0.0, 0.1), (-0.06, 0.05, 0.22), (0.05, -0.04, 0.14), (0.14, 0.03, 0.26))):
        tube(f, 'ws_cord', [(x, 0.74, z), (x, 0.74 - drop * 0.5, z)], 0.0016, count=3, ends=False)
        bat(f, x, 0.74 - drop * 0.5, z, k * 1.1, 1.0)


@workshop('ws_dried_herbs', (0.68, 0.47, 0.12), 'five bunches of herbs tied by their stems and hung to dry from a pole on two cords, with a string of red chillies and a head of garlic', kind='dried', budget=1800,
          rests='hanging', tags=('dried', 'hanging', 'herbs'))
def dried_herbs(f: Frame) -> None:
    top = 0.9
    f = lowered(f, 0.43)
    if f.detail >= 2:
        massing(f, ('ws_herb', (-0.3, 0.44, -0.06), (0.3, top, 0.06)))
        return
    bar(f, 'oak_mid', (-0.34, 0.78, 0.0), (0.34, 0.78, 0.0), 0.016, 0.016)
    for s in (-1, 1):
        bar(f, 'ws_cord', (s * 0.3, 0.78, 0.0), (s * 0.04, top, 0.0), 0.005, 0.005)
    rng = np.random.default_rng(81)
    for k in range(5 if f.detail == 0 else 3):
        x = -0.26 + 0.13 * k * (1.0 if f.detail == 0 else 2.0)
        length = float(rng.uniform(0.2, 0.3))
        bar(f, 'ws_cord', (x, 0.78, 0.0), (x, 0.74, 0.0), 0.006, 0.006)
        for leaf in range(7 if f.detail == 0 else 3):
            a = 2 * math.pi * leaf / 7 + k
            spread = 0.035 + 0.02 * leaf / 7
            dx, dz = math.cos(a) * spread, math.sin(a) * spread
            base = (x, 0.74, 0.0)
            tip = (x + dx, 0.74 - length * float(rng.uniform(0.8, 1.0)), dz)
            side = (-math.sin(a) * 0.016, 0.0, math.cos(a) * 0.016)
            f.quad('ws_herb', (base[0] - side[0], base[1], base[2] - side[2]), (base[0] + side[0], base[1], base[2] + side[2]),
                   (tip[0] + side[0] * 2.0, tip[1], tip[2] + side[2] * 2.0), (tip[0] - side[0] * 2.0, tip[1], tip[2] - side[2] * 2.0))
    if f.detail > 0:
        return
    path = [(0.28, 0.78, 0.0), (0.3, 0.7, 0.01), (0.28, 0.6, 0.0), (0.3, 0.52, 0.01)]
    tube(f, 'ws_cord', path, 0.0022, count=3, ends=False)
    for k, (x, y) in enumerate(((0.3, 0.7), (0.285, 0.62), (0.3, 0.56))):
        ellipsoid(f, 'ws_wax_red', (x + 0.012, y, 0.012 * (k % 2) - 0.004), (0.012, 0.03, 0.012), count=6, rows=4)
    ellipsoid(f, 'linen', (-0.31, 0.6, 0.0), (0.03, 0.03, 0.03), count=8, rows=5)


@workshop('ws_dried_fish', (0.6, 0.6, 0.07), 'a cord of five dried fish hung by their tails, stiff and silver-grey, beside a dried lizard and a string of small bones', kind='dried', budget=2400, rests='hanging',
          tags=('dried', 'hanging', 'fish'))
def dried_fish(f: Frame) -> None:
    top = 0.9
    f = lowered(f, 0.3)
    if f.detail >= 2:
        massing(f, ('ws_dried', (-0.28, 0.34, -0.04), (0.28, top, 0.04)))
        return
    sag = [(x, 0.8 - 0.05 * (1.0 - (x / 0.3) ** 2), 0.0) for x in np.linspace(-0.3, 0.3, 7)]
    tube(f, 'ws_cord', sag, 0.0025, count=3, ends=False)
    for s in (-1, 1):
        tube(f, 'ws_cord', [(s * 0.3, 0.8, 0.0), (s * 0.25, 0.86, 0.0), (s * 0.05, top, 0.0)], 0.0025, count=4, ends=False)
    rng = np.random.default_rng(91)
    for k in range(5 if f.detail == 0 else 3):
        x = -0.24 + 0.12 * k * (1.0 if f.detail == 0 else 2.0)
        y0 = 0.8 - 0.05 * (1.0 - (x / 0.3) ** 2)
        length = float(rng.uniform(0.28, 0.4))
        tube(f, 'ws_cord', [(x, y0, 0.0), (x, y0 - 0.03, 0.0)], 0.0015, count=3, ends=False)
        top_y = y0 - 0.03
        ellipsoid(f, 'ws_scales', (x, top_y - length * 0.5, 0.0), (0.014, length * 0.5, 0.034), count=8 if f.detail == 0 else 5, rows=8 if f.detail == 0 else 4)
        if f.detail == 0:
            ellipsoid(f, 'ws_dried', (x, top_y - length - 0.012, 0.0), (0.004, 0.022, 0.03), count=5, rows=3)
        if f.detail == 0:
            ellipsoid(f, 'ws_eye_amber', (x + 0.012, top_y - length * 0.85, 0.016), (0.004, 0.004, 0.004), count=4, rows=3)
    lizard = [(0.23, 0.78, 0.0), (0.24, 0.66, 0.0), (0.22, 0.58, 0.01), (0.235, 0.5, 0.0), (0.23, 0.44, -0.01)]
    tube(f, 'ws_dried', lizard, [0.009, 0.014, 0.016, 0.01, 0.003], count=6)
    for y, s in ((0.7, 1), (0.62, -1)):
        tube(f, 'ws_dried', [(0.23, y, 0.0), (0.23 + s * 0.04, y - 0.015, 0.02), (0.23 + s * 0.05, y - 0.04, 0.02)], 0.004, count=4)


@workshop('ws_wire_constellation', (0.61, 0.76, 0.07), 'a constellation of wire and beads hung on three threads: glass beads of teal, violet and amber joined by thin brass wires, a crescent moon of frosted glass and a ring of the zodiac', kind='hanging',
          budget=2800, rests='hanging', tags=('hanging', 'glow', 'constellation'))
def wire_constellation(f: Frame) -> None:
    top = 0.9
    f = lowered(f, 0.14)
    if f.detail >= 2:
        massing(f, ('ws_gem_teal', (-0.3, 0.2, -0.03), (0.3, 0.8, 0.03)))
        return
    stars = [(-0.28, 0.42, 'violet', 0.016), (-0.17, 0.62, 'teal', 0.012), (-0.05, 0.5, 'amber', 0.018), (0.07, 0.7, 'teal', 0.012), (0.18, 0.55, 'violet', 0.014), (0.28, 0.66, 'amber', 0.012),
             (0.2, 0.36, 'teal', 0.011), (-0.1, 0.34, 'amber', 0.011)]
    links = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (2, 7))
    for a, b in links[: len(links) if f.detail == 0 else 4]:
        pa, pb = stars[a], stars[b]
        tube(f, 'brass', [(pa[0], pa[1], 0.0), ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, 0.003), (pb[0], pb[1], 0.0)], 0.0017, count=3, ends=False)
    for x, y, colour, r in stars:
        ellipsoid(f, 'ws_glow_' + colour, (x, y, 0.0), (r, r, r), count=8, rows=5)
        if f.detail == 0:
            ellipsoid(f, 'ws_halo_' + colour, (x, y, 0.0), (r * 2.0, r * 2.0, r * 2.0), count=8, rows=5)
    ring(f, 'brass', (0.0, 0.55, 0.0), 0.3, 0.0022, axis=(0.0, 0.0, 1.0), count=28 if f.detail == 0 else 14, sides=3)
    lathe(f, 'ws_halo_teal', (-0.22, 0.2, 0.0), [(0.05, -0.006), (0.05, 0.006)], count=18, axis=(0.0, 0.0, 1.0))
    for x, y in ((-0.28, 0.42), (0.07, 0.7), (0.28, 0.66)):
        tube(f, 'ws_cord', [(x, y, 0.0), (x * 0.5, (y + top) / 2, 0.0), (x * 0.1, top, 0.0)], 0.0016, count=3, ends=False)


@workshop('ws_cages_stack', (0.56, 1.1, 0.42), 'a frame of three shelves of stacked wire cages with rats, toads and a spider in them, a grey cloth thrown half over the top one, a water dish and a dish of grain on the lowest shelf',
          kind='cage', budget=9500, tags=('cage', 'creature', 'stack'))
def cages_stack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-0.28, 0.0, -0.21), (0.28, 1.1, 0.21)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'ws_oak_stained', (sx * 0.26 - 0.02, 0.0, sz * 0.19 - 0.02), (sx * 0.26 + 0.02, 1.1, sz * 0.19 + 0.02), bevel=0.003, grain=1)
    levels = ((0.0, 'rats'), (0.36, 'toads'), (0.72, 'spider'))
    for y, _ in levels:
        box(f, 'ws_oak_stained', (-0.28, y, -0.21), (0.28, y + 0.03, 0.21), bevel=0.004, grain=0)
    box(f, 'ws_oak_stained', (-0.28, 1.08, -0.21), (0.28, 1.1, 0.21), bevel=0.004, grain=0)
    cage_h = 0.25
    for y, kind in levels:
        def build(g: Frame, kind: str = kind) -> None:
            box_cage(g, 0.4, cage_h, 0.28, base=0.02, pitch=0.07, lid=False)
            if kind == 'rats':
                place_organic(g, 'rat', (-0.04, 0.02, 0.0), length=0.2, yaw=1.4)
            elif kind == 'toads':
                toad(g, 0.05, 0.02, 0.02, 0.5)
            else:
                spider(g, 0.0, 0.02, 0.0, 0.3, 0.9)

        f.part(('stack-cage', kind), build, (0.0, y + 0.03, 0.0))
    # a grey cloth thrown over the top cage and hanging down its right side
    roof = 0.72 + 0.03 + 0.02 + cage_h
    path = [(-0.12, roof + 0.012), (0.1, roof + 0.012), (0.2, roof + 0.008), (0.225, roof - 0.04), (0.235, roof - 0.14), (0.24, roof - 0.24)]
    grid = np.array([[(x, y, -0.15 + 0.3 * j / 3) for j, _ in enumerate(range(4))] for x, y in path])
    cloth_over(f, 'wool_grey', grid)


@workshop('ws_owl_stuffed', (0.2, 0.34, 0.18), 'a stuffed barn owl on a small oak plinth, wings folded, head turned over its shoulder, two amber glass eyes that catch the light', kind='creature', budget=1400,
          tags=('creature', 'stuffed', 'glow'))
def owl_stuffed(f: Frame) -> None:
    n = 10 if f.detail == 0 else 6
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-0.09, 0.0, -0.07), (0.09, 0.03, 0.07)), ('ws_feather', (-0.06, 0.03, -0.05), (0.06, 0.34, 0.05)))
        return
    box(f, 'ws_oak_stained', (-0.1, 0.0, -0.08), (0.1, 0.03, 0.08), bevel=0.005, grain=0)
    ellipsoid(f, 'ws_feather', (0.0, 0.16, 0.0), (0.06, 0.13, 0.055), count=n + 2, rows=n)
    ellipsoid(f, 'ws_feather', (0.015, 0.29, 0.01), (0.055, 0.05, 0.05), count=n, rows=n // 2 + 2)
    for s in (-1, 1):
        ellipsoid(f, 'ws_feather', (s * 0.05, 0.15, -0.015), (0.02, 0.11, 0.05), count=8, rows=6)
        ellipsoid(f, 'ws_eye_amber', (0.015 + s * 0.02, 0.298, 0.052), (0.012, 0.012, 0.007), count=7, rows=5)
        if f.detail == 0:
            lathe(f, 'ws_feather', (0.015 + s * 0.038, 0.325, 0.0), [(0.012, 0.0), (0.0, 0.025)], count=5)
            tube(f, 'bone', [(s * 0.025, 0.03, 0.03), (s * 0.025, 0.03, 0.06)], 0.004, count=4)
    lathe(f, 'horn', (0.015, 0.28, 0.058), [(0.008, 0.0), (0.0, 0.025)], count=5, axis=(0.0, -0.3, 1.0))
    if f.detail == 0:
        ellipsoid(f, 'linen', (0.015, 0.285, 0.044), (0.03, 0.03, 0.01), count=8, rows=5)
