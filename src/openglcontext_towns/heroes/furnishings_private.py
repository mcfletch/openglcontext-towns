"""Furniture of the private rooms and the upper floor: settles, chairs, beds, chests, stands."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    band,
    band_ring,
    bar,
    box,
    drape,
    extrude,
    face,
    furnishing,
    massing,
    nail,
    plank,
    relief_panel,
    revolve,
    turned_leg,
)
from openglcontext_towns.heroes.furnishings_vessels import bottle, jar, jug

BODY = 'oak_mid'
TRIM = 'oak_dark'


def finial(f: Frame, x: float, y: float, z: float, scale: float = 1.0, material: str = TRIM) -> None:
    """A turned acorn finial standing on ``(x, y, z)``."""
    s = scale
    profile = [(0.022 * s, 0.0), (0.03 * s, 0.018 * s), (0.021 * s, 0.038 * s), (0.034 * s, 0.058 * s), (0.036 * s, 0.072 * s),
               (0.022 * s, 0.092 * s), (0.0, 0.1 * s)]
    if f.detail > 0:
        profile = [(0.022 * s, 0.0), (0.034 * s, 0.058 * s), (0.0, 0.1 * s)]
    revolve(f, material, (x, y, z), profile, 10 if f.detail == 0 else 6)


def cushion(f: Frame, material: str, x0: float, x1: float, y0: float, z0: float, z1: float, rise: float = 0.085) -> None:
    """A stuffed cushion resting on a seat at ``y0``: a rounded block with a domed top, ``rise`` metres high."""
    zc = (z0 + z1) / 2
    r = rise
    if f.detail > 0:
        section = [(zc, y0), (z1, y0), (z1 - 0.02, y0 + r), (zc, y0 + r), (z0 + 0.02, y0 + r), (z0, y0)]
    else:
        section = [(zc, y0), (z1 - 0.015, y0), (z1, y0 + r * 0.15), (z1 + 0.004, y0 + r * 0.45), (z1 - 0.025, y0 + r * 0.82),
                   (z1 - 0.1, y0 + r * 0.97), (zc, y0 + r), (z0 + 0.1, y0 + r * 0.97), (z0 + 0.025, y0 + r * 0.82), (z0 - 0.004, y0 + r * 0.45),
                   (z0, y0 + r * 0.15), (z0 + 0.015, y0)]
    extrude(f, material, section, (x0, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (x1 - x0, 0, 0), grain=(0.0, 0.0, 1.0))
    if f.detail == 0:
        for k in range(3):
            x = x0 + (x1 - x0) * (k + 0.5) / 3
            box(f, 'brass', (x - 0.011, y0 + r - 0.008, zc - 0.011), (x + 0.011, y0 + r + 0.006, zc + 0.011), bevel=0.003)


def tassels(f: Frame, material: str, xs: tuple[float, float], y: float, zs: tuple[float, float]) -> None:
    """A tassel hanging at each corner of a cushion whose underside is at ``y``."""
    if f.detail > 0:
        return
    for x in xs:
        for z in zs:
            revolve(f, material, (x, y + 0.01, z), [(0.0, 0.0), (0.012, -0.012), (0.014, -0.05), (0.0, -0.07)], 6)


@furnishing('settle', (1.7, 1.4, 0.6), 'a high-backed bench with a carved dragon panel, turned finials, arms darkened by hands and a red velvet cushion')
def settle(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.85, 0.0, -0.3), (0.85, 0.5, 0.3)), (BODY, (-0.85, 0.5, -0.3), (0.85, 1.38, -0.22)),
                (TRIM, (-0.85, 0.5, -0.3), (-0.77, 0.72, 0.3)), (TRIM, (0.77, 0.5, -0.3), (0.85, 0.72, 0.3)))
        return
    # base: end boards, a panelled front, the seat
    for s in (-1, 1):
        x0, x1 = (0.775, 0.85) if s > 0 else (-0.85, -0.775)
        box(f, BODY, (x0, 0.0, -0.3), (x1, 0.5, 0.3), bevel=0.01, grain=1)
        box(f, BODY, (x0, 0.5, -0.3), (x1, 1.3, -0.22), bevel=0.01, grain=1)
        box(f, BODY, (x0 + 0.015, 0.5, -0.22), (x1 - 0.015, 0.72, 0.24), bevel=0.008, grain=1)
        # arm, darkened by hands, and the turned post under its front
        bar(f, TRIM, (s * 0.8125, 0.74, -0.27), (s * 0.8125, 0.74, 0.31), 0.095, 0.045, bevel=0.012)
        turned_leg(f, BODY, s * 0.8125, 0.265, 0.5, 0.72, 0.034)
        finial(f, s * 0.8125, 1.3, -0.26)
        nail(f, (s * 0.8125, 0.755, 0.2), size=0.012)
    box(f, TRIM, (-0.775, 0.0, 0.26), (0.775, 0.06, 0.3), bevel=0.008, grain=0)
    # front: top rail with runes, two stiles, three raised panels
    box(f, BODY, (-0.775, 0.38, 0.26), (0.775, 0.45, 0.3), bevel=0.008, grain=0)
    band(f, -0.74, 0.74, 0.39, 0.44, 0.3005)
    box(f, BODY, (-0.775, 0.06, 0.26), (0.775, 0.12, 0.3), bevel=0.008, grain=0)
    for x in (-0.26, 0.26):
        box(f, BODY, (x - 0.035, 0.12, 0.26), (x + 0.035, 0.38, 0.3), bevel=0.008, grain=1)
    for x0, x1 in ((-0.74, -0.295), (-0.225, 0.225), (0.295, 0.74)):
        box(f, TRIM, (x0, 0.14, 0.275), (x1, 0.36, 0.292), bevel=0.01, grain=1)
    plank(f, BODY, -0.78, 0.78, 0.45, 0.5, -0.24, 0.3, cup=0.005, worn=[(-0.78, -0.4), (-0.15, 0.2), (0.45, 0.78)], worn_material='oak_weathered')
    cushion(f, 'velvet_red', -0.46, 0.46, 0.5 + 0.005, -0.2, 0.27)
    tassels(f, 'brass', (-0.46, 0.46), 0.5, (-0.2, 0.27))
    # back: boards on both sides of the panel, rails, crest
    for side in (-1, 1):
        edges = np.linspace(0.2, 0.775, 4)
        for lo, hi in zip(edges, edges[1:], strict=False):
            box(f, BODY, (min(side * lo, side * hi) + 0.003, 0.12, -0.3), (max(side * lo, side * hi) - 0.003, 1.18, -0.24), bevel=0.007, grain=1)
    box(f, BODY, (-0.2, 0.12, -0.3), (0.2, 1.18, -0.24), bevel=0.004, grain=1)
    relief_panel(f, 'relief_dragon', 0.0, 0.84, -0.225, 0.3, frame_material=TRIM, moulding=0.03, depth=0.005)
    box(f, TRIM, (-0.78, 0.53, -0.3), (0.78, 0.6, -0.2), bevel=0.01, grain=0)
    band(f, -0.74, 0.74, 0.54, 0.59, -0.1995)
    crest = [(0.0, 1.18), (0.775, 1.18), (0.775, 1.27), (0.6, 1.29), (0.38, 1.32), (0.18, 1.36), (0.0, 1.375), (-0.18, 1.36), (-0.38, 1.32),
             (-0.6, 1.29), (-0.775, 1.27), (-0.775, 1.18)]
    extrude(f, BODY, crest, (0.0, 0.0, -0.3), (1, 0, 0), (0, 1, 0), (0, 0, 0.075), grain=(1.0, 0.0, 0.0))
    band(f, -0.5, 0.5, 1.2, 1.265, -0.2245)
    for x in (-0.38, 0.38):
        nail(f, (x, 1.23, -0.226), size=0.014)


@furnishing('armchair', (0.7, 1.1, 0.65), 'a carved armchair with turned front legs, a wolf panel in the back, arms darkened by hands and a blue velvet seat')
def armchair(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.35, 0.0, -0.325), (0.35, 0.46, 0.325)), (BODY, (-0.35, 0.46, -0.325), (0.35, 1.1, -0.25)),
                (TRIM, (-0.35, 0.46, -0.325), (-0.27, 0.72, 0.325)), (TRIM, (0.27, 0.46, -0.325), (0.35, 0.72, 0.325)))
        return
    for s in (-1, 1):
        x = s * 0.3
        turned_leg(f, BODY, x, 0.27, 0.0, 0.46, 0.034)
        bar(f, BODY, (x, 0.0, -0.285), (x, 1.02, -0.3), 0.055, 0.045, bevel=0.008, up=(0.0, 0.0, 1.0))
        finial(f, x, 1.01, -0.3, 0.9)
        turned_leg(f, BODY, x, 0.26, 0.46, 0.72, 0.026)
        bar(f, TRIM, (x, 0.74, -0.3), (x, 0.74, 0.31), 0.07, 0.04, bevel=0.01)
        bar(f, BODY, (x, 0.4, -0.28), (x, 0.4, 0.27), 0.04, 0.07, bevel=0.007)
        box(f, BODY, (x - 0.02, 0.1, -0.28), (x + 0.02, 0.16, 0.27), bevel=0.005, grain=2)
    box(f, BODY, (-0.3, 0.38, 0.25), (0.3, 0.46, 0.29), bevel=0.008, grain=0)
    band(f, -0.26, 0.26, 0.4, 0.45, 0.2905)
    box(f, BODY, (-0.3, 0.38, -0.3), (0.3, 0.46, -0.26), bevel=0.008, grain=0)
    plank(f, BODY, -0.3, 0.3, 0.44, 0.47, -0.27, 0.27, cup=0.002, chamfer=0.006, worn_material='oak_weathered', worn=[(-0.3, 0.3)])
    cushion(f, 'velvet_blue', -0.27, 0.27, 0.47, -0.25, 0.27, 0.075)
    for lo, hi in ((-0.27, -0.14), (0.14, 0.27)):
        box(f, BODY, (lo, 0.6, -0.31), (hi, 1.0, -0.27), bevel=0.006, grain=1)
    box(f, BODY, (-0.14, 0.6, -0.31), (0.14, 1.0, -0.27), bevel=0.004, grain=1)
    relief_panel(f, 'relief_wolf', 0.0, 0.79, -0.265, 0.25, frame_material=TRIM, moulding=0.025, depth=0.004)
    box(f, BODY, (-0.3, 0.52, -0.32), (0.3, 0.6, -0.26), bevel=0.008, grain=0)
    crest = [(0.0, 1.0), (0.3, 1.0), (0.3, 1.03), (0.2, 1.05), (0.09, 1.09), (0.0, 1.1), (-0.09, 1.09), (-0.2, 1.05), (-0.3, 1.03), (-0.3, 1.0)]
    extrude(f, BODY, crest, (0.0, 0.0, -0.32), (1, 0, 0), (0, 1, 0), (0, 0, 0.06), grain=(1.0, 0.0, 0.0))
    revolve(f, 'velvet_blue', (-0.2, 0.53, -0.2), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.4), (0.0, 0.4)], 10 if f.detail == 0 else 6, axis=(1.0, 0.0, 0.0))


@furnishing('round_table', (1.0, 0.74, 1.0), 'a round table with a turned pedestal, three carved feet, a runic apron and a polished top')
def round_table(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('bar_top', (-0.5, 0.69, -0.5), (0.5, 0.74, 0.5)), (BODY, (-0.12, 0.0, -0.12), (0.12, 0.69, 0.12)), (BODY, (-0.4, 0.0, -0.4), (0.4, 0.1, 0.4)))
        return
    n = 28 if f.detail == 0 else 14
    revolve(f, BODY, (0.0, 0.0, 0.0), [(0.0, 0.69), (0.44, 0.69), (0.49, 0.7), (0.5, 0.72), (0.49, 0.735), (0.46, 0.74), (0.0, 0.74)], n,
            materials=[BODY, BODY, BODY, BODY, 'bar_top', 'bar_top'])
    revolve(f, TRIM, (0.0, 0.0, 0.0), [(0.34, 0.62), (0.4, 0.635), (0.4, 0.69)], 20 if f.detail == 0 else 10)
    band_ring(f, (0.0, 0.0, 0.0), 0.4005, 0.645, 0.685, 24)
    pedestal = [(0.1, 0.1), (0.075, 0.14), (0.085, 0.2), (0.05, 0.27), (0.06, 0.34), (0.095, 0.4), (0.11, 0.46), (0.07, 0.52), (0.06, 0.58), (0.09, 0.62), (0.2, 0.64),
                (0.0, 0.64)]
    if f.detail > 0:
        pedestal = [(0.1, 0.1), (0.05, 0.27), (0.11, 0.46), (0.06, 0.58), (0.2, 0.64), (0.0, 0.64)]
    revolve(f, BODY, (0.0, 0.0, 0.0), pedestal, 14 if f.detail == 0 else 8)
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 2
        d = np.array([math.cos(a), 0.0, math.sin(a)])
        pts = [d * 0.06 + (0.0, 0.2, 0.0), d * 0.2 + (0.0, 0.14, 0.0), d * 0.32 + (0.0, 0.07, 0.0), d * 0.4 + (0.0, 0.025, 0.0)]
        for p, q in zip(pts, pts[1:], strict=False):
            bar(f, BODY, p, q, 0.075, 0.06, bevel=0.01)
        revolve(f, TRIM, d * 0.41 + (0.0, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.05, 0.03), (0.035, 0.055), (0.0, 0.06)], 8 if f.detail == 0 else 5)


@furnishing('bed_plain', (1.0, 0.7, 2.0), 'a plank bed with a straw mattress and a grey wool blanket folded at the foot')
def bed_plain(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.5, 0.0, -1.0), (0.5, 0.7, -0.94)), ('oak_dark', (-0.5, 0.0, 0.94), (0.5, 0.45, 1.0)), ('hay', (-0.46, 0.28, -0.94), (0.46, 0.5, 0.94)),
                ('wool_grey', (-0.46, 0.5, 0.4), (0.46, 0.58, 0.9)))
        return
    for z0, z1, top in ((-1.0, -0.94, 0.7), (0.94, 1.0, 0.45)):
        box(f, 'oak_dark', (-0.5, 0.0, z0), (-0.43, top, z1), bevel=0.012, grain=1)
        box(f, 'oak_dark', (0.43, 0.0, z0), (0.5, top, z1), bevel=0.012, grain=1)
        for k, (a, b) in enumerate(zip(np.linspace(-0.43, 0.43, 5), np.linspace(-0.43, 0.43, 5)[1:], strict=False)):
            box(f, 'oak_weathered' if k == 2 else 'oak_dark', (a + 0.003, 0.12, z0 + 0.01), (b - 0.003, top - 0.04, z1 - 0.01), bevel=0.005, grain=1)
        box(f, 'oak_dark', (-0.5, top - 0.06, z0 - 0.005), (0.5, top, z1 + 0.005), bevel=0.012, grain=0)
        nail(f, (-0.46, top - 0.03, z1 + 0.006 if z1 > 0 else z0 - 0.006), size=0.016)
        nail(f, (0.46, top - 0.03, z1 + 0.006 if z1 > 0 else z0 - 0.006), size=0.016)
    for s in (-1, 1):
        box(f, 'oak_dark', (s * 0.46 - 0.03, 0.22, -0.95), (s * 0.46 + 0.03, 0.32, 0.95), bevel=0.01, grain=2)
        box(f, 'oak_dark', (s * 0.46 - 0.04, 0.0, -0.45), (s * 0.46 + 0.04, 0.22, -0.37), bevel=0.01, grain=1)
        box(f, 'oak_dark', (s * 0.46 - 0.04, 0.0, 0.37), (s * 0.46 + 0.04, 0.22, 0.45), bevel=0.01, grain=1)
    for z in np.linspace(-0.8, 0.8, 5):
        box(f, 'oak_weathered', (-0.46, 0.3, z - 0.05), (0.46, 0.33, z + 0.05), bevel=0.004, grain=0)
    box(f, 'hay', (-0.43, 0.33, -0.9), (0.43, 0.5, 0.9), bevel=0.05, grain=2)
    if f.detail == 0:
        for k in range(14):
            turn = 0.9 * k
            sx, sz = 0.4 * math.sin(turn * 1.7), -0.9 + 1.8 * ((k * 5) % 14) / 14
            bar(f, 'hay', (sx, 0.49, sz), (sx + 0.08 * math.cos(turn), 0.52, sz + 0.1 * math.sin(turn)), 0.01, 0.006)
    revolve(f, 'linen', (-0.3, 0.5, -0.78), [(0.0, 0.0), (0.07, 0.0), (0.07, 0.6), (0.0, 0.6)], 10 if f.detail == 0 else 6, axis=(1.0, 0.0, 0.0))
    for k, (z0, z1, inset) in enumerate(((0.2, 0.92, 0.0), (0.24, 0.88, 0.015), (0.28, 0.84, 0.03))):
        box(f, 'wool_grey', (-0.435 + inset, 0.5 + 0.03 * k, z0), (0.435 - inset, 0.53 + 0.03 * k, z1), bevel=0.012, grain=2)
    box(f, 'wool_red', (-0.436, 0.5, 0.55), (0.436, 0.53, 0.6), bevel=0.0, grain=0)
    if f.detail == 0:
        for x in np.linspace(-0.42, 0.42, 12):
            box(f, 'wool_grey', (x - 0.006, 0.5, 0.92), (x + 0.006, 0.52, 0.97), bevel=0.0, grain=2)


@furnishing('bed_fine', (1.5, 2.2, 2.1), 'a four-post bed with turned posts, a griffin panel in the headboard, a velvet canopy, curtains tied back, a linen sheet turned down and pillows')
def bed_fine(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.75, 0.0, -1.05), (0.75, 1.55, -0.95)), (BODY, (-0.75, 0.38, -0.95), (0.75, 0.7, 1.05)), ('velvet_red', (-0.75, 1.9, -1.05), (0.75, 2.2, 1.05)),
                (BODY, (-0.75, 0.0, 0.95), (0.75, 0.85, 1.05)))
        return
    n = 12 if f.detail == 0 else 7
    for sx in (-1, 1):
        for sz in (-1, 1):
            x, z = sx * 0.7, sz * 1.0
            turned_leg(f, BODY, x, z, 0.0, 0.95, 0.055, count=n)
            revolve(f, BODY, (x, 0.95, z), [(0.04, 0.0), (0.04, 1.1), (0.05, 1.13), (0.04, 1.16), (0.04, 1.17)], n)
            finial(f, x, 2.12, z, 0.9, TRIM)
    for sx in (-1, 1):
        bar(f, BODY, (sx * 0.7, 0.44, -1.0), (sx * 0.7, 0.44, 1.0), 0.05, 0.13, bevel=0.01)
        bar(f, TRIM, (sx * 0.7, 2.07, -1.0), (sx * 0.7, 2.07, 1.0), 0.05, 0.06, bevel=0.01)
    for sz in (-1, 1):
        bar(f, BODY, (-0.7, 0.44, sz * 1.0), (0.7, 0.44, sz * 1.0), 0.05, 0.13, bevel=0.01)
        bar(f, TRIM, (-0.7, 2.07, sz * 1.0), (0.7, 2.07, sz * 1.0), 0.05, 0.06, bevel=0.01)
    # headboard
    slats = np.linspace(-0.68, 0.68, 7)
    for lo, hi in zip(slats, slats[1:], strict=False):
        if abs((lo + hi) / 2) < 0.3:
            continue
        box(f, BODY, (lo + 0.003, 0.5, -1.03), (hi - 0.003, 1.5, -0.97), bevel=0.007, grain=1)
    box(f, BODY, (-0.3, 0.5, -1.03), (0.3, 1.5, -0.97), bevel=0.004, grain=1)
    relief_panel(f, 'relief_griffin', 0.0, 1.0, -0.955, 0.5, frame_material=TRIM, moulding=0.04, depth=0.004)
    box(f, TRIM, (-0.7, 1.5, -1.04), (0.7, 1.62, -0.96), bevel=0.012, grain=0)
    band(f, -0.66, 0.66, 1.52, 1.6, -0.9595)
    # footboard
    box(f, BODY, (-0.68, 0.5, 0.97), (0.68, 0.82, 1.03), bevel=0.01, grain=0)
    band(f, -0.62, 0.62, 0.56, 0.74, 1.0305)
    box(f, TRIM, (-0.7, 0.82, 0.96), (0.7, 0.9, 1.04), bevel=0.012, grain=0)
    # mattress, sheet, blanket and pillows
    box(f, 'linen', (-0.68, 0.5, -0.96), (0.68, 0.68, 0.96), bevel=0.05, grain=2)
    box(f, 'linen', (-0.69, 0.68, -0.4), (0.69, 0.7, 0.97), bevel=0.01, grain=2)
    box(f, 'linen', (-0.7, 0.67, -0.52), (0.7, 0.705, -0.34), bevel=0.012, grain=0)
    box(f, 'wool_red', (-0.7, 0.7, 0.35), (0.7, 0.735, 0.98), bevel=0.014, grain=2)
    box(f, 'wool_grey', (-0.7, 0.7, 0.25), (0.7, 0.745, 0.4), bevel=0.014, grain=0)
    cushion(f, 'linen', -0.64, -0.04, 0.68, -0.94, -0.5, 0.12)
    cushion(f, 'linen', 0.04, 0.64, 0.68, -0.94, -0.5, 0.12)
    # canopy
    f.quad('velvet_red', (-0.77, 2.115, -1.03), (0.77, 2.115, -1.03), (0.77, 2.115, 1.03), (-0.77, 2.115, 1.03), uv=[(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (0.0, 4.0)])
    for z, out in ((1.07, 1.0), (-1.07, -1.0)):
        drape(f, 'velvet_red', (0.0, 0.0, z), (1.0, 0.0, 0.0), 2.09, 1.9, lambda y: (-0.76, 0.76), folds=9.0, amplitude=lambda t: 0.012, depth=0.0, columns=36,
              rows=2, outward=(0.0, 0.0, out))
    for x, out in ((0.77, 1.0), (-0.77, -1.0)):
        drape(f, 'velvet_red', (x, 0.0, 0.0), (0.0, 0.0, 1.0), 2.09, 1.9, lambda y: (-1.03, 1.03), folds=11.0, amplitude=lambda t: 0.012, depth=0.0, columns=40,
              rows=2, outward=(out, 0.0, 0.0))
    # curtains tied back to the foot and head posts
    tie = 1.15
    for sx in (-1, 1):
        for sz in (-1, 1):
            def edges(y: float, sz: int = sz) -> tuple[float, float]:
                bulge = min(1.0, abs(y - tie) / 1.0) ** 1.5
                near = 1.0 * sz
                far = near - sz * (0.2 + 0.2 * bulge)
                return (min(near, far), max(near, far))

            drape(f, 'velvet_red', (sx * 0.77, 0.0, 0.0), (0.0, 0.0, 1.0), 2.07, 0.01, edges, folds=3.0, amplitude=lambda t: 0.03 + 0.015 * (1 - t), depth=0.0, columns=14, rows=9,
                  outward=(sx, 0.0, 0.0), phase=1.0 * sx)
            if f.detail == 0:
                z0 = sz * 0.86
                for dz in (-0.012, 0.012):
                    bar(f, 'brass', (sx * 0.76, tie, z0 + dz), (sx * 0.83, tie, z0 + dz), 0.012, 0.012)
                bar(f, 'brass', (sx * 0.76, tie, z0 - 0.012), (sx * 0.76, tie, z0 + 0.012), 0.012, 0.012)
                bar(f, 'brass', (sx * 0.83, tie, z0 - 0.012), (sx * 0.83, tie, z0 + 0.012), 0.012, 0.012)
                revolve(f, 'brass', (sx * 0.83, tie - 0.01, z0), [(0.0, 0.0), (0.012, -0.012), (0.012, -0.06), (0.0, -0.08)], 6)


@furnishing('chest', (1.1, 0.55, 0.55), 'an iron-banded chest with a vaulted lid, a lock plate, end handles and a runic band on the front')
def chest(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.55, 0.0, -0.275), (0.55, 0.32, 0.275)), (BODY, (-0.55, 0.32, -0.26), (0.55, 0.55, 0.26)))
        return
    box(f, TRIM, (-0.55, 0.0, -0.275), (0.55, 0.05, 0.275), bevel=0.01, grain=0)
    box(f, BODY, (-0.53, 0.05, -0.255), (0.53, 0.32, 0.255), bevel=0.01, grain=0)
    lid = [(0.0, 0.32), (0.265, 0.32), (0.265, 0.37), (0.245, 0.44), (0.195, 0.5), (0.1, 0.54), (0.0, 0.55), (-0.1, 0.54), (-0.195, 0.5), (-0.245, 0.44), (-0.265, 0.37),
           (-0.265, 0.32)]
    extrude(f, [BODY, BODY, BODY, 'oak_mid', 'oak_mid', 'oak_mid', 'oak_mid', 'oak_mid', 'oak_mid', BODY, BODY, BODY], lid, (-0.55, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (1.1, 0, 0))
    band(f, -0.34, 0.34, 0.12, 0.27, 0.2565)
    for x in (-0.44, 0.0, 0.44):
        pts = [(0.275, 0.05), (0.275, 0.32), (0.272, 0.37), (0.252, 0.443), (0.2, 0.505), (0.105, 0.547), (0.0, 0.558)]
        if f.detail > 0:
            pts = [(0.275, 0.05), (0.275, 0.32), (0.2, 0.505), (0.0, 0.558)]
        full = pts + [(-z, y) for z, y in pts[-2::-1]]
        for (z0, y0), (z1, y1) in zip(full, full[1:], strict=False):
            bar(f, 'iron', (x, y0, z0), (x, y1, z1), 0.06, 0.014, up=(1.0, 0.0, 0.0))
        for y in (0.1, 0.28):
            nail(f, (x - 0.02, y, 0.282), size=0.014)
            nail(f, (x + 0.02, y, 0.282), size=0.014)
    box(f, 'iron', (-0.045, 0.24, 0.265), (0.045, 0.36, 0.28), bevel=0.004, grain=1)
    box(f, 'brass', (-0.012, 0.27, 0.28), (0.012, 0.31, 0.284), grain=1)
    for s in (-1, 1):
        revolve(f, 'iron', (s * 0.545, 0.22, 0.0), [(0.03, 0.0), (0.042, 0.0), (0.042, 0.012), (0.03, 0.012), (0.03, 0.0)], 10, axis=(float(s), 0.0, 0.0))
        box(f, 'iron', (s * 0.545 - 0.006, 0.24, -0.02), (s * 0.545 + 0.006, 0.26, 0.02), grain=2)


@furnishing('washstand', (0.62, 1.05, 0.42), 'a stand with a pewter basin and ewer, a lower shelf, a towel rail and a carved backboard')
def washstand(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.27, 0.0, -0.2), (0.27, 0.84, 0.2)), (BODY, (-0.27, 0.84, -0.2), (0.27, 1.05, -0.16)), ('pewter', (-0.26, 0.84, -0.12), (0.26, 0.98, 0.14)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            turned_leg(f, BODY, sx * 0.25, sz * 0.17, 0.0, 0.8, 0.028, count=10)
    plank(f, BODY, -0.28, 0.28, 0.8, 0.84, -0.21, 0.21, cup=0.002, chamfer=0.007, worn=[(-0.28, 0.28)], worn_material='oak_dark')
    for z in (-0.17, 0.17):
        box(f, BODY, (-0.25, 0.72, z - 0.012), (0.25, 0.8, z + 0.012), bevel=0.004, grain=0)
    for x in (-0.25, 0.25):
        box(f, BODY, (x - 0.012, 0.72, -0.17), (x + 0.012, 0.8, 0.17), bevel=0.004, grain=2)
    plank(f, BODY, -0.26, 0.26, 0.24, 0.265, -0.19, 0.19, cup=0.0, chamfer=0.005, worn_front=False)
    section = [(0.0, 0.84), (0.28, 0.84), (0.28, 0.99), (0.2, 1.0), (0.12, 1.03), (0.05, 1.05), (0.0, 1.05), (-0.05, 1.05), (-0.12, 1.03), (-0.2, 1.0), (-0.28, 0.99), (-0.28, 0.84)]
    extrude(f, BODY, section, (0.0, 0.0, -0.21), (1, 0, 0), (0, 1, 0), (0, 0, 0.04), grain=(0.0, 1.0, 0.0))
    band(f, -0.24, 0.24, 0.87, 0.93, -0.169)
    n = 16 if f.detail == 0 else 8
    revolve(f, 'pewter', (-0.07, 0.84, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.16, 0.06), (0.18, 0.075), (0.17, 0.078), (0.14, 0.07), (0.09, 0.012), (0.0, 0.01)], n)
    jug(f, 0.19, 0.84, 0.02, 0.0, height=0.26, radius=0.065, material='pewter')
    for z in (-0.13, 0.13):
        bar(f, BODY, (0.28, 0.75, z), (0.36, 0.75, z), 0.02, 0.02) if f.detail == 0 else None
    if f.detail == 0:
        bar(f, BODY, (0.35, 0.75, -0.13), (0.35, 0.75, 0.13), 0.02, 0.02)
        drape(f, 'linen', (0.35, 0.0, 0.0), (0.0, 0.0, 1.0), 0.75, 0.38, lambda y: (-0.1, 0.1), folds=2.0, amplitude=lambda t: 0.012, depth=0.0, columns=8, rows=4,
              outward=(1.0, 0.0, 0.0))
    bowl_n = 12 if f.detail == 0 else 7
    revolve(f, 'clay_pot', (0.0, 0.265, 0.0), [(0.07, 0.0), (0.12, 0.05), (0.13, 0.07), (0.12, 0.07), (0.1, 0.05)], bowl_n)


@furnishing('candle_stand', (0.4, 1.5, 0.4), 'a tall iron candle stand on three scrolled feet with a drip plate and one lit candle')
def candle_stand(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.2, 0.0, -0.2), (0.2, 0.08, 0.2)), ('iron', (-0.03, 0.08, -0.03), (0.03, 1.25, 0.03)), ('candle', (-0.02, 1.26, -0.02), (0.02, 1.46, 0.02)))
        return
    n = 10 if f.detail == 0 else 6
    stem = [(0.04, 0.12), (0.022, 0.16), (0.02, 0.36), (0.034, 0.4), (0.02, 0.45), (0.016, 0.78), (0.03, 0.83), (0.016, 0.88), (0.014, 1.2), (0.03, 1.24), (0.0, 1.24)]
    revolve(f, 'iron', (0.0, 0.0, 0.0), stem, n)
    for k in range(3):
        a = 2 * math.pi * k / 3
        d = np.array([math.cos(a), 0.0, math.sin(a)])
        pts = [d * 0.03 + (0.0, 0.2, 0.0), d * 0.09 + (0.0, 0.1, 0.0), d * 0.16 + (0.0, 0.035, 0.0), d * 0.19 + (0.0, 0.012, 0.0)]
        for p, q in zip(pts, pts[1:], strict=False):
            bar(f, 'iron', p, q, 0.026, 0.026)
        revolve(f, 'iron', d * 0.19 + (0.0, 0.0, 0.0), [(0.0, 0.0), (0.022, 0.0), (0.026, 0.012), (0.0, 0.026)], 6)
    revolve(f, 'iron', (0.0, 1.24, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.1, 0.012), (0.09, 0.016), (0.0, 0.012)], 14 if f.detail == 0 else 8)
    revolve(f, 'iron', (0.0, 1.25, 0.0), [(0.0, 0.0), (0.01, 0.0), (0.01, 0.04), (0.0, 0.04)], 4)
    from openglcontext_towns.heroes.furnishings_vessels import candle
    candle(f, 0.0, 1.254, 0.0, 0.2, 0.02)


@furnishing('shelf_jars', (1.2, 0.9, 0.3), 'a wall shelf of two boards with jars and bottles in amber, green, blue and clay; the origin is at its lower edge')
def shelf_jars(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.6, 0.0, -0.15), (0.6, 0.9, -0.12)), (BODY, (-0.6, 0.42, -0.15), (0.6, 0.46, 0.15)), ('clay_pot', (-0.5, 0.46, -0.1), (0.5, 0.66, 0.1)))
        return
    box(f, BODY, (-0.6, 0.0, -0.15), (0.6, 0.9, -0.125), bevel=0.0, grain=0)
    for x in (-0.6, 0.575):
        box(f, TRIM, (x, 0.0, -0.15), (x + 0.025, 0.9, 0.15), bevel=0.005, grain=1)
    for y in (0.0, 0.42, 0.875):
        box(f, TRIM, (-0.6, y, -0.15), (0.6, y + 0.025, 0.15), bevel=0.006, grain=0)
    glass = ('ale', 'leaf_dark', 'water', 'ale', 'leaf_dark')
    xs = [-0.5, -0.38, -0.25, -0.1, 0.03, 0.17, 0.3, 0.42, 0.52]
    for k, x in enumerate(xs):
        if k % 3 == 0:
            jar(f, x, 0.025, 0.0 + 0.02 * (k % 2), 'clay_pot', radius=0.055, height=0.16 + 0.02 * (k % 2))
        elif k % 3 == 1:
            bottle(f, x, 0.025, -0.02, glass[k % 5], radius=0.042, length=0.3)
        else:
            jar(f, x, 0.025, 0.02, glass[(k + 1) % 5], radius=0.045, height=0.2)
    for k, x in enumerate(xs[:8]):
        if k % 2 == 0:
            bottle(f, x + 0.03, 0.445, 0.0, glass[(k + 2) % 5], radius=0.045, length=0.34)
        else:
            jar(f, x + 0.02, 0.445, 0.03, 'clay_pot' if k % 3 else 'copper', radius=0.05, height=0.13)
    jar(f, 0.55, 0.445, 0.0, 'pewter', radius=0.04, height=0.1, lid='pewter')


@furnishing('bottle_rack', (0.6, 0.9, 0.3), 'a wooden rack with nine bottles lying in three rows, the necks toward +z')
def bottle_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.3, 0.0, -0.15), (-0.26, 0.9, 0.15)), (BODY, (0.26, 0.0, -0.15), (0.3, 0.9, 0.15)), ('ale', (-0.26, 0.1, -0.13), (0.26, 0.76, 0.12)))
        return
    for s in (-1, 1):
        box(f, TRIM, (s * 0.28 - 0.025, 0.0, -0.15), (s * 0.28 + 0.025, 0.9, 0.15), bevel=0.006, grain=1)
    box(f, TRIM, (-0.3, 0.86, -0.15), (0.3, 0.9, 0.15), bevel=0.006, grain=0)
    box(f, TRIM, (-0.3, 0.0, -0.15), (0.3, 0.05, 0.15), bevel=0.006, grain=0)
    glass = ('leaf_dark', 'ale', 'water')
    for row in range(3):
        y = 0.1 + 0.27 * row
        for z in (-0.08, 0.1):
            box(f, BODY, (-0.255, y, z - 0.015), (0.255, y + 0.03, z + 0.015), bevel=0.004, grain=0)
        for k in range(3):
            bottle(f, -0.16 + 0.16 * k, y + 0.03 + 0.04, -0.14, glass[(row + k) % 3], axis=(0.0, 0.0, 1.0), radius=0.04, length=0.28)


@furnishing('rug_woven', (2.0, 0.02, 1.3), 'a red woven rug with a grey border, a lozenge and fringe at both ends')
def rug_woven(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('wool_red', (-1.0, 0.0, -0.65), (1.0, 0.015, 0.65)))
        return
    box(f, 'wool_red', (-0.9, 0.0, -0.65), (0.9, 0.012, 0.65), faces='xXYzZ')
    box(f, 'wool_grey', (-0.85, 0.012, -0.6), (0.85, 0.0135, -0.54), faces='Y')
    box(f, 'wool_grey', (-0.85, 0.012, 0.54), (0.85, 0.0135, 0.6), faces='Y')
    box(f, 'wool_grey', (-0.85, 0.012, -0.54), (-0.79, 0.0135, 0.54), faces='Y')
    box(f, 'wool_grey', (0.79, 0.012, -0.54), (0.85, 0.0135, 0.54), faces='Y')
    face(f, 'wool_grey', [np.array(p) for p in ((-0.5, 0.0135, 0.0), (0.0, 0.0135, 0.34), (0.5, 0.0135, 0.0), (0.0, 0.0135, -0.34))], np.array([0.0, 1.0, 0.0]))
    face(f, 'wool_red', [np.array(p) for p in ((-0.32, 0.014, 0.0), (0.0, 0.014, 0.2), (0.32, 0.014, 0.0), (0.0, 0.014, -0.2))], np.array([0.0, 1.0, 0.0]))
    if f.detail == 0:
        for k in range(22):
            z = -0.62 + 1.24 * k / 21
            for s in (-1, 1):
                box(f, 'linen', (s * 0.9 if s > 0 else -1.0, 0.0, z - 0.012), (1.0 if s > 0 else -0.9, 0.006, z + 0.012), faces='Y')


def hide_piece(f: Frame, outline: list[tuple[float, float]], thickness: float) -> None:
    """A convex piece of a hide rug lying on the floor: a slab at detail 0, its top face alone at detail 1."""
    if f.detail == 0:
        extrude(f, 'leather', outline, (0.0, 0.0, 0.0), (1, 0, 0), (0, 0, 1), (0.0, thickness, 0.0), caps=(False, True))
    else:
        face(f, 'leather', [np.array([x, thickness, z]) for x, z in outline], np.array([0.0, 1.0, 0.0]))


@furnishing('rug_hide', (2.0, 0.03, 1.3), 'a hide rug: a body with four legs, a neck and a flat head, edged with a pale rim')
def rug_hide(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('leather', (-1.0, 0.0, -0.65), (1.0, 0.02, 0.65)))
        return
    n = 18 if f.detail == 0 else 10
    body = [(0.55 * math.cos(2 * math.pi * k / n), 0.4 * math.sin(2 * math.pi * k / n)) for k in range(n)]
    hide_piece(f, body, 0.016)
    parts = [
        [(0.3, -0.3), (0.55, -0.62), (0.88, -0.6), (0.92, -0.45), (0.7, -0.3), (0.5, -0.1)],
        [(0.3, 0.3), (0.55, 0.62), (0.88, 0.6), (0.92, 0.45), (0.7, 0.3), (0.5, 0.1)],
        [(-0.3, -0.3), (-0.55, -0.64), (-0.85, -0.6), (-0.9, -0.46), (-0.7, -0.3), (-0.5, -0.1)],
        [(-0.3, 0.3), (-0.55, 0.64), (-0.85, 0.6), (-0.9, 0.46), (-0.7, 0.3), (-0.5, 0.1)],
        [(0.4, -0.26), (0.7, -0.22), (0.88, -0.16), (1.0, -0.06), (1.0, 0.06), (0.88, 0.16), (0.7, 0.22), (0.4, 0.26)],
        [(-0.45, -0.1), (-0.9, -0.05), (-0.98, 0.0), (-0.9, 0.05), (-0.45, 0.1)],
    ]
    for k, outline in enumerate(parts):
        hide_piece(f, outline, 0.014 + 0.001 * k)
