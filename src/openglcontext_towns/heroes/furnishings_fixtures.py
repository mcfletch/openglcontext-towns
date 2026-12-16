"""Fixtures and hangings: the jobs board, lights, tapestries and curtains."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.artwork_signs import NOTICE_VARIANTS
from openglcontext_towns.heroes.furnishings_base import (
    Pose,
    band,
    bar,
    box,
    chain,
    drape,
    furnishing,
    massing,
    nail,
    pick,
    revolve,
    sheet,
)
from openglcontext_towns.heroes.furnishings_vessels import candle

# --- the jobs board ---------------------------------------------------------------------------


def _paper(f: Frame, material: str, cx: float, cy: float, w: float, h: float, z: float, curl: int, tilt: float) -> None:
    """A sheet pinned flat at depth ``z``, turned ``tilt`` radians, with the corner ``curl`` (0 to 3) bent up off the board."""
    grid = np.zeros((3, 3, 3))
    c, s = math.cos(tilt), math.sin(tilt)
    for i in range(3):
        for j in range(3):
            lx, ly = (i - 1) * w / 2, (j - 1) * h / 2
            grid[i, j] = (cx + lx * c - ly * s, cy + lx * s + ly * c, z)
    if curl >= 0:
        i, j = ((0, 0), (2, 0), (2, 2), (0, 2))[curl]
        toward = (np.array([cx, cy, z]) - grid[i, j]) * 0.12
        grid[i, j] = grid[i, j] + toward + np.array([0.0, 0.0, 0.022])
        grid[1, j] = grid[1, j] + np.array([0.0, 0.0, 0.004])
    sheet(f, material, grid, (0.0, 0.0, 1.0, 1.0), facing=(0.0, 0.0, 1.0))


#: The height of the top of the chandelier's chains above its origin.
CHANDELIER_CHAIN_TOP = 4.7


@furnishing('jobs_board', (1.8, 1.9, 0.15), 'a timber board on two posts with a carved lintel and a small roof, covered in pinned notices, scrolls and a coin purse')
def jobs_board(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.9, 0.0, -0.04), (-0.74, 1.8, 0.04)), ('oak_dark', (0.74, 0.0, -0.04), (0.9, 1.8, 0.04)),
                ('oak_weathered', (-0.74, 0.72, 0.0), (0.74, 1.72, 0.05)), ('oak_dark', (-0.92, 1.74, -0.04), (0.92, 1.92, 0.11)))
        return
    for s in (-1, 1):
        box(f, 'oak_dark', (s * 0.82 - 0.06, 0.0, -0.04), (s * 0.82 + 0.06, 1.8, 0.04), bevel=0.012, grain=1)
        box(f, 'oak_dark', (s * 0.82 - 0.075, 0.0, -0.055), (s * 0.82 + 0.075, 0.1, 0.055), bevel=0.012, grain=1)
        nail(f, (s * 0.82, 0.76, 0.042), size=0.018)
        nail(f, (s * 0.82, 1.66, 0.042), size=0.018)
    edges = np.linspace(-0.76, 0.76, 9)
    for k, (a, b) in enumerate(zip(edges, edges[1:], strict=False)):
        wood = 'oak_weathered' if k % 3 else 'oak_mid'
        box(f, wood, (a + 0.003, 0.74, 0.0), (b - 0.003, 1.7, 0.045), bevel=0.005, grain=1)
    box(f, 'oak_dark', (-0.78, 1.66, 0.0), (0.78, 1.72, 0.055), bevel=0.008, grain=0)
    box(f, 'oak_dark', (-0.78, 0.7, 0.0), (0.78, 0.76, 0.055), bevel=0.008, grain=0)
    box(f, 'oak_dark', (-0.92, 1.74, -0.04), (0.92, 1.88, 0.075), bevel=0.014, grain=0)
    band(f, -0.8, 0.8, 1.76, 1.86, 0.0755)
    roof = Pose.about((1.0, 0.0, 0.0), 0.2, (0.0, 1.89, -0.04))
    roof.box(f, 'oak_weathered', (-0.92, 0.0, 0.0), (0.92, 0.03, 0.15), bevel=0.006, grain=0)
    roof.box(f, 'oak_dark', (-0.94, 0.0, 0.14), (0.94, 0.035, 0.155), bevel=0.005, grain=0)
    # notices, pinned in rows and overlapping
    kinds = tuple(pick(f, 'notice_' + variant, 'parchment') for variant in NOTICE_VARIANTS)
    roll = pick(f, 'ws_parchment', 'parchment')
    layer = 0
    for row, y in enumerate((1.5, 1.22, 0.94)):
        for col in range(5):
            jitter = math.sin(row * 7.3 + col * 3.1)
            x = -0.58 + col * 0.29 + 0.04 * jitter
            w = (0.2, 0.22, 0.19)[(row + col) % 3]
            h = w / 0.72
            kind = kinds[(row * 5 + col) % len(kinds)]  # no two neighbours the same
            z = 0.0475 + 0.0014 * layer
            layer += 1
            _paper(f, kind, x, y + 0.03 * math.cos(col * 2.3), w, h, z, (row + col) % 4 if (row * col) % 2 == 0 else -1, 0.06 * jitter)
            nail(f, (x, y + 0.03 * math.cos(col * 2.3) + h / 2 - 0.025, z + 0.002), size=0.012)
    # twine-tied scrolls hanging from nails
    for x, y in ((-0.66, 0.84), (0.2, 0.8), (0.66, 0.86)):
        nail(f, (x, y + 0.08, 0.05), size=0.016)
        bar(f, 'sack', (x, y + 0.08, 0.05), (x - 0.06, y - 0.01, 0.065), 0.004, 0.004)
        revolve(f, roll, (x - 0.14, y - 0.02, 0.07), [(0.0, 0.0), (0.022, 0.0), (0.022, 0.22), (0.0, 0.22)], 8, axis=(1.0, 0.0, 0.0))
        for t in (0.04, 0.18):
            revolve(f, 'sack', (x - 0.14 + t, y - 0.02, 0.07), [(0.0225, 0.0), (0.0235, 0.0), (0.0235, 0.012), (0.0225, 0.012)], 8, axis=(1.0, 0.0, 0.0))
    # a coin purse on a nail
    nail(f, (0.52, 1.62, 0.055), size=0.016)
    revolve(f, 'leather', (0.52, 1.5, 0.075), [(0.0, 0.0), (0.03, 0.005), (0.048, 0.035), (0.038, 0.08), (0.016, 0.1), (0.022, 0.116), (0.0, 0.12)], 10 if f.detail == 0 else 6)
    bar(f, 'sack', (0.52, 1.62, 0.055), (0.52, 1.615, 0.075), 0.006, 0.006)
    revolve(f, 'brass', (0.545, 1.5, 0.118), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.004), (0.0, 0.004)], 8, axis=(0.0, 0.0, 1.0))


# --- lights -----------------------------------------------------------------------------------


@furnishing('lantern_hanging', (0.22, 1.1, 0.22), 'an iron and horn lantern with a lit candle, on a chain to y = 3.4; the lantern hangs at y = 2.3 to 2.7')
def lantern_hanging(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.11, 2.3, -0.11), (0.11, 2.72, 0.11)), ('iron', (-0.01, 2.72, -0.01), (0.01, 3.4, 0.01)))
        return
    y0, h = 2.3, 0.3
    box(f, 'iron', (-0.1, y0, -0.1), (0.1, y0 + 0.025, 0.1), bevel=0.005, grain=0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'iron', (sx * 0.085 - 0.008, y0 + 0.025, sz * 0.085 - 0.008), (sx * 0.085 + 0.008, y0 + h, sz * 0.085 + 0.008), grain=1)
    top, low = y0 + h - 0.01, y0 + 0.03
    f.quad('lamp', (-0.077, low, 0.085), (0.077, low, 0.085), (0.077, top, 0.085), (-0.077, top, 0.085))
    f.quad('lamp', (0.077, low, -0.085), (-0.077, low, -0.085), (-0.077, top, -0.085), (0.077, top, -0.085))
    f.quad('lamp', (0.085, low, 0.077), (0.085, low, -0.077), (0.085, top, -0.077), (0.085, top, 0.077))
    f.quad('lamp', (-0.085, low, -0.077), (-0.085, low, 0.077), (-0.085, top, 0.077), (-0.085, top, -0.077))
    box(f, 'iron', (-0.11, y0 + h, -0.11), (0.11, y0 + h + 0.015, 0.11), bevel=0.004, grain=0)
    revolve(f, 'iron', (0.0, y0 + h + 0.015, 0.0), [(0.09, 0.0), (0.012, 0.09), (0.0, 0.1)], 4, phase=math.pi / 4)
    candle(f, 0.0, y0 + 0.025, 0.0, 0.09, 0.015, drips=False)
    chain(f, (0.0, y0 + h + 0.1, 0.0), (0.0, 3.38, 0.0), link=0.05)
    revolve(f, 'iron', (0.0, 3.385, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.015), (0.0, 0.015)], 8)


@furnishing('chandelier_wheel', (1.26, 2.45, 1.26), 'a cartwheel iron ring 1.2 m across with ten candles, on three chains to y = 4.7; the ring is at y = 2.3')
def chandelier_wheel(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.63, 2.3, -0.06), (0.63, 2.5, 0.06)), ('iron', (-0.06, 2.3, -0.63), (0.06, 2.5, 0.63)), ('iron', (-0.02, 2.5, -0.02), (0.02, CHANDELIER_CHAIN_TOP, 0.02)))
        return
    y = 2.3
    n = 20 if f.detail == 0 else 12
    revolve(f, 'iron', (0.0, y, 0.0), [(0.57, 0.0), (0.63, 0.0), (0.63, 0.035), (0.57, 0.035), (0.57, 0.0)], n)
    revolve(f, 'iron', (0.0, y, 0.0), [(0.05, 0.0), (0.09, 0.0), (0.09, 0.06), (0.05, 0.065), (0.0, 0.065)], 10 if f.detail == 0 else 6)
    for k in range(8 if f.detail == 0 else 4):
        a = math.pi * k / (4 if f.detail == 0 else 2)
        d = np.array([math.cos(a), 0.0, math.sin(a)])
        bar(f, 'iron', d * 0.07 + (0, y + 0.015, 0), d * 0.58 + (0, y + 0.015, 0), 0.022, 0.02)
        bar(f, 'iron', -d * 0.07 + (0, y + 0.015, 0), -d * 0.58 + (0, y + 0.015, 0), 0.022, 0.02)
    count = 10
    for k in range(count):
        a = 2 * math.pi * (k + 0.5) / count
        x, z = 0.6 * math.cos(a), 0.6 * math.sin(a)
        revolve(f, 'iron', (x, y + 0.035, z), [(0.012, 0.0), (0.02, 0.012), (0.03, 0.032), (0.024, 0.032), (0.016, 0.018), (0.0, 0.018)], 8 if f.detail == 0 else 5)
        candle(f, x, y + 0.045, z, 0.13 - 0.01 * (k % 3), 0.018, drips=k % 2 == 0)
        if f.detail == 0 and k % 3 == 0:
            box(f, 'candle', (x * 1.05 - 0.005, y - 0.04, z * 1.05 - 0.005), (x * 1.05 + 0.005, y + 0.02, z * 1.05 + 0.005), bevel=0.002)
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 2
        chain(f, (0.6 * math.cos(a), y + 0.036, 0.6 * math.sin(a)), (0.0, CHANDELIER_CHAIN_TOP - 0.02, 0.0), link=0.085)
    revolve(f, 'iron', (0.0, CHANDELIER_CHAIN_TOP - 0.02, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.03), (0.0, 0.03)], 8)


@furnishing('sconce', (0.11, 0.27, 0.2), 'a wall bracket with a candle and a drip plate; the origin is at the wall, +z away from it')
def sconce(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.04, 0.0, 0.0), (0.04, 0.2, 0.02)), ('iron', (-0.03, 0.08, 0.0), (0.03, 0.1, 0.16)), ('candle', (-0.02, 0.1, 0.12), (0.02, 0.24, 0.16)))
        return
    box(f, 'iron', (-0.035, 0.0, 0.0), (0.035, 0.2, 0.012), bevel=0.004, grain=1)
    nail(f, (0.0, 0.03, 0.013), size=0.014)
    nail(f, (0.0, 0.17, 0.013), size=0.014)
    bar(f, 'iron', (0.0, 0.08, 0.01), (0.0, 0.08, 0.15), 0.016, 0.016, bevel=0.003)
    bar(f, 'iron', (0.0, 0.17, 0.01), (0.0, 0.085, 0.1), 0.012, 0.012)
    revolve(f, 'iron', (0.0, 0.086, 0.14), [(0.0, 0.0), (0.05, 0.0), (0.055, 0.008), (0.05, 0.012), (0.03, 0.01), (0.0, 0.01)], 12 if f.detail == 0 else 6)
    revolve(f, 'iron', (0.0, 0.096, 0.14), [(0.0, 0.0), (0.008, 0.0), (0.008, 0.03), (0.0, 0.03)], 4)
    candle(f, 0.0, 0.098, 0.14, 0.13, 0.017)
    if f.detail == 0:
        revolve(f, 'candle', (0.012, 0.096, 0.17), [(0.0, 0.0), (0.012, 0.0), (0.008, 0.006), (0.0, 0.006)], 6)


@furnishing('candle_dish', (0.14, 0.1, 0.1), 'a pewter dish with a ring handle, a candle stub and a pool of wax')
def candle_dish(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('pewter', (-0.06, 0.0, -0.06), (0.06, 0.02, 0.06)), ('candle', (-0.02, 0.02, -0.02), (0.02, 0.08, 0.02)))
        return
    n = 14 if f.detail == 0 else 8
    revolve(f, 'pewter', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.035, 0.0), (0.06, 0.012), (0.063, 0.02), (0.056, 0.02), (0.052, 0.014), (0.0, 0.008)], n)
    if f.detail == 0:
        revolve(f, 'pewter', (0.065, 0.012, 0.0), [(0.012, 0.0), (0.02, 0.0), (0.02, 0.005), (0.012, 0.005), (0.012, 0.0)], 10, axis=(0.0, 1.0, 0.0))
        revolve(f, 'candle', (0.0, 0.008, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.026, 0.006), (0.0, 0.007)], 10)
    candle(f, 0.0, 0.008, 0.0, 0.055, 0.017)


# --- tapestries -------------------------------------------------------------------------------


def _rod(f: Frame, y: float, z: float, half: float, ring_x: tuple[float, ...], *, wood: str = 'oak_dark') -> None:
    """A hanging rod along x at ``y``, ``z`` with carved finials and a pair of iron rings on hooks."""
    n = 10 if f.detail == 0 else 6
    revolve(f, wood, (-half, y, z), [(0.0, 0.0), (0.02, 0.0), (0.02, 2 * half), (0.0, 2 * half)], n, axis=(1.0, 0.0, 0.0))
    for s in (-1, 1):
        profile = [(0.02, 0.0), (0.03, 0.01), (0.022, 0.025), (0.038, 0.045), (0.04, 0.06), (0.02, 0.085), (0.0, 0.09)]
        if f.detail > 0:
            profile = [(0.02, 0.0), (0.04, 0.05), (0.0, 0.09)]
        revolve(f, wood, (s * half, y, z), profile, n, axis=(float(s), 0.0, 0.0))
    if f.detail > 0:
        return
    for x in ring_x:
        revolve(f, 'iron', (x - 0.006, y, z), [(0.03, 0.0), (0.043, 0.0), (0.043, 0.012), (0.03, 0.012), (0.03, 0.0)], 12, axis=(1.0, 0.0, 0.0))
        bar(f, 'iron', (x, y + 0.075, 0.0), (x, y + 0.075, z), 0.014, 0.014)
        bar(f, 'iron', (x, y + 0.075, z), (x, y + 0.04, z), 0.014, 0.014)


def _tapestry(f: Frame, art: str) -> None:
    if f.detail >= 2:
        f.quad(art, (-0.7, 0.7, 0.06), (0.7, 0.7, 0.06), (0.7, 2.9, 0.06), (-0.7, 2.9, 0.06), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        massing(f, ('oak_dark', (-0.8, 2.9, 0.03), (0.8, 2.96, 0.07)))
        return
    _rod(f, 2.93, 0.05, 0.8, (-0.5, 0.5))
    cols, rows = (8, 10) if f.detail == 0 else (4, 5)
    grid = np.zeros((cols + 1, rows + 1, 3))
    for j in range(rows + 1):
        t = j / rows
        y = 0.7 + 2.2 * t
        for i in range(cols + 1):
            s = i / cols
            x = -0.7 + 1.4 * s + 0.012 * math.sin(3 * t + 5 * s)
            fold = (0.012 + 0.022 * (1 - t)) * math.sin(2 * math.pi * 2.25 * s + 1.1 + 2.0 * t)
            sag = 0.018 * (1 - t) ** 2 + 0.014 * math.sin(math.pi * s) * (1 - t)
            grid[i, j] = (x, y, 0.062 + fold + sag + (0.02 * max(0.0, 0.12 - t) / 0.12 ** 2 * 0.12 if t < 0.12 else 0.0))
    sheet(f, art, grid, (0.0, 0.0, 1.0, 1.0), facing=(0.0, 0.0, 1.0))


for _subject in ('hunt', 'dragon', 'arms', 'meadow'):
    furnishing('tapestry_' + _subject, (1.7, 2.3, 0.15), 'a rod with carved finials and a pair of rings, and the %s tapestry hung in folds from y = 2.9 to 0.7; the origin is at the wall' % _subject)(
        (lambda art: lambda f: _tapestry(f, art))('tapestry_' + _subject))


# --- curtains ---------------------------------------------------------------------------------


def _curtain_rod(f: Frame, half: float, y: float) -> None:
    """An iron rod over an alcove with wall brackets, finials and rings."""
    n = 8 if f.detail == 0 else 5
    revolve(f, 'iron', (-half, y, 0.07), [(0.0, 0.0), (0.012, 0.0), (0.012, 2 * half), (0.0, 2 * half)], n, axis=(1.0, 0.0, 0.0))
    for s in (-1, 1):
        revolve(f, 'iron', (s * half, y, 0.07), [(0.0, 0.0), (0.02, 0.015), (0.03, 0.035), (0.018, 0.05), (0.0, 0.055)], n, axis=(float(s), 0.0, 0.0))
        if f.detail == 0:
            bar(f, 'iron', (s * (half - 0.05), y, 0.0), (s * (half - 0.05), y, 0.07), 0.02, 0.014, bevel=0.003)
            box(f, 'iron', (s * (half - 0.05) - 0.025, y - 0.04, 0.0), (s * (half - 0.05) + 0.025, y + 0.04, 0.008), bevel=0.003)


def _rings(f: Frame, xs: list[float], y: float) -> None:
    if f.detail > 0:
        return
    for x in xs:
        revolve(f, 'iron', (x - 0.005, y, 0.07), [(0.017, 0.0), (0.026, 0.0), (0.026, 0.01), (0.017, 0.01), (0.017, 0.0)], 8, axis=(1.0, 0.0, 0.0))


def _curtain_drawn(f: Frame, material: str) -> None:
    if f.detail >= 2:
        massing(f, (material, (-1.0, 0.0, 0.03), (1.0, 2.52, 0.1)))
        return
    rod_y = 2.55
    _curtain_rod(f, 1.08, rod_y)
    _rings(f, [-0.95 + 1.9 * k / 10 for k in range(11)], rod_y)
    drape(f, material, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2.52, 0.01, lambda y: (-1.0, 1.0), folds=7.0, amplitude=lambda t: 0.022 + 0.028 * (1 - t),
          depth=0.075, columns=70, rows=8, phase=0.3)


def _curtain_open(f: Frame, material: str) -> None:
    if f.detail >= 2:
        for s in (-1, 1):
            massing(f, (material, (s * 0.8 if s > 0 else -1.36, 0.0, 0.02), (1.36 if s > 0 else -0.8, 2.52, 0.13)))
        return
    rod_y = 2.55
    _curtain_rod(f, 1.4, rod_y)
    tie_y = 1.05
    outer = 1.36
    for s in (-1, 1):
        _rings(f, [s * (0.86 + 0.095 * k) for k in range(6)], rod_y)

        # full width at the rod and the floor, drawn in to a third of it against the outer side where the tie holds it
        def edges(y: float, s: int = s) -> tuple[float, float]:
            spread = min(1.0, abs(y - tie_y) / (1.2 if y > tie_y else 0.8)) ** 0.7
            inner = outer - (0.2 + 0.34 * spread)
            return (inner, outer) if s > 0 else (-outer, -inner)

        drape(f, material, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 2.52, 0.01, edges, folds=3.5, amplitude=lambda t: 0.03 + 0.012 * (1 - t), depth=0.075,
              columns=36, rows=16, phase=0.8 * s)
        if f.detail == 0:
            # the tie: a gold band round the gathered cloth, a hook in the wall behind it and a tassel
            lo, hi = sorted((s * (outer - 0.215), s * (outer + 0.012)))
            box(f, 'brass', (lo, tie_y - 0.03, 0.025), (hi, tie_y + 0.03, 0.13), bevel=0.012)
            bar(f, 'brass', (s * outer, tie_y, 0.0), (s * outer, tie_y, 0.03), 0.02, 0.02)
            revolve(f, 'brass', (s * (outer - 0.18), tie_y - 0.03, 0.14), [(0.0, 0.0), (0.012, -0.02), (0.026, -0.11), (0.0, -0.125)], 8)


for _colour, _material in (('', 'velvet_red'), ('_green', 'velvet_green'), ('_blue', 'velvet_blue')):
    if _colour != '_blue':
        furnishing('curtain_drawn' + _colour, (2.28, 2.6, 0.15), 'a heavy %s velvet curtain across a 1.9 m alcove opening, in deep folds on an iron rod' % _material)(
            (lambda m: lambda f: _curtain_drawn(f, m))(_material))
    furnishing('curtain_open' + _colour, (2.9, 2.6, 0.17), 'a pair of %s velvet curtains pulled to the sides of an alcove opening and held by tie-backs' % _material)(
        (lambda m: lambda f: _curtain_open(f, m))(_material))


@furnishing('wall_pegs', (1.2, 0.9, 0.14), 'a rail of five pegs with a red cloak and a leather hat; the origin is at the wall, at the foot of the cloak')
def wall_pegs(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.6, 0.8, 0.0), (0.6, 0.9, 0.04)), ('wool_red', (-0.4, 0.0, 0.03), (-0.1, 0.8, 0.1)))
        return
    box(f, 'oak_dark', (-0.6, 0.8, 0.0), (0.6, 0.9, 0.035), bevel=0.01, grain=0)
    for k in range(5):
        x = -0.48 + 0.24 * k
        revolve(f, 'oak_mid', (x, 0.85, 0.035), [(0.016, 0.0), (0.014, 0.08), (0.022, 0.1), (0.0, 0.11)], 6 if f.detail == 0 else 4, axis=(0.0, 0.0, 1.0))
        nail(f, (x, 0.85, 0.037), size=0.012)
    drape(f, 'wool_red', (-0.4, 0.0, 0.0), (1.0, 0.0, 0.0), 0.82, 0.0, lambda y: (-0.2 + 0.1 * (1 - y), 0.2 - 0.1 * (1 - y)), folds=3.0, amplitude=lambda t: 0.025 * (1 - t) + 0.01,
          depth=0.1, columns=12, rows=8, tile=0.5)
    revolve(f, 'leather', (0.24, 0.76, 0.045), [(0.1, 0.0), (0.12, 0.0), (0.12, 0.008), (0.06, 0.04), (0.0, 0.1)], 10 if f.detail == 0 else 6, axis=(0.0, 0.0, 1.0))
