"""The bakery's props: bread oven and peel, kneading trough, flour bins and sacks, long counter, loaf shelves, bread racks, dough boards, a work table and the wood stack."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    bar,
    box,
    furnishing,
    massing,
    nail,
    obox,
    plank,
    turned_leg,
)
from openglcontext_towns.heroes.trades import bakery_oven
from openglcontext_towns.heroes.trades.containers import sack
from openglcontext_towns.heroes.trades.shapes import blob, lathe, parametric, ring, spindle, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'SHELVES']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = (
    *bakery_oven.PIECES, 'bakery_trough', 'bakery_flour_bins', 'bakery_flour_sacks', 'bakery_counter', 'bakery_shelves', 'bakery_rack', 'bakery_boards',
    'bakery_table',
)

#: Shelf surfaces of the props that carry goods: prop name to ``(y, x0, z0, x1, z1)`` of each shelf's top in the prop's frame, from the lowest shelf up.
#: ``scatter_goods(..., arrangement='rows')`` fills each rectangle (``x`` along the shelf, ``z`` toward the front).
SHELVES: dict[str, list[tuple[float, float, float, float, float]]] = {
    'bakery_shelves': [(y, -0.8, -0.2, 0.8, 0.175) for y in (0.4, 0.8, 1.2, 1.6)],
    'bakery_rack': [(y, -0.4, -0.2, 0.4, 0.2) for y in (0.38, 0.72, 1.06, 1.4)],
}

#: The height of the counter's top.
COUNTER_TOP = 0.95


def _dust(f: Frame, x: float, z: float, y: float, width: float, depth: float, turn: float = 0.0) -> None:
    """A smear of flour lying on a surface at height ``y``: a flat lozenge ``width`` by ``depth`` turned by ``turn``."""
    if f.detail > 0:
        return
    blob(f, 'dust', (x, y, z), (width / 2, 0.0015, depth / 2), columns=14, rows=2, base=y, turn=turn, stream=Stream('dust', x, z), lump=0.12)


@furnishing('bakery_trough', (1.52, 0.97, 0.7), 'a kneading trough of oak boards, wider at the top, on two trestles, with dough rising in it and a linen cloth over the right half; '
            'the rim is at 0.9 m')
def bakery_trough(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.72, 0.68, -0.29), (0.72, 0.9, 0.29)), ('oak_dark', (-0.55, 0.0, -0.25), (-0.45, 0.68, 0.25)),
                ('oak_dark', (0.45, 0.0, -0.25), (0.55, 0.68, 0.25)))
        return
    bevel = 0.004
    for x in (-0.5, 0.5):
        box(f, 'oak_dark', (x - 0.05, 0.6, -0.27), (x + 0.05, 0.68, 0.27), bevel=0.008, grain=2)
        box(f, 'oak_dark', (x - 0.05, 0.0, -0.3), (x + 0.05, 0.07, 0.3), bevel=0.01, grain=2)
        for side in (-1, 1):
            bar(f, 'oak_dark', (x, 0.04, side * 0.285), (x, 0.62, side * 0.19), 0.075, 0.06, bevel=0.008, up=(1.0, 0.0, 0.0))
        nail(f, (x + 0.052, 0.5, 0.0), size=0.016)
    box(f, 'oak_dark', (-0.58, 0.24, -0.04), (0.58, 0.3, 0.04), bevel=0.008, grain=0)
    # the body: a bottom board, two sloping sides and two sloping ends
    rise, run = 0.2, 0.11
    slope = math.hypot(rise, run)
    for side in (-1, 1):
        up = np.array([0.0, rise / slope, side * run / slope])
        bar(f, 'oak_mid', (-0.7, 0.8, side * (0.17 + run / 2)), (0.7, 0.8, side * (0.17 + run / 2)), 0.036, slope + 0.02, bevel=bevel, up=tuple(up))
        bar(f, 'oak_dark', (-0.7, 0.9 + 0.012, side * 0.285), (0.7, 0.9 + 0.012, side * 0.285), 0.05, 0.03, bevel=0.006)
    for side in (-1, 1):
        up = np.array([side * 0.07 / 0.21, 0.2 / 0.21, 0.0])
        bar(f, 'oak_mid', (side * (0.67 + 0.035), 0.8, -0.2), (side * (0.67 + 0.035), 0.8, 0.2), 0.036, 0.22, bevel=bevel, up=tuple(up))
    box(f, 'oak_dark', (-0.68, 0.68, -0.185), (0.68, 0.715, 0.185), bevel=bevel, grain=0)
    if f.detail == 0:
        for x in (-0.45, 0.0, 0.45):
            for side in (-1, 1):
                bar(f, 'iron_forged', (x, 0.71, side * 0.19), (x, 0.9, side * 0.285), 0.03, 0.006, bevel=0.002, up=(0.0, 0.0, 1.0))
    stream = Stream('trough')
    spindle(f, 'dough', (-0.12, 0.0, 0.0), (0.58, 0.14, 0.19), power=0.4, columns=14 if f.detail == 0 else 8, rows=8 if f.detail == 0 else 5, base=0.715,
            flat=0.35, stream=stream, lump=0.05)
    _cloth_over_trough(f)
    if f.detail == 0:
        nail(f, (0.2, 0.9, 0.29), size=0.014)


def _cloth_over_trough(f: Frame) -> None:
    """A linen cloth over the right half of the trough: it rises over the dough and hangs over both long rims."""
    profile = [(-0.35, 0.76), (-0.31, 0.84), (-0.285, 0.915), (-0.15, 0.95), (0.0, 0.965), (0.15, 0.95), (0.285, 0.915), (0.31, 0.84), (0.35, 0.76)]
    columns, rows = (14, 8) if f.detail == 0 else (6, 4)
    last = len(profile) - 1

    def shape(u: float, v: float) -> np.ndarray:
        x = 0.05 + 0.65 * u
        position = v * last
        k = min(int(position), last - 1)
        t = position - k
        z = profile[k][0] * (1 - t) + profile[k + 1][0] * t
        y = profile[k][1] * (1 - t) + profile[k + 1][1] * t
        fall = abs(v - 0.5) * 2.0
        y -= 0.025 * fall * (0.5 + 0.5 * math.sin(9.0 * x)) + 0.03 * max(0.0, 0.15 - u) * 6.0 * fall
        return np.array([x, y, z])

    parametric(f, 'cloth_fine_linen', shape, columns, rows, closed=False, want=lambda c, n: np.array([0.0, 1.0, 0.7 * np.sign(c[2])]))


def _lid_hinge(a: float) -> np.ndarray:
    """The direction a lid hinged along the back top edge points once turned ``a`` radians up from lying forward."""
    return np.array([0.0, math.sin(a), math.cos(a)])


@furnishing('bakery_flour_bins', (1.3, 1.4, 0.62), 'two lidded flour bins of oak with iron straps, one closed and one open with its lid propped back and a wooden scoop in the flour; '
            'the back stands against a wall')
def bakery_flour_bins(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.65, 0.1, -0.29), (-0.02, 0.8, 0.29)), ('oak_dark', (0.02, 0.1, -0.29), (0.65, 0.8, 0.29)),
                ('oak_dark', (0.02, 0.8, -0.31), (0.65, 1.08, -0.26)))
        return
    bevel = 0.005
    for cx, closed in ((-0.335, True), (0.335, False)):
        x0, x1 = cx - 0.3, cx + 0.3
        for fx in (x0 + 0.03, x1 - 0.03):
            for fz in (-0.24, 0.24):
                box(f, 'oak_dark', (fx - 0.03, 0.0, fz - 0.03), (fx + 0.03, 0.14, fz + 0.03), bevel=0.004, grain=1)
        box(f, 'oak_weathered', (x0, 0.12, -0.28), (x1, 0.15, 0.28), bevel=bevel, grain=0)
        # the walls: boards edge to edge, with corner posts
        for k in range(4):
            y0 = 0.15 + k * 0.16
            box(f, 'oak_mid' if k % 2 else 'oak_dark', (x0 + 0.04, y0, 0.25), (x1 - 0.04, y0 + 0.155, 0.28), bevel=bevel, grain=0)
            box(f, 'oak_dark', (x0 + 0.04, y0, -0.28), (x1 - 0.04, y0 + 0.155, -0.25), bevel=bevel, grain=0)
            box(f, 'oak_mid', (x0, y0, -0.25), (x0 + 0.03, y0 + 0.155, 0.25), bevel=bevel, grain=2)
            box(f, 'oak_mid', (x1 - 0.03, y0, -0.25), (x1, y0 + 0.155, 0.25), bevel=bevel, grain=2)
        for px in (x0, x1 - 0.04):
            for pz in (-0.28, 0.24):
                box(f, 'oak_dark', (px, 0.15, pz), (px + 0.04, 0.8, pz + 0.04), bevel=bevel, grain=1)
        for y in (0.3, 0.62):
            box(f, 'iron_forged', (x0 - 0.003, y, 0.279), (x1 + 0.003, y + 0.035, 0.287), bevel=0.002, grain=0)
        if closed:
            box(f, 'oak_mid', (x0 - 0.01, 0.8, -0.29), (x1 + 0.01, 0.835, 0.3), bevel=0.006, grain=0)
            box(f, 'oak_dark', (x0 - 0.01, 0.835, -0.29), (x1 + 0.01, 0.855, -0.2), bevel=0.004, grain=0)
            box(f, 'iron_forged', (cx - 0.02, 0.8, 0.298), (cx + 0.02, 0.835, 0.306), bevel=0.002, grain=1)
        else:
            box(f, 'dust', (x0 + 0.03, 0.71, -0.25), (x1 - 0.03, 0.74, 0.25), grain=0)
            _flour_surface(f, cx)
            up = _lid_hinge(math.radians(88))
            hinge = np.array([cx, 0.8, -0.3])
            axes = np.stack([np.array([1.0, 0.0, 0.0]), up, np.cross(np.array([1.0, 0.0, 0.0]), up)])
            obox(f, 'oak_mid', hinge + up * 0.3 + axes[2] * 0.018, axes, (0.31, 0.3, 0.018), bevel=0.006, grain=1)
            for dx in (-0.2, 0.2):
                obox(f, 'oak_dark', hinge + up * 0.25 + axes[2] * 0.052 + np.array([dx, 0.0, 0.0]), axes, (0.03, 0.22, 0.017), bevel=0.004, grain=1)
            _scoop(f, cx)
        for dx in (-0.2, 0.2):
            box(f, 'iron_forged', (cx + dx - 0.03, 0.78, -0.31), (cx + dx + 0.03, 0.835, -0.292), bevel=0.002, grain=1)


def _flour_surface(f: Frame, cx: float) -> None:
    """The heaped surface of the flour in the open bin: a low mound on its top."""
    columns, rows = (12, 4) if f.detail == 0 else (7, 3)
    blob(f, 'dust', (cx, 0.0, 0.0), (0.26, 0.05, 0.22), columns=columns, rows=rows, base=0.725, flat=0.3, stream=Stream('bin_flour'), lump=0.1)


def _scoop(f: Frame, cx: float) -> None:
    """A wooden scoop standing in the flour of the open bin, its handle leaning on the rim."""
    lathe(f, 'oak_mid', (cx + 0.06, 0.74, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.055, 0.025), (0.048, 0.055), (0.04, 0.055), (0.045, 0.026), (0.0, 0.01)],
          10 if f.detail == 0 else 6, crease=60.0)
    if f.detail == 0:
        bar(f, 'oak_mid', (cx + 0.1, 0.78, 0.04), (cx + 0.2, 0.88, 0.3), 0.025, 0.025, bevel=0.004)


@furnishing('bakery_flour_sacks', (1.03, 0.72, 0.9), 'four burlap flour sacks standing on a board pallet, two tied at the neck and two open with the mouth rolled down and flour heaped in them, '
            'and flour spilled on the boards')
def bakery_flour_sacks(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.5, 0.0, -0.45), (0.5, 0.1, 0.45)), ('sack', (-0.46, 0.1, -0.4), (0.46, 0.7, 0.4)))
        return
    for x in (-0.45, 0.0, 0.45):
        box(f, 'oak_weathered', (x - 0.04, 0.0, -0.45), (x + 0.04, 0.08, 0.45), bevel=0.004, grain=2)
    for k in range(6):
        box(f, 'oak_dark' if k % 2 else 'oak_weathered', (-0.5, 0.08, -0.45 + k * 0.15), (0.5, 0.1, -0.45 + k * 0.15 + 0.135), bevel=0.003, grain=0)
    stream = Stream('flour_sacks')
    plan = [(-0.27, -0.24, 0.5, 0.62, True), (0.27, -0.24, 0.5, 0.58, True), (-0.27, 0.22, 0.5, 0.46, False), (0.27, 0.22, 0.52, 0.44, False)]
    for x, z, width, height, tied in plan:
        base = (x, 0.1, z)
        turn = stream.uniform(-0.6, 0.6)
        sack(f, base, width, height, stream.child(x, z), material='burlap_fine', tied=tied, contents=None if tied else 'dust', turn=turn)
        if not tied and f.detail < 2:
            mouth = width * 0.43
            cuff = [np.array([x + mouth * math.cos(2 * math.pi * k / 10) * math.cos(turn) + mouth * 0.62 * math.sin(2 * math.pi * k / 10) * math.sin(turn), 0.1 + height - 0.01,
                              z - mouth * math.cos(2 * math.pi * k / 10) * math.sin(turn) + mouth * 0.62 * math.sin(2 * math.pi * k / 10) * math.cos(turn)]) for k in range(10)]
            tube(f, 'burlap_fine', cuff, 0.016, 6 if f.detail == 0 else 4, closed=True)
    _dust(f, 0.38, 0.38, 0.1, 0.22, 0.12, 0.4)
    _dust(f, -0.38, -0.05, 0.1, 0.16, 0.2, 1.1)


@furnishing('bakery_counter', (2.6, 0.95, 0.74), 'a long shop counter of oak: a worn plank top flat at 0.95 m overhanging a panelled front, a bank of three drawers with brass pulls at the right '
            'and an open shelf behind; the customer side is +z')
def bakery_counter(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-1.3, 0.9, -0.37), (1.3, COUNTER_TOP, 0.37)), ('oak_dark', (-1.25, 0.0, -0.3), (1.25, 0.9, 0.3)))
        return
    plank(f, 'oak_mid', -1.3, 1.3, 0.9, COUNTER_TOP, -0.37, 0.0, cup=0.0, chamfer=0.012, worn=[(-1.0, -0.4), (0.2, 0.9)], worn_front=False, worn_back=True,
          notches=[(-0.3, 0.05, 0.012)], patch=(0.9, 1.3, 'oak_weathered'))
    plank(f, 'oak_mid', -1.3, 1.3, 0.9, COUNTER_TOP, 0.0, 0.37, cup=0.0, chamfer=0.012, worn=[(-1.1, -0.5), (-0.1, 0.8), (1.0, 1.25)], notches=[(0.4, 0.04, 0.012), (-0.7, 0.05, 0.015)])
    # carcase: posts, rails, panels
    xs = [-1.22, -0.62, 0.0, 0.42, 1.22]
    for x in xs:
        box(f, 'oak_dark', (x - 0.04, 0.0, 0.22), (x + 0.04, 0.9, 0.3), bevel=0.006, grain=1)
    box(f, 'oak_dark', (-1.26, 0.82, 0.22), (1.26, 0.9, 0.3), bevel=0.006, grain=0)
    box(f, 'oak_dark', (-1.26, 0.0, 0.22), (1.26, 0.12, 0.31), bevel=0.006, grain=0)
    for a, b in zip(xs[:3], xs[1:4], strict=False):
        box(f, 'oak_mid', (a + 0.04, 0.12, 0.25), (b - 0.04, 0.82, 0.275), bevel=0.004, grain=1)
        box(f, 'oak_dark', (a + 0.09, 0.2, 0.275), (b - 0.09, 0.74, 0.295), bevel=0.008, grain=1)
    # the drawer bank
    for k in range(3):
        y0 = 0.14 + k * 0.226
        box(f, 'oak_mid', (0.46, y0, 0.24), (1.18, y0 + 0.21, 0.3), bevel=0.004, grain=0)
        box(f, 'oak_dark', (0.5, y0 + 0.03, 0.3), (1.14, y0 + 0.18, 0.314), bevel=0.004, grain=0)
        lathe(f, 'brass', (0.82, y0 + 0.105, 0.314), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.004), (0.0065, 0.008), (0.0065, 0.022), (0.016, 0.03), (0.0, 0.032)], 8 if f.detail == 0 else 5)
    # the back: boards and a shelf for the baker
    for x in (-1.22, -0.4, 0.4, 1.22):
        box(f, 'oak_dark', (x - 0.04, 0.0, -0.3), (x + 0.04, 0.9, -0.22), bevel=0.006, grain=1)
    box(f, 'oak_weathered', (-1.26, 0.3, -0.3), (1.26, 0.34, 0.25), bevel=0.004, grain=0)
    for k in range(2):
        a = -1.18 + k * 1.6
        box(f, 'oak_mid', (a, 0.4, -0.3), (a + 0.78, 0.82, -0.27), bevel=0.004, grain=1)
        box(f, 'oak_mid', (a, 0.36, -0.3), (a + 0.78, 0.4, -0.22), bevel=0.004, grain=0)
    for x in (-1.22, 1.22):
        box(f, 'oak_weathered', (x - 0.05, 0.0, -0.31), (x + 0.05, 0.1, 0.31), bevel=0.006, grain=1)


@furnishing('bakery_shelves', (1.8, 2.05, 0.44), 'wall shelving of oak for the loaves: two side boards, four shelf boards at 0.4, 0.8, 1.2 and 1.6 m each with a low lip along the front, '
            'iron brackets and a top rail; the shelf tops are listed in bakery.SHELVES and are empty; the back stands against a wall')
def bakery_shelves(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.85, 0.0, -0.21), (-0.8, 2.05, 0.21)), ('oak_dark', (0.8, 0.0, -0.21), (0.85, 2.05, 0.21)),
                *[('oak_mid', (-0.8, y - 0.025, -0.2), (0.8, y, 0.195)) for y in (0.4, 0.8, 1.2, 1.6)])
        return
    bevel = 0.004
    for side in (-1, 1):
        x0, x1 = sorted((side * 0.8, side * 0.85))
        box(f, 'oak_dark', (x0, 0.0, -0.21), (x1, 2.05, 0.21), bevel=0.006, grain=1)
        box(f, 'oak_dark', (x0 - 0.01 * side, 0.0, 0.17), (x1 + 0.01 * side, 0.08, 0.21), bevel=0.004, grain=1)
    for y in (0.4, 0.8, 1.2, 1.6):
        box(f, 'oak_mid', (-0.8, y - 0.025, -0.2), (0.8, y, 0.175), bevel=bevel, grain=0)
        box(f, 'oak_dark', (-0.8, y - 0.025, 0.175), (0.8, y + 0.03, 0.195), bevel=bevel, grain=0)
        if f.detail == 0:
            for x in (-0.7, 0.0, 0.7):
                bar(f, 'iron_forged', (x, y - 0.025, 0.12), (x, y - 0.12, -0.17), 0.025, 0.008, bevel=0.002, up=(1.0, 0.0, 0.0))
                bar(f, 'iron_forged', (x, y - 0.12, -0.19), (x, y - 0.025, -0.19), 0.025, 0.008, bevel=0.002, up=(0.0, 0.0, 1.0))
    box(f, 'oak_dark', (-0.9, 1.96, -0.22), (0.9, 2.05, 0.22), bevel=0.008, grain=0)
    box(f, 'oak_dark', (-0.85, 1.9, -0.2), (0.85, 1.96, 0.2), bevel=0.004, grain=0)
    for x in (-0.8, 0.8):
        box(f, 'oak_weathered', (x - 0.04, 1.9, -0.21), (x + 0.04, 1.96, -0.17), grain=1)
    for k in range(4):
        box(f, 'oak_weathered', (-0.8 + k * 0.4, 0.0, -0.215), (-0.8 + (k + 1) * 0.4 - 0.004, 0.08, -0.205), grain=1)


@furnishing('bakery_rack', (0.94, 1.55, 0.52), 'a freestanding wooden cooling rack on four small wheels: four slatted shelves at 0.38, 0.72, 1.06 and 1.4 m between square posts with a cross brace; '
            'the shelf tops are listed in bakery.SHELVES')
def bakery_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.46, 0.08, -0.24), (-0.4, 1.5, -0.18)), ('oak_mid', (0.4, 0.08, -0.24), (0.46, 1.5, -0.18)), ('oak_mid', (-0.46, 0.08, 0.18), (-0.4, 1.5, 0.24)),
                ('oak_mid', (0.4, 0.08, 0.18), (0.46, 1.5, 0.24)), ('oak_dark', (-0.46, 1.4, -0.24), (0.46, 1.5, 0.24)))
        return
    bevel = 0.004
    px = (-0.43, 0.43)
    pz = (-0.21, 0.21)
    for x in px:
        for z in pz:
            box(f, 'oak_mid', (x - 0.03, 0.1, z - 0.03), (x + 0.03, 1.52, z + 0.03), bevel=bevel, grain=1)
            ring(f, 'iron_forged', (x, 0.05, z), 0.035, 0.013, axis='x', sides=5, segments=9)
            box(f, 'iron_forged', (x - 0.02, 0.06, z - 0.02), (x + 0.02, 0.1, z + 0.02), grain=1)
    for y in (0.38, 0.72, 1.06, 1.4):
        for z in pz:
            box(f, 'oak_dark', (-0.46, y - 0.065, z - 0.03), (0.46, y - 0.015, z + 0.03), bevel=bevel, grain=0)
        for x in px:
            box(f, 'oak_dark', (x - 0.03, y - 0.065, -0.21), (x + 0.03, y - 0.015, 0.21), bevel=bevel, grain=2)
        count = 11 if f.detail == 0 else 6
        for k in range(count):
            x = -0.385 + 0.77 * k / (count - 1)
            box(f, 'oak_weathered', (x - 0.0185, y - 0.015, -0.19), (x + 0.0185, y, 0.19), bevel=0.0015 if f.detail == 0 else 0.0, grain=2)
    box(f, 'oak_dark', (-0.47, 1.52, -0.25), (0.47, 1.55, 0.25), bevel=0.006, grain=0)
    if f.detail == 0:
        bar(f, 'oak_dark', (-0.43, 0.12, -0.245), (0.43, 1.35, -0.245), 0.03, 0.024, bevel=0.003, up=(0.0, 0.0, 1.0))


@furnishing('bakery_boards', (1.82, 1.19, 0.7), 'a long floured dough board on a pair of trestles, and a stack of three floured boards leaning on the back wall at the right; '
            'the back stands against a wall')
def bakery_boards(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.85, 0.78, -0.22), (0.15, 0.83, 0.22)), ('oak_dark', (-0.72, 0.0, -0.2), (-0.58, 0.78, 0.2)),
                ('oak_dark', (-0.12, 0.0, -0.2), (0.02, 0.78, 0.2)), ('oak_mid', (0.35, 0.0, -0.32), (0.95, 1.2, -0.2)))
        return
    for x in (-0.65, -0.05):
        box(f, 'oak_dark', (x - 0.05, 0.7, -0.2), (x + 0.05, 0.78, 0.2), bevel=0.006, grain=2)
        box(f, 'oak_dark', (x - 0.05, 0.0, -0.25), (x + 0.05, 0.07, 0.25), bevel=0.008, grain=2)
        for side in (-1, 1):
            bar(f, 'oak_dark', (x, 0.04, side * 0.24), (x, 0.72, side * 0.15), 0.07, 0.05, bevel=0.006, up=(1.0, 0.0, 0.0))
    box(f, 'oak_dark', (-0.65, 0.26, -0.03), (-0.05, 0.31, 0.03), bevel=0.006, grain=0)
    plank(f, 'oak_mid', -0.92, 0.22, 0.78, 0.82, -0.23, 0.23, cup=0.0, chamfer=0.008, worn=[(-0.8, -0.3), (-0.1, 0.1)], notches=[(0.0, 0.04, 0.01)])
    for x, z, w, d, turn in ((-0.55, 0.0, 0.5, 0.28, 0.3), (-0.2, 0.05, 0.32, 0.2, -0.5)):
        _dust(f, x, z, 0.82, w, d, turn)
    for k, (x, width, tip) in enumerate(((0.62, 0.52, 0.0), (0.66, 0.46, 0.03), (0.7, 0.4, 0.06))):
        angle = math.radians(9)
        up = np.array([0.0, math.cos(angle), -math.sin(angle)])
        foot = np.array([x, 0.0, -0.02 - tip - k * 0.04])
        axes = np.stack([np.array([1.0, 0.0, 0.0]), up, np.cross(np.array([1.0, 0.0, 0.0]), up)])
        obox(f, 'oak_mid' if k != 1 else 'oak_weathered', foot + up * 0.6 + axes[2] * 0.015, axes, (width / 2, 0.6, 0.015), bevel=0.004, grain=1)


@furnishing('bakery_table', (1.5, 0.91, 0.78), 'a floury work table of scrubbed oak on turned legs with a frieze drawer and a low stretcher shelf, a rolling pin and a steel bench scraper on the top; '
            'the top is at 0.84 m')
def bakery_table(f: Frame) -> None:
    top = 0.84
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.75, 0.78, -0.39), (0.75, top, 0.39)), ('oak_dark', (-0.7, 0.0, -0.33), (0.7, 0.78, 0.33)))
        return
    plank(f, 'oak_mid', -0.75, 0.75, 0.79, top, -0.39, 0.0, cup=0.002, chamfer=0.01, worn=[(-0.6, -0.1), (0.3, 0.7)], worn_front=False, worn_back=True)
    plank(f, 'oak_mid', -0.75, 0.75, 0.79, top, 0.0, 0.39, cup=0.002, chamfer=0.01, worn=[(-0.7, -0.2), (0.1, 0.6)], notches=[(-0.3, 0.04, 0.012)])
    for x in (-0.66, 0.66):
        for z in (-0.3, 0.3):
            turned_leg(f, 'oak_dark', x, z, 0.0, 0.79, 0.04, count=10 if f.detail == 0 else 6)
    box(f, 'oak_dark', (-0.7, 0.64, 0.26), (0.7, 0.78, 0.34), bevel=0.005, grain=0)
    box(f, 'oak_dark', (-0.7, 0.64, -0.34), (0.7, 0.78, -0.26), bevel=0.005, grain=0)
    box(f, 'oak_mid', (-0.3, 0.665, 0.34), (0.3, 0.765, 0.355), bevel=0.003, grain=0)
    lathe(f, 'brass', (0.0, 0.715, 0.355), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.004), (0.0065, 0.008), (0.0065, 0.02), (0.015, 0.028), (0.0, 0.03)], 8 if f.detail == 0 else 5)
    for x in (-0.68, 0.68):
        box(f, 'oak_dark', (x - 0.02, 0.2, -0.3), (x + 0.02, 0.24, 0.3), bevel=0.003, grain=2)
    box(f, 'oak_weathered', (-0.7, 0.19, -0.3), (0.7, 0.215, 0.3), bevel=0.003, grain=0)
    _dust(f, -0.3, 0.05, top, 0.5, 0.35, 0.4)
    _dust(f, 0.35, -0.12, top, 0.3, 0.2, -0.6)
    # a rolling pin
    xs = [-0.3, -0.26, -0.2, 0.2, 0.26, 0.3]
    radii = [0.014, 0.014, 0.032, 0.032, 0.014, 0.014]
    pts = [np.array([x - 0.05, top + 0.034, 0.12]) for x in xs]
    tube(f, 'oak_mid', pts, radii, 8 if f.detail == 0 else 5)
    # a bench scraper: a steel blade with a wooden handle
    box(f, 'steel_bright', (0.2, top, -0.08), (0.36, top + 0.003, 0.0), grain=0)
    box(f, 'oak_dark', (0.2, top + 0.003, -0.085), (0.36, top + 0.017, -0.06), bevel=0.003, grain=0)
