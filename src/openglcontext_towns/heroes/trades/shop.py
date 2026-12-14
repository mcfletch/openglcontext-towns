"""The props every shop shares: counters, shelving, a sign bracket, a till, stock and a street shutter that folds down into a counter."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    bar,
    box,
    chain,
    disc,
    extrude,
    furnishing,
    massing,
    nail,
    obox,
    plank,
)
from openglcontext_towns.heroes.trades.draper_cloth import sub_frame
from openglcontext_towns.heroes.trades.goods_general import (
    arched_lid,
    barrel_small,
    crate,
    crates_stacked,
    keg_lying,
    sack_tied,
)
from openglcontext_towns.heroes.trades.shapes import lathe, ring, smooth_path, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'SHELVES', 'HANGING']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = ('shop_counter', 'shop_counter_long', 'shop_shelves_3', 'shop_shelves_4', 'shop_sign_bracket', 'shop_till', 'shop_stock',
                           'shop_shutter_counter')

#: Free shelf surfaces by furnishing: each is ``(y, x0, z0, x1, z1)``, the height of a board's top and the rectangle on it that goods may stand in.
SHELVES: dict[str, list[tuple[float, float, float, float, float]]] = {}

#: The lowest point of each furnishing that does not stand on the floor, in metres (none of this module's).
HANGING: dict[str, float] = {}

COUNTER_TOP = 0.95
SHELF_TOPS_3 = (0.34, 0.76, 1.18)
SHELF_TOPS_4 = (0.3, 0.76, 1.22, 1.68)


def _counter(f: Frame, width: float, bays: int, drawers: int, *, hatch: bool) -> None:
    """A shop counter ``width`` along x, its top at 0.95 m: panelled front in ``bays`` bays, ``drawers`` drawers under the top, and with ``hatch`` a lift-up flap at the right end."""
    half = width / 2
    box(f, 'oak_dark', (-half, 0.08, -0.28), (half, 0.9, 0.26), bevel=0.004, grain=1)
    box(f, 'oak_dark', (-half + 0.02, 0.0, -0.26), (half - 0.02, 0.08, 0.24), bevel=0.006, grain=0)
    flap_x0 = half - 0.56
    if hatch:
        box(f, 'oak_mid', (-half - 0.02, 0.9, -0.3), (flap_x0 - 0.006, COUNTER_TOP, 0.32), bevel=0.01, grain=0)
        box(f, 'oak_mid', (flap_x0 + 0.006, 0.9, -0.3), (half + 0.02, COUNTER_TOP, 0.32), bevel=0.01, grain=0)
    else:
        box(f, 'oak_mid', (-half - 0.02, 0.9, -0.3), (half + 0.02, COUNTER_TOP, 0.32), bevel=0.01, grain=0)
    stile = 0.06
    bay = (width - stile) / bays
    for k in range(bays + 1):
        x = -half + k * bay
        box(f, 'oak_mid', (x - stile / 2 if 0 < k < bays else (x if k == 0 else x - stile), 0.08, 0.26), (x + stile / 2 if 0 < k < bays else (x + stile if k == 0 else x), 0.9, 0.285),
            bevel=0.004, grain=1)
    box(f, 'oak_mid', (-half, 0.77, 0.26), (half, 0.8, 0.285), bevel=0.004, grain=0)
    box(f, 'oak_mid', (-half, 0.08, 0.26), (half, 0.12, 0.285), bevel=0.004, grain=0)
    for k in range(bays):
        x0 = -half + stile / 2 + k * bay + stile / 2 + 0.012
        x1 = -half + stile / 2 + (k + 1) * bay - stile / 2 - 0.012
        box(f, 'oak_weathered', (x0, 0.13, 0.262), (x1, 0.76, 0.278), grain=1)
        boards = max(1, int((x1 - x0) / 0.16))
        if f.detail == 0:
            for j in range(1, boards):
                x = x0 + (x1 - x0) * j / boards
                f.quad('plain_dark', (x - 0.002, 0.13, 0.2785), (x + 0.002, 0.13, 0.2785), (x + 0.002, 0.76, 0.2785), (x - 0.002, 0.76, 0.2785))
    span = (width - 2 * stile) / drawers
    for k in range(drawers):
        x = -half + stile + span * (k + 0.5)
        box(f, 'oak_mid', (x - span / 2 + 0.012, 0.815, 0.262), (x + span / 2 - 0.012, 0.885, 0.282), bevel=0.003, grain=0)
        if f.detail == 0:
            disc(f, 'iron', (x, 0.85, 0.2825), 0.014, 8)
            tube(f, 'iron', [np.array([x + 0.02 * math.cos(a), 0.85 + 0.02 * math.sin(a), 0.286]) for a in np.linspace(0, 2 * math.pi * 11 / 12, 12)], 0.003, 4, closed=True)
    if hatch:
        # the flap: strap hinges across its right-hand seam and a ring to lift it by
        hinge_x = half - 0.03
        for z in (-0.2, 0.2):
            box(f, 'iron_forged', (flap_x0 + 0.34, COUNTER_TOP, z - 0.018), (hinge_x + 0.01, COUNTER_TOP + 0.006, z + 0.018), bevel=0.001, grain=0)
            if f.detail == 0:
                tube(f, 'iron_forged', [np.array([hinge_x + 0.01, COUNTER_TOP + 0.006, z - 0.02]), np.array([hinge_x + 0.01, COUNTER_TOP + 0.006, z + 0.02])], 0.007, 6)
                for x in (flap_x0 + 0.4, flap_x0 + 0.46, flap_x0 + 0.52):
                    nail(f, (x, COUNTER_TOP + 0.006, z), size=0.01)
        if f.detail == 0:
            ring(f, 'iron_forged', (flap_x0 + 0.1, COUNTER_TOP - 0.006, 0.3), 0.02, 0.0035, axis='y', sides=4, segments=10)
            box(f, 'iron_forged', (flap_x0 + 0.085, COUNTER_TOP - 0.003, 0.28), (flap_x0 + 0.115, COUNTER_TOP, 0.32), grain=0)


@furnishing('shop_counter', (1.54, 0.96, 0.62), 'a shop counter, top at 0.95 m, with a lift-up flap at the right-hand end on strap hinges, three drawers under the top and a panelled front; the front is +z')
def shop_counter(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.8, 0.0, -0.28), (0.8, 0.9, 0.26)), ('oak_mid', (-0.82, 0.9, -0.3), (0.82, COUNTER_TOP, 0.32)))
        return
    _counter(f, 1.5, 3, 3, hatch=True)


@furnishing('shop_counter_long', (2.64, 0.95, 0.62), 'a long straight shop counter, top at 0.95 m, five panelled bays under four drawers; the front is +z')
def shop_counter_long(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-1.3, 0.0, -0.28), (1.3, 0.9, 0.26)), ('oak_mid', (-1.32, 0.9, -0.3), (1.32, COUNTER_TOP, 0.32)))
        return
    _counter(f, 2.6, 5, 4, hatch=False)


def _upright(f: Frame, x0: float, x1: float, height: float, depth: float) -> None:
    """A side board of a shelf unit, ``depth`` front to back and ``height`` high, its front top corner cut and a toe cut at the foot."""
    h = depth / 2
    section = [(-h, 0.0), (h - 0.03, 0.0), (h - 0.03, 0.09), (h, 0.09), (h, height - 0.1), (h - 0.05, height), (-h, height)]
    if f.detail > 0:
        section = [(-h, 0.0), (h, 0.0), (h, height - 0.1), (h - 0.05, height), (-h, height)]
    extrude(f, 'oak_mid', section, (x0, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (x1 - x0, 0, 0), grain=(0, 1, 0))


_SHELF_DEPTH = 0.34
_SHELF_SIDE = 0.035


def _shelf_rects(width: float, tops: tuple[float, ...]) -> list[tuple[float, float, float, float, float]]:
    """The free rectangle on each board of a shelf unit ``width`` wide whose board tops are at ``tops``."""
    half = width / 2 - _SHELF_SIDE - 0.01
    return [(y, -half, -_SHELF_DEPTH / 2 + 0.03, half, _SHELF_DEPTH / 2 - 0.025) for y in tops]


def _shelves(f: Frame, width: float, height: float, tops: tuple[float, ...]) -> None:
    """The carcass of a shelf unit: two uprights, a back, a cap and a board at each of ``tops``."""
    depth = _SHELF_DEPTH
    half = width / 2
    t = _SHELF_SIDE
    _upright(f, -half, -half + t, height, depth)
    _upright(f, half - t, half, height, depth)
    box(f, 'oak_weathered', (-half + t, 0.09, -depth / 2), (half - t, height - 0.02, -depth / 2 + 0.014), grain=1)
    box(f, 'oak_dark', (-half - 0.015, height, -depth / 2 - 0.005), (half + 0.015, height + 0.035, depth / 2 + 0.02), bevel=0.006, grain=0)
    box(f, 'oak_mid', (-half + t, 0.0, depth / 2 - 0.06), (half - t, 0.09, depth / 2 - 0.045), grain=0)
    for y in tops:
        plank(f, 'oak_mid', -half + t, half - t, y - 0.028, y, -depth / 2 + 0.014, depth / 2, cup=0.0, chamfer=0.006)
        if f.detail == 0:
            box(f, 'oak_dark', (-half + t, y, depth / 2 - 0.016), (half - t, y + 0.018, depth / 2), bevel=0.002, grain=0)
    for x in (-half + t, half - t):
        box(f, 'oak_dark', (x - (0.012 if x < 0 else 0.0), tops[0] - 0.07, -depth / 2 + 0.014), (x + (0.0 if x < 0 else 0.012), tops[0] - 0.028, depth / 2 - 0.02), grain=2)


@furnishing('shop_shelves_3', (1.47, 1.54, 0.365), 'floor-standing shelves of three boards between two shaped side boards, a plank back and a cap, for goods to stand on; the back is at -z against a wall')
def shop_shelves_3(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.73, 0.0, -0.17), (-0.695, 1.5, 0.17)), ('oak_mid', (0.695, 0.0, -0.17), (0.73, 1.5, 0.17)), ('oak_weathered', (-0.7, 0.0, -0.17), (0.7, 1.5, -0.155)),
                ('oak_mid', (-0.7, 0.3, -0.17), (0.7, 0.34, 0.17)), ('oak_mid', (-0.7, 0.9, -0.17), (0.7, 0.94, 0.17)), ('oak_dark', (-0.745, 1.5, -0.18), (0.745, 1.54, 0.19)))
        return
    _shelves(f, 1.44, 1.5, SHELF_TOPS_3)


@furnishing('shop_shelves_4', (1.47, 2.04, 0.365), 'floor-standing shelves of four boards between two shaped side boards, a plank back and a cap, for goods to stand on; the back is at -z against a wall')
def shop_shelves_4(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.73, 0.0, -0.17), (-0.695, 2.0, 0.17)), ('oak_mid', (0.695, 0.0, -0.17), (0.73, 2.0, 0.17)), ('oak_weathered', (-0.7, 0.0, -0.17), (0.7, 2.0, -0.155)),
                ('oak_mid', (-0.7, 0.4, -0.17), (0.7, 0.44, 0.17)), ('oak_mid', (-0.7, 1.2, -0.17), (0.7, 1.24, 0.17)), ('oak_dark', (-0.745, 2.0, -0.18), (0.745, 2.04, 0.19)))
        return
    _shelves(f, 1.44, 2.0, SHELF_TOPS_4)


SHELVES['shop_shelves_3'] = _shelf_rects(1.44, SHELF_TOPS_3)
SHELVES['shop_shelves_4'] = _shelf_rects(1.44, SHELF_TOPS_4)


def _scroll(centre: tuple[float, float], radius: float, start: float, turns: float, shrink: float, *, x: float = 0.0, steps: int = 20) -> list[np.ndarray]:
    """A spiral in the plane x = ``x`` about ``centre`` (z, y), from angle ``start`` (0 along +z, pi / 2 up) clockwise for ``turns``, its radius shrinking by ``shrink`` of itself."""
    cz, cy = centre
    out = []
    for k in range(steps + 1):
        t = k / steps
        a = start - 2 * math.pi * turns * t
        r = radius * (1.0 - shrink * t)
        out.append(np.array([x, cy + r * math.sin(a), cz + r * math.cos(a)]))
    return out


@furnishing('shop_sign_bracket', (0.18, 2.6, 1.02), 'a freestanding oak post with a wrought-iron arm, brace and scrolls carrying a hanging oak sign board on two chains; the post is at the back (-z) and the arm points to +z, the street')
def shop_sign_bracket(f: Frame) -> None:
    arm_y = 2.42
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.05, 0.0, -0.39), (0.05, 2.6, -0.29)), ('iron_forged', (-0.012, 2.4, -0.29), (0.012, 2.44, 0.6)), ('oak_weathered', (-0.025, 1.86, 0.02), (0.025, 2.3, 0.56)))
        return
    box(f, 'oak_dark', (-0.09, 0.0, -0.43), (0.09, 0.1, -0.25), bevel=0.008, grain=0)
    box(f, 'oak_mid', (-0.05, 0.1, -0.39), (0.05, 2.56, -0.29), bevel=0.008, grain=1)
    box(f, 'oak_dark', (-0.07, 2.56, -0.41), (0.07, 2.6, -0.27), bevel=0.006, grain=0)
    for y in (0.5, 1.2, 1.9):
        box(f, 'iron_forged', (-0.056, y, -0.396), (0.056, y + 0.05, -0.284), bevel=0.002, grain=0)
        if f.detail == 0:
            nail(f, (0.0, y + 0.025, -0.283), size=0.014)
    sides = 6 if f.detail == 0 else 4
    # the arm, a flat bar bent down into a scroll at its end, and a brace with a small scroll in the angle
    arm = [np.array([0.0, arm_y, -0.29]), np.array([0.0, arm_y, 0.2]), np.array([0.0, arm_y, 0.42])]
    curl = _scroll((0.5, arm_y - 0.09), 0.09, math.pi / 2, 1.15, 0.62, steps=16 if f.detail == 0 else 8)
    tube(f, 'iron_forged', smooth_path([*arm[:2], *curl], 3 if f.detail == 0 else 1), 0.0115, sides)
    brace = smooth_path([np.array([0.0, 2.02, -0.29]), np.array([0.0, 2.1, -0.15]), np.array([0.0, 2.24, 0.04]), np.array([0.0, arm_y - 0.012, 0.3])], 4 if f.detail == 0 else 2)
    tube(f, 'iron_forged', brace, 0.009, sides)
    if f.detail == 0:
        tube(f, 'iron_forged', _scroll((0.02, 2.26), 0.07, math.pi * 0.75, 1.0, 0.6, steps=14), 0.006, 5)
        box(f, 'iron_forged', (-0.02, arm_y - 0.1, -0.298), (0.02, arm_y + 0.1, -0.288), bevel=0.002, grain=1)
        for z in (0.14, 0.44):
            ring(f, 'iron_forged', (0.0, arm_y - 0.026, z), 0.014, 0.0032, axis='x', sides=4, segments=8)
    board_top = 2.27
    for z in (0.14, 0.44):
        chain(f, (0.0, arm_y - 0.04, z), (0.0, board_top, z), link=0.034)
    # the board: planks with a raised border on both faces and iron corner studs
    box(f, 'oak_weathered', (-0.02, 1.86, 0.02), (0.02, board_top, 0.56), bevel=0.003, grain=1)
    for sx in (-1, 1):
        x0, x1 = (-0.032, -0.02) if sx < 0 else (0.02, 0.032)
        box(f, 'oak_dark', (x0, 1.86, 0.02), (x1, 1.9, 0.56), grain=2)
        box(f, 'oak_dark', (x0, board_top - 0.04, 0.02), (x1, board_top, 0.56), grain=2)
        box(f, 'oak_dark', (x0, 1.9, 0.02), (x1, board_top - 0.04, 0.06), grain=1)
        box(f, 'oak_dark', (x0, 1.9, 0.52), (x1, board_top - 0.04, 0.56), grain=1)
        if f.detail == 0:
            for z in (0.04, 0.54):
                for y in (1.88, board_top - 0.02):
                    nail(f, (sx * 0.033, y, z), size=0.012)


@furnishing('shop_till', (0.5, 0.175, 0.345), 'an iron-bound oak strongbox with a hasp and padlock, a tray of coins, a closed ledger with a quill and an inkpot, set out on a counter; the front is +z')
def shop_till(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.25, 0.0, -0.17), (0.03, 0.18, 0.05)), ('leather', (0.07, 0.0, -0.15), (0.25, 0.04, 0.03)), ('oak_mid', (-0.2, 0.0, 0.08), (-0.02, 0.03, 0.17)))
        return
    stream = Stream('shop_till')
    box(f, 'oak_dark', (-0.25, 0.0, -0.17), (0.03, 0.12, 0.05), bevel=0.005, grain=0)
    arched_lid(f, 'oak_dark', -0.25, 0.03, -0.06, 0.11, 0.12, 0.05, columns=8 if f.detail == 0 else 4, bands=(-0.2, -0.02), band_width=0.028)
    for x in (-0.2, -0.02):
        box(f, 'iron_forged', (x - 0.014, 0.0, 0.048), (x + 0.014, 0.12, 0.056), bevel=0.0015, grain=1)
    if f.detail == 0:
        box(f, 'iron_forged', (-0.12, 0.07, 0.05), (-0.08, 0.15, 0.058), bevel=0.001, grain=1)
        box(f, 'brass', (-0.115, 0.04, 0.058), (-0.085, 0.078, 0.07), bevel=0.003, grain=1)
        ring(f, 'steel_blued', (-0.1, 0.082, 0.064), 0.011, 0.0028, axis='z', sides=4, segments=10)
        box(f, 'oak_mid', (-0.2, 0.0, 0.09), (-0.02, 0.014, 0.17), bevel=0.002, grain=0)
        for edge in ((-0.2, 0.014, 0.09, -0.02, 0.024, 0.096), (-0.2, 0.014, 0.164, -0.02, 0.024, 0.17)):
            box(f, 'oak_dark', (edge[0], edge[1], edge[2]), (edge[3], edge[4], edge[5]), grain=0)
        metals = ('brass', 'pewter', 'brass', 'steel_bright', 'brass', 'pewter', 'gold', 'brass')
        for k, metal in enumerate(metals):
            x = -0.18 + 0.02 * (k % 4) + stream.uniform(-0.004, 0.004)
            z = 0.115 + 0.025 * (k // 4) + stream.uniform(-0.004, 0.004)
            lathe(f, metal, (x, 0.014 + 0.003 * (k % 3 == 0), z), [(0.0, 0.0), (0.0095, 0.0), (0.0095, 0.002), (0.0, 0.002)], 7)
    box(f, 'leather', (0.07, 0.0, -0.15), (0.25, 0.006, 0.03), bevel=0.002, grain=0)
    box(f, 'leather', (0.07, 0.034, -0.15), (0.25, 0.04, 0.03), bevel=0.002, grain=0)
    box(f, 'leather', (0.07, 0.0, -0.15), (0.082, 0.04, 0.03), bevel=0.003, grain=2)
    box(f, 'parchment', (0.082, 0.006, -0.145), (0.247, 0.034, 0.025), grain=0)
    if f.detail == 0:
        for z in (-0.12, -0.06, 0.0):
            box(f, 'brass', (0.07, 0.03, z - 0.01), (0.079, 0.036, z + 0.01), grain=2)
        tube(f, 'cloth_madder', [np.array([0.19, 0.04, -0.145]), np.array([0.19, 0.041, -0.1]), np.array([0.196, 0.036, 0.04])], 0.0025, 4, squash=0.4)
        tube(f, 'bone', [np.array([0.09, 0.046, 0.02]), np.array([0.14, 0.046, -0.06]), np.array([0.21, 0.052, -0.12])], 0.003, 4)
    lathe(f, 'glaze_brown', (0.2, 0.0, 0.12), [(0.0, 0.0), (0.02, 0.0), (0.023, 0.012), (0.021, 0.024), (0.012, 0.032), (0.012, 0.038), (0.015, 0.04), (0.009, 0.04), (0.0, 0.036)],
          8 if f.detail == 0 else 5, crease=50.0)


@furnishing('shop_stock', (1.42, 1.03, 0.79), "a shop's stock set out: stacked crates with a keg on them, two barrels with a crate across their tops and a tied sack in front")
def shop_stock(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.7, 0.0, -0.31), (-0.14, 0.66, 0.13)), ('oak_mid', (-0.65, 0.66, -0.2), (-0.17, 1.03, 0.0)), ('oak_mid', (-0.16, 0.0, -0.31), (0.71, 0.52, 0.11)),
                ('oak_weathered', (-0.0, 0.52, -0.3), (0.55, 0.82, 0.1)), ('cloth_fine_linen', (0.04, 0.0, 0.2), (0.32, 0.5, 0.44)))
        return
    # goods are drawn a level coarser where they are not the near ones, so the whole stays within one prop's budget
    near, far = f.detail, f.detail + 1
    crates_stacked(sub_frame(f, (-0.42, 0.0, -0.09), 0.1, detail=far))
    keg_lying(sub_frame(f, (-0.42, 0.66, -0.1), 0.0, detail=far))
    barrel_small(sub_frame(f, (0.05, 0.0, -0.1), 0.4, detail=near))
    barrel_small(sub_frame(f, (0.5, 0.0, -0.1), 1.1, detail=far))
    crate(sub_frame(f, (0.275, 0.52, -0.1), 0.03, detail=near))
    sack_tied(sub_frame(f, (0.18, 0.0, 0.31), 0.5, detail=near))


@furnishing('shop_shutter_counter', (1.76, 2.45, 0.75), "a street window of two timber shutters: the lower folded down on iron strap hinges as a counter on two chains, the upper propped out as an awning on two stays; the wall side is -z, the street +z")
def shop_shutter_counter(f: Frame) -> None:
    wall_z0, wall_z1 = -0.3, -0.18
    sill = 0.97
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.85, 0.0, wall_z0), (0.85, 0.97, wall_z1)), ('oak_mid', (-0.85, 0.97, wall_z0), (-0.75, 2.25, wall_z1)), ('oak_mid', (0.75, 0.97, wall_z0), (0.85, 2.25, wall_z1)),
                ('oak_dark', (-0.85, 2.1, wall_z0), (0.85, 2.25, wall_z1)), ('oak_mid', (-0.75, 0.97, -0.12), (0.75, 1.01, 0.43)), ('oak_mid', (-0.75, 2.2, -0.14), (0.75, 2.42, 0.45)))
        return
    # the wall below the opening: vertical boards under a sill beam, with jambs and a lintel
    count = 8
    width = 1.5 / count
    for k in range(count):
        box(f, 'oak_weathered', (-0.75 + k * width + 0.002, 0.0, wall_z0), (-0.75 + (k + 1) * width - 0.002, 0.9, wall_z1), bevel=0.003, grain=1)
    box(f, 'oak_dark', (-0.78, 0.9, wall_z0 - 0.01), (0.78, sill, -0.12), bevel=0.006, grain=0)
    for sx in (-1, 1):
        x0, x1 = (-0.88, -0.75) if sx < 0 else (0.75, 0.88)
        box(f, 'oak_dark', (x0, 0.0, wall_z0 - 0.01), (x1, 2.25, -0.12), bevel=0.006, grain=1)
    box(f, 'oak_dark', (-0.88, 2.1, wall_z0 - 0.01), (0.88, 2.25, -0.12), bevel=0.006, grain=0)
    # the lower shutter folded down: three boards across two battens, hinged at the sill front on three straps
    for k in range(3):
        box(f, 'oak_mid', (-0.75, sill + 0.002, -0.12 + k * 0.185), (0.75, sill + 0.04, -0.12 + (k + 1) * 0.185 - 0.004), bevel=0.003, grain=0)
    for x in (-0.5, 0.5):
        box(f, 'oak_dark', (x - 0.03, sill - 0.03, -0.1), (x + 0.03, sill + 0.002, 0.42), bevel=0.003, grain=2)
    for x in (-0.55, 0.0, 0.55):
        box(f, 'iron_forged', (x - 0.018, sill + 0.04, -0.125), (x + 0.018, sill + 0.046, 0.12), bevel=0.001, grain=2)
        if f.detail == 0:
            tube(f, 'iron_forged', [np.array([x - 0.022, sill + 0.043, -0.12]), np.array([x + 0.022, sill + 0.043, -0.12])], 0.008, 6)
            for z in (0.0, 0.07, 0.115):
                nail(f, (x, sill + 0.047, z), size=0.01)
    for sx in (-1, 1):
        chain(f, (sx * 0.72, sill + 0.04, 0.4), (sx * 0.84, 1.55, -0.1), link=0.045)
        if f.detail == 0:
            ring(f, 'iron_forged', (sx * 0.72, sill + 0.05, 0.4), 0.014, 0.003, axis='y', sides=4, segments=8)
    # the upper shutter propped out as an awning
    angle = math.radians(24.0)
    length_dir = np.array([0.0, math.sin(angle), math.cos(angle)])
    normal = np.array([0.0, math.cos(angle), -math.sin(angle)])
    axes = np.stack([np.array([1.0, 0.0, 0.0]), normal, length_dir])
    hinge = np.array([0.0, 2.15, -0.14])
    run = 0.64
    for k in range(3):
        centre = hinge + length_dir * run / 2 + np.array([-0.5 + 0.5 * k, 0.0, 0.0]) + normal * 0.02
        obox(f, 'oak_mid', centre, axes, (0.248, 0.02, run / 2), bevel=0.003, grain=2)
    for x in (-0.55, 0.55):
        obox(f, 'oak_dark', hinge + length_dir * (run * 0.45) - normal * 0.012 + np.array([x, 0.0, 0.0]), axes, (0.03, 0.014, run * 0.45), bevel=0.003, grain=2)
    for sx in (-1, 1):
        foot = np.array([sx * 0.76, 1.72, -0.1])
        tip = hinge + length_dir * run * 0.88 - normal * 0.03 + np.array([sx * 0.72, 0.0, 0.0])
        bar(f, 'iron_forged', foot, tip, 0.014, 0.014)
        if f.detail == 0:
            nail(f, tuple(foot), size=0.016)
    if f.detail == 0:
        for x in (-0.55, 0.0, 0.55):
            tube(f, 'iron_forged', [np.array([x - 0.022, 2.15, -0.125]), np.array([x + 0.022, 2.15, -0.125])], 0.007, 6)
