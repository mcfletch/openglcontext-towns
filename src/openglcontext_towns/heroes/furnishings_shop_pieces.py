"""The fittings of the shop room: the counter and its flap, the shelves, the curiosity cabinet, the till, scales, bell and ledger, the glass case of rings, the fire, the magic lanterns and the rug.

Each is a piece of :mod:`openglcontext_towns.heroes.furnishings_shop` standing on the floor with its front toward +z; a hanging piece has its lowest point at its origin.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.artwork_core import seeded
from openglcontext_towns.heroes.furnishings_base import bar, box, chain, massing, obox, revolve
from openglcontext_towns.heroes.furnishings_shop import piece, sphere
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, frames_along, skin, tube

__all__ = ['COUNTER_LENGTH', 'COUNTER_HEIGHT', 'SHELF_BAY']

#: The counter's length and height, and the width of one bay of the shop's shelves.
COUNTER_LENGTH = 4.2
COUNTER_HEIGHT = 1.0
SHELF_BAY = 1.225
COUNTER_DEPTH = 0.65


@piece('shop_counter_carved', (COUNTER_LENGTH, COUNTER_HEIGHT + 0.05, COUNTER_DEPTH + 0.1), 'the heavy carved counter: panelled front under a worn top, a kick rail, brass corner caps')
def shop_counter_carved(f: Frame) -> None:
    w, d, h = COUNTER_LENGTH, COUNTER_DEPTH, COUNTER_HEIGHT
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)), ('bar_top', (-w / 2 - 0.02, h, -d / 2 - 0.05), (w / 2 + 0.02, h + 0.05, d / 2 + 0.05)))
        return
    # the carcass and the top, which overhangs a little toward the customers
    _counter_carcass(f)
    box(f, 'bar_top', (-w / 2 - 0.02, h - 0.02, -d / 2 - 0.05), (w / 2 + 0.02, h + 0.05, d / 2 + 0.05), bevel=0.012, grain=0)
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, 0.08, d / 2 + 0.02), bevel=0.01, grain=0)
    # panels on the customers' side: stiles every 0.7 m, each panel framed, a band of carving under the top
    count = 6
    step = w / count
    for k in range(count + 1):
        x = -w / 2 + k * step
        box(f, 'oak_mid', (x - 0.04, 0.08, d / 2 - 0.07), (x + 0.04, h - 0.1, d / 2 + 0.02), bevel=0.006, grain=1)
    for y0, y1 in ((0.08, 0.14), (h - 0.18, h - 0.1)):
        box(f, 'oak_mid', (-w / 2, y0, d / 2 - 0.07), (w / 2, y1, d / 2 + 0.02), bevel=0.006, grain=0)
    if f.detail >= 1:
        return
    f.quad('relief_band', (-w / 2 + 0.05, h - 0.17, d / 2 + 0.023), (w / 2 - 0.05, h - 0.17, d / 2 + 0.023), (w / 2 - 0.05, h - 0.1, d / 2 + 0.023), (-w / 2 + 0.05, h - 0.1, d / 2 + 0.023),
           uv=[(0.0, 1.0), (w * 1.5, 1.0), (w * 1.5, 0.0), (0.0, 0.0)])
    for k in range(count):
        x = -w / 2 + (k + 0.5) * step
        box(f, 'oak_dark', (x - step / 2 + 0.06, 0.15, d / 2 + 0.005), (x + step / 2 - 0.06, h - 0.19, d / 2 + 0.02), bevel=0.01, grain=1)
        # a brass stud at the corners of each panel, and a rune cut in the middle
        for sx in (-1.0, 1.0):
            for y in (0.2, h - 0.25):
                box(f, 'brass', (x + sx * (step / 2 - 0.09) - 0.012, y - 0.012, d / 2 + 0.018), (x + sx * (step / 2 - 0.09) + 0.012, y + 0.012, d / 2 + 0.03))
    for sx in (-1.0, 1.0):
        # a brass cap on each end of the top
        x0, x1 = sorted((sx * w / 2 - sx * 0.04, sx * w / 2 + sx * 0.02))
        box(f, 'brass', (x0, h - 0.03, -d / 2 - 0.05), (x1, h + 0.055, d / 2 + 0.05))
    # a pale hollow where hands have rested
    f.quad('oak_mid', (-0.9, h + 0.052, 0.15), (-0.2, h + 0.052, 0.15), (-0.2, h + 0.052, -0.05), (-0.9, h + 0.052, -0.05))


#: The heights of the boards inside the counter, from the floor of the carcass: the keeper's side is open between them.
COUNTER_SHELVES = (0.36, 0.66)
#: What stands on each shelf of each of the counter's three sections, as ``(kind, x offset from the section's middle)``; the lowest board is the carcass floor.
COUNTER_STOCK = (
    (('strongbox', -0.38), ('ledgers', 0.05), ('crate', 0.42)),
    (('parcel', -0.4), ('jar', -0.12), ('jar', 0.05), ('ledgers', 0.4)),
    (('crate', -0.4), ('jar', -0.1), ('cashbox', 0.3)),
    (('ledgers', -0.42), ('parcel', 0.0), ('jar', 0.3), ('jar', 0.43)),
    (('jar', -0.4), ('crate', -0.05), ('strongbox', 0.38)),
    (('parcel', -0.36), ('ledgers', 0.05), ('jar', 0.4)),
    (('cashbox', -0.4), ('jar', -0.1), ('jar', 0.05), ('parcel', 0.4)),
    (('crate', -0.42), ('ledgers', 0.0), ('jar', 0.33)),
    (('strongbox', -0.3), ('jar', 0.05), ('parcel', 0.4)),
)


def _counter_carcass(f: Frame) -> None:
    """The counter's body: end panels and a front board under the top, an open back on the keeper's side with two boards in three sections, and the stock standing on them."""
    w, d, h = COUNTER_LENGTH, COUNTER_DEPTH, COUNTER_HEIGHT
    xl, xr, zb, zf = -w / 2 + 0.05, w / 2 - 0.05, -d / 2, d / 2 - 0.05
    top = h - 0.02
    for x0, x1 in ((xl, xl + 0.04), (xr - 0.04, xr)):
        box(f, 'oak_dark', (x0, 0.08, zb), (x1, top, zf), grain=1)
    box(f, 'oak_dark', (xl, 0.08, zf - 0.04), (xr, top, zf), grain=0)
    sections = 3
    step = (xr - xl) / sections
    for k in range(1, sections):
        x = xl + k * step
        box(f, 'oak_mid', (x - 0.025, 0.08, zb), (x + 0.025, top, zf - 0.04), grain=1, bevel=0.004)
    box(f, 'oak_mid', (xl, top - 0.1, zb), (xr, top, zb + 0.035), grain=0, bevel=0.004)
    if f.detail >= 2:
        return
    for y in COUNTER_SHELVES:
        box(f, 'oak_weathered', (xl + 0.04, y, zb + 0.02), (xr - 0.04, y + 0.025, zf - 0.04), grain=0, bevel=0.004)


@piece('shop_counter_stock', (COUNTER_LENGTH - 0.35, 0.81, 0.27), 'what stands on the boards inside the counter: strongboxes, a cashbox, crates, ledgers, parcels and jars; it stands where the counter does')
def shop_counter_stock(f: Frame) -> None:
    w, d = COUNTER_LENGTH, COUNTER_DEPTH
    xl, xr, zb, zf = -w / 2 + 0.05, w / 2 - 0.05, -d / 2, d / 2 - 0.05
    step = (xr - xl) / 3
    boards = (0.08, *(y + 0.025 for y in COUNTER_SHELVES))
    if f.detail >= 1:
        # one low mass for each board, spanning the sections' stock
        for y in boards[: 3 - f.detail]:
            massing(f, ('oak_mid', (xl + 0.2, y, zb + 0.1), (xr - 0.2, y + 0.15, zf - 0.1)))
        return
    for n, (y, row) in enumerate(zip(boards * 3, COUNTER_STOCK, strict=True)):
        section = n // len(boards)
        cx = xl + (section + 0.5) * step
        for kind, dx in row:
            _counter_stock(f, kind, cx + dx, y, (zb + zf) / 2.0 - 0.02)


def _counter_stock(f: Frame, kind: str, x: float, y: float, z: float) -> None:
    """One thing standing on a board of the counter at ``(x, y, z)``: a strongbox, a cashbox, a crate, a stack of ledgers, a wrapped parcel or a jar."""
    if kind == 'jar':
        profile = [(0.0, 0.0), (0.05, 0.0), (0.052, 0.1), (0.032, 0.125), (0.03, 0.15), (0.0, 0.15)]
        revolve(f, 'pot_scorched', (x, y, z), profile, 8, materials=['pot_scorched'] * 4 + ['cork'])
    elif kind == 'strongbox':
        box(f, 'oak_dark', (x - 0.14, y, z - 0.12), (x + 0.14, y + 0.17, z + 0.12))
        box(f, 'iron', (x - 0.1 - 0.012, y, z - 0.123), (x - 0.1 + 0.012, y + 0.17, z + 0.123))
        box(f, 'brass', (x - 0.018, y + 0.1, z + 0.12), (x + 0.018, y + 0.14, z + 0.127))
    elif kind == 'cashbox':
        box(f, 'iron', (x - 0.11, y, z - 0.08), (x + 0.11, y + 0.1, z + 0.08))
        box(f, 'brass', (x - 0.015, y + 0.05, z + 0.08), (x + 0.015, y + 0.075, z + 0.087))
    elif kind == 'crate':
        box(f, 'oak_mid', (x - 0.15, y, z - 0.13), (x + 0.15, y + 0.2, z + 0.13), grain=0)
        box(f, 'oak_dark', (x - 0.152, y + 0.1, z - 0.132), (x + 0.152, y + 0.115, z + 0.132), grain=0)
    elif kind == 'ledgers':
        for n, (ln, wd, th, material) in enumerate(((0.3, 0.22, 0.04, 'leather'), (0.28, 0.2, 0.035, 'oak_dark'), (0.26, 0.2, 0.03, 'leather'))):
            lo = y + sum(t for _, _, t, _ in ((0.3, 0.22, 0.04, 0), (0.28, 0.2, 0.035, 0))[:n])
            box(f, material, (x - ln / 2, lo, z - wd / 2), (x + ln / 2, lo + th, z + wd / 2), grain=0)
    else:
        box(f, 'parchment', (x - 0.14, y, z - 0.1), (x + 0.14, y + 0.12, z + 0.1))
        box(f, 'leather', (x - 0.142, y + 0.05, z - 0.102), (x + 0.142, y + 0.06, z + 0.102))


@piece('shop_shelf_bay', (1.225, 2.68, 0.4), 'one bay of the shelves behind the counter: a plinth, two posts, a battened back panel, six boards with a lip and a stepped cornice with dentils')
def shop_shelf_bay(f: Frame) -> None:
    w, d, h = SHELF_BAY, 0.4, 2.6
    heights = (0.25, 0.7, 1.15, 1.6, 2.05, 2.5)
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, -d / 2 + 0.04)), ('oak_dark', (-w / 2, 0.0, -d / 2), (-w / 2 + 0.05, h, d / 2)),
                ('oak_dark', (w / 2 - 0.05, 0.0, -d / 2), (w / 2, h, d / 2)), ('oak_mid', (-w / 2, 1.2, -d / 2), (w / 2, 1.25, d / 2)), ('oak_mid', (-w / 2 - 0.02, h, -d / 2), (w / 2 + 0.02, h + 0.08, d / 2 + 0.05)))
        return
    # the back panel stands between the posts, with a batten over each joint between its planks, and the plinth carries the posts
    box(f, 'oak_dark', (-w / 2 + 0.02, 0.0, -d / 2), (w / 2 - 0.02, h, -d / 2 + 0.03), grain=1)
    if f.detail == 0:
        for k in range(1, 4):
            x = -w / 2 + k * w / 4
            box(f, 'oak_mid', (x - 0.025, 0.1, -d / 2 + 0.03), (x + 0.025, h, -d / 2 + 0.042), bevel=0.003, grain=1)
    for sx in (-1.0, 1.0):
        box(f, 'oak_mid', (sx * (w / 2 - 0.025) - 0.025, 0.0, -d / 2), (sx * (w / 2 - 0.025) + 0.025, h + 0.05, d / 2), bevel=0.006, grain=1)
    box(f, 'oak_dark', (-w / 2, 0.0, d / 2 - 0.03), (w / 2, 0.12, d / 2 + 0.015), bevel=0.005, grain=0)
    for y in heights:
        box(f, 'oak_weathered', (-w / 2, y - 0.02, -d / 2 + 0.03), (w / 2, y + 0.015, d / 2), bevel=0.004, grain=0)
        if f.detail == 0:
            box(f, 'oak_dark', (-w / 2 + 0.05, y + 0.015, d / 2 - 0.02), (w / 2 - 0.05, y + 0.05, d / 2), bevel=0.003, grain=0)
    # the cornice: a cavetto course, a deeper crown and a flat cap, with a row of dentils under the crown
    box(f, 'oak_mid', (-w / 2, h, -d / 2), (w / 2, h + 0.03, d / 2 + 0.02), bevel=0.004, grain=0)
    box(f, 'oak_mid', (-w / 2 - 0.015, h + 0.03, -d / 2), (w / 2 + 0.015, h + 0.06, d / 2 + 0.045), bevel=0.005, grain=0)
    box(f, 'oak_dark', (-w / 2 - 0.025, h + 0.06, -d / 2), (w / 2 + 0.025, h + 0.08, d / 2 + 0.055), bevel=0.004, grain=0)
    if f.detail == 0:
        for k in range(int(w / 0.05)):
            x = -w / 2 + 0.03 + k * 0.05
            box(f, 'oak_dark', (x, h - 0.05, d / 2 + 0.0), (x + 0.03, h, d / 2 + 0.02))
        f.quad('relief_band', (-w / 2 + 0.05, h + 0.03, d / 2 + 0.047), (w / 2 - 0.05, h + 0.03, d / 2 + 0.047), (w / 2 - 0.05, h + 0.06, d / 2 + 0.047), (-w / 2 + 0.05, h + 0.06, d / 2 + 0.047),
               uv=[(0.0, 1.0), (6.0, 1.0), (6.0, 0.0), (0.0, 0.0)])


@piece('shop_cabinet', (1.46, 2.0, 0.47), 'a glass-fronted curiosity cabinet for the right wall, its front facing +z in the model (turn it to face -x)')
def shop_cabinet(f: Frame) -> None:
    w, h, d = 1.4, 2.0, 0.45
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, -d / 2 + 0.03), grain=1)
    for sx in (-1.0, 1.0):
        box(f, 'oak_dark', (sx * w / 2 - 0.03, 0.0, -d / 2), (sx * w / 2 + 0.03, h, d / 2), bevel=0.006, grain=1)
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, 0.5, d / 2), bevel=0.006, grain=1)
    box(f, 'oak_dark', (-w / 2, h - 0.08, -d / 2), (w / 2, h, d / 2 + 0.02), bevel=0.008, grain=0)
    for y in (0.9, 1.3, 1.65):
        box(f, 'jar_glass', (-w / 2 + 0.03, y, -d / 2 + 0.03), (w / 2 - 0.03, y + 0.012, d / 2 - 0.03))
    f.quad('jar_glass', (-w / 2 + 0.03, 0.5, d / 2 - 0.02), (w / 2 - 0.03, 0.5, d / 2 - 0.02), (w / 2 - 0.03, h - 0.08, d / 2 - 0.02), (-w / 2 + 0.03, h - 0.08, d / 2 - 0.02))
    f.quad('jar_glass', (w / 2 - 0.03, 0.5, d / 2 - 0.02), (-w / 2 + 0.03, 0.5, d / 2 - 0.02), (-w / 2 + 0.03, h - 0.08, d / 2 - 0.02), (w / 2 - 0.03, h - 0.08, d / 2 - 0.02))
    box(f, 'oak_mid', (-0.02, 0.5, d / 2 - 0.03), (0.02, h - 0.08, d / 2 + 0.01), grain=1)
    box(f, 'brass', (0.05, 1.0, d / 2 - 0.01), (0.09, 1.1, d / 2 + 0.02))


@piece('shop_till_brass', (0.31, 0.21, 0.31), 'a brass-bound cash box with its lid up and coins in it')
def shop_till_brass(f: Frame) -> None:
    box(f, 'oak_dark', (-0.15, 0.0, -0.11), (0.15, 0.13, 0.11), bevel=0.006, grain=0)
    if f.detail >= 2:
        return
    box(f, 'brass', (-0.155, 0.0, -0.115), (-0.14, 0.13, 0.115))
    box(f, 'brass', (0.14, 0.0, -0.115), (0.155, 0.13, 0.115))
    obox(f, 'oak_dark', (0.0, 0.17, -0.1), np.array([[1.0, 0.0, 0.0], [0.0, 0.95, 0.31], [0.0, -0.31, 0.95]]), (0.15, 0.005, 0.1))
    for k in range(4 if f.detail == 0 else 2):
        box(f, 'gold', (-0.1 + k * 0.045, 0.13, -0.05), (-0.065 + k * 0.045, 0.138, -0.02 + 0.02 * (k % 2)))


#: The pin the scales' beam turns on, in the model's frame; the pans hang from the beam's ends 0.15 m either side of it.
SCALES_PIN = (0.0, 0.36, 0.0)


@piece('shop_scales', (0.34, 0.42, 0.14), 'a brass balance on a turned foot, a pan at each end of the beam, one weighing a small black thing')
def shop_scales(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('brass', (-0.17, 0.0, -0.07), (0.17, 0.42, 0.07)))
        return
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.05, 0.02), (0.015, 0.05), (0.012, 0.36), (0.0, 0.37)], 8 if f.detail == 0 else 5)
    # the beam turns on the central pin and each pan hangs from its end, level, rising and falling with it
    bar(f.split('beam', SCALES_PIN), 'brass', (-0.15, 0.35, 0.0), (0.15, 0.37, 0.0), 0.012, 0.012)
    for name, sx, drop in (('pan_left', -1.0, 0.0), ('pan_right', 1.0, 0.03)):
        x = sx * 0.15
        pan = f.split(name, (x, 0.36, 0.0))
        for k in (-1.0, 1.0):
            bar(pan, 'brass', (x, 0.36, 0.0), (x + k * 0.045, 0.22 - drop, 0.0), 0.004, 0.004)
        revolve(pan, 'brass', (x, 0.205 - drop, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.05, 0.015), (0.0, 0.01)], 9 if f.detail == 0 else 6)
        if sx > 0:
            sphere(pan, 'guano', (0.15, 0.225, 0.0), 0.016, 6)


@piece('shop_bell', (0.1, 0.1, 0.1), 'a brass service bell with a turned handle')
def shop_bell(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('brass', (-0.045, 0.0, -0.045), (0.045, 0.115, 0.045)))
        return
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.045, 0.008), (0.03, 0.04), (0.012, 0.06), (0.012, 0.07), (0.0, 0.075)], 10 if f.detail == 0 else 6)
    if f.detail == 0:
        revolve(f, 'brass', (0.0, 0.075, 0.0), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.03), (0.02, 0.035), (0.0, 0.04)], 6)


@piece('shop_ledger', (0.5, 0.05, 0.3), 'an open ledger on the counter, ruled in two columns, a pen and an inkwell beside it')
def shop_ledger(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('parchment', (-0.2, 0.0, -0.15), (0.2, 0.05, 0.15)))
        return
    box(f, 'leather', (-0.2, 0.0, -0.15), (0.2, 0.025, 0.15), bevel=0.004, grain=0)
    for sx in (-1.0, 1.0):
        box(f, 'parchment', (min(0.0, sx * 0.19), 0.025, -0.14), (max(0.0, sx * 0.19), 0.05, 0.14), grain=0)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            for k in range(2):
                x = sx * (0.04 + 0.075 * k + 0.02)
                f.quad('plain_dark', (x - 0.004, 0.0505, -0.12), (x + 0.004, 0.0505, -0.12), (x + 0.004, 0.0505, 0.12), (x - 0.004, 0.0505, 0.12))
        bar(f, 'oak_dark', (0.23, 0.01, 0.1), (0.3, 0.012, -0.12), 0.008, 0.008)
        revolve(f, 'jar_glass', (0.25, 0.0, 0.1), [(0.0, 0.0), (0.025, 0.0), (0.025, 0.04), (0.012, 0.05)], 7)


@piece('shop_case_rings', (0.6, 0.22, 0.34), 'a glass-fronted case of velvet trays for rings and amulets')
def shop_case_rings(f: Frame) -> None:
    w, h, d = 0.6, 0.22, 0.34
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, 0.06, d / 2)), ('jar_glass', (-w / 2, 0.06, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, 0.07, d / 2), bevel=0.006, grain=0)
    box(f, 'velvet_red', (-w / 2 + 0.02, 0.07, -d / 2 + 0.02), (w / 2 - 0.02, 0.085, d / 2 - 0.02))
    for sx in (-1.0, 1.0):
        box(f, 'oak_dark', (sx * w / 2 - 0.012, 0.07, -d / 2), (sx * w / 2 + 0.012, h, d / 2), grain=1)
    f.quad('jar_glass', (-w / 2, 0.07, d / 2), (w / 2, 0.07, d / 2), (w / 2, h, d / 2), (-w / 2, h, d / 2))
    f.quad('jar_glass', (w / 2, 0.07, d / 2), (-w / 2, 0.07, d / 2), (-w / 2, h, d / 2), (w / 2, h, d / 2))
    f.quad('jar_glass', (-w / 2, h, d / 2), (w / 2, h, d / 2), (w / 2, h, -d / 2), (-w / 2, h, -d / 2))
    f.quad('jar_glass', (w / 2, h, d / 2), (-w / 2, h, d / 2), (-w / 2, h, -d / 2), (w / 2, h, -d / 2))
    f.quad('oak_dark', (-w / 2, 0.07, -d / 2), (-w / 2, h, -d / 2), (w / 2, h, -d / 2), (w / 2, 0.07, -d / 2))
    box(f, 'brass', (-0.03, 0.0, d / 2 - 0.004), (0.03, 0.05, d / 2 + 0.008))


#: The logs on the fire, each as the two ends of its length (across the hearth, up, out) and its radius: two on the dogs and three leaning over them.
_LOGS = (
    ((-0.39, 0.1, -0.15), (0.37, 0.11, -0.12), 0.062),
    ((-0.36, 0.1, 0.15), (0.39, 0.1, 0.13), 0.056),
    ((-0.31, 0.14, 0.2), (0.1, 0.25, -0.17), 0.048),
    ((0.33, 0.14, 0.19), (-0.08, 0.23, -0.18), 0.044),
    ((0.02, 0.12, 0.24), (0.14, 0.27, -0.11), 0.036),
)


def _log(f: Frame, start: tuple[float, float, float], end: tuple[float, float, float], radius: float, rng: np.random.Generator) -> None:
    """A burnt log from ``start`` to ``end``: a crooked, swelling and shrinking stick of char with a glowing face where it broke at each end."""
    count = 8 if f.detail == 0 else 6
    t = np.linspace(0.0, 1.0, 9)
    path = np.asarray(start) + (np.asarray(end) - np.asarray(start)) * t[:, None] + rng.uniform(-0.006, 0.006, (len(t), 3))
    radii = radius * rng.uniform(0.82, 1.14, len(t))
    radii[[0, -1]] *= 0.82
    tube(f, 'fire_charwood', list(path), radii.tolist(), count=count, ends=False)
    _, across, other = frames_along(path)
    angles = np.linspace(0.0, 2.0 * math.pi, count + 1)[:-1]
    for k, facing in ((0, path[0] - path[1]), (-1, path[-1] - path[-2])):
        ring_ = path[k] + radii[k] * (np.cos(angles)[:, None] * across[k] + np.sin(angles)[:, None] * other[k])
        if float(np.dot(np.cross(ring_[1] - ring_[0], ring_[2] - ring_[0]), facing)) < 0.0:
            ring_ = ring_[::-1]
        f.polygon('fire_embers', [tuple(v) for v in ring_])


def _knobbly(factors: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """The uneven radius of a lump of charcoal, as :func:`ellipsoid`'s ``bumps``: ``factors`` dealt out over its points."""
    return lambda directions: np.resize(factors, len(directions))


def _bed_height(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """How high the heap of embers stands at ``(x, z)``: a low mound that thins to nothing at its edges."""
    return 0.012 + 0.07 * np.clip(1.0 - (x / 0.43) ** 4, 0.0, 1.0) * np.clip(1.0 - (z / 0.27) ** 2, 0.0, 1.0)


@piece('shop_fire', (0.86, 0.4, 0.68), 'charred logs crossed on iron firedogs over a heap of glowing coals and ash, for the fireplace; the flames are particles the shop stands over it')
def shop_fire(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('fire_embers', (-0.43, 0.0, -0.27), (0.43, 0.1, 0.27)), ('fire_charwood', (-0.36, 0.1, -0.16), (0.36, 0.3, 0.16)))
        return
    rng = seeded('shop_fire')
    for sz in (-1.0, 1.0):
        bar(f, 'iron', (-0.4, 0.02, sz * 0.32), (0.4, 0.02, sz * 0.32), 0.04, 0.03)
        bar(f, 'iron', (-0.4, 0.02, sz * 0.32), (-0.4, 0.4, sz * 0.32), 0.04, 0.03)
        bar(f, 'iron', (0.4, 0.02, sz * 0.32), (0.4, 0.4, sz * 0.32), 0.04, 0.03)
    nx, nz = (18, 10) if f.detail == 0 else (8, 4)
    x, z = np.meshgrid(np.linspace(-0.43, 0.43, nx + 1), np.linspace(-0.27, 0.27, nz + 1), indexing='ij')
    inner = np.zeros_like(x)
    inner[1:-1, 1:-1] = 1.0
    y = _bed_height(x, z) + inner * rng.uniform(-0.012, 0.016, x.shape)
    # the heap's outline: rounded at the corners and ragged round the rim
    ragged = 1.0 - (1.0 - inner) * rng.uniform(0.0, 0.14, x.shape)
    outline = np.stack([x * (1.0 - 0.14 * (z / 0.27) ** 2) * ragged, y, z * (1.0 - 0.45 * (x / 0.43) ** 4) * ragged], axis=2)
    skin(f, 'fire_embers', outline, around=np.array([0.0, -5.0, 0.0]))
    for start, end, radius in _LOGS:
        _log(f, start, end, radius, rng)
    # loose coals, mostly toward the front where they have rolled from the logs
    for k in range(18 if f.detail == 0 else 5):
        cx, cz = float(rng.uniform(-0.37, 0.37)), float(rng.uniform(-0.06, 0.25))
        size = float(rng.uniform(0.018, 0.04))
        ellipsoid(f, 'fire_embers' if k % 3 else 'fire_charwood', (cx, float(_bed_height(np.array(cx), np.array(cz))) + size * 0.4, cz), (size, size * 0.7, size * 0.9),
                  count=6, rows=3, bumps=_knobbly(rng.uniform(0.65, 1.25, 28)))


def _lantern(f: Frame, glow: str) -> None:
    """A magic lantern: an iron cap and chain, a glass globe lit from within in ``glow``, an iron cage and a hanging foot; its lowest point is at the origin."""
    if f.detail >= 2:
        massing(f, (glow, (-0.1, 0.0, -0.1), (0.1, 0.22, 0.1)), ('iron', (-0.02, 0.22, -0.02), (0.02, 0.62, 0.02)))
        return
    n = 10 if f.detail == 0 else 6
    revolve(f, 'iron', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.045, 0.03), (0.0, 0.03)], n)
    sphere(f, glow, (0.0, 0.11, 0.0), 0.095, n, squash=1.1)
    revolve(f, 'iron', (0.0, 0.22, 0.0), [(0.07, 0.0), (0.04, 0.03), (0.025, 0.06), (0.0, 0.06)], n)
    if f.detail == 0:
        for k in range(6):
            a = 2 * math.pi * k / 6
            bar(f, 'iron', (0.035 * math.cos(a), 0.03, 0.035 * math.sin(a)), (0.062 * math.cos(a), 0.22, 0.062 * math.sin(a)), 0.01, 0.01)
    chain(f, (0.0, 0.28, 0.0), (0.0, 0.62, 0.0), link=0.035)


for _colour in ('teal', 'violet', 'amber', 'green'):
    piece('lantern_' + _colour, (0.19, 0.62, 0.19), 'a magic lantern of %s glass hanging on a chain; its lowest point is at the origin' % _colour)(partial(_lantern, glow='glint_' + _colour))


@piece('shop_rug', (2.0, 0.06, 1.49), 'a worn rug with one corner turned back over a scorched ring on the boards')
def shop_rug(f: Frame) -> None:
    w, d = 2.0, 1.3
    f.quad('rug_rag', (-w / 2, 0.012, d / 2), (w / 2, 0.012, d / 2), (w / 2, 0.012, -d / 2), (-w / 2, 0.012, -d / 2), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    if f.detail >= 2:
        return
    # the scorched ring under the turned corner, and the corner itself lying over
    n = 20 if f.detail == 0 else 10
    centre = (0.62, 0.003, 0.5)
    ring = [(centre[0] + 0.34 * math.cos(2 * math.pi * k / n), 0.003, centre[2] + 0.34 * math.sin(2 * math.pi * k / n)) for k in range(n)]
    f.polygon('scorch', ring[::-1])
    if f.detail == 0:
        for k in range(8):
            a = 2 * math.pi * k / 8
            bar(f, 'scorch', (centre[0] + 0.14 * math.cos(a), 0.004, centre[2] + 0.14 * math.sin(a)), (centre[0] + 0.26 * math.cos(a + 0.4), 0.004, centre[2] + 0.26 * math.sin(a + 0.4)), 0.012, 0.002)
    f.quad('rug_rag', (0.2, 0.013, d / 2), (w / 2, 0.013, d / 2), (w / 2, 0.06, d / 2 - 0.04), (0.2, 0.06, d / 2 - 0.04), uv=[(0.6, 1.0), (1.0, 1.0), (1.0, 0.95), (0.6, 0.95)])


@piece('shop_stool', (0.35, 0.65, 0.35), 'a tall three-legged stool for the keeper behind the counter')
def shop_stool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.17, 0.0, -0.17), (0.17, 0.65, 0.17)))
        return
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.5
        bar(f, 'oak_dark', (0.1 * math.cos(a), 0.0, 0.1 * math.sin(a)), (0.05 * math.cos(a), 0.62, 0.05 * math.sin(a)), 0.035, 0.035)
    revolve(f, 'oak_mid', (0.0, 0.6, 0.0), [(0.0, 0.0), (0.17, 0.0), (0.17, 0.04), (0.0, 0.04)], 10 if f.detail == 0 else 6)
