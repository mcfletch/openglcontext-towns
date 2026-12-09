"""The fittings of the shop room: the counter and its flap, the shelves, the curiosity cabinet, the till, scales, bell and ledger, the glass case of rings, the fire, the magic lanterns and the rug.

Each is a piece of :mod:`opengl_towns.heroes.furnishings_shop` standing on the floor with its front toward +z; a hanging piece has its lowest point at its origin.
"""
from __future__ import annotations

import math
from functools import partial

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar, box, chain, massing, obox, revolve
from opengl_towns.heroes.furnishings_shop import piece, sphere

__all__ = ['COUNTER_LENGTH', 'COUNTER_HEIGHT', 'SHELF_BAY']

#: The counter's length and height, and the width of one bay of the shop's shelves.
COUNTER_LENGTH = 4.2
COUNTER_HEIGHT = 1.0
SHELF_BAY = 1.225
COUNTER_DEPTH = 0.65


@piece('shop_counter', (COUNTER_LENGTH, COUNTER_HEIGHT + 0.05, COUNTER_DEPTH + 0.1), 'the heavy carved counter: panelled front under a worn top, a kick rail, brass corner caps')
def shop_counter(f: Frame) -> None:
    w, d, h = COUNTER_LENGTH, COUNTER_DEPTH, COUNTER_HEIGHT
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)), ('bar_top', (-w / 2 - 0.02, h, -d / 2 - 0.05), (w / 2 + 0.02, h + 0.05, d / 2 + 0.05)))
        return
    # the carcass and the top, which overhangs a little toward the customers
    box(f, 'oak_dark', (-w / 2 + 0.05, 0.08, -d / 2), (w / 2 - 0.05, h - 0.02, d / 2 - 0.05), grain=0)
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


@piece('shop_till', (0.31, 0.21, 0.31), 'a brass-bound cash box with its lid up and coins in it')
def shop_till(f: Frame) -> None:
    box(f, 'oak_dark', (-0.15, 0.0, -0.11), (0.15, 0.13, 0.11), bevel=0.006, grain=0)
    if f.detail >= 2:
        return
    box(f, 'brass', (-0.155, 0.0, -0.115), (-0.14, 0.13, 0.115))
    box(f, 'brass', (0.14, 0.0, -0.115), (0.155, 0.13, 0.115))
    obox(f, 'oak_dark', (0.0, 0.17, -0.1), np.array([[1.0, 0.0, 0.0], [0.0, 0.95, 0.31], [0.0, -0.31, 0.95]]), (0.15, 0.005, 0.1))
    for k in range(4 if f.detail == 0 else 2):
        box(f, 'gold', (-0.1 + k * 0.045, 0.13, -0.05), (-0.065 + k * 0.045, 0.138, -0.02 + 0.02 * (k % 2)))


@piece('shop_scales', (0.34, 0.42, 0.14), 'a brass balance on a turned foot, a pan at each end of the beam, one weighing a small black thing')
def shop_scales(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('brass', (-0.17, 0.0, -0.07), (0.17, 0.42, 0.07)))
        return
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.05, 0.02), (0.015, 0.05), (0.012, 0.36), (0.0, 0.37)], 8 if f.detail == 0 else 5)
    bar(f, 'brass', (-0.15, 0.35, 0.0), (0.15, 0.37, 0.0), 0.012, 0.012)
    for sx, drop in ((-1.0, 0.0), (1.0, 0.03)):
        x = sx * 0.15
        for k in (-1.0, 1.0):
            bar(f, 'brass', (x, 0.36, 0.0), (x + k * 0.045, 0.22 - drop, 0.0), 0.004, 0.004)
        revolve(f, 'brass', (x, 0.205 - drop, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.05, 0.015), (0.0, 0.01)], 9 if f.detail == 0 else 6)
    sphere(f, 'guano', (0.15, 0.225, 0.0), 0.016, 6)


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


def _tongue(f: Frame, material: str, x: float, y: float, z: float, height: float, width: float, angle: float) -> None:
    """A flame tongue: a teardrop card standing at ``(x, y, z)`` turned ``angle`` about the vertical, drawn from both sides."""
    c, s = math.cos(angle), math.sin(angle)
    outline = [(-0.5, 0.0), (0.5, 0.0), (0.62, 0.22), (0.38, 0.55), (0.12, 0.82), (0.0, 1.0), (-0.12, 0.8), (-0.4, 0.5), (-0.6, 0.2)]
    pts = [(x + c * u * width, y + v * height, z + s * u * width) for u, v in outline]
    f.polygon(material, pts)
    f.polygon(material, pts[::-1])


@piece('shop_fire', (1.0, 0.6, 0.6), 'round logs on iron firedogs over a bed of embers, with orange flame tongues, for the fireplace')
def shop_fire(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('tavern_ember', (-0.4, 0.0, -0.25), (0.4, 0.5, 0.25)))
        return
    for sz in (-1.0, 1.0):
        bar(f, 'iron', (-0.4, 0.02, sz * 0.32), (0.4, 0.02, sz * 0.32), 0.04, 0.03)
        bar(f, 'iron', (-0.4, 0.02, sz * 0.32), (-0.4, 0.4, sz * 0.32), 0.04, 0.03)
        bar(f, 'iron', (0.4, 0.02, sz * 0.32), (0.4, 0.4, sz * 0.32), 0.04, 0.03)
    box(f, 'tavern_ember', (-0.45, 0.0, -0.28), (0.45, 0.07, 0.28))
    n = 9 if f.detail == 0 else 6
    # two logs on the dogs and one across them, each ending in a pale cut face
    for z, y, r in ((-0.15, 0.11, 0.06), (0.17, 0.11, 0.065), (0.0, 0.2, 0.055)):
        revolve(f, 'oak_dark', (-0.42, y, z), [(0.0, 0.0), (r, 0.0), (r, 0.84), (0.0, 0.84)], n, axis=(1.0, 0.0, 0.0), materials=['oak_mid', 'oak_dark', 'oak_mid'])
    if f.detail == 0:
        for z, y in ((-0.15, 0.17), (0.17, 0.176)):
            box(f, 'ws_char', (-0.38, y, z - 0.03), (0.38, y + 0.008, z + 0.03))
    count = 5 if f.detail == 0 else 3
    for k in range(count):
        x = -0.3 + 0.6 * k / max(count - 1, 1)
        h = 0.3 + 0.14 * (1.0 - abs(2.0 * k / max(count - 1, 1) - 1.0)) + 0.03 * (k % 2)
        for a in ((0.0, 1.2) if f.detail == 0 else (0.6,)):
            _tongue(f, 'fire_orange', x, 0.14, 0.0 if f.detail else 0.04 * (k % 3 - 1), h, 0.14, a)
            if f.detail == 0:
                _tongue(f, 'flame', x, 0.14, 0.04 * (k % 3 - 1), h * 0.55, 0.07, a)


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
