"""The family's room: a carved double bed, a boy's trundle and his toys, a thief's pegboard of tools, a map table, a worn shield, a shelf of ledgers and a wyvern's claw, a stove, herbs, laundry, a cat's basket, layered rugs."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    band,
    bar,
    box,
    face,
    furnishing,
    massing,
    nail,
    relief_panel,
    revolve,
    sheet,
    turned_leg,
)
from openglcontext_towns.heroes.furnishings_vessels import bottle, bowl, candle, jug, mug

#: The pieces of the family's room, for the furnishings test's allowance.
FAMILY_PIECES = ('bed_double', 'trundle_bed', 'footlocker', 'toys_heap', 'rogue_corner', 'dressing_table', 'map_table', 'weapon_stand', 'bookcase_curios',
                 'herb_stand', 'laundry_line', 'cat_basket', 'stove_small', 'rug_braided', 'rug_rag', 'dish_dresser')

BODY, TRIM = 'oak_mid', 'oak_dark'


def sides(f: Frame, n: int) -> int:
    """How many sides a small round part gets at this level of detail."""
    return n if f.detail == 0 else max(4, n // 2)


def shifted(f: Frame, dx: float, dy: float, dz: float) -> Frame:
    """A frame on the same mesh whose origin is moved by ``(dx, dy, dz)``, for drawing a part built about another origin."""
    return Frame(f.mesh, f.point((dx, dy, dz)), f.yaw, None, detail=f.detail)


def cloth(f: Frame, material: str, x0: float, x1: float, z0: float, z1: float, y: float, sag: float = 0.0, *, grid: int = 4, uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> None:
    """A cloth lying flat at height ``y`` over ``x0``..``x1`` and ``z0``..``z1``, dipping ``sag`` in the middle; a single quad at coarse detail."""
    n = grid if f.detail == 0 else 1
    pts = np.zeros((n + 1, n + 1, 3))
    for i in range(n + 1):
        for j in range(n + 1):
            u, v = i / n, j / n
            pts[i, j] = (x0 + (x1 - x0) * u, y - sag * math.sin(math.pi * u) * math.sin(math.pi * v), z1 + (z0 - z1) * v)
    sheet(f, material, pts, uv, facing=np.array([0.0, 1.0, 0.0]))


@furnishing('bed_double', (1.7, 1.35, 2.12), 'a carved double bed: a headboard with a wyvern panel and acorn finials, a low footboard, a patchwork quilt over a wool blanket, three pillows')
def bed_double(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.85, 0.0, -1.075), (0.85, 1.45, -0.99)), (BODY, (-0.85, 0.35, -0.99), (0.85, 0.7, 1.075)), (BODY, (-0.85, 0.0, 0.99), (0.85, 0.8, 1.075)),
                ('quilt_patch', (-0.8, 0.7, -0.3), (0.8, 0.8, 1.0)))
        return
    for sx in (-1, 1):
        x = sx * 0.8
        turned_leg(f, BODY, x, -1.03, 0.0, 1.2, 0.05, count=10 if f.detail == 0 else 6)
        box(f, BODY, (x - 0.045, 0.0, 0.99 - 0.045), (x + 0.045, 0.85, 0.99 + 0.045), bevel=0.008, grain=1)
        revolve(f, TRIM, (x, 1.2, -1.03), [(0.0, 0.0), (0.045, 0.0), (0.05, 0.06), (0.03, 0.12), (0.0, 0.14)], sides(f, 8))
        bar(f, BODY, (x, 0.42, -1.0), (x, 0.42, 1.0), 0.06, 0.13, bevel=0.01)
    bar(f, BODY, (-0.8, 0.42, 0.99), (0.8, 0.42, 0.99), 0.06, 0.13, bevel=0.01)
    box(f, BODY, (-0.75, 0.9, -1.075), (0.75, 1.3, -0.99), bevel=0.008, grain=1)
    relief_panel(f, 'relief_wyvern', 0.0, 1.0, -0.985, 0.4, frame_material=TRIM, moulding=0.035, depth=0.004)
    box(f, TRIM, (-0.85, 1.2, -1.08), (0.85, 1.32, -0.98), bevel=0.012, grain=0)
    box(f, BODY, (-0.76, 0.5, 0.98), (0.76, 0.78, 1.04), bevel=0.01, grain=0)
    band(f, -0.72, 0.72, 0.56, 0.72, 1.0405)
    # slats, mattress, blanket, quilt and pillows
    box(f, 'oak_weathered', (-0.78, 0.46, -0.98), (0.78, 0.5, 0.98), grain=2)
    box(f, 'linen', (-0.77, 0.5, -0.97), (0.77, 0.66, 0.97), bevel=0.05, grain=2)
    box(f, 'wool_grey', (-0.8, 0.66, -0.35), (0.8, 0.72, 1.0), bevel=0.02, grain=2)
    cloth(f, 'quilt_patch', -0.82, 0.82, -0.2, 1.02, 0.77, 0.02, uv=(0.0, 0.0, 1.4, 1.0))
    for x in (-0.4, 0.0, 0.4):
        box(f, 'linen', (x - 0.2, 0.67, -0.92), (x + 0.2, 0.86, -0.5), bevel=0.06, grain=0)
    for sx in (-1, 1):
        box(f, 'quilt_patch', (sx * 0.82 - (0.0 if sx > 0 else 0.03), 0.55, -0.2), (sx * 0.82 + (0.03 if sx > 0 else 0.0), 0.77, 1.02), grain=2)
    box(f, 'wool_red', (-0.8, 0.77, 0.7), (0.8, 0.8, 1.04), bevel=0.012, grain=0)


@furnishing('trundle_bed', (0.9, 0.7, 1.6), 'a boy-sized low bed with a straw tick, a blue wool blanket, a small pillow and a stuffed beast')
def trundle_bed(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.45, 0.0, -0.8), (0.45, 0.3, 0.8)), ('wool_grey', (-0.4, 0.3, -0.7), (0.4, 0.45, 0.8)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, BODY, (sx * 0.41 - 0.04, 0.0, sz * 0.76 - 0.04), (sx * 0.41 + 0.04, 0.3, sz * 0.76 + 0.04), bevel=0.006, grain=1)
    box(f, BODY, (-0.45, 0.14, -0.8), (-0.37, 0.3, 0.8), bevel=0.008, grain=2)
    box(f, BODY, (0.37, 0.14, -0.8), (0.45, 0.3, 0.8), bevel=0.008, grain=2)
    box(f, BODY, (-0.45, 0.14, -0.8), (0.45, 0.3, -0.72), bevel=0.008, grain=0)
    box(f, BODY, (-0.45, 0.14, 0.72), (0.45, 0.3, 0.8), bevel=0.008, grain=0)
    box(f, 'hay', (-0.37, 0.18, -0.72), (0.37, 0.32, 0.72), bevel=0.04, grain=2)
    box(f, 'wool_grey', (-0.38, 0.32, -0.15), (0.38, 0.4, 0.75), bevel=0.025, grain=2)
    cloth(f, 'quilt_patch', -0.39, 0.39, 0.0, 0.76, 0.41, 0.015, uv=(0.0, 0.0, 0.7, 0.8))
    box(f, 'linen', (-0.18, 0.34, -0.7), (0.18, 0.44, -0.4), bevel=0.04, grain=0)
    # the stuffed beast: a sack body, a head and two ears
    revolve(f, 'wool_red', (0.1, 0.41, -0.1), [(0.0, 0.0), (0.09, 0.0), (0.11, 0.07), (0.07, 0.14), (0.0, 0.15)], sides(f, 8))
    revolve(f, 'wool_red', (0.1, 0.56, -0.1), [(0.0, 0.0), (0.06, 0.0), (0.065, 0.05), (0.04, 0.1), (0.0, 0.11)], sides(f, 8))
    if f.detail == 0:
        for dx in (-0.03, 0.03):
            revolve(f, 'wool_red', (0.1 + dx, 0.66, -0.1), [(0.0, 0.0), (0.015, 0.0), (0.0, 0.05)], 5)


@furnishing('footlocker', (1.15, 0.57, 0.58), 'an oak chest with a rounded lid, three iron bands, a hasp and rope handles, scuffed pale at the corners')
def footlocker(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.55, 0.0, -0.275), (0.55, 0.58, 0.275)))
        return
    box(f, BODY, (-0.55, 0.04, -0.275), (0.55, 0.38, 0.275), bevel=0.012, grain=0)
    box(f, TRIM, (-0.57, 0.0, -0.29), (0.57, 0.06, 0.29), bevel=0.01, grain=0)
    # the lid: a half-round of staves along the chest, seven at the finest level
    staves = 7 if f.detail == 0 else 3
    for i in range(staves):
        a0, a1 = math.pi * i / staves, math.pi * (i + 1) / staves
        rim = [np.array([x, 0.38 + 0.2 * math.sin(a), 0.275 * math.cos(a)]) for x, a in ((-0.55, a0), (-0.55, a1), (0.55, a1), (0.55, a0))]
        face(f, BODY, rim, np.array([0.0, math.sin((a0 + a1) / 2), math.cos((a0 + a1) / 2)]), u_axis=np.array([1.0, 0.0, 0.0]))
    for x in (-0.38, 0.0, 0.38):
        box(f, 'iron', (x - 0.035, 0.0, 0.27), (x + 0.035, 0.4, 0.29), grain=1)
        nail(f, (x, 0.12, 0.292), size=0.016)
    box(f, 'iron', (-0.04, 0.3, 0.275), (0.04, 0.46, 0.3), grain=1)
    for sx in (-1, 1):
        bar(f, 'rope_silk', (sx * 0.56, 0.3, -0.08), (sx * 0.56, 0.3, 0.08), 0.03, 0.02)


@furnishing('toys_heap', (0.7, 0.14, 0.5), "a boy's toys on the boards: a wooden wyvern with painted wings, a wooden sword, a spinning top, a rag doll and three blocks")
def toys_heap(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.3, 0.0, -0.2), (0.3, 0.1, 0.2)))
        return
    # the wyvern: a body, a neck and head, two wings on a spine, a tail
    bar(f, 'oak_red', (-0.1, 0.05, 0.0), (0.12, 0.05, 0.0), 0.06, 0.07, bevel=0.01)
    bar(f, 'oak_red', (0.12, 0.05, 0.0), (0.2, 0.12, 0.0), 0.03, 0.03)
    box(f, 'oak_red', (0.19, 0.1, -0.02), (0.25, 0.14, 0.02), grain=0)
    bar(f, 'oak_red', (-0.1, 0.05, 0.0), (-0.26, 0.03, 0.04), 0.025, 0.02)
    for s in (-1, 1):
        face(f, 'wool_red', [np.array(p) for p in ((0.0, 0.07, s * 0.02), (0.07, 0.07, s * 0.02), (0.03, 0.13, s * 0.15), (-0.06, 0.1, s * 0.16))], np.array([0.0, 1.0, 0.0]))
    # the sword
    bar(f, 'oak_weathered', (-0.3, 0.012, 0.2), (0.0, 0.012, 0.15), 0.035, 0.012)
    bar(f, 'oak_dark', (-0.3, 0.012, 0.2), (-0.34, 0.012, 0.21), 0.04, 0.02)
    bar(f, 'oak_dark', (-0.27, 0.012, 0.17), (-0.26, 0.012, 0.24), 0.02, 0.02)
    # the top
    revolve(f, 'oak_red', (0.22, 0.0, 0.18), [(0.0, 0.0), (0.012, 0.02), (0.05, 0.06), (0.05, 0.075), (0.015, 0.09), (0.01, 0.12)], sides(f, 10))
    # the doll
    box(f, 'linen', (-0.12, 0.0, -0.22), (-0.04, 0.02, -0.0), grain=2)
    box(f, 'wool_red', (-0.12, 0.02, -0.18), (-0.04, 0.045, -0.08), bevel=0.006, grain=2)
    revolve(f, 'linen', (-0.08, 0.0, -0.22), [(0.0, 0.0), (0.03, 0.01), (0.03, 0.03), (0.0, 0.05)], 8)
    for k, (x, z) in enumerate(((0.3, -0.12), (0.34, -0.06), (0.32, -0.09))):
        box(f, ('oak_red', 'oak_mid', 'oak_weathered')[k], (x - 0.025, 0.0 + 0.05 * (k == 2), z - 0.025), (x + 0.025, 0.05 + 0.05 * (k == 2), z + 0.025), bevel=0.003, grain=1)


def boot(f: Frame, x: float, y: float, z: float, yaw: float = 0.0) -> None:
    """A leather boot standing on ``(x, y, z)`` with its toe along the turn ``yaw`` from +z: a shaft and a foot."""
    c, s = math.cos(yaw), math.sin(yaw)

    def at(along: float, up: float) -> np.ndarray:
        return np.array([x + along * s, y + up, z + along * c])

    bar(f, 'leather', at(-0.03, 0.04), at(-0.03, 0.3), 0.075, 0.075, bevel=0.008)
    bar(f, 'leather_black', at(-0.04, 0.04), at(0.1, 0.04), 0.08, 0.07, bevel=0.008)


@furnishing('rogue_corner', (1.3, 2.1, 0.36), "Mirelle's corner: a pegboard of lockpicks, a leather tool roll, daggers on pegs and a hooded cloak, with two pairs of boots below")
def rogue_corner(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.65, 0.8, -0.2), (0.65, 2.1, -0.14)), ('leather', (-0.2, 1.0, -0.14), (0.2, 1.7, 0.0)), (BODY, (-0.65, 0.0, -0.2), (0.65, 0.3, 0.1)))
        return
    for sx in (-1, 1):
        box(f, BODY, (sx * 0.62 - 0.04, 0.0, -0.2), (sx * 0.62 + 0.04, 2.1, -0.12), bevel=0.008, grain=1)
    box(f, TRIM, (-0.62, 0.8, -0.18), (0.62, 2.04, -0.14), grain=0)
    box(f, BODY, (-0.66, 2.04, -0.21), (0.66, 2.1, -0.1), bevel=0.01, grain=0)
    box(f, BODY, (-0.62, 0.8, -0.2), (0.62, 0.86, -0.1), bevel=0.01, grain=0)
    # a pale patch of leather worn on the boards, and the pegs
    for k in range(7):
        x = -0.54 + k * 0.18
        bar(f, BODY, (x, 1.78, -0.14), (x, 1.78, -0.01), 0.025, 0.025, bevel=0.003)
    # daggers: blade, guard, grip, pommel, hanging point-down on pairs of pegs
    for k in range(4):
        x = -0.5 + k * 0.17
        bar(f, 'steel_bright', (x, 1.1, -0.1), (x, 1.46, -0.1), 0.035, 0.008, up=(0.0, 0.0, 1.0))
        bar(f, 'brass', (x - 0.035, 1.47, -0.1), (x + 0.035, 1.47, -0.1), 0.012, 0.015)
        bar(f, 'leather_black', (x, 1.47, -0.1), (x, 1.62, -0.1), 0.02, 0.02)
        revolve(f, 'brass', (x, 1.62, -0.1), [(0.0, 0.0), (0.014, 0.0), (0.012, 0.02), (0.0, 0.025)], 6)
    # lockpicks: a fan of thin bars from a ring on a peg, and the leather roll
    for k in range(6):
        a = -0.5 + k * 0.2
        bar(f, 'steel_blued', (0.12, 1.92, -0.1), (0.12 + 0.12 * math.sin(a), 1.92 - 0.2 * math.cos(a), -0.1), 0.006, 0.004)
    revolve(f, 'iron', (0.12, 1.92, -0.12), [(0.02, 0.0), (0.03, 0.005), (0.02, 0.01)], 8, axis=(0.0, 0.0, 1.0))
    box(f, 'leather_stitched', (0.02, 1.0, -0.12), (0.3, 1.22, -0.07), bevel=0.012, grain=1)
    # the hooded cloak on the end peg: a hood, then folds falling to the shelf
    hood = [(0.0, 0.0), (0.09, 0.0), (0.12, 0.08), (0.08, 0.17), (0.0, 0.2)]
    revolve(f, 'wool_grey', (-0.5, 1.64, -0.04), hood, sides(f, 10))
    for k in range(5 if f.detail == 0 else 2):
        x = -0.6 + k * 0.05
        face(f, 'wool_grey', [np.array(p) for p in ((x, 1.64, -0.06), (x + 0.07, 1.64, -0.06), (x + 0.08, 0.92 + 0.03 * k, 0.0), (x - 0.01, 0.92, 0.0))], np.array([0.0, 0.0, 1.0]))
    # the boots on the shelf and a pair on the floor
    box(f, BODY, (-0.62, 0.28, -0.2), (0.62, 0.32, 0.12), bevel=0.01, grain=0)
    for k, x in enumerate((-0.4, -0.28, 0.2, 0.34)):
        boot(f, x, 0.32, -0.02, 0.2 * (k % 2))
    for x in (-0.62, 0.62):
        box(f, BODY, (x - 0.03, 0.0, 0.0), (x + 0.03, 0.3, 0.1), grain=1)
    for k, x in enumerate((-0.15, 0.05)):
        boot(f, x, 0.0, 0.05, 0.4 + 0.1 * k)


@furnishing('dressing_table', (1.0, 1.52, 0.5), 'a table with a drawer, turned legs and a small standing mirror in a carved frame, a brush and comb, a jewel box and a candle')
def dressing_table(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.5, 0.0, -0.25), (0.5, 0.78, 0.25)), (TRIM, (-0.2, 0.78, -0.25), (0.2, 1.55, -0.2)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            turned_leg(f, BODY, sx * 0.44, sz * 0.2, 0.0, 0.72, 0.03, count=8 if f.detail == 0 else 5)
    box(f, BODY, (-0.5, 0.72, -0.25), (0.5, 0.77, 0.25), bevel=0.01, grain=0)
    box(f, TRIM, (-0.42, 0.6, -0.22), (0.42, 0.72, 0.22), bevel=0.006, grain=0)
    box(f, BODY, (-0.38, 0.62, 0.22), (0.38, 0.7, 0.235), bevel=0.004, grain=0)
    nail(f, (0.0, 0.66, 0.24), size=0.03, material='brass')
    # the mirror: a polished plate in a frame on a swivel
    box(f, TRIM, (-0.2, 0.9, -0.22), (0.2, 1.52, -0.19), bevel=0.01, grain=1)
    f.quad('steel_bright', (-0.16, 0.94, -0.188), (0.16, 0.94, -0.188), (0.16, 1.48, -0.188), (-0.16, 1.48, -0.188))
    bar(f, TRIM, (-0.2, 0.78, -0.2), (-0.2, 1.2, -0.2), 0.04, 0.04)
    bar(f, TRIM, (0.2, 0.78, -0.2), (0.2, 1.2, -0.2), 0.04, 0.04)
    bar(f, 'candle', (0.25, 0.78, 0.0), (0.4, 0.78, 0.05), 0.04, 0.012)
    bar(f, 'wool_red', (-0.4, 0.775, 0.1), (-0.3, 0.775, 0.1), 0.02, 0.01)
    box(f, 'brass', (-0.4, 0.77, -0.1), (-0.22, 0.83, 0.02), bevel=0.004, grain=0)
    candle(f, 0.3, 0.77, -0.1)


@furnishing('map_table', (1.4, 1.3, 0.93), 'a drafting table with a sloped top under a hand-drawn map pinned and weighted with a pewter cup, an inkwell and a dagger, and a second map on a board behind')
def map_table(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.7, 0.0, -0.45), (0.7, 0.9, 0.45)), (TRIM, (-0.55, 0.9, -0.45), (0.55, 1.3, -0.4)))
        return
    for sx in (-1, 1):
        box(f, BODY, (sx * 0.6 - 0.05, 0.0, -0.4), (sx * 0.6 + 0.05, 0.9, -0.3), bevel=0.01, grain=1)
        box(f, BODY, (sx * 0.6 - 0.05, 0.0, 0.3), (sx * 0.6 + 0.05, 0.75, 0.4), bevel=0.01, grain=1)
        bar(f, BODY, (sx * 0.6, 0.2, -0.35), (sx * 0.6, 0.2, 0.35), 0.05, 0.05, bevel=0.006)
    # the sloped top: high at the back, 0.15 m over its depth
    p = [np.array(c) for c in ((-0.7, 0.75, 0.45), (0.7, 0.75, 0.45), (0.7, 0.9, -0.45), (-0.7, 0.9, -0.45))]
    face(f, BODY, p, np.array([0.0, 1.0, 0.1]), u_axis=np.array([1.0, 0.0, 0.0]))
    box(f, TRIM, (-0.7, 0.6, -0.46), (0.7, 0.75, -0.4), grain=0)
    q = [np.array(c) for c in ((-0.55, 0.757, 0.3), (0.55, 0.757, 0.3), (0.55, 0.893, -0.38), (-0.55, 0.893, -0.38))]
    f.quad('map_parchment', q[0], q[1], q[2], q[3], uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    bar(f, 'brass', (-0.7, 0.745, 0.45), (0.7, 0.745, 0.45), 0.03, 0.03)
    # weights on the map
    mug(f, -0.45, 0.8, 0.12, material='pewter', full=False)
    revolve(f, 'iron', (0.42, 0.832, -0.1), [(0.0, 0.0), (0.04, 0.0), (0.045, 0.035), (0.02, 0.055), (0.0, 0.055)], sides(f, 8))
    bar(f, 'steel_bright', (0.05, 0.82, 0.05), (0.25, 0.82, 0.15), 0.025, 0.006, up=(0.0, 1.0, 0.0))
    # the map board standing behind, tilted back, with a map pinned to it
    box(f, TRIM, (-0.52, 1.0, -0.43), (0.52, 1.3, -0.41), grain=0)
    f.quad('map_parchment', (-0.48, 1.03, -0.405), (0.48, 1.03, -0.405), (0.48, 1.27, -0.405), (-0.48, 1.27, -0.405), uv=[(0.0, 1.0), (0.7, 1.0), (0.7, 0.0), (0.0, 0.0)])
    for x, y in ((-0.45, 1.25), (0.45, 1.25), (-0.45, 1.05), (0.45, 1.05)):
        nail(f, (x, y, -0.4), size=0.02, material='brass')


@furnishing('weapon_stand', (1.0, 1.75, 0.4), 'a stand with a worn round shield, its boss dented and a green wyvern scale nailed on, a spare bow on pegs and a quiver')
def weapon_stand(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.5, 0.0, -0.2), (0.5, 0.1, 0.2)), (BODY, (-0.45, 0.1, -0.05), (0.45, 1.75, 0.05)))
        return
    for sx in (-1, 1):
        box(f, BODY, (sx * 0.46 - 0.04, 0.0, -0.04), (sx * 0.46 + 0.04, 1.75, 0.04), bevel=0.008, grain=1)
        box(f, BODY, (sx * 0.46 - 0.04, 0.0, -0.2), (sx * 0.46 + 0.04, 0.06, 0.2), bevel=0.008, grain=2)
    box(f, TRIM, (-0.46, 1.0, -0.03), (0.46, 1.06, 0.03), grain=0)
    box(f, TRIM, (-0.46, 1.62, -0.03), (0.46, 1.68, 0.03), grain=0)
    # the shield: a dished disc of planks with an iron rim and a dented boss
    profile = [(0.0, 0.0), (0.12, 0.012), (0.3, 0.02), (0.34, 0.03), (0.34, 0.06), (0.3, 0.05), (0.12, 0.04), (0.0, 0.03)]
    revolve(f, 'oak_weathered', (0.0, 1.36, 0.05), profile, sides(f, 18), axis=(0.0, 0.0, 1.0), materials=['oak_weathered'] * 3 + ['iron', 'iron', 'oak_dark', 'oak_dark'])
    revolve(f, 'iron', (0.0, 1.36, 0.08), [(0.0, 0.0), (0.08, 0.0), (0.075, 0.03), (0.04, 0.06), (0.0, 0.05)], sides(f, 10), axis=(0.0, 0.0, 1.0))
    # the wyvern scale, a rounded diamond nailed to the shield
    scale = [np.array(p) for p in ((0.18, 1.3, 0.1), (0.25, 1.4, 0.1), (0.18, 1.52, 0.1), (0.11, 1.4, 0.1))]
    face(f, 'velvet_green', scale, np.array([0.0, 0.0, 1.0]), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    for p in scale:
        nail(f, tuple(p), size=0.012, material='brass')
    # the bow on two pegs below, and the quiver
    for x in (-0.3, 0.3):
        bar(f, BODY, (x, 1.0, 0.03), (x, 1.0, 0.12), 0.025, 0.025)
    for a, b in (((-0.42, 0.78, 0.12), (-0.2, 0.78, 0.12)), ((-0.2, 0.78, 0.12), (0.0, 0.84, 0.12)), ((0.0, 0.84, 0.12), (0.2, 0.78, 0.12)), ((0.2, 0.78, 0.12), (0.42, 0.78, 0.12))):
        bar(f, 'oak_red', a, b, 0.025, 0.02)
    bar(f, 'rope_silk', (-0.42, 0.78, 0.125), (0.42, 0.78, 0.125), 0.004, 0.004)


@furnishing('bookcase_curios', (1.19, 2.12, 0.36), 'a carved oak bookcase of ledgers and curios, among them a wyvern claw and fang')
def bookcase_curios(f: Frame) -> None:
    from openglcontext_towns.heroes.tavern.secret import LEAF_DEPTH, LEAF_WIDTH, build_bookcase_leaf
    build_bookcase_leaf(shifted(f, -LEAF_WIDTH / 2.0, 0.0, -LEAF_DEPTH / 2.0), latch=False)


@furnishing('herb_stand', (0.76, 1.81, 0.72), 'a tripod of poles with a hoop of rope and bunches of drying herbs hanging from it')
def herb_stand(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.35, 0.0, -0.35), (0.35, 1.85, 0.35)))
        return
    tops = []
    for k in range(3):
        a = 2.0 * math.pi * k / 3 + 0.4
        bottom = (0.38 * math.sin(a), 0.0, 0.38 * math.cos(a))
        top = (0.03 * math.sin(a), 1.8, 0.03 * math.cos(a))
        bar(f, BODY, bottom, top, 0.04, 0.04, bevel=0.004)
        tops.append(a)
    for h, r in ((1.55, 0.2), (1.25, 0.3)):
        for k in range(10 if f.detail == 0 else 5):
            a0, a1 = 2 * math.pi * k / (10 if f.detail == 0 else 5), 2 * math.pi * (k + 1) / (10 if f.detail == 0 else 5)
            bar(f, 'rope_silk', (r * math.sin(a0), h, r * math.cos(a0)), (r * math.sin(a1), h, r * math.cos(a1)), 0.012, 0.012)
    for k in range(7 if f.detail == 0 else 4):
        a = 2.0 * math.pi * k / 7
        r = 0.2 if k % 2 else 0.3
        h = 1.55 if k % 2 else 1.25
        x, z = r * math.sin(a), r * math.cos(a)
        bar(f, 'rope_silk', (x, h, z), (x, h - 0.08, z), 0.006, 0.006)
        revolve(f, ('leaf_dark', 'hay', 'leaf')[k % 3], (x, h - 0.4, z), [(0.0, 0.0), (0.03, 0.02), (0.07, 0.2), (0.075, 0.3), (0.03, 0.32)], sides(f, 8))


@furnishing('laundry_line', (2.3, 1.9, 0.08), 'two posts with a rope strung between them and a shirt, a pair of small trousers, a pair of socks and an apron pegged out to dry')
def laundry_line(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-1.15, 0.0, -0.05), (-1.07, 1.9, 0.05)), (BODY, (1.07, 0.0, -0.05), (1.15, 1.9, 0.05)), ('linen', (-0.8, 0.9, -0.01), (0.8, 1.7, 0.01)))
        return
    for sx in (-1, 1):
        box(f, BODY, (sx * 1.11 - 0.04, 0.0, -0.04), (sx * 1.11 + 0.04, 1.9, 0.04), bevel=0.006, grain=1)
    n = 12 if f.detail == 0 else 4
    for k in range(n):
        x0, x1 = -1.1 + 2.2 * k / n, -1.1 + 2.2 * (k + 1) / n
        sag0, sag1 = 0.12 * math.sin(math.pi * k / n), 0.12 * math.sin(math.pi * (k + 1) / n)
        bar(f, 'rope_silk', (x0, 1.7 - sag0, 0.0), (x1, 1.7 - sag1, 0.0), 0.012, 0.012)

    def garment(material: str, x0: float, x1: float, y_top: float, y_bottom: float, wave: float = 0.03) -> None:
        columns = 5 if f.detail == 0 else 1
        pts = np.zeros((columns + 1, 3, 3))
        for i in range(columns + 1):
            for j in range(3):
                pts[i, j] = (x0 + (x1 - x0) * i / columns, y_bottom + (y_top - y_bottom) * j / 2, wave * math.sin(i * 1.7 + j))
        sheet(f, material, pts, facing=np.array([0.0, 0.0, 1.0]))

    garment('linen', -0.75, -0.2, 1.68, 1.0)
    garment('wool_red', -0.08, 0.1, 1.68, 1.25, 0.02)
    garment('wool_grey', 0.14, 0.32, 1.68, 1.25, 0.02)
    garment('sack', 0.5, 1.0, 1.68, 0.95)
    for x in (-0.7, -0.25, -0.05, 0.1, 0.18, 0.3, 0.55, 0.95):
        box(f, BODY, (x - 0.012, 1.66, -0.02), (x + 0.012, 1.72, 0.02), grain=1)


@furnishing('cat_basket', (0.54, 0.22, 0.54), 'a wicker basket with a wool cushion and a grey cat asleep in it')
def cat_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.27, 0.0, -0.22), (0.27, 0.2, 0.22)), ('wool_grey', (-0.15, 0.2, -0.1), (0.15, 0.32, 0.12)))
        return
    n = sides(f, 16)
    revolve(f, 'oak_weathered', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.22, 0.0), (0.26, 0.1), (0.27, 0.2), (0.24, 0.2), (0.23, 0.12), (0.0, 0.04)], n)
    if f.detail == 0:
        for k in range(3):
            revolve(f, 'oak_weathered', (0.0, 0.05 + 0.06 * k, 0.0), [(0.235 + 0.01 * k, 0.0), (0.24 + 0.01 * k, 0.012)], n)
    revolve(f, 'wool_red', (0.0, 0.045, 0.0), [(0.0, 0.0), (0.2, 0.0), (0.21, 0.04), (0.0, 0.05)], n)
    revolve(f, 'wool_grey', (-0.02, 0.07, 0.0), [(0.0, 0.0), (0.12, 0.0), (0.14, 0.07), (0.1, 0.13), (0.0, 0.14)], sides(f, 10))
    revolve(f, 'wool_grey', (0.1, 0.1, 0.02), [(0.0, 0.0), (0.06, 0.0), (0.065, 0.04), (0.04, 0.08), (0.0, 0.09)], sides(f, 8))
    if f.detail == 0:
        for dx in (0.07, 0.13):
            revolve(f, 'wool_grey', (dx, 0.18, 0.05), [(0.0, 0.0), (0.02, 0.0), (0.0, 0.04)], 4)


@furnishing('stove_small', (0.58, 1.72, 0.62), 'a small cast-iron stove on short legs with a door, a kettle on its top and a pipe rising to the elbow that runs into the stack; the stack is behind it')
def stove_small(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.25, 0.1, -0.2), (0.25, 0.75, 0.25)), ('iron', (-0.04, 0.75, -0.3), (0.04, 1.75, -0.22)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'iron', (sx * 0.2 - 0.025, 0.0, sz * 0.17 - 0.025 + 0.03), (sx * 0.2 + 0.025, 0.12, sz * 0.17 + 0.025 + 0.03), grain=1)
    box(f, 'iron', (-0.26, 0.12, -0.18), (0.26, 0.72, 0.26), bevel=0.012, grain=1)
    box(f, 'iron', (-0.29, 0.72, -0.21), (0.29, 0.76, 0.29), bevel=0.008, grain=0)
    box(f, 'plain_dark', (-0.14, 0.26, 0.26), (0.14, 0.52, 0.275), grain=1)
    f.quad('tavern_ember', (-0.09, 0.3, 0.28), (0.09, 0.3, 0.28), (0.09, 0.4, 0.28), (-0.09, 0.4, 0.28))
    nail(f, (0.12, 0.4, 0.285), size=0.025, material='brass')
    revolve(f, 'copper', (0.0, 0.76, 0.05), [(0.0, 0.0), (0.09, 0.0), (0.12, 0.08), (0.09, 0.16), (0.0, 0.17)], sides(f, 12))
    bar(f, 'iron', (0.0, 0.76, -0.14), (0.0, 1.62, -0.14), 0.08, 0.08, bevel=0.0)
    bar(f, 'iron', (0.0, 1.62, -0.14), (0.0, 1.62, -0.31), 0.08, 0.08)
    if f.detail == 0:
        box(f, 'iron', (-0.07, 1.6, -0.33), (0.07, 1.72, -0.28), bevel=0.006, grain=1)


@furnishing('rug_braided', (1.7, 0.03, 1.7), 'a round braided rug in bands of red, cream, blue, gold and green wool')
def rug_braided(f: Frame) -> None:
    thick = 0.025
    n = sides(f, 32)
    # the picture is drawn once over a square: each wedge of the disc reads its own part of it
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        rim0, rim1 = (0.85 * math.sin(a0), 0.85 * math.cos(a0)), (0.85 * math.sin(a1), 0.85 * math.cos(a1))
        f.polygon('rug_braided', [(0.0, thick, 0.0), (rim0[0], thick, rim0[1]), (rim1[0], thick, rim1[1])], u_axis=np.array([1.0, 0.0, 0.0]),
                  v_up=np.array([0.0, 0.0, -1.0]), offset=(0.5, 0.5))
        if f.detail < 2:
            f.quad('wool_grey', (rim0[0], thick, rim0[1]), (rim1[0], thick, rim1[1]), (rim1[0], 0.0, rim1[1]), (rim0[0], 0.0, rim0[1]))


@furnishing('rug_rag', (1.6, 0.02, 1.2), 'a rag rug woven of strips of old cloth with a dark border')
def rug_rag(f: Frame) -> None:
    w, d, t = 1.6, 1.1, 0.02
    f.quad('rug_rag', (-w / 2, t, d / 2), (w / 2, t, d / 2), (w / 2, t, -d / 2), (-w / 2, t, -d / 2), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    if f.detail < 2:
        box(f, 'wool_grey', (-w / 2, 0.0, -d / 2), (w / 2, t, d / 2), grain=0, faces='xXzZ')
        box(f, 'wool_grey', (-w / 2, 0.0, -d / 2), (w / 2, 0.003, d / 2), grain=0, faces='y')
    if f.detail == 0:
        for sz in (-1, 1):
            for k in range(16):
                x = -w / 2 + 0.05 + k * (w - 0.1) / 15
                bar(f, 'wool_red' if k % 3 else 'linen', (x, 0.01, sz * d / 2), (x, 0.004, sz * (d / 2 + 0.05)), 0.01, 0.004)


@furnishing('dish_dresser', (1.16, 1.72, 0.51), 'a dresser: a cupboard with two doors below, open shelves above with pewter plates and cups, jugs on hooks and a rail of mugs')
def dish_dresser(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.55, 0.0, -0.23), (0.55, 0.9, 0.23)), (BODY, (-0.55, 0.9, -0.23), (0.55, 1.7, -0.08)))
        return
    box(f, BODY, (-0.55, 0.08, -0.23), (0.55, 0.9, 0.23), bevel=0.01, grain=1)
    box(f, TRIM, (-0.57, 0.0, -0.24), (0.57, 0.08, 0.24), bevel=0.008, grain=0)
    box(f, BODY, (-0.58, 0.9, -0.24), (0.58, 0.95, 0.26), bevel=0.01, grain=0)
    for x0 in (-0.5, 0.01):
        box(f, TRIM, (x0, 0.14, 0.23), (x0 + 0.49, 0.84, 0.25), bevel=0.006, grain=1)
        box(f, BODY, (x0 + 0.05, 0.2, 0.25), (x0 + 0.44, 0.78, 0.262), bevel=0.004, grain=1)
        nail(f, (x0 + 0.42 if x0 < 0 else x0 + 0.07, 0.5, 0.27), size=0.03, material='brass')
    for sx in (-1, 1):
        box(f, BODY, (sx * 0.52 - 0.03, 0.95, -0.23), (sx * 0.52 + 0.03, 1.7, -0.08), bevel=0.006, grain=1)
    box(f, BODY, (-0.55, 0.95, -0.23), (0.55, 1.7, -0.2), grain=1)
    for y in (1.22, 1.52):
        box(f, BODY, (-0.55, y, -0.23), (0.55, y + 0.03, -0.02), bevel=0.004, grain=0)
        box(f, TRIM, (-0.55, y + 0.03, -0.04), (0.55, y + 0.07, -0.02), grain=0)
    box(f, BODY, (-0.57, 1.66, -0.24), (0.57, 1.72, -0.06), bevel=0.01, grain=0)
    # plates standing on edge on the middle shelf, cups on the lower and jugs hung from hooks below the top
    for k in range(5 if f.detail == 0 else 2):
        x = -0.4 + k * 0.2
        revolve(f, 'pewter', (x, 1.55, -0.12), [(0.0, 0.0), (0.085, 0.0), (0.09, 0.012), (0.0, 0.01)], sides(f, 12), axis=(0.0, 0.2, 1.0))
    for k in range(4 if f.detail == 0 else 2):
        mug(f, -0.35 + k * 0.2, 1.25, -0.12, material='pewter', full=False)
    for k, x in enumerate((-0.3, 0.1, 0.35)):
        jug(f, x, 0.95, 0.0, 0.5 * k)
    if f.detail == 0:
        for k in range(4):
            bar(f, 'iron', (-0.4 + k * 0.25, 1.62, -0.06), (-0.4 + k * 0.25, 1.62, 0.0), 0.012, 0.012)
    bowl(f, 0.0, 0.95, 0.12, 0.1, 0.06)
    if f.detail == 0:
        bottle(f, 0.38, 0.95, 0.1, 'glass_clear')
