"""The common sleeping loft: straw pallets, a board of pegs with cloaks and packs, a long washing trough, boots under the beds."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, face, furnishing, massing, nail, revolve
from openglcontext_towns.heroes.furnishings_family import boot, sides
from openglcontext_towns.heroes.furnishings_vessels import bowl, jug

#: The pieces of the dormitory, for the furnishings test's allowance.
DORMITORY_PIECES = ('pallet_straw', 'peg_board', 'washing_trough', 'boots_pair')

BODY = 'oak_dark'


@furnishing('pallet_straw', (0.89, 0.34, 1.9), 'a straw pallet on a plank frame under a grey blanket, with a rolled cloak for a pillow')
def pallet_straw(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.42, 0.0, -0.95), (0.42, 0.1, 0.95)), ('hay', (-0.4, 0.1, -0.9), (0.4, 0.26, 0.9)))
        return
    box(f, BODY, (-0.42, 0.0, -0.95), (-0.35, 0.12, 0.95), bevel=0.008, grain=2)
    box(f, BODY, (0.35, 0.0, -0.95), (0.42, 0.12, 0.95), bevel=0.008, grain=2)
    box(f, BODY, (-0.42, 0.0, -0.95), (0.42, 0.12, -0.88), bevel=0.008, grain=0)
    box(f, BODY, (-0.42, 0.0, 0.88), (0.42, 0.12, 0.95), bevel=0.008, grain=0)
    box(f, 'hay', (-0.38, 0.08, -0.9), (0.38, 0.22, 0.9), bevel=0.05, grain=2)
    if f.detail == 0:
        for k in range(24):
            a = 0.9 * k
            x, z = 0.36 * math.sin(a * 1.3), -0.85 + 1.7 * ((k * 7) % 24) / 24
            bar(f, 'hay', (x, 0.21, z), (x + 0.1 * math.cos(a), 0.23, z + 0.12 * math.sin(a)), 0.01, 0.006)
    box(f, 'wool_grey', (-0.39, 0.22, -0.3), (0.39, 0.26, 0.9), bevel=0.02, grain=2)
    box(f, 'wool_red', (-0.39, 0.22, 0.4), (0.39, 0.26, 0.46), grain=0)
    revolve(f, 'leather', (-0.2, 0.26, -0.78), [(0.0, 0.0), (0.07, 0.0), (0.075, 0.5), (0.0, 0.5)], sides(f, 8), axis=(1.0, 0.0, 0.0))


@furnishing('peg_board', (0.9, 0.95, 0.3), 'a low plank board standing against the wall with a row of pegs and a cloak, a pack, a satchel and a hat hanging from them')
def peg_board(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.45, 0.0, -0.15), (0.45, 0.95, -0.1)), ('wool_grey', (-0.4, 0.3, -0.1), (0.4, 0.85, 0.05)))
        return
    for sx in (-1, 1):
        box(f, BODY, (sx * 0.42 - 0.04, 0.0, -0.15), (sx * 0.42 + 0.04, 0.95, -0.08), bevel=0.008, grain=1)
    box(f, 'oak_mid', (-0.45, 0.5, -0.14), (0.45, 0.9, -0.1), bevel=0.004, grain=1)
    box(f, BODY, (-0.45, 0.88, -0.16), (0.45, 0.95, -0.08), bevel=0.008, grain=0)
    box(f, BODY, (-0.45, 0.46, -0.16), (0.45, 0.52, -0.08), bevel=0.008, grain=0)
    xs = (-0.3, -0.1, 0.1, 0.3)
    for x in xs:
        bar(f, 'oak_mid', (x, 0.78, -0.1), (x, 0.78, 0.06), 0.03, 0.03, bevel=0.003)
        nail(f, (x, 0.78, 0.062), size=0.03, material='oak_weathered')
    # a cloak hanging in folds, a pack on a strap, a satchel, a hat
    for k in range(4 if f.detail == 0 else 2):
        x = -0.38 + 0.05 * k
        face(f, 'wool_grey', [np.array(p) for p in ((x, 0.8, 0.0), (x + 0.09, 0.8, 0.0), (x + 0.1, 0.22 + 0.02 * k, 0.08), (x - 0.02, 0.2, 0.08))], np.array([0.0, 0.0, 1.0]))
    box(f, 'leather_stitched', (-0.14, 0.3, 0.0), (0.06, 0.72, 0.12), bevel=0.02, grain=1)
    box(f, 'leather', (0.07, 0.45, 0.0), (0.2, 0.7, 0.07), bevel=0.012, grain=1)
    revolve(f, 'wool_red', (0.3, 0.72, 0.03), [(0.0, 0.0), (0.07, 0.0), (0.085, 0.01), (0.04, 0.09), (0.0, 0.1)], sides(f, 10), axis=(0.0, 0.0, 1.0))


@furnishing('washing_trough', (1.9, 0.98, 0.56), 'a long plank trough on trestles with a pewter basin, a jug, a lump of soap and a linen towel on a rail')
def washing_trough(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BODY, (-0.95, 0.0, -0.25), (0.95, 0.75, 0.25)), (BODY, (-0.95, 0.75, -0.27), (0.95, 0.9, -0.2)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, BODY, (sx * 0.85 - 0.04, 0.0, sz * 0.18 - 0.04), (sx * 0.85 + 0.04, 0.72, sz * 0.18 + 0.04), bevel=0.006, grain=1)
        box(f, BODY, (sx * 0.85 - 0.03, 0.2, -0.2), (sx * 0.85 + 0.03, 0.26, 0.2), grain=2)
    box(f, BODY, (-0.95, 0.5, -0.25), (0.95, 0.56, -0.2), bevel=0.01, grain=0)
    box(f, BODY, (-0.95, 0.5, 0.2), (0.95, 0.56, 0.25), bevel=0.01, grain=0)
    box(f, BODY, (-0.95, 0.5, -0.25), (-0.9, 0.78, 0.25), bevel=0.01, grain=1)
    box(f, BODY, (0.9, 0.5, -0.25), (0.95, 0.78, 0.25), bevel=0.01, grain=1)
    box(f, BODY, (-0.95, 0.72, -0.25), (0.95, 0.78, -0.2), bevel=0.01, grain=0)
    box(f, BODY, (-0.95, 0.72, 0.2), (0.95, 0.78, 0.25), bevel=0.01, grain=0)
    box(f, 'oak_mid', (-0.9, 0.5, -0.2), (0.9, 0.55, 0.2), grain=0)
    box(f, 'water', (-0.89, 0.6, -0.19), (0.89, 0.62, 0.19), grain=0, faces='Y')
    for x in (-0.5, 0.0, 0.5):
        box(f, 'iron', (x - 0.02, 0.5, -0.26), (x + 0.02, 0.78, 0.26), grain=1)
    # the rail behind with a towel, and the things on the lip
    box(f, BODY, (-0.95, 0.8, -0.3), (0.95, 0.84, -0.26), grain=0)
    face(f, 'linen', [np.array(p) for p in ((-0.5, 0.84, -0.27), (-0.1, 0.84, -0.27), (-0.1, 0.5, -0.3), (-0.5, 0.5, -0.3))], np.array([0.0, 0.0, 1.0]))
    jug(f, 0.6, 0.78, -0.02, 0.5)
    bowl(f, -0.1, 0.78, 0.0, 0.12, 0.05, material='pewter')
    nail(f, (0.2, 0.79, 0.1), size=0.05, material='candle')


@furnishing('boots_pair', (0.27, 0.3, 0.24), 'two worn leather boots standing and one fallen over')
def boots_pair(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('leather', (-0.17, 0.0, -0.1), (0.17, 0.32, 0.15)))
        return
    boot(f, -0.08, 0.0, -0.02, 0.1)
    boot(f, 0.1, 0.0, 0.0, -0.2)
    bar(f, 'leather_black', (-0.1, 0.05, 0.12), (0.12, 0.04, 0.1), 0.075, 0.07, bevel=0.008)
