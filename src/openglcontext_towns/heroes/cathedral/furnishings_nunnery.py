"""What stands in the nuns' cells, the abbess's room and the rooms of the upper floor: cots, prayer stools, shelves, peg rails, candlesticks, the abbess's bed and desk, books and a hanging lamp.

Each piece is drawn at the origin on the floor, centred on its footprint, the front toward +z (a wall piece has its back at ``-z``), and at three
levels of detail by reading ``frame.detail``.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.furnishings_base import (
    bar,
    box,
    chain,
    face,
    massing,
    nail,
    revolve,
    turned_leg,
)
from openglcontext_towns.heroes.furnishings_family import cloth, sides
from openglcontext_towns.heroes.furnishings_vessels import bowl, candle

FRAME, DARK = 'oak_mid', 'oak_dark'
BOOKS = ('ws_book_oxblood', 'ws_book_tan', 'ws_book_green', 'ws_book_blue', 'ws_book_dun', 'ws_book_plum', 'ws_book_ochre', 'ws_book_black')


@piece('nun_cot', (0.82, 0.62, 1.94), 'a narrow cot of plain posts and rails with a straw tick, a grey wool blanket folded back from a linen sheet and a bolster', kind='bed', budget=1100)
def cot(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.41, 0.0, -0.97), (0.41, 0.62, -0.91)), (FRAME, (-0.41, 0.0, 0.91), (0.41, 0.4, 0.97)), ('hay', (-0.38, 0.25, -0.9), (0.38, 0.38, 0.9)),
                ('ws_wool_grey', (-0.39, 0.38, -0.2), (0.39, 0.43, 0.92)))
        return
    for sx in (-1, 1):
        x = sx * 0.375
        box(f, FRAME, (x - 0.035, 0.0, -0.97), (x + 0.035, 0.62, -0.9), bevel=0.006, grain=1)
        box(f, FRAME, (x - 0.035, 0.0, 0.9), (x + 0.035, 0.42, 0.97), bevel=0.006, grain=1)
        box(f, DARK, (x - 0.02, 0.2, -0.9), (x + 0.02, 0.3, 0.9), bevel=0.004, grain=2)
    box(f, DARK, (-0.4, 0.4, -0.95), (0.4, 0.58, -0.92), bevel=0.004, grain=0)
    if f.detail == 0:
        box(f, DARK, (-0.4, 0.14, -0.95), (0.4, 0.3, -0.92), bevel=0.004, grain=0)
    box(f, DARK, (-0.4, 0.2, 0.9), (0.4, 0.38, 0.93), bevel=0.004, grain=0)
    box(f, 'hay', (-0.37, 0.28, -0.89), (0.37, 0.38, 0.89), bevel=0.04, grain=2)
    box(f, 'ws_linen_old', (-0.38, 0.375, -0.88), (0.38, 0.395, 0.0), bevel=0.01, grain=2)
    cloth(f, 'ws_wool_grey', -0.4, 0.4, -0.05, 0.91, 0.43, 0.012, grid=4)
    # 3 mm proud of the foot rail: in one plane, which of the two is drawn varies from pixel to pixel
    box(f, 'ws_wool_grey', (-0.4, 0.3, 0.88), (0.4, 0.43, 0.933), bevel=0.01, grain=0)
    revolve(f, 'ws_linen_old', (-0.3, 0.405, -0.74), [(0.0, 0.0), (0.075, 0.0), (0.085, 0.03), (0.075, 0.06), (0.0, 0.065)], sides(f, 10), axis=(1.0, 0.0, 0.0))
    if f.detail == 0:
        box(f, 'ws_wool_grey', (-0.4, 0.28, 0.2), (-0.37, 0.43, 0.91), grain=2)
        box(f, 'ws_wool_grey', (0.37, 0.28, 0.2), (0.4, 0.43, 0.91), grain=2)


@piece('nun_prayer_stool', (0.5, 0.62, 0.38), 'a kneeling stool of two board ends with a worn red cushion and a high rail to rest the hands on', kind='stool', budget=520)
def prayer_stool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.25, 0.0, -0.19), (0.25, 0.2, 0.19)), (FRAME, (-0.25, 0.2, -0.19), (0.25, 0.62, -0.13)))
        return
    for sx in (-1, 1):
        x = sx * 0.225
        box(f, FRAME, (x - 0.025, 0.0, -0.19), (x + 0.025, 0.2, 0.19), bevel=0.005, grain=1)
        box(f, FRAME, (x - 0.025, 0.2, -0.19), (x + 0.025, 0.62, -0.13), bevel=0.005, grain=1)
    box(f, DARK, (-0.25, 0.18, -0.19), (0.25, 0.21, 0.19), bevel=0.004, grain=0)
    box(f, 'ws_wool_red', (-0.2, 0.21, -0.06), (0.2, 0.245, 0.17), bevel=0.012, grain=0)
    box(f, DARK, (-0.26, 0.58, -0.2), (0.26, 0.62, -0.1), bevel=0.008, grain=0)
    if f.detail == 0:
        box(f, 'oak_weathered', (-0.2, 0.21, 0.17), (0.2, 0.22, 0.19), grain=0)
        box(f, 'oak_mid', (-0.04, 0.575, -0.19), (0.04, 0.585, -0.11), grain=0)


@piece('nun_cell_shelf', (0.7, 0.34, 0.22), 'a plank on two brackets with a few worn books, a wooden bowl and a clay cup', kind='shelf', budget=900)
def cell_shelf(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.35, 0.0, -0.11), (0.35, 0.12, 0.11)), ('ws_book_tan', (-0.3, 0.12, -0.08), (-0.1, 0.34, 0.05)))
        return
    for sx in (-1, 1):
        box(f, DARK, (sx * 0.27 - 0.02, 0.0, -0.11), (sx * 0.27 + 0.02, 0.11, -0.07), bevel=0.004, grain=1)
        if f.detail == 0:
            box(f, DARK, (sx * 0.27 - 0.02, 0.0, -0.11), (sx * 0.27 + 0.02, 0.04, 0.09), bevel=0.004, grain=2)
    box(f, FRAME, (-0.35, 0.1, -0.11), (0.35, 0.125, 0.11), bevel=0.005, grain=0)
    top = 0.125
    for _k, (x0, w, h, mat) in enumerate(((-0.3, 0.05, 0.2, 'ws_book_tan'), (-0.25, 0.04, 0.17, 'ws_book_oxblood'), (-0.21, 0.05, 0.19, 'ws_book_dun'))):
        box(f, mat, (x0, top, -0.07), (x0 + w, top + h, 0.03), bevel=0.003, grain=1)
    box(f, 'ws_book_pages', (-0.1, top, -0.06), (0.0, top + 0.035, 0.04), grain=0)
    box(f, 'ws_book_green', (-0.1, top + 0.035, -0.06), (0.0, top + 0.06, 0.04), grain=0)
    bowl(f, 0.17, top, 0.0, 0.08, 0.05, material='oak_mid')
    revolve(f, 'clay_pot', (0.29, top, -0.02), [(0.0, 0.0), (0.028, 0.0), (0.034, 0.04), (0.03, 0.08), (0.0, 0.08)], sides(f, 8))


@piece('nun_peg_rail', (0.72, 0.65, 0.22), 'a rail of four pegs on the wall with a grey habit and a white veil hanging from it', kind='rack', budget=700)
def peg_rail(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (DARK, (-0.36, 0.55, -0.08), (0.36, 0.64, -0.03)), ('ws_wool_grey', (-0.3, 0.0, -0.05), (-0.05, 0.6, 0.06)))
        return
    box(f, DARK, (-0.36, 0.55, -0.08), (0.36, 0.64, -0.04), bevel=0.006, grain=0)
    for x in (-0.27, -0.09, 0.09, 0.27):
        bar(f, FRAME, (x, 0.6, -0.05), (x, 0.6, 0.06), 0.028, 0.028, bevel=0.004)
    for x0, mat, hang in ((-0.3, 'ws_wool_grey', 0.0), (0.05, 'ws_linen_old', 0.2)):
        face(f, mat, [np.array(p) for p in ((x0, 0.58, 0.07), (x0 + 0.1, 0.58, 0.07), (x0 + 0.12, hang + 0.02, 0.1), (x0 - 0.02, hang, 0.1))], np.array([0.0, 0.0, 1.0]))
        if f.detail == 0:
            face(f, mat, [np.array(p) for p in ((x0 - 0.02, hang, 0.1), (x0 + 0.12, hang + 0.02, 0.1), (x0 + 0.1, 0.58, 0.07), (x0, 0.58, 0.07))], np.array([0.0, 0.0, -1.0]))
    revolve(f, 'ws_wool_grey', (0.27, 0.6, 0.075), [(0.0, 0.0), (0.04, 0.0), (0.05, 0.03), (0.0, 0.06)], sides(f, 8), axis=(0.0, 0.0, 1.0))


@piece('nun_candlestick', (0.1, 0.2, 0.1), 'a brass saucer holder with a short candle, wax run down it', kind='light', budget=360)
def candlestick(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('brass', (-0.05, 0.0, -0.05), (0.05, 0.05, 0.05)), ('candle', (-0.016, 0.05, -0.016), (0.016, 0.18, 0.016)))
        return
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.05, 0.008), (0.035, 0.014), (0.012, 0.02), (0.012, 0.045), (0.02, 0.05), (0.014, 0.052)], sides(f, 12))
    candle(f, 0.0, 0.05, 0.0, 0.13, 0.016, drips=f.detail == 0)


@piece('nun_abbess_bed', (1.25, 1.05, 2.15), 'a plain wooden bed with turned corner posts, a headboard, a patchwork quilt over a wool blanket and two linen pillows', kind='bed', budget=3200)
def abbess_bed(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.625, 0.0, -1.075), (0.625, 1.05, -1.0)), (FRAME, (-0.625, 0.22, -1.0), (0.625, 0.5, 1.075)), ('nun_quilt', (-0.58, 0.5, -0.3), (0.58, 0.62, 1.05)))
        return
    for sx in (-1, 1):
        x = sx * 0.58
        turned_leg(f, FRAME, x, -1.03, 0.0, 1.05, 0.04, count=10)
        turned_leg(f, FRAME, x, 1.03, 0.0, 0.62, 0.035, count=10)
        box(f, DARK, (x - 0.025, 0.25, -1.0), (x + 0.025, 0.4, 1.0), bevel=0.004, grain=2)
    box(f, DARK, (-0.6, 0.32, -1.05), (0.6, 0.97, -1.01), bevel=0.006, grain=1)
    box(f, FRAME, (-0.6, 0.3, 1.0), (0.6, 0.5, 1.04), bevel=0.006, grain=0)
    box(f, 'hay', (-0.55, 0.38, -0.98), (0.55, 0.5, 0.98), bevel=0.04, grain=2)
    box(f, 'ws_linen_old', (-0.56, 0.49, -0.98), (0.56, 0.52, -0.2), bevel=0.01, grain=2)
    cloth(f, 'nun_quilt', -0.6, 0.6, -0.25, 1.04, 0.545, 0.02, grid=5, uv=(0.0, 0.0, 3.0, 3.0))
    box(f, 'ws_wool_grey', (-0.6, 0.32, 0.98), (0.6, 0.55, 1.06), bevel=0.012, grain=0)
    for x in (-0.28, 0.28):
        box(f, 'ws_linen_old', (x - 0.22, 0.51, -0.95), (x + 0.22, 0.6, -0.55), bevel=0.04, grain=0)
    if f.detail == 0:
        for x in (-0.58, 0.58):
            revolve(f, FRAME, (x, 1.05, -1.03), [(0.0, 0.0), (0.03, 0.0), (0.035, 0.04), (0.0, 0.07)], 8)


@piece('nun_abbess_desk', (1.3, 1.1, 0.68), 'a writing table with a drawer and turned legs, a raised slope at the back for her letters, ink and a quill', kind='desk', budget=3000)
def abbess_desk(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.65, 0.0, -0.34), (0.65, 0.76, 0.34)), (DARK, (-0.5, 0.76, -0.34), (0.5, 1.1, -0.08)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            turned_leg(f, FRAME, sx * 0.59, sz * 0.27, 0.0, 0.72, 0.035, count=8)
    box(f, FRAME, (-0.65, 0.72, -0.34), (0.65, 0.76, 0.34), bevel=0.008, grain=0)
    box(f, DARK, (-0.58, 0.58, -0.3), (0.58, 0.72, -0.26), bevel=0.004, grain=0)
    box(f, DARK, (-0.58, 0.58, 0.26), (0.58, 0.72, 0.3), bevel=0.004, grain=0)
    box(f, FRAME, (-0.3, 0.58, -0.28), (0.3, 0.71, 0.28), bevel=0.006, grain=0)
    if f.detail == 0:
        bar(f, 'brass', (-0.06, 0.65, 0.3), (0.06, 0.65, 0.3), 0.015, 0.015)
    # the slope: a wedge of boards with a ledge, parchment on it
    face(f, DARK, [np.array(p) for p in ((-0.5, 0.76, -0.33), (0.5, 0.76, -0.33), (0.5, 1.1, -0.33), (-0.5, 1.1, -0.33))], np.array([0.0, 0.0, 1.0]))
    face(f, FRAME, [np.array(p) for p in ((-0.5, 0.76, -0.08), (0.5, 0.76, -0.08), (0.5, 0.95, -0.08), (-0.5, 0.95, -0.08))], np.array([0.0, 0.0, 1.0]))
    face(f, 'oak_mid', [np.array(p) for p in ((-0.5, 0.95, -0.08), (0.5, 0.95, -0.08), (0.5, 1.1, -0.33), (-0.5, 1.1, -0.33))], np.array([0.0, 1.0, 0.6]))
    for edge in (-0.5, 0.5):
        face(f, DARK, [np.array(p) for p in ((edge, 0.76, -0.33), (edge, 0.76, -0.08), (edge, 0.95, -0.08), (edge, 1.1, -0.33))], np.array([edge, 0.0, 0.0]))
    box(f, DARK, (-0.5, 0.9, -0.1), (0.5, 0.96, -0.06), grain=0)
    if f.detail == 0:
        face(f, 'parchment', [np.array(p) for p in ((-0.2, 0.985, -0.17), (0.12, 0.985, -0.17), (0.12, 1.045, -0.28), (-0.2, 1.045, -0.28))], np.array([0.0, 1.0, 0.6]))
        revolve(f, 'ws_ink', (0.32, 0.76, 0.1), [(0.0, 0.0), (0.035, 0.0), (0.035, 0.05), (0.015, 0.06), (0.0, 0.06)], 8)
        bar(f, 'ws_feather', (0.32, 0.82, 0.1), (0.44, 0.97, 0.2), 0.01, 0.003)


@piece('nun_writing_set', (0.31, 0.06, 0.25), 'a sheet of parchment, an ink pot and two quills lying on a desk', kind='prop', budget=300)
def writing_set(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('parchment', (-0.14, 0.0, -0.12), (0.1, 0.01, 0.12)), ('ws_ink', (0.12, 0.0, -0.05), (0.17, 0.06, 0.0)))
        return
    face(f, 'parchment', [np.array(p) for p in ((-0.14, 0.004, 0.12), (0.1, 0.004, 0.12), (0.1, 0.004, -0.12), (-0.14, 0.004, -0.12))], np.array([0.0, 1.0, 0.0]))
    revolve(f, 'ws_ink', (0.145, 0.0, -0.03), [(0.0, 0.0), (0.028, 0.0), (0.028, 0.045), (0.012, 0.055), (0.0, 0.055)], sides(f, 8))
    bar(f, 'ws_feather', (0.1, 0.02, 0.0), (0.0, 0.01, 0.12), 0.012, 0.004)
    if f.detail == 0:
        bar(f, 'ws_feather', (0.12, 0.012, 0.1), (0.02, 0.008, 0.01), 0.012, 0.004)
        box(f, 'ws_ink', (-0.1, 0.005, -0.06), (0.02, 0.006, -0.05), grain=0)


@piece('nun_book_stack', (0.3, 0.2, 0.24), 'four books laid in a pile, the top one open at a ribbon', kind='prop', budget=420)
def book_stack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('ws_book_oxblood', (-0.15, 0.0, -0.12), (0.15, 0.17, 0.12)))
        return
    y = 0.0
    for k, (w, d, h, mat) in enumerate(((0.3, 0.22, 0.05, 'ws_book_oxblood'), (0.27, 0.2, 0.045, 'ws_book_tan'), (0.26, 0.19, 0.055, 'ws_book_green'), (0.22, 0.17, 0.035, 'ws_book_dun'))):
        sx = 0.01 * (-1) ** k
        box(f, mat, (-w / 2 + sx, y, -d / 2), (w / 2 + sx, y + h, d / 2), bevel=0.004, grain=0)
        if f.detail == 0:
            box(f, 'ws_book_pages', (-w / 2 + sx + 0.01, y + 0.004, d / 2 - 0.005), (w / 2 + sx - 0.005, y + h - 0.004, d / 2 + 0.003), grain=0)
        y += h
    if f.detail == 0:
        bar(f, 'ws_wool_red', (0.0, y, 0.0), (0.02, y - 0.03, 0.14), 0.01, 0.002)


@piece('nun_hanging_lamp', (0.34, 0.85, 0.34), 'a brass oil lamp with a pierced shade hung on a chain from a beam', kind='light', budget=900, rests='hanging')
def hanging_lamp(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('brass', (-0.15, -0.85, -0.15), (0.15, -0.5, 0.15)))
        return
    chain(f, (0.0, 0.0, 0.0), (0.0, -0.45, 0.0), link=0.045)
    n = sides(f, 14)
    revolve(f, 'brass', (0.0, -0.85, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.12, 0.03), (0.15, 0.1), (0.14, 0.2), (0.11, 0.28), (0.05, 0.34), (0.045, 0.4), (0.0, 0.4)], n)
    revolve(f, 'flame', (0.0, -0.74, 0.0), [(0.0, 0.0), (0.018, 0.01), (0.03, 0.05), (0.014, 0.1), (0.0, 0.14)], 6)
    if f.detail == 0:
        revolve(f, 'glass_clear', (0.0, -0.78, 0.0), [(0.12, 0.0), (0.11, 0.08), (0.08, 0.2), (0.065, 0.2)], 12)
        for k in range(3):
            a = 2.1 * k
            bar(f, 'brass', (0.1 * np.cos(a), -0.45, 0.1 * np.sin(a)), (0.0, -0.45, 0.0), 0.008, 0.008)
        nail(f, (0.0, -0.62, 0.0), size=0.02, material='brass')
