"""The library, the study hall and the refectory: a tall bookcase full of books, a reading desk, a globe, a library ladder, long tables and benches, the reader's lectern and a writing slope.

Each piece is drawn at the origin on the floor, centred on its footprint, the front toward +z (a piece that stands against a wall has its back
at ``-z``), at three levels of detail.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.furnishings_base import bar, box, face, massing, nail, plank, revolve
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, ring
from openglcontext_towns.rng import unit

FRAME, DARK, WEATHERED = 'oak_mid', 'oak_dark', 'oak_weathered'
SPINES = ('ws_book_oxblood', 'ws_book_tan', 'ws_book_green', 'ws_book_blue', 'ws_book_dun', 'ws_book_plum', 'ws_book_ochre', 'ws_book_black')


def book_row(f: Frame, x0: float, x1: float, y: float, z0: float, z1: float, top: float, seed: str) -> None:
    """Books standing on a shelf between ``x0`` and ``x1`` at height ``y``, spines toward +z, none taller than ``top``.

    Volumes come in sets of one binding. At detail 0 each book is a box with a gilt band on some spines; at detail 1 a set is one block.
    """
    books: list[tuple[float, float, float, str, float]] = []
    x, k, binding, left = x0 + 0.01, 0, '', 0
    while True:
        w = 0.022 + 0.03 * unit(seed, 'w', k)
        if x + w > x1 - 0.04:
            break
        if left == 0:
            binding = SPINES[int(unit(seed, 'm', k) * len(SPINES))]
            left = 1 + int(unit(seed, 'n', k) * 5)
        left -= 1
        books.append((x, w, top * (0.72 + 0.28 * unit(seed, 'h', k)), binding, z1 - z0 - 0.025 * unit(seed, 'd', k)))
        x += w + 0.002
        k += 1
    if f.detail == 0:
        for k, (bx, w, h, material, depth) in enumerate(books):
            box(f, material, (bx, y, z1 - depth), (bx + w, y + h, z1), grain=1, faces='xXyZ')
            if unit(seed, 'band', k) < 0.5:
                yb = y + h * 0.8
                f.quad('gold', (bx, yb, z1 + 0.001), (bx + w, yb, z1 + 0.001), (bx + w, yb + 0.008, z1 + 0.001), (bx, yb + 0.008, z1 + 0.001))
        return
    start = 0
    for end in range(1, len(books) + 1):
        if end == len(books) or books[end][3] != books[start][3]:
            first, last = books[start], books[end - 1]
            box(f, first[3], (first[0], y, z0), (last[0] + last[1], y + max(b[2] for b in books[start:end]), z1), grain=1, faces='xXyZ')
            start = end


@piece('nun_library_case', (1.3, 2.85, 0.42), 'a tall bookcase of oak with a moulded cornice, six shelves of bound books with gilt bands on their spines and a few lying flat', kind='bookcase', budget=3800)
def library_case(f: Frame) -> None:
    w, d, h = 1.3, 0.42, 2.85
    if f.detail >= 2:
        massing(f, (DARK, (-w / 2, 0.0, -d / 2), (w / 2, 0.1, d / 2)), (FRAME, (-w / 2, 0.1, -d / 2), (w / 2, h, -d / 2 + 0.04)), (FRAME, (-w / 2, 0.1, -d / 2), (-w / 2 + 0.04, h, d / 2)),
                (FRAME, (w / 2 - 0.04, 0.1, -d / 2), (w / 2, h, d / 2)), ('ws_book_oxblood', (-w / 2 + 0.04, 0.12, -d / 2 + 0.05), (w / 2 - 0.04, h - 0.18, d / 2 - 0.04)))
        return
    box(f, DARK, (-w / 2, 0.0, -d / 2), (w / 2, 0.1, d / 2), bevel=0.008, grain=0)
    box(f, FRAME, (-w / 2, 0.1, -d / 2), (-w / 2 + 0.035, h - 0.12, d / 2), bevel=0.006, grain=1)
    box(f, FRAME, (w / 2 - 0.035, 0.1, -d / 2), (w / 2, h - 0.12, d / 2), bevel=0.006, grain=1)
    box(f, WEATHERED, (-w / 2 + 0.035, 0.1, -d / 2), (w / 2 - 0.035, h - 0.12, -d / 2 + 0.02), grain=1)
    # the cornice: a board, a cove and a cap
    box(f, FRAME, (-w / 2 - 0.02, h - 0.12, -d / 2 - 0.01), (w / 2 + 0.02, h - 0.06, d / 2 + 0.03), bevel=0.008, grain=0)
    box(f, DARK, (-w / 2 - 0.04, h - 0.06, -d / 2 - 0.02), (w / 2 + 0.04, h, d / 2 + 0.05), bevel=0.01, grain=0)
    shelves = [0.1 + 0.4 * k for k in range(7)]
    for y in shelves[1:]:
        box(f, FRAME, (-w / 2 + 0.035, y - 0.012, -d / 2 + 0.02), (w / 2 - 0.035, y + 0.012, d / 2 - 0.005), bevel=0.004, grain=0)
    for k in range(6):
        y = shelves[k] + 0.012 if k else 0.1
        book_row(f, -w / 2 + 0.045, w / 2 - 0.045, y, -d / 2 + 0.03, d / 2 - 0.02, 0.34 if k < 5 else 0.3, 'case%d' % k)
    if f.detail == 0:
        # a pile of books lying flat on the third shelf's end, a rolled map in the fifth
        y = shelves[2] + 0.012
        for j, (bw, bh) in enumerate(((0.2, 0.04), (0.18, 0.035))):
            box(f, 'ws_book_tan' if j else 'ws_book_oxblood', (w / 2 - 0.05 - bw, y + 0.0, -0.1), (w / 2 - 0.05, y + bh, 0.12), bevel=0.003, grain=0)
        revolve(f, 'map_parchment', (-0.2, shelves[4] + 0.05, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.3), (0.0, 0.3)], 8, axis=(1.0, 0.0, 0.0))


@piece('nun_reading_desk', (0.75, 1.2, 0.6), 'a standing reading desk with a slanted top and a ledge, an open book held by a cord, and a shelf for more under it', kind='desk', budget=1500)
def reading_desk(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.375, 0.0, -0.3), (0.375, 0.95, 0.3)), (DARK, (-0.375, 0.95, -0.3), (0.375, 1.2, 0.0)))
        return
    for sx in (-1, 1):
        box(f, FRAME, (sx * 0.33 - 0.03, 0.0, -0.3), (sx * 0.33 + 0.03, 1.0, -0.24), bevel=0.006, grain=1)
        box(f, FRAME, (sx * 0.33 - 0.03, 0.0, 0.24), (sx * 0.33 + 0.03, 0.95, 0.3), bevel=0.006, grain=1)
        box(f, DARK, (sx * 0.33 - 0.02, 0.0, -0.3), (sx * 0.33 + 0.02, 0.07, 0.3), bevel=0.004, grain=2)
    box(f, WEATHERED, (-0.33, 0.35, -0.27), (0.33, 0.38, 0.27), bevel=0.004, grain=0)
    box(f, FRAME, (-0.36, 0.9, -0.28), (0.36, 0.95, 0.3), bevel=0.006, grain=0)
    # the slanted top: rises to the back, ledge at the front
    pts = [np.array(p) for p in ((-0.38, 0.95, 0.3), (0.38, 0.95, 0.3), (0.38, 1.18, -0.28), (-0.38, 1.18, -0.28))]
    face(f, FRAME, pts, np.array([0.0, 1.0, 0.5]))
    for sx in (-1, 1):
        face(f, DARK, [np.array(p) for p in ((sx * 0.38, 0.95, 0.3), (sx * 0.38, 1.18, -0.28), (sx * 0.38, 0.95, -0.28))], np.array([sx, 0.0, 0.0]))
    box(f, DARK, (-0.38, 0.95, 0.28), (0.38, 1.02, 0.32), bevel=0.004, grain=0)
    box(f, DARK, (-0.38, 1.18, -0.3), (0.38, 1.2, -0.26), grain=0)
    if f.detail == 0:
        face(f, 'ws_book_pages', [np.array(p) for p in ((-0.2, 1.045, 0.22), (0.2, 1.045, 0.22), (0.2, 1.125, 0.0), (-0.2, 1.125, 0.0))], np.array([0.0, 1.0, 0.5]))
        face(f, 'ws_book_oxblood', [np.array(p) for p in ((-0.22, 1.04, 0.225), (0.22, 1.04, 0.225), (0.22, 1.12, -0.02), (-0.22, 1.12, -0.02))], np.array([0.0, 1.0, 0.5]))
        face(f, 'ws_book_pages', [np.array(p) for p in ((-0.2, 1.05, 0.2), (0.0, 1.05, 0.2), (0.0, 1.12, 0.0), (-0.2, 1.12, 0.0))], np.array([0.0, 1.0, 0.5]))
        box(f, 'ws_book_dun', (-0.2, 0.38, -0.2), (0.0, 0.5, 0.1), bevel=0.004, grain=0)
        box(f, 'ws_book_green', (0.05, 0.38, -0.2), (0.25, 0.46, 0.1), bevel=0.004, grain=0)


@piece('nun_globe', (0.46, 0.86, 0.45), 'a globe of painted parchment in a brass meridian on a turned oak stand with three feet', kind='instrument', budget=2200)
def globe(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.25, 0.0, -0.25), (0.25, 0.5, 0.25)), ('map_parchment', (-0.2, 0.5, -0.2), (0.2, 0.82, 0.2)))
        return
    n = 16 if f.detail == 0 else 8
    lathe(f, FRAME, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.12, 0.05), (0.05, 0.1), (0.04, 0.2), (0.07, 0.3), (0.04, 0.42), (0.03, 0.5)], count=n)
    for k in range(3):
        a = 2.0 * math.pi * k / 3.0
        bar(f, FRAME, (0.03 * math.cos(a), 0.34, 0.03 * math.sin(a)), (0.24 * math.cos(a), 0.0, 0.24 * math.sin(a)), 0.035, 0.035, bevel=0.005)
    ellipsoid(f, 'map_parchment', (0.0, 0.64, 0.0), (0.18, 0.18, 0.18), count=n, rows=n // 2, uv=(1.0, 1.0))
    ring(f, 'brass', (0.0, 0.64, 0.0), 0.205, 0.012, axis=(1.0, 0.0, 0.0), count=n, sides=4)
    if f.detail == 0:
        ring(f, 'brass', (0.0, 0.64, 0.0), 0.2, 0.008, axis=(0.0, 1.0, 0.0), count=n, sides=4)
        bar(f, 'brass', (0.0, 0.43, 0.0), (0.0, 0.46, 0.0), 0.02, 0.02)


@piece('nun_library_ladder', (0.5, 2.7, 0.78), 'a tall ladder of ash with iron hooks at the top that lean on a shelf, its rungs worn pale', kind='ladder', budget=900)
def library_ladder(f: Frame) -> None:
    top_z, foot_z = -0.37, 0.37
    if f.detail >= 2:
        massing(f, (FRAME, (-0.25, 0.0, 0.34), (-0.21, 0.06, 0.4)), (FRAME, (0.21, 0.0, 0.34), (0.25, 0.06, 0.4)), (FRAME, (-0.25, 2.6, -0.4), (0.25, 2.7, -0.34)))
        return
    for sx in (-1, 1):
        bar(f, FRAME, (sx * 0.22, 0.0, foot_z), (sx * 0.22, 2.7, top_z), 0.045, 0.03, bevel=0.005, up=(0.0, 0.0, 1.0))
    rungs = 9 if f.detail == 0 else 5
    for k in range(rungs):
        t = (k + 0.7) / (rungs + 0.4)
        y, z = 2.7 * t, foot_z + (top_z - foot_z) * t
        bar(f, 'oak_weathered', (-0.22, y, z), (0.22, y, z), 0.03, 0.03, bevel=0.004)
    if f.detail == 0:
        for sx in (-1, 1):
            bar(f, 'iron', (sx * 0.22, 2.62, top_z - 0.03), (sx * 0.22, 2.7, top_z - 0.06), 0.02, 0.012)
            box(f, 'iron', (sx * 0.22 - 0.012, 2.6, top_z - 0.08), (sx * 0.22 + 0.012, 2.72, top_z - 0.06), grain=1)


@piece('nun_long_table', (3.0, 0.78, 0.82), 'a long scrubbed table of thick oak boards pegged to two splayed trestle ends with a stretcher through them, the top worn pale along its edges', kind='table', budget=1700)
def long_table(f: Frame) -> None:
    length, depth = 3.0, 0.82
    if f.detail >= 2:
        massing(f, (WEATHERED, (-length / 2, 0.72, -depth / 2), (length / 2, 0.78, depth / 2)), (FRAME, (-1.25, 0.0, -0.3), (-1.15, 0.72, 0.3)), (FRAME, (1.15, 0.0, -0.3), (1.25, 0.72, 0.3)))
        return
    plank(f, WEATHERED, -length / 2, length / 2, 0.72, 0.775, -depth / 2, 0.0, worn=((-1.5, -1.1), (0.8, 1.5)), worn_back=True)
    plank(f, WEATHERED, -length / 2, length / 2, 0.72, 0.775, 0.0, depth / 2, worn=((-0.6, 0.7),), worn_back=False, worn_front=True)
    for sx in (-1, 1):
        x = sx * 1.2
        for sz in (-1, 1):
            bar(f, FRAME, (x, 0.72, sz * 0.14), (x + sx * 0.05, 0.0, sz * 0.32), 0.07, 0.055, bevel=0.006, up=(1.0, 0.0, 0.0))
        box(f, DARK, (x - 0.06, 0.62, -0.3), (x + 0.06, 0.72, 0.3), bevel=0.006, grain=2)
        box(f, DARK, (x - 0.045, 0.1, -0.33), (x + 0.045, 0.16, 0.33), bevel=0.004, grain=2)
    box(f, DARK, (-1.3, 0.28, -0.025), (1.3, 0.34, 0.025), bevel=0.005, grain=0)
    if f.detail == 0:
        for sx in (-1, 1):
            box(f, WEATHERED, (sx * 1.2 + sx * 0.07 - 0.015, 0.25, -0.04), (sx * 1.2 + sx * 0.07 + 0.015, 0.37, 0.04), grain=1)
        for x in (-1.0, 0.0, 1.0):
            nail(f, (x, 0.776, -0.2), size=0.012, material='oak_dark')


@piece('nun_long_bench', (3.0, 0.45, 0.3), 'a long plank bench on two splayed board ends, the seat worn smooth', kind='seat', budget=900)
def long_bench(f: Frame) -> None:
    length = 3.0
    if f.detail >= 2:
        massing(f, (WEATHERED, (-length / 2, 0.4, -0.15), (length / 2, 0.45, 0.15)), (FRAME, (-1.2, 0.0, -0.13), (-1.15, 0.4, 0.13)), (FRAME, (1.15, 0.0, -0.13), (1.2, 0.4, 0.13)))
        return
    plank(f, WEATHERED, -length / 2, length / 2, 0.4, 0.445, -0.15, 0.15, worn=((-1.3, 1.3),), worn_back=True)
    for sx in (-1, 1):
        x = sx * 1.2
        box(f, FRAME, (x - 0.03, 0.0, -0.13), (x + 0.03, 0.4, 0.13), bevel=0.006, grain=1)
        box(f, DARK, (x - 0.045, 0.0, -0.14), (x + 0.045, 0.05, 0.14), bevel=0.004, grain=2)
    box(f, DARK, (-1.2, 0.18, -0.02), (1.2, 0.22, 0.02), grain=0)


@piece('nun_lectern', (1.1, 1.75, 1.0), 'the refectory reader\'s stand: a low plank platform with two steps, a slanted desk with a bound book on it and a rail along the open sides', kind='lectern', budget=2000)
def lectern(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.55, 0.0, -0.5), (0.55, 0.4, 0.5)), (DARK, (-0.3, 0.4, -0.45), (0.3, 1.75, -0.1)))
        return
    box(f, FRAME, (-0.55, 0.0, -0.5), (0.55, 0.38, 0.35), bevel=0.008, grain=0)
    plank(f, WEATHERED, -0.55, 0.55, 0.38, 0.42, -0.5, 0.35, worn=((-0.2, 0.2),), worn_back=False)
    box(f, FRAME, (-0.4, 0.0, 0.35), (0.4, 0.2, 0.5), bevel=0.006, grain=0)
    box(f, WEATHERED, (-0.4, 0.17, 0.33), (0.4, 0.2, 0.5), grain=0)
    # the desk: a post on the platform, a slanted top with a ledge, and a rail either side
    box(f, DARK, (-0.28, 0.42, -0.42), (-0.22, 1.2, -0.3), bevel=0.006, grain=1)
    box(f, DARK, (0.22, 0.42, -0.42), (0.28, 1.2, -0.3), bevel=0.006, grain=1)
    box(f, DARK, (-0.26, 0.9, -0.42), (0.26, 1.0, -0.3), bevel=0.006, grain=0)
    top = [np.array(p) for p in ((-0.36, 1.18, -0.05), (0.36, 1.18, -0.05), (0.36, 1.55, -0.42), (-0.36, 1.55, -0.42))]
    face(f, FRAME, top, np.array([0.0, 1.0, 0.5]))
    for sx in (-1, 1):
        face(f, DARK, [np.array(p) for p in ((sx * 0.36, 1.18, -0.05), (sx * 0.36, 1.55, -0.42), (sx * 0.36, 1.18, -0.42))], np.array([sx, 0.0, 0.0]))
    box(f, DARK, (-0.36, 1.16, -0.07), (0.36, 1.24, -0.03), bevel=0.004, grain=0)
    box(f, DARK, (-0.36, 1.55, -0.44), (0.36, 1.58, -0.4), grain=0)
    for sx in (-1, 1):
        x = sx * 0.5
        box(f, DARK, (x - 0.025, 0.42, 0.25), (x + 0.025, 0.95, 0.3), bevel=0.004, grain=1)
        box(f, DARK, (x - 0.025, 0.42, -0.45), (x + 0.025, 0.95, -0.4), bevel=0.004, grain=1)
        bar(f, DARK, (x, 0.95, -0.45), (x, 0.95, 0.3), 0.04, 0.04, bevel=0.006)
    if f.detail == 0:
        face(f, 'ws_book_pages', [np.array(p) for p in ((-0.25, 1.26, -0.08), (0.25, 1.26, -0.08), (0.25, 1.5, -0.36), (-0.25, 1.5, -0.36))], np.array([0.0, 1.0, 0.5]))
        face(f, 'ws_book_oxblood', [np.array(p) for p in ((-0.27, 1.25, -0.1), (0.27, 1.25, -0.1), (0.27, 1.49, -0.38), (-0.27, 1.49, -0.38))], np.array([0.0, 1.0, 0.5]))
        face(f, 'ws_book_pages', [np.array(p) for p in ((-0.22, 1.27, -0.1), (0.0, 1.27, -0.1), (0.0, 1.5, -0.37), (-0.22, 1.5, -0.37))], np.array([0.0, 1.0, 0.5]))


@piece('nun_writing_slope', (0.55, 0.22, 0.42), 'a slanted writing board on two feet with a ledge and a pen groove, to stand on a table', kind='desk', budget=360)
def writing_slope(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.27, 0.0, -0.21), (0.27, 0.12, 0.21)))
        return
    for sx in (-1, 1):
        face(f, FRAME, [np.array(p) for p in ((sx * 0.265, 0.0, 0.2), (sx * 0.265, 0.0, -0.2), (sx * 0.265, 0.22, -0.2), (sx * 0.265, 0.07, 0.2))], np.array([sx, 0.0, 0.0]))
    face(f, FRAME, [np.array(p) for p in ((-0.275, 0.07, 0.2), (0.275, 0.07, 0.2), (0.275, 0.22, -0.2), (-0.275, 0.22, -0.2))], np.array([0.0, 1.0, 0.4]))
    box(f, DARK, (-0.275, 0.0, 0.19), (0.275, 0.07, 0.21), bevel=0.004, grain=0)
    box(f, FRAME, (-0.275, 0.0, -0.21), (0.275, 0.22, -0.19), bevel=0.004, grain=0)
    if f.detail == 0:
        box(f, DARK, (-0.275, 0.07, 0.17), (0.275, 0.095, 0.2), grain=0)
        face(f, 'parchment', [np.array(p) for p in ((-0.18, 0.1, 0.12), (0.12, 0.1, 0.12), (0.12, 0.2, -0.14), (-0.18, 0.2, -0.14))], np.array([0.0, 1.0, 0.4]))
