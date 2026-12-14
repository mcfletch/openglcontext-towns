"""The workshop's tables and what lies on them: books open at drawn pages, ledgers, papers, scrolls, an inkwell and quills, guttering candles, a drawing of the street and the named jar."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    bar,
    box,
    chain,
    disc,
    face,
    massing,
    nail,
    obox,
    revolve,
    sheet,
    turned_leg,
)
from openglcontext_towns.heroes.furnishings_workshop_curios import lying_book, spin_y, witch_candle
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, glass_jar, rough, tube, workshop

__all__ = ['TOP', 'BENCH_HEIGHT', 'BOOK_SPREADS']

TOP = 'ws_tabletop'
LEG = 'ws_oak_stained'
#: The height of the working surface of the long bench, the middle table, the side table and the round table.
BENCH_HEIGHT = {'ws_table_long': 0.86, 'ws_table_mid': 0.8, 'ws_table_side': 0.84, 'ws_table_round': 0.78, 'ws_table_work': 0.9}
#: The picture on each open book's pages.
BOOK_SPREADS = ('runes', 'anatomy', 'stars')


def _bench(f: Frame, w: float, d: float, h: float, *, drawers: int, shelf: bool) -> None:
    """A heavy trestle bench ``w`` by ``d`` with its working surface at ``h``: a thick stained top, four square legs, aprons, stretchers and a low shelf."""
    hw, hd = w / 2, d / 2
    t = 0.06
    if f.detail >= 2:
        massing(f, (TOP, (-hw, h - t, -hd), (hw, h, hd)), (LEG, (-hw + 0.07, 0.0, -hd + 0.06), (-hw + 0.16, h - t, hd - 0.06)),
                (LEG, (hw - 0.16, 0.0, -hd + 0.06), (hw - 0.07, h - t, hd - 0.06)))
        return
    box(f, TOP, (-hw, h - t, -hd), (hw, h, hd), bevel=0.012, grain=0)
    lx, lz = hw - 0.09, hd - 0.08
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, LEG, (sx * lx - 0.045, 0.0, sz * lz - 0.045), (sx * lx + 0.045, h - t, sz * lz + 0.045), bevel=0.006, grain=1)
    apron = (h - t - 0.13, h - t)
    box(f, LEG, (-lx, apron[0], -lz - 0.02), (lx, apron[1], -lz + 0.0), grain=0)
    box(f, LEG, (-lx, apron[0], lz + 0.0), (lx, apron[1], lz + 0.02), grain=0)
    for sx in (-1, 1):
        box(f, LEG, (sx * lx - 0.01, apron[0], -lz), (sx * lx + 0.01, apron[1], lz), grain=2)
    # drawers in the front apron, the first pulled out a hand's breadth
    if drawers:
        span = (2 * lx - 0.1) / drawers
        for k in range(drawers):
            x0 = -lx + 0.05 + k * span
            out = 0.09 if k == 0 else 0.0
            box(f, 'oak_mid', (x0 + 0.02, apron[0] + 0.015, lz + 0.02), (x0 + span - 0.02, apron[1] - 0.015, lz + 0.04 + out), bevel=0.004, grain=0)
            if f.detail == 0:
                revolve(f, 'iron', (x0 + span / 2, apron[0] + 0.055, lz + 0.04 + out), [(0.008, 0.0), (0.008, 0.014), (0.0, 0.014)], 6, axis=(0.0, 0.0, 1.0))
                if k == 0:
                    box(f, 'oak_dark', (x0 + 0.03, apron[0] + 0.02, lz - 0.06 + out), (x0 + span - 0.03, apron[0] + 0.03, lz + 0.02 + out))
    if shelf:
        low = 0.2
        for sx in (-1, 1):
            box(f, LEG, (sx * lx - 0.012, low, -lz), (sx * lx + 0.012, low + 0.03, lz), grain=2)
        for k in range(3):
            z0 = -lz + 0.02 + k * (2 * lz - 0.04) / 3
            box(f, 'oak_weathered', (-lx, low + 0.03, z0), (lx, low + 0.05, z0 + (2 * lz - 0.04) / 3 - 0.01), bevel=0.003, grain=0)
        if f.detail == 0:
            for sx in (-1, 1):
                nail(f, (sx * lx, low + 0.02, lz + 0.001), size=0.014)


def _round_table(f: Frame, radius: float, h: float) -> None:
    t = 0.05
    if f.detail >= 2:
        massing(f, (TOP, (-radius, h - t, -radius), (radius, h, radius)), (LEG, (-0.07, 0.0, -0.07), (0.07, h - t, 0.07)))
        return
    n = 20 if f.detail == 0 else 10
    revolve(f, TOP, (0.0, h - t, 0.0), [(0.0, -0.01), (0.12, -0.01), (radius * 0.97, -0.01), (radius, 0.0), (radius, t), (0.0, t)], n)
    turned_leg(f, LEG, 0.0, 0.0, 0.0, h - t - 0.01, 0.06, count=10 if f.detail == 0 else 6)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.3
        c, s = math.cos(a), math.sin(a)
        bar(f, LEG, (c * 0.05, 0.05, s * 0.05), (c * radius * 0.7, 0.04, s * radius * 0.7), 0.07, 0.07, bevel=0.01)


@workshop('ws_table_long', (2.4, 0.86, 0.96), 'a long heavy workbench of stained oak, burnt and inked, with two drawers, one pulled out, and a low shelf', kind='table', budget=1800,
          tags=('table',))
def table_long(f: Frame) -> None:
    _bench(f, 2.4, 0.9, BENCH_HEIGHT['ws_table_long'], drawers=2, shelf=True)


@workshop('ws_table_mid', (1.2, 0.8, 0.66), 'a plain scored work table with one drawer', kind='table', budget=1300, tags=('table',))
def table_mid(f: Frame) -> None:
    _bench(f, 1.2, 0.6, BENCH_HEIGHT['ws_table_mid'], drawers=1, shelf=True)


@workshop('ws_table_side', (1.3, 0.84, 0.5), 'a narrow side table of stained oak with a low shelf', kind='table', budget=1300, tags=('table',))
def table_side(f: Frame) -> None:
    _bench(f, 1.3, 0.5, BENCH_HEIGHT['ws_table_side'], drawers=0, shelf=True)


@workshop('ws_table_work', (1.7, 0.9, 0.59), 'a heavy low work bench of stained oak with two drawers, one pulled out a hand\'s breadth, and a shelf near the floor', kind='table', budget=1500, tags=('table', 'bench'))
def table_work(f: Frame) -> None:
    _bench(f, 1.7, 0.5, BENCH_HEIGHT['ws_table_work'], drawers=2, shelf=True)


@workshop('ws_table_round', (0.94, 0.78, 0.94), 'a round stained table on a turned pedestal with three feet', kind='table', budget=1000, tags=('table',))
def table_round(f: Frame) -> None:
    _round_table(f, 0.475, BENCH_HEIGHT['ws_table_round'])


# --- books and papers ---------------------------------------------------------------------------


def _open_book(f: Frame, spread: str, *, binding: str = 'leather_black') -> None:
    """A book open at ``spread``, its pages curving to the fold: 0.34 wide by 0.245 deep."""
    w, d = 0.34, 0.245
    if f.detail >= 2:
        rough(f, binding, (w, 0.045, d))
        return
    hw, hd = w / 2, d / 2
    cover = 0.012
    box(f, binding, (-hw, 0.0, -hd), (hw, cover, hd), bevel=0.003, grain=0)
    for sign in (-1, 1):
        box(f, 'ws_book_pages', (min(sign * 0.005, sign * (hw - 0.012)), cover, -hd + 0.008), (max(sign * 0.005, sign * (hw - 0.012)), cover + 0.016, hd - 0.008), grain=2)
    columns = 8 if f.detail == 0 else 2
    xs = np.linspace(-hw + 0.014, hw - 0.014, columns + 1)
    ys = cover + 0.016 + 0.006 * np.cos(np.abs(xs) / hw * math.pi / 2)
    grid = np.zeros((columns + 1, 2, 3))
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        grid[i, 0] = (x, y, hd - 0.012)
        grid[i, 1] = (x, y, -hd + 0.012)
    # the pages dip toward the fold and rise at the edges, as an open book lies
    sheet(f, spread, grid, (0.0, 0.0, 1.0, 1.0), facing=(0.0, 1.0, 0.0))
    if f.detail == 0:
        y = float(ys[-3]) + 0.0008
        face(f, 'ws_ribbon', [np.array(p) for p in ((0.06, y, -0.05), (0.072, y, -0.05), (0.072, y, hd + 0.04), (0.06, y, hd + 0.04))], np.array([0.0, 1.0, 0.0]))


def _book_model(spread: str) -> None:
    name = 'ws_book_open_' + spread

    @workshop(name, (0.34, 0.034, 0.285), 'an open book showing a drawn %s' % {'runes': 'page of runes',
              'anatomy': 'anatomical figure', 'stars': 'star chart', 'ledger': 'ledger ruled in two columns'}[spread], kind='book', budget=300, tags=('book', spread))
    def build(f: Frame) -> None:
        _open_book(f, 'ws_spread_' + spread, binding='ws_book_oxblood' if spread in ('runes', 'stars') else 'leather_black')


for _spread in BOOK_SPREADS:
    _book_model(_spread)


@workshop('ws_ledger_pair', (0.87, 0.06, 0.31), 'two ledgers side by side: one open at columns of figures, the other black, closed and clasped with brass', kind='book', budget=600,
          tags=('book', 'ledger', 'hint'))
def ledger_pair(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'leather_black', (0.78, 0.055, 0.3))
        return
    w, d = 0.34, 0.245
    hw, hd = w / 2, d / 2
    cx = -0.2
    box(f, 'leather_black', (cx - hw, 0.0, -hd), (cx + hw, 0.012, hd), bevel=0.003, grain=0)
    for sign in (-1, 1):
        box(f, 'ws_book_pages', (cx + min(sign * 0.005, sign * (hw - 0.012)), 0.012, -hd + 0.008), (cx + max(sign * 0.005, sign * (hw - 0.012)), 0.03, hd - 0.008), grain=2)
    columns = 6 if f.detail == 0 else 2
    xs = np.linspace(-hw + 0.014, hw - 0.014, columns + 1)
    grid = np.zeros((columns + 1, 2, 3))
    for i, x in enumerate(xs):
        y = 0.03 + 0.006 * math.cos(abs(x) / hw * math.pi / 2)
        grid[i, 0] = (cx + x, y, hd - 0.012)
        grid[i, 1] = (cx + x, y, -hd + 0.012)
    sheet(f, 'ws_spread_ledger', grid, (0.0, 0.0, 1.0, 1.0), facing=(0.0, 1.0, 0.0))
    lying_book(f, 'leather_black', (0.38, 0.0275, 0.0), (0.2, 0.055, 0.27), 0.12, gilt=True)
    if f.detail == 0:
        obox(f, 'ws_brass_dark', (0.36, 0.057, 0.12), spin_y(0.12), (0.018, 0.003, 0.012))
        obox(f, 'ws_brass_dark', (0.285, 0.03, 0.13), spin_y(0.12), (0.004, 0.012, 0.03))


@workshop('ws_book_stack', (0.36, 0.22, 0.36), 'six closed books heaped askew, the top one with a ribbon bookmark hanging', kind='book', budget=450, tags=('book',))
def book_stack(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_book_oxblood', (0.34, 0.19, 0.25))
        return
    bindings = ('ws_book_blue', 'ws_book_tan', 'leather_black', 'ws_book_green', 'ws_book_oxblood', 'ws_book_dun')
    y = 0.0
    for k, (material, size, yaw) in enumerate(zip(bindings, ((0.3, 0.04, 0.22), (0.27, 0.035, 0.2), (0.32, 0.05, 0.23), (0.24, 0.03, 0.18), (0.28, 0.038, 0.2), (0.22, 0.03, 0.17)),
                                                    (0.0, 0.3, -0.22, 0.15, -0.35, 0.5), strict=True)):
        lying_book(f, material, (0.01 * (k % 3) - 0.01, y + size[1] / 2, -0.005 * k), size, yaw, gilt=k % 2 == 0)
        y += size[1]
    if f.detail == 0:
        box(f, 'wool_red', (0.1, 0.19, 0.12), (0.112, 0.192, 0.2))


@workshop('ws_book_chained', (0.46, 0.08, 0.3), 'a black-bound book lying on the bench with its spine chained to an iron staple at the corner', kind='book', budget=600, tags=('book', 'hint'))
def book_chained(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'leather_black', (0.5, 0.06, 0.3))
        return
    lying_book(f, 'leather_black', (0.12, 0.0325, 0.0), (0.22, 0.065, 0.3), 0.0, gilt=True)
    for z in (-0.09, 0.09):
        obox(f, 'iron', (0.005, 0.07, z), spin_y(0.0), (0.012, 0.004, 0.01))
    chain(f, np.array([0.0, 0.07, 0.09]), np.array([-0.2, 0.012, 0.05]), link=0.03)
    chain(f, np.array([0.0, 0.07, -0.09]), np.array([-0.2, 0.012, -0.05]), link=0.03)
    if f.detail == 0:
        box(f, 'iron', (-0.235, 0.0, 0.02), (-0.205, 0.016, 0.06), bevel=0.003)


@workshop('ws_papers', (0.36, 0.03, 0.34), 'six loose sheets scattered and overlapping, written close and one a half-worked sum', kind='paper', budget=100, tags=('paper',))
def papers(f: Frame) -> None:
    if f.detail >= 2:
        f.quad('ws_sheet_script', (-0.15, 0.01, 0.15), (0.15, 0.01, 0.15), (0.15, 0.01, -0.15), (-0.15, 0.01, -0.15))
        return
    sheets = (('ws_sheet_script', 0.0, -0.02, 0.0, 0.26), ('ws_sheet_scrawl', 0.03, 0.02, 0.5, 0.26), ('ws_sheet_script', -0.03, 0.03, -0.8, 0.25),
              ('ws_sheet_scrawl', 0.0, -0.04, 1.9, 0.23), ('ws_sheet_script', 0.04, -0.01, 2.6, 0.24), ('ws_sheet_scrawl', -0.03, 0.0, -2.2, 0.22))
    for k, (material, x, z, yaw, length) in enumerate(sheets):
        width = length * 0.72
        y = 0.002 + 0.004 * k
        c, s = math.cos(yaw), math.sin(yaw)

        def at(u: float, v: float, x: float = x, z: float = z, c: float = c, s: float = s, y: float = y) -> tuple[float, float, float]:
            return (x + u * c + v * s, y, z - u * s + v * c)

        if f.detail > 0:
            f.quad(material, at(-width / 2, length / 2), at(width / 2, length / 2), at(width / 2, -length / 2), at(-width / 2, -length / 2), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
            continue
        # a crease across the middle lifts the sheet a little at the edges
        for half, (v0, v1) in enumerate(((length / 2, 0.0), (0.0, -length / 2))):
            lift = 0.004 if half == 0 else 0.0
            corners = (at(-width / 2, v0), at(width / 2, v0), at(width / 2, v1), at(-width / 2, v1))
            lifted = [(q[0], q[1] + (lift if k_ < 2 else 0.0), q[2]) for k_, q in enumerate(corners)]
            f.quad(material, *lifted, uv=[(0.0, 1.0 - half * 0.5), (1.0, 1.0 - half * 0.5), (1.0, 0.5 - half * 0.5), (0.0, 0.5 - half * 0.5)])


@workshop('ws_inkwell', (0.18, 0.27, 0.11), 'a pewter inkwell with three quills, spilled ink and a pounce pot', kind='writing', budget=650, tags=('writing',))
def inkwell(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'pewter', (0.1, 0.1, 0.1), centre=(-0.03, 0.0))
        return
    n = 10 if f.detail == 0 else 6
    revolve(f, 'pewter', (-0.04, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.045, 0.012), (0.04, 0.045), (0.028, 0.052), (0.028, 0.045)], n)
    disc(f, 'ws_ink', (-0.04, 0.045, 0.0), 0.026, n)
    if f.detail == 0:
        disc(f, 'ws_ink', (0.03, 0.002, 0.045), 0.03, 10)
        revolve(f, 'clay_pot', (0.065, 0.0, -0.02), [(0.0, 0.0), (0.022, 0.0), (0.022, 0.03), (0.014, 0.042), (0.0, 0.042)], 8)
    for tilt, yaw in ((0.45, 0.0), (0.3, 0.6), (0.55, -0.5)):
        base = np.array([-0.04, 0.045, 0.0])
        d = np.array([math.sin(tilt) * math.cos(yaw + 0.3), math.cos(tilt), math.sin(tilt) * math.sin(yaw + 0.3)])
        tip = base + d * 0.24
        tube(f, 'ws_book_pages', [base, (base + tip) / 2, tip], 0.0032, count=4 if f.detail else 5)
        if f.detail == 0:
            side = np.cross(d, [0.0, 1.0, 0.0])
            side = side / max(np.linalg.norm(side), 1e-6) * 0.02
            f.quad('ws_book_pages', tuple(base + d * 0.08 - side * 0.2), tuple(base + d * 0.08 + side * 0.2), tuple(tip + side), tuple(tip - side))


@workshop('ws_candle_ritual', (0.08, 0.12, 0.08), 'a black candle burnt down in a pool of its own wax, its flame violet', kind='candle', budget=220, tags=('candle', 'circle'))
def candle_ritual(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_wax_black', (0.04, 0.12, 0.04))
        return
    witch_candle(f, 0.0, 0.0, 0.0, colour='violet', height=0.075, radius=0.018)


@workshop('ws_candle_cluster', (0.18, 0.21, 0.18), 'three black candles of different heights standing in a crust of old wax on an iron dish, flames green and violet', kind='candle', budget=700,
          tags=('candle',))
def candle_cluster(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_wax_black', (0.16, 0.19, 0.12))
        return
    revolve(f, 'ws_iron_black', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.08, 0.0), (0.09, 0.014), (0.0, 0.014)], 12 if f.detail == 0 else 7)
    for x, z, h, colour in ((-0.04, -0.02, 0.15, 'green'), (0.035, 0.015, 0.1, 'violet'), (-0.005, 0.05, 0.065, 'green')):
        witch_candle(f, x, 0.014, z, colour=colour, height=h)


@workshop('ws_drawing_street', (0.36, 0.04, 0.44), 'a large ink drawing of the shop\'s own street front with the windows and door crossed in red, held flat by a knife and a stone', kind='paper',
          budget=250, tags=('paper', 'hint'))
def drawing_street(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'parchment', (0.34, 0.01, 0.44))
        return
    f.quad('ws_sheet_street', (-0.17, 0.003, 0.22), (0.17, 0.003, 0.22), (0.17, 0.003, -0.22), (-0.17, 0.003, -0.22), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    obox(f, 'steel_bright', (-0.1, 0.012, -0.12), spin_y(0.7), (0.07, 0.004, 0.011))
    if f.detail > 0:
        return
    ellipsoid(f, 'stone_grey', (0.12, 0.022, 0.15), (0.04, 0.022, 0.035), count=8, rows=5)
    obox(f, 'oak_dark', (-0.1 + 0.075 * math.cos(0.7) * -1, 0.016, -0.12 + 0.075 * math.sin(0.7) * 1), spin_y(0.7), (0.03, 0.014, 0.012))


@workshop('ws_jar_named', (0.1, 0.22, 0.1), 'a stoppered jar of amber liquid holding a lock of dark hair, a wax seal and a label in a looping hand with a townsman\'s name', kind='curio',
          budget=600, tags=('jar', 'hint'))
def jar_named(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_glass_green', (0.11, 0.2, 0.11))
        return
    glass_jar(f, 0.0, 0.0, 0.0, radius=0.055, height=0.2, glass='ws_glass_green')
    if f.detail == 0:
        ellipsoid(f, 'ws_gem_amber', (0.0, 0.085, 0.0), (0.046, 0.075, 0.046), count=10, rows=6)
        tube(f, 'plain_dark', [(0.0, 0.14, 0.0), (0.012, 0.1, 0.01), (-0.01, 0.06, -0.005), (0.008, 0.03, 0.006)], 0.006, count=5)
        f.quad('ws_label_name', (-0.036, 0.06, 0.0545), (0.036, 0.06, 0.0545), (0.036, 0.12, 0.0545), (-0.036, 0.12, 0.0545), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        revolve(f, 'ws_blood', (0.0, 0.2, 0.0), [(0.0, 0.0), (0.035, 0.0), (0.035, 0.006), (0.0, 0.01)], 10)
