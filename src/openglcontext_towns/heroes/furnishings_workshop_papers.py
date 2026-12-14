"""Paper in the workshop: stacks of old sheets, scrolls loose and in racks, buckets and stands, charts pinned on walls and hung across the beams, a board of pinned notes joined with red string, a slate of chalk writing, quills, candle stubs and a spilt inkwell.

Every sheet is a drawn picture (:mod:`~openglcontext_towns.heroes.artwork_workshop_charts`) on simple geometry. A wall piece has its origin on the wall at the bottom of the piece, its front toward +z (the
room) and ``rests='wall'``; a hanging piece has its highest point on the ceiling and ``rests='hanging'``. Everything else rests on a surface.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.artwork_workshop_charts import CHART_ASPECTS
from openglcontext_towns.heroes.furnishings_base import bar, box, massing, obox, revolve, sheet, unit
from openglcontext_towns.heroes.furnishings_workshop_curios import spin_y
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    ellipsoid,
    lathe,
    lowered,
    skin,
    tube,
    workshop,
)

__all__ = ['CHART_SIZE', 'wall_name', 'beam_name', 'PILES', 'SCROLLS']

EDGE = 'ws_page_edge'
#: The height in metres of each wall chart; its width follows its aspect.
CHART_SIZE = 0.56
#: The names of the models of stacked papers and of scrolls.
PILES = ('ws_papers_pile_a', 'ws_papers_pile_b', 'ws_papers_pile_c')
SCROLLS = ('ws_scroll_loose_a', 'ws_scroll_loose_b', 'ws_scroll_bundle', 'ws_scroll_rack', 'ws_scroll_bucket', 'ws_chart_stand')


def wall_name(chart: str) -> str:
    """The model name of ``chart`` (``'ws_chart_map'``...) pinned to a wall."""
    return 'ws_wall_' + chart.removeprefix('ws_chart_')


def beam_name(variant: str) -> str:
    """The model name of the line of charts hung from a beam, variant ``'a'``, ``'b'`` or ``'c'``."""
    return 'ws_beam_charts_' + variant


def _at(yaw: float, u: float, v: float) -> tuple[float, float]:
    """The model ``(x, z)`` of the point ``u`` along and ``v`` across a thing turned ``yaw`` about +y."""
    c, s = math.cos(yaw), math.sin(yaw)
    return u * c + v * s, -u * s + v * c


def _flat_sheet(f: Frame, top: str, x: float, y: float, z: float, w: float, d: float, yaw: float, *, thick: float = 0.0012, uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> float:
    """A sheet ``w`` by ``d`` lying on a surface at ``y`` with the picture ``top`` on its upper side; returns the height of its upper side."""
    obox(f, EDGE, (x, y + thick / 2, z), spin_y(yaw), (w / 2, thick / 2, d / 2), faces='xXzZ')
    if f.detail >= 2:
        return y + thick
    corners = [_at(yaw, -w / 2, d / 2), _at(yaw, w / 2, d / 2), _at(yaw, w / 2, -d / 2), _at(yaw, -w / 2, -d / 2)]
    u0, v0, u1, v1 = uv
    f.quad(top, *[(x + a, y + thick, z + b) for a, b in corners], uv=[(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
    return y + thick


def _pin(f: Frame, x: float, y: float, z: float, material: str = 'ws_brass_dark', r: float = 0.005) -> None:
    ellipsoid(f, material, (x, y, z), (r, r, r * 0.6), count=6 if f.detail == 0 else 4, rows=3)


def _pile(f: Frame, seed: int, tops: tuple[str, ...], count: int, width: float, depth: float, *, tie: bool = False, weight: bool = False) -> None:
    """A pile of ``count`` old sheets, each turned and shifted a little, the top three showing ``tops``; tied with a cord and sealed, or held down by a stone."""
    rng = np.random.default_rng(seed)
    if f.detail >= 2:
        massing(f, (EDGE, (-width / 2, 0.0, -depth / 2), (width / 2, count * 0.0035, depth / 2)))
        return
    y = 0.0
    sheets = count if f.detail == 0 else count // 2
    for k in range(sheets):
        top = tops[k - (sheets - len(tops))] if k >= sheets - len(tops) else EDGE
        w, d = width * float(rng.uniform(0.82, 1.0)), depth * float(rng.uniform(0.82, 1.0))
        y = _flat_sheet(f, top, float(rng.uniform(-0.012, 0.012)), y, float(rng.uniform(-0.012, 0.012)), w, d, float(rng.uniform(-0.18, 0.18)), thick=0.0035)
    if f.detail == 0:
        if tie:
            for z in (-depth * 0.2, depth * 0.2):
                tube(f, 'ws_cord', [(-width / 2 - 0.004, y * 0.5, z), (0.0, y + 0.003, z), (width / 2 + 0.004, y * 0.5, z)], 0.0022, count=4, ends=False)
            ellipsoid(f, 'ws_wax_red', (0.0, y + 0.004, 0.0), (0.016, 0.005, 0.016), count=8, rows=3)
        if weight:
            ellipsoid(f, 'stone_dark', (width * 0.15, y + 0.025, depth * 0.1), (0.04, 0.026, 0.034), count=8, rows=5)


def _scroll(f: Frame, x: float, y: float, z: float, length: float, radius: float, yaw: float, *, tied: bool = True, wax: bool = True, material: str = 'ws_parchment') -> None:
    """A scroll lying along its own x (turned ``yaw``) with its middle at ``(x, y + radius, z)``: a roll of parchment, a ribbon and a seal; the ends show the spiral of the roll."""
    n = 10 if f.detail == 0 else 6
    a, b = _at(yaw, -length / 2, 0.0), _at(yaw, length / 2, 0.0)
    if f.detail >= 2:
        massing(f, (material, (x - length / 2, y, z - radius), (x + length / 2, y + 2 * radius, z + radius)))
        return
    tube(f, material, [(x + a[0], y + radius, z + a[1]), (x, y + radius, z), (x + b[0], y + radius, z + b[1])], radius, count=n, ends=False)
    for sign, (px, pz) in ((-1.0, a), (1.0, b)):
        direction = unit(np.array([math.cos(yaw), 0.0, -math.sin(yaw)]))
        lathe(f, 'ws_dried', (x + px, y + radius, z + pz), [(0.0, 0.0), (radius * 0.9, 0.0)], count=n, axis=tuple(direction * sign))
        lathe(f, 'ws_parchment', (x + px, y + radius, z + pz), [(radius * 0.35, 0.0006 * sign), (radius, 0.0006 * sign)], count=n, axis=tuple(direction * sign))
    if f.detail == 0 and tied:
        c = _at(yaw, length * 0.22, 0.0)
        ring_points = [(x + c[0] + radius * 1.04 * math.sin(t) * math.sin(yaw), y + radius + radius * 1.04 * math.cos(t), z + c[1] + radius * 1.04 * math.sin(t) * math.cos(yaw))
                       for t in np.linspace(0.0, 2 * math.pi, 10)]
        tube(f, 'ws_ribbon', ring_points, 0.0035, count=4, ends=False)
        if wax:
            ellipsoid(f, 'ws_wax_red', (x + c[0], y + radius * 2.02, z + c[1]), (0.012, 0.005, 0.012), count=7, rows=3)


def _rack_hole_scroll(f: Frame, x: float, y: float, z: float, radius: float, length: float, tilt: float) -> None:
    """A scroll stood in a hole with its top at an angle, drawn as a tube from ``y`` up ``length`` along a lean of ``tilt``."""
    tube(f, 'ws_parchment', [(x, y, z), (x + math.sin(tilt) * length * 0.5, y + length * 0.5, z), (x + math.sin(tilt) * length, y + length * math.cos(tilt), z)], radius,
         count=8 if f.detail == 0 else 5, ends=False)
    if f.detail == 0:
        lathe(f, 'ws_dried', (x + math.sin(tilt) * length, y + length * math.cos(tilt), z), [(0.0, 0.0), (radius * 0.9, 0.0)], count=8, axis=(math.sin(tilt), math.cos(tilt), 0.0))


@workshop('ws_papers_pile_a', (0.24, 0.04, 0.3), 'a low pile of ten loose sheets of old paper, the top ones covered in close handwriting and a sum', kind='paper', budget=900, tags=('paper', 'pile'))
def pile_a(f: Frame) -> None:
    _pile(f, 11, ('ws_sheet_script', 'ws_sheet_scrawl'), 12, 0.2, 0.28)


@workshop('ws_papers_pile_b', (0.29, 0.15, 0.24), 'a thick bundle of papers tied with cord and sealed in red wax, a stone on top to hold it down', kind='paper', budget=1200, tags=('paper', 'pile'))
def pile_b(f: Frame) -> None:
    _pile(f, 12, ('ws_sheet_scrawl',), 28, 0.26, 0.19, tie=True, weight=True)


@workshop('ws_papers_pile_c', (0.28, 0.08, 0.33), 'a tall untidy pile of parchment sheets with a chart of the town on top, a burn mark on its edge', kind='paper', budget=1100, tags=('paper', 'pile'))
def pile_c(f: Frame) -> None:
    _pile(f, 13, ('ws_chart_town', 'ws_chart_hand'), 24, 0.22, 0.3)


@workshop('ws_scroll_loose_a', (0.4, 0.06, 0.1), 'a scroll of parchment tied with a red ribbon and a wax seal', kind='paper', budget=400, tags=('paper', 'scroll'))
def scroll_loose_a(f: Frame) -> None:
    _scroll(f, 0.0, 0.0, 0.0, 0.38, 0.028, 0.15)


@workshop('ws_scroll_loose_b', (0.5, 0.06, 0.34), 'a scroll unrolled across a table, its far end curling back on itself, a map of coast and hills on it', kind='paper', budget=900, tags=('paper', 'scroll'))
def scroll_loose_b(f: Frame) -> None:
    n = 6 if f.detail == 0 else 3
    w, d = 0.5, 0.34
    x = np.linspace(-w / 2, w / 2, 9 if f.detail == 0 else 3)
    z = np.linspace(-d / 2, d / 2, n)
    grid = np.zeros((len(x), len(z), 3))
    for i, xi in enumerate(x):
        curl = (abs(xi) / (w / 2)) ** 6 * 0.035
        for j, zj in enumerate(z):
            grid[i, j] = (xi, 0.004 + curl + 0.003 * math.sin(xi * 14.0 + zj * 6.0), zj)
    skin(f, 'ws_chart_map', grid, around=grid.reshape(-1, 3).mean(axis=0) - np.array([0.0, 50.0, 0.0]), uv='unit')
    if f.detail >= 2:
        return
    for sx in (-1.0, 1.0):
        tube(f, 'ws_parchment', [(sx * (w / 2 + 0.004), 0.03, -d / 2 - 0.0), (sx * (w / 2 + 0.004), 0.03, 0.0), (sx * (w / 2 + 0.004), 0.03, d / 2)], 0.026, count=8 if f.detail == 0 else 5, ends=False)


@workshop('ws_scroll_bundle', (0.42, 0.12, 0.12), 'four scrolls lying in a heap, tied in pairs with cord, one sealed in black wax', kind='paper', budget=1400, tags=('paper', 'scroll'))
def scroll_bundle(f: Frame) -> None:
    for k, (x, y, z, yaw) in enumerate(((0.0, 0.0, -0.025, 0.05), (0.0, 0.0, 0.025, -0.04), (0.01, 0.05, 0.0, 0.1), (-0.03, 0.0, 0.0, 0.0))):
        _scroll(f, x, y, z, 0.38 - 0.02 * k, 0.024, yaw, tied=k < 2, wax=k == 0)


@workshop('ws_scroll_rack', (0.56, 0.4, 0.26), 'a rack of twelve pigeonholes in dark oak, a scroll lying in each with its end showing', kind='paper', budget=2600, tags=('paper', 'scroll', 'rack'))
def scroll_rack(f: Frame) -> None:
    w, h, d = 0.56, 0.4, 0.26
    if f.detail >= 2:
        massing(f, ('ws_oak_stained', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    cols, rows = 4, 3
    cw, ch = (w - 0.02) / cols, (h - 0.02) / rows
    box(f, 'ws_oak_stained', (-w / 2, 0.0, -d / 2), (w / 2, 0.012, d / 2), grain=0)
    box(f, 'ws_oak_stained', (-w / 2, h - 0.012, -d / 2), (w / 2, h, d / 2), grain=0)
    box(f, 'ws_oak_stained', (-w / 2, 0.0, -d / 2), (-w / 2 + 0.012, h, d / 2), grain=1)
    box(f, 'ws_oak_stained', (w / 2 - 0.012, 0.0, -d / 2), (w / 2, h, d / 2), grain=1)
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, -d / 2 + 0.01), grain=1)
    for i in range(1, cols):
        box(f, 'ws_oak_stained', (-w / 2 + 0.01 + i * cw - 0.005, 0.0, -d / 2), (-w / 2 + 0.01 + i * cw + 0.005, h, d / 2), grain=1)
    for j in range(1, rows):
        box(f, 'ws_oak_stained', (-w / 2, 0.01 + j * ch - 0.005, -d / 2), (w / 2, 0.01 + j * ch + 0.005, d / 2), grain=0)
    rng = np.random.default_rng(21)
    for i in range(cols):
        for j in range(rows):
            if rng.random() < 0.12 or (f.detail == 1 and (i + j) % 2):
                continue
            x, y = -w / 2 + 0.01 + (i + 0.5) * cw, 0.01 + j * ch + 0.007
            r = float(rng.uniform(0.016, 0.026))
            out = float(rng.uniform(0.0, 0.03))
            tube(f, 'ws_parchment', [(x, y + r, -d / 2 + 0.02), (x, y + r, 0.02), (x, y + r, d / 2 + out)], r, count=8, ends=False)
            lathe(f, 'ws_dried', (x, y + r, d / 2 + out), [(0.0, 0.0005), (r * 0.9, 0.0005)], count=8, axis=(0.0, 0.0, 1.0))
            if rng.random() < 0.3:
                ellipsoid(f, 'ws_wax_red', (x, y + r * 2.0, d / 2 + out - 0.03), (0.01, 0.004, 0.01), count=6, rows=3)


@workshop('ws_scroll_bucket', (0.36, 0.77, 0.45), 'a banded oak bucket stood on the floor and stuffed with scrolls, rolled charts and a map tube, their ends at different heights', kind='paper', budget=2800,
          tags=('paper', 'scroll', 'bucket'))
def scroll_bucket(f: Frame) -> None:
    n = 14 if f.detail == 0 else 8
    lathe(f, 'ws_oak_stained', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.15, 0.0), (0.16, 0.02), (0.175, 0.4), (0.18, 0.41)], count=n)
    lathe(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.18, 0.41), (0.165, 0.405), (0.15, 0.04)], count=n, inside=True)
    if f.detail >= 2:
        massing(f, ('ws_parchment', (-0.12, 0.3, -0.12), (0.12, 0.78, 0.12)))
        return
    for y in (0.06, 0.2, 0.36) if f.detail == 0 else (0.2,):
        revolve(f, 'ws_iron_black', (0.0, y, 0.0), [(0.15 + 0.1 * y * 0.0 + 0.0, 0.0), (0.172 + 0.02 * y, 0.0), (0.172 + 0.02 * y, 0.022), (0.15, 0.022)], n)
    rng = np.random.default_rng(31)
    for k in range(11 if f.detail == 0 else 5):
        a = 2 * math.pi * k / 11 + rng.uniform(-0.2, 0.2)
        r_base = float(rng.uniform(0.0, 0.1))
        lean = float(rng.uniform(0.08, 0.3))
        length = float(rng.uniform(0.45, 0.72))
        radius = float(rng.uniform(0.014, 0.024))
        base = (r_base * math.cos(a), 0.06, r_base * math.sin(a))
        top = (base[0] + math.cos(a) * lean * length, 0.06 + length * math.cos(lean), base[2] + math.sin(a) * lean * length)
        tube(f, 'ws_parchment' if k % 3 else 'ws_chart_map', [base, ((base[0] + top[0]) / 2, 0.06 + length * 0.5, (base[2] + top[2]) / 2), top], radius, count=8, ends=False)
        direction = unit(np.array(top) - np.array(base))
        lathe(f, 'ws_dried', top, [(0.0, 0.0006), (radius * 0.9, 0.0006)], count=8, axis=tuple(direction))
        if k % 4 == 0:
            ellipsoid(f, 'ws_wax_red', (top[0] - direction[0] * 0.06 + radius, top[1] - direction[1] * 0.06, top[2] - direction[2] * 0.06), (0.01, 0.01, 0.006), count=6, rows=3)


@workshop('ws_chart_stand', (0.34, 1.05, 0.34), 'a stand like an umbrella stand of iron hoops on a drip tray, holding eight rolled charts of different lengths tied with ribbon', kind='paper', budget=2000,
          tags=('paper', 'scroll', 'stand'))
def chart_stand(f: Frame) -> None:
    n = 12 if f.detail == 0 else 7
    if f.detail >= 2:
        massing(f, ('ws_iron_black', (-0.15, 0.0, -0.15), (0.15, 0.25, 0.15)), ('ws_parchment', (-0.1, 0.25, -0.1), (0.1, 1.05, 0.1)))
        return
    lathe(f, 'ws_iron_black', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.16, 0.0), (0.17, 0.02), (0.15, 0.04), (0.0, 0.03)], count=n)
    for y in (0.3, 0.58):
        revolve(f, 'ws_iron_black', (0.0, y, 0.0), [(0.15, 0.0), (0.16, 0.0), (0.16, 0.014), (0.15, 0.014)], n)
    for k in range(4):
        a = 2 * math.pi * k / 4 + math.pi / 4
        bar(f, 'ws_iron_black', (0.15 * math.cos(a), 0.03, 0.15 * math.sin(a)), (0.15 * math.cos(a), 0.6, 0.15 * math.sin(a)), 0.014, 0.014)
    rng = np.random.default_rng(41)
    for k in range(8 if f.detail == 0 else 4):
        a = 2 * math.pi * k / 8 + rng.uniform(-0.2, 0.2)
        d = float(rng.uniform(0.02, 0.1))
        length = float(rng.uniform(0.7, 1.0))
        r = float(rng.uniform(0.016, 0.022))
        base = (d * math.cos(a), 0.04, d * math.sin(a))
        lean = float(rng.uniform(0.0, 0.07))
        top = (base[0] + math.cos(a) * lean * length, 0.04 + length, base[2] + math.sin(a) * lean * length)
        tube(f, 'ws_parchment' if k % 2 else 'ws_chart_stars', [base, ((base[0] + top[0]) / 2, 0.04 + length / 2, (base[2] + top[2]) / 2), top], r, count=8, ends=False)
        direction = unit(np.array(top) - np.array(base))
        lathe(f, 'ws_dried', top, [(0.0, 0.0006), (r * 0.9, 0.0006)], count=8, axis=tuple(direction))
        if k % 3 == 0:
            tube(f, 'ws_ribbon', [(base[0] + math.cos(a) * 0.0 + r, 0.04 + length * 0.8, base[2]), (base[0], 0.04 + length * 0.8 + r, base[2] + r), (base[0] - r, 0.04 + length * 0.8, base[2])], 0.003,
                 count=4, ends=False)


def _pinned(f: Frame, chart: str, aspect: float, size: float, *, weights: tuple[str, ...]) -> None:
    """A sheet ``size`` high pinned flat on a table with the objects of ``weights`` on its corners; its upper side shows ``chart``."""
    w, d = size * aspect, size
    xs = np.linspace(-w / 2, w / 2, 9 if f.detail == 0 else 3)
    zs = np.linspace(-d / 2, d / 2, 5 if f.detail == 0 else 2)
    grid = np.zeros((len(xs), len(zs), 3))
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            grid[i, j] = (x, 0.003 + 0.004 * math.sin(x * 16.0 + z * 9.0) + (abs(x) / (w / 2)) ** 8 * 0.025, z)
    skin(f, chart, grid, around=grid.reshape(-1, 3).mean(axis=0) - np.array([0.0, 50.0, 0.0]), uv='unit')
    if f.detail >= 2:
        return
    corners = [(-w / 2 + 0.05, -d / 2 + 0.05), (w / 2 - 0.05, -d / 2 + 0.05), (w / 2 - 0.05, d / 2 - 0.05), (-w / 2 + 0.05, d / 2 - 0.05)]
    for (cx, cz), kind in zip(corners, weights, strict=False):
        if kind == 'stone':
            ellipsoid(f, 'stone_dark', (cx, 0.02, cz), (0.035, 0.022, 0.03), count=8 if f.detail == 0 else 5, rows=5 if f.detail == 0 else 3)
        elif kind == 'brass':
            lathe(f, 'ws_brass_dark', (cx, 0.0, cz), [(0.0, 0.0), (0.03, 0.0), (0.026, 0.02), (0.012, 0.032), (0.0, 0.034)], count=10 if f.detail == 0 else 6)
        elif kind == 'skull':
            ellipsoid(f, 'bone', (cx, 0.04, cz), (0.035, 0.035, 0.04), count=8 if f.detail == 0 else 5, rows=5 if f.detail == 0 else 3)
        elif kind == 'ink':
            lathe(f, 'ws_iron_black', (cx, 0.0, cz), [(0.0, 0.0), (0.03, 0.0), (0.032, 0.012), (0.03, 0.045), (0.016, 0.05), (0.016, 0.04)], count=10 if f.detail == 0 else 6)
        else:
            _pin(f, cx, 0.01, cz)


def _register_pinned() -> None:
    for chart, size, weights in (('ws_chart_stars', 0.44, ('stone', 'brass', 'ink', 'stone')), ('ws_chart_machine', 0.34, ('brass', 'stone', 'stone', 'skull')), ('ws_chart_alchemy', 0.5, ('ink', 'stone', 'brass', 'brass'))):
        aspect = CHART_ASPECTS[chart]

        def build(f: Frame, chart: str = chart, aspect: float = aspect, size: float = size, weights: tuple[str, ...] = weights) -> None:
            _pinned(f, chart, aspect, size, weights=weights)

        workshop('ws_scroll_pinned_' + chart.removeprefix('ws_chart_'), (size * aspect + 0.02, 0.06, size + 0.02), 'a chart of %s held flat on a table by four weights, its edges curling' % chart.removeprefix('ws_chart_'),
                 kind='paper', budget=1100, tags=('paper', 'chart', 'pinned'))(build)


def _wall_chart(f: Frame, chart: str, width: float, height: float, *, seed: int = 0) -> None:
    """A chart on the wall, ``width`` by ``height`` with its bottom edge at ``y = 0``, held by four pins, its lower right corner curling off the wall."""
    rng = np.random.default_rng(seed)
    if f.detail >= 2:
        f.quad(chart, (-width / 2, 0.0, 0.004), (width / 2, 0.0, 0.004), (width / 2, height, 0.004), (-width / 2, height, 0.004))
        return
    cols, rows = (6, 6) if f.detail == 0 else (2, 2)
    xs = np.linspace(-width / 2, width / 2, cols + 1)
    ys = np.linspace(0.0, height, rows + 1)
    grid = np.zeros((cols + 1, rows + 1, 3))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            s, t = (x + width / 2) / width, y / height
            lift = 0.06 * max(0.0, s - 0.7) / 0.3 * max(0.0, 0.3 - t) / 0.3
            grid[i, j] = (x, y, 0.004 + 0.003 * math.sin(s * 9.0 + t * 5.0) * (f.detail == 0) + lift * lift * 3.0)
    sheet(f, chart, grid, facing=(0.0, 0.0, 1.0))
    if f.detail >= 1:
        return
    for sx, sy in ((-1, 1), (1, 1), (-1, 0.0), (1, 0.18)):
        _pin(f, sx * (width / 2 - 0.02 - float(rng.uniform(0.0, 0.01))), height - 0.02 if sy == 1 else 0.02 + sy * height, 0.008, 'ws_brass_dark' if sx < 0 else 'ws_iron_black', 0.006)


def _register_walls() -> None:
    for k, (chart, aspect) in enumerate(CHART_ASPECTS.items()):
        height = CHART_SIZE if aspect < 1.1 else CHART_SIZE * 0.8
        width = height * aspect

        def build(f: Frame, chart: str = chart, width: float = width, height: float = height, seed: int = k) -> None:
            _wall_chart(f, chart, width, height, seed=seed)

        workshop(wall_name(chart), (width, height, 0.02), 'a %s pinned to the wall by four pins, its lower corner curling' % chart.removeprefix('ws_chart_'), kind='chart', budget=500, rests='wall',
                 tags=('paper', 'chart', 'wall', chart.removeprefix('ws_chart_')))(build)


def _beam_line(f: Frame, charts: tuple[str, ...], seed: int) -> None:
    """Charts pegged to a cord that sags between two hangers from a beam: the model's top is on the ceiling and its lowest edge 0.7 m below it."""
    rng = np.random.default_rng(seed)
    drop, top = 0.36, 0.7
    cord_y = top - 0.26
    half = 0.5
    if f.detail >= 2:
        massing(f, ('ws_parchment', (-half, 0.0, -0.01), (half, top, 0.01)))
        return
    points = [(x, cord_y - 0.05 * (1.0 - (x / half) ** 2) * 0.0 - 0.04 * (1.0 - (x / half) ** 2), 0.0) for x in np.linspace(-half, half, 9)]
    tube(f, 'ws_cord', points, 0.003, count=4 if f.detail == 0 else 3, ends=False)
    for sx in (-half, half):
        bar(f, 'ws_cord', (sx, cord_y, 0.0), (sx, top, 0.0), 0.006, 0.006)
    spans = [CHART_ASPECTS[c] * drop for c in charts]
    gap = (2 * half - sum(spans)) / (len(charts) + 1)
    x = -half + gap
    for chart, w in zip(charts, spans, strict=True):
        cx = x + w / 2
        y_cord = cord_y - 0.04 * (1.0 - (cx / half) ** 2)
        yaw = float(rng.uniform(-0.3, 0.3))
        dx, dz = math.cos(yaw) * w / 2, -math.sin(yaw) * w / 2
        y1 = y_cord - 0.01
        y0 = y1 - drop
        corners = [(cx - dx, y0, -dz), (cx + dx, y0, dz), (cx + dx, y1, dz), (cx - dx, y1, -dz)]
        f.quad(chart, *corners)
        if f.detail == 0:
            f.quad(chart, corners[1], corners[0], corners[3], corners[2])
        for px in (-0.3, 0.3) if f.detail == 0 else ():
            box(f, 'oak_mid', (cx + px * w - 0.006, y1 - 0.02, -0.006), (cx + px * w + 0.006, y1 + 0.016, 0.006), grain=1)
        x += w + gap


def _register_beam_lines() -> None:
    for variant, charts, seed in (('a', ('ws_chart_stars', 'ws_chart_orrery', 'ws_chart_moon'), 3), ('b', ('ws_chart_alchemy', 'ws_chart_anatomy', 'ws_chart_hand'), 4),
                                  ('c', ('ws_chart_sigils', 'ws_chart_tree', 'ws_chart_town'), 5)):
        def build(f: Frame, charts: tuple[str, ...] = charts, seed: int = seed) -> None:
            _beam_line(f, charts, seed)

        workshop(beam_name(variant), (1.01, 0.7, 0.07), 'three charts (%s) pegged along a cord hung from a beam' % ', '.join(c.removeprefix('ws_chart_') for c in charts), kind='chart', budget=500, rests='hanging',
                 tags=('paper', 'chart', 'hanging'))(build)


@workshop('ws_board_notes', (1.3, 0.96, 0.06), 'an oak-framed board of pinned notes, cards and scraps joined by red string from pin to pin, taut across the front of the board', kind='board', budget=1500, rests='wall',
          tags=('paper', 'notes', 'wall', 'red-string'))
def board_notes(f: Frame) -> None:
    f = lowered(f, -0.05)
    w, h = 1.2, 0.857
    t = 0.05
    bar_mat = 'ws_oak_stained'
    if f.detail < 2:
        for lo, hi in (((-w / 2 - t, -t, 0.0), (w / 2 + t, 0.0, 0.05)), ((-w / 2 - t, h, 0.0), (w / 2 + t, h + t, 0.05)), ((-w / 2 - t, 0.0, 0.0), (-w / 2, h, 0.05)), ((w / 2, 0.0, 0.0), (w / 2 + t, h, 0.05))):
            box(f, bar_mat, lo, hi, bevel=0.004)
    grid = np.array([[(x, y, 0.006) for y in (0.0, h)] for x in (-w / 2, w / 2)])
    sheet(f, 'ws_board_notes', grid, facing=(0.0, 0.0, 1.0))
    if f.detail >= 1:
        return
    rng = np.random.default_rng(61)
    pins = [(float(rng.uniform(-w / 2 + 0.08, w / 2 - 0.08)), float(rng.uniform(0.1, h - 0.1))) for _ in range(9)]
    for x, y in pins:
        _pin(f, x, y, 0.022, 'ws_wax_red', 0.008)
    for a, b in zip(pins, pins[1:] + pins[:1], strict=True):
        tube(f, 'ws_string_red', [(a[0], a[1], 0.022), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.004, 0.026), (b[0], b[1], 0.022)], 0.0016, count=3, ends=False)
    for k, (x, y, material, yaw) in enumerate(((-0.3, 0.55, 'ws_sheet_script', 0.1), (0.35, 0.3, 'ws_sheet_scrawl', -0.12), (-0.05, 0.2, 'ws_label_name', 0.05), (0.1, 0.62, 'ws_sheet_street', -0.06))):
        wd, hh = (0.14, 0.19) if k != 2 else (0.15, 0.12)
        c, s = math.cos(yaw), math.sin(yaw)
        f.quad(material, (x - wd / 2 * c + hh / 2 * s, y - wd / 2 * s - hh / 2 * c, 0.012 + 0.002 * k), (x + wd / 2 * c + hh / 2 * s, y + wd / 2 * s - hh / 2 * c, 0.012 + 0.002 * k),
               (x + wd / 2 * c - hh / 2 * s, y + wd / 2 * s + hh / 2 * c, 0.012 + 0.002 * k), (x - wd / 2 * c - hh / 2 * s, y - wd / 2 * s + hh / 2 * c, 0.012 + 0.002 * k))


@workshop('ws_slate_chalk', (1.28, 0.89, 0.1), 'a slate in an oak frame covered with chalk writing, sums, an orbit and rows of sigils, a ledge with chalk and a grey rag', kind='slate', budget=900, rests='wall',
          tags=('paper', 'chalk', 'wall'))
def slate_chalk(f: Frame) -> None:
    f = lowered(f, -0.05)
    w, h = 1.2, 0.8
    if f.detail < 2:
        for lo, hi in (((-w / 2 - 0.04, -0.04, 0.0), (w / 2 + 0.04, 0.0, 0.05)), ((-w / 2 - 0.04, h, 0.0), (w / 2 + 0.04, h + 0.04, 0.05)), ((-w / 2 - 0.04, 0.0, 0.0), (-w / 2, h, 0.05)),
                       ((w / 2, 0.0, 0.0), (w / 2 + 0.04, h, 0.05))):
            box(f, 'ws_oak_stained', lo, hi, bevel=0.004)
        box(f, 'ws_oak_stained', (-w / 2 - 0.04, -0.05, 0.0), (w / 2 + 0.04, -0.03, 0.1), bevel=0.003, grain=0)
    grid = np.array([[(x, y, 0.01) for y in (0.0, h)] for x in (-w / 2, w / 2)])
    sheet(f, 'ws_chalk', grid, facing=(0.0, 0.0, 1.0))
    if f.detail >= 1:
        return
    for k in range(4):
        obox(f, 'bone', (-0.3 + 0.07 * k, -0.02, 0.06), spin_y(0.4 + 0.5 * k), (0.02, 0.006, 0.006))
    box(f, 'wool_grey', (0.2, -0.018, 0.03), (0.34, -0.005, 0.09), bevel=0.003)


@workshop('ws_notes_pinned_a', (0.3, 0.33, 0.01), 'three notes pinned one over another on the end of a bookcase, joined by a loop of red string', kind='notes', budget=300, rests='wall', tags=('paper', 'notes', 'wall'))
def notes_pinned_a(f: Frame) -> None:
    _notes(f, (('ws_sheet_script', 0.0, 0.2, 0.2, 0.26, 0.08), ('ws_sheet_scrawl', 0.07, 0.13, 0.17, 0.22, -0.12), ('ws_label_name', -0.05, 0.1, 0.14, 0.11, 0.2)))


@workshop('ws_notes_pinned_b', (0.26, 0.32, 0.01), 'two notes and a drawing pinned together on the end of a bookcase, a thread running from one to the next', kind='notes', budget=300, rests='wall', tags=('paper', 'notes', 'wall'))
def notes_pinned_b(f: Frame) -> None:
    _notes(f, (('ws_sheet_street', 0.0, 0.19, 0.2, 0.26, -0.06), ('ws_sheet_scrawl', -0.06, 0.12, 0.16, 0.2, 0.1)))


def _notes(f: Frame, sheets: tuple[tuple[str, float, float, float, float, float], ...]) -> None:
    """Sheets ``(material, x, y, width, height, turn)`` on a wall plane, each pinned at its top, with a red thread looped between the pins."""
    pins = []
    for k, (material, x, y, w, h, turn) in enumerate(sheets[: len(sheets) if f.detail < 2 else 1]):
        c, s = math.cos(turn), math.sin(turn)
        z = 0.004 + 0.003 * k
        f.quad(material, (x - w / 2 * c + h / 2 * s, y - w / 2 * s - h / 2 * c, z), (x + w / 2 * c + h / 2 * s, y + w / 2 * s - h / 2 * c, z),
               (x + w / 2 * c - h / 2 * s, y + w / 2 * s + h / 2 * c, z), (x - w / 2 * c - h / 2 * s, y - w / 2 * s + h / 2 * c, z))
        pins.append((x - h / 2 * s * 0.8, y + h / 2 * c * 0.8, z + 0.002))
        if f.detail == 0:
            _pin(f, *pins[-1], 'ws_wax_red', 0.006)
    if f.detail == 0:
        for a, b in zip(pins, pins[1:] + pins[:1], strict=False):
            tube(f, 'ws_string_red', [a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 0.02, a[2] + 0.004), b], 0.0014, count=3, ends=False)


@workshop('ws_quill_jar', (0.13, 0.3, 0.12), 'a stoneware pot of five quill pens with ragged feathers, black at the nibs', kind='paper', budget=700, tags=('paper', 'quill'))
def quill_jar(f: Frame) -> None:
    n = 10 if f.detail == 0 else 6
    lathe(f, 'ws_porcelain', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.045, 0.01), (0.046, 0.09), (0.04, 0.1)], count=n)
    lathe(f, 'ws_ink', (0.0, 0.0, 0.0), [(0.04, 0.1), (0.036, 0.095), (0.0, 0.07)], count=n, inside=True)
    if f.detail >= 2:
        massing(f, ('ws_feather', (-0.05, 0.1, -0.05), (0.05, 0.3, 0.05)))
        return
    for k in range(5 if f.detail == 0 else 3):
        a = 2 * math.pi * k / 5 + 0.4
        lean = 0.18 + 0.05 * (k % 3)
        top = (math.cos(a) * lean * 0.28, 0.1 + 0.2 * math.cos(lean), math.sin(a) * lean * 0.28)
        tube(f, 'bone', [(0.0, 0.07, 0.0), ((top[0]) / 2, 0.17, top[2] / 2), top], 0.0025, count=4, ends=False)
        if f.detail == 0:
            side = unit(np.array([-math.sin(a), 0.0, math.cos(a)])) * 0.012
            base = np.array([top[0] * 0.3, 0.13, top[2] * 0.3])
            f.quad('ws_feather', tuple(base - side), tuple(base + side), tuple(np.array(top) + side * 0.4), tuple(np.array(top) - side * 0.4))
            f.quad('ws_feather', tuple(base + side), tuple(base - side), tuple(np.array(top) - side * 0.4), tuple(np.array(top) + side * 0.4))


@workshop('ws_candle_stubs', (0.14, 0.1, 0.13), 'a pewter saucer of three tallow candle stubs in pools of wax, one still lit', kind='paper', budget=500, tags=('paper', 'candle', 'glow'))
def candle_stubs(f: Frame) -> None:
    n = 10 if f.detail == 0 else 6
    lathe(f, 'pewter', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.07, 0.012), (0.065, 0.014), (0.0, 0.006)], count=n)
    if f.detail >= 2:
        massing(f, ('pewter', (-0.07, 0.0, -0.07), (0.07, 0.014, 0.07)), ('candle', (-0.03, 0.014, -0.04), (0.04, 0.06, 0.04)))
        return
    for x, z, h, lit in ((-0.02, 0.0, 0.05, True), (0.03, 0.025, 0.03, False), (0.025, -0.03, 0.04, False)):
        revolve(f, 'candle', (x, 0.012, z), [(0.011, 0.0), (0.009, h * 0.5), (0.008, h), (0.0, h)], 7)
        if f.detail == 0:
            revolve(f, 'candle', (x, 0.012, z), [(0.02, 0.0), (0.018, 0.002), (0.011, 0.004)], 8)
        if lit and f.detail < 2:
            revolve(f, 'ws_flame_amber', (x, 0.012 + h, z), [(0.0, 0.0), (0.005, 0.004), (0.0065, 0.014), (0.003, 0.026), (0.0, 0.034)], 6)


@workshop('ws_ink_spill', (0.24, 0.05, 0.15), 'a pool of black ink spilt on a table with a spatter of drops and an overturned inkwell at its source', kind='paper', budget=300, tags=('paper', 'ink'))
def ink_spill(f: Frame) -> None:
    rng = np.random.default_rng(71)
    n = 12 if f.detail == 0 else 7
    revolve(f, 'ws_ink', (0.02, 0.0015, 0.0), [(0.075, 0.0), (0.06, 0.001), (0.0, 0.0015)], n)
    if f.detail >= 2:
        return
    for _ in range(9 if f.detail == 0 else 3):
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.07, 0.1)
        revolve(f, 'ws_ink', (0.02 + d * math.cos(a) * 1.1, 0.0012, d * math.sin(a) * 0.8), [(float(rng.uniform(0.004, 0.011)), 0.0), (0.0, 0.0012)], 6)
    obox(f, 'ws_iron_black', (-0.07, 0.025, 0.0), spin_y(0.3), (0.034, 0.026, 0.026))


_register_pinned()
_register_walls()
_register_beam_lines()
