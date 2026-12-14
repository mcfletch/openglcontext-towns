"""Chandler goods: tallow and beeswax candles, a tied dozen, a joined pair, holders, a rushlight, an oil lamp, a lantern, rope, soap and a pot of wax."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box
from openglcontext_towns.heroes.trades.chandler_parts import candle_wax, rope_coil, soap_pile
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import arc, blob, lathe, smooth_path, tube

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()


@good('candle_tallow', 'chandler', (0.025, 0.213, 0.027), 'a dipped tallow candle with its wick and runs of wax down one side', weight=3.0, circular=True, triangles=260)
def candle_tallow(f: Frame) -> None:
    candle_wax(f, (0.0, 0.0, 0.0), 0.2, 0.0125, taper=0.2, wick=0.016, drips=2)


@good('candles_dozen', 'chandler', (0.105, 0.201, 0.095), 'a dozen tallow candles standing in a bundle, tied with hemp cord in two places', weight=1.5, circular=True, triangles=950)
def candles_dozen(f: Frame) -> None:
    if f.detail >= 2:
        lathe(f, 'tallow', (0.0, 0.0, 0.0), [(0.044, 0.0), (0.04, 0.19), (0.0, 0.19)], 6)
        return
    inner = [(0.0125 * math.cos(2 * math.pi * k / 3 + 0.5), 0.0125 * math.sin(2 * math.pi * k / 3 + 0.5)) for k in range(3)]
    outer = [(0.0335 * math.cos(2 * math.pi * k / 9), 0.0335 * math.sin(2 * math.pi * k / 9)) for k in range(9)]
    for k, (x, z) in enumerate([*inner, *outer]):
        wax = 'tallow' if k % 4 else 'candle'
        candle_wax(f, (x, 0.0, z), 0.19 - 0.004 * (k % 3), 0.0108, material=wax, taper=0.16, wick=0.014 if k % 2 == 0 else 0.0, columns=7 if f.detail == 0 else 5, simple=True)
    around = 0.0456
    for y in (0.055, 0.135):
        loop = arc((0.0, y, 0.0), around, 0.0, 2 * math.pi * (1 - 1 / 14), 13, plane='xz')
        tube(f, 'hemp', loop, 0.0032, 4 if f.detail == 0 else 3, closed=True)
    if f.detail == 0:
        knot = np.array([around, 0.135, 0.0])
        tube(f, 'hemp', [knot, knot + (0.006, -0.012, 0.004), knot + (0.008, -0.03, 0.002)], 0.0028, 3)
        tube(f, 'hemp', [knot, knot + (0.004, -0.008, -0.006), knot + (0.007, -0.024, -0.008)], 0.0028, 3)


@good('candles_pair', 'chandler', (0.079, 0.22, 0.025), 'two dipped candles joined by one wick looped over the top, as they come off the dipping rod', weight=2.0, aligned=True, triangles=520)
def candles_pair(f: Frame) -> None:
    gap = 0.026
    for sign in (-1, 1):
        candle_wax(f, (sign * gap, 0.0, 0.0), 0.2, 0.0125, taper=0.22, wick=0.0, drips=1, columns=9)
    top = 0.2 - 0.0035
    loop = [np.array([gap * math.cos(a), top + 0.022 * math.sin(a), 0.0]) for a in np.linspace(math.pi, 0.0, 7 if f.detail < 2 else 3)]
    tube(f, 'wick', loop, 0.0014, 3, caps=False)


@good('candle_beeswax', 'chandler', (0.025, 0.281, 0.025), 'a long tapered beeswax candle, smooth and golden, with a plaited wick', weight=1.5, circular=True, triangles=240)
def candle_beeswax(f: Frame) -> None:
    candle_wax(f, (0.0, 0.0, 0.0), 0.27, 0.0125, material='beeswax', taper=0.42, wick=0.014, columns=12)


@good('candle_pricket', 'chandler', (0.1, 0.203, 0.097), 'a tallow candle pushed onto the spike of an iron pricket, on a dished iron foot', weight=1.5, circular=True, triangles=520)
def candle_pricket(f: Frame) -> None:
    sides = 14 if f.detail == 0 else 8 if f.detail == 1 else 4
    foot = [(0.0, 0.0), (0.05, 0.0), (0.05, 0.004), (0.042, 0.012), (0.012, 0.02), (0.01, 0.024), (0.0, 0.024)]
    if f.detail >= 2:
        lathe(f, 'iron', (0.0, 0.0, 0.0), [(0.05, 0.0), (0.042, 0.012), (0.0, 0.024)], sides)
        lathe(f, 'tallow', (0.0, 0.02, 0.0), [(0.0125, 0.0), (0.01, 0.18), (0.0, 0.18)], 4)
        return
    lathe(f, 'iron', (0.0, 0.0, 0.0), foot, sides)
    lathe(f, 'iron', (0.0, 0.02, 0.0), [(0.009, 0.0), (0.004, 0.04), (0.001, 0.05)], 4)
    candle_wax(f, (0.0, 0.022, 0.0), 0.17, 0.0125, taper=0.2, wick=0.014, drips=2, columns=9)


@good('candlestick_brass', 'chandler', (0.09, 0.221, 0.09), 'a turned brass candlestick with a drip pan and a half-burnt beeswax candle', weight=1.0, circular=True, triangles=760)
def candlestick_brass(f: Frame) -> None:
    sides = 14 if f.detail == 0 else 8 if f.detail == 1 else 4
    stem = [(0.0, 0.0), (0.042, 0.0), (0.045, 0.006), (0.04, 0.014), (0.02, 0.03), (0.0145, 0.042), (0.0145, 0.05), (0.022, 0.058), (0.0145, 0.066), (0.0145, 0.09),
            (0.0235, 0.098), (0.0235, 0.104), (0.0165, 0.108), (0.0165, 0.13), (0.026, 0.134), (0.0235, 0.14), (0.0145, 0.14)]
    if f.detail == 1:
        stem = [stem[k] for k in (0, 1, 3, 4, 5, 8, 9, 10, 12, 13, 14, 16)]
    if f.detail >= 2:
        stem = [stem[k] for k in (1, 4, 5, 9, 16)]
    lathe(f, 'brass', (0.0, 0.0, 0.0), stem, sides)
    if f.detail >= 2:
        lathe(f, 'beeswax', (0.0, 0.14, 0.0), [(0.012, 0.0), (0.01, 0.07), (0.0, 0.07)], 4)
        return
    candle_wax(f, (0.0, 0.1, 0.0), 0.11, 0.0125, material='beeswax', taper=0.1, wick=0.014, drips=3, columns=10)


@good('rushlight', 'chandler', (0.109, 0.207, 0.09), 'a rush dipped in fat and held slanting in the pincers of an iron stand with a wooden foot', weight=1.0, triangles=500)
def rushlight(f: Frame) -> None:
    if f.detail >= 2:
        lathe(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.045, 0.0), (0.036, 0.022), (0.0, 0.026)], 4)
        lathe(f, 'iron', (0.0, 0.02, 0.0), [(0.006, 0.0), (0.006, 0.14)], 3)
        tube(f, 'hemp', [(0.0, 0.17, 0.0), (0.05, 0.2, 0.0)], 0.008, 3, caps=True)
        return
    sides = 12 if f.detail == 0 else 7
    lathe(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.045, 0.014), (0.036, 0.022), (0.018, 0.026), (0.0, 0.026)], sides)
    stem_top = 0.16
    lathe(f, 'iron', (0.0, 0.02, 0.0), [(0.006, 0.0), (0.006, 0.05), (0.011, 0.056), (0.006, 0.062), (0.006, stem_top - 0.02), (0.0, stem_top - 0.02)],
          6)
    top = np.array([0.0, stem_top, 0.0])
    bar(f, 'iron', top - (0.0, 0.015, 0.0), top + (0.004, 0.006, -0.014), 0.007, 0.004)
    bar(f, 'iron', top - (0.0, 0.015, 0.0), top + (0.004, 0.006, 0.014), 0.007, 0.004)
    if f.detail == 0:
        box(f, 'iron', top + (-0.006, -0.02, -0.011), top + (0.004, -0.012, 0.011), bevel=0.0015)
    rush = [top + (-0.03, -0.012, 0.0), top + (0.0, 0.004, 0.0), top + (0.03, 0.02, 0.0), top + (0.06, 0.04, 0.0)]
    tube(f, 'hemp', smooth_path(rush, 2) if f.detail == 0 else rush, 0.0042, 5 if f.detail == 0 else 4)
    lathe(f, 'soot', rush[-1], [(0.0042, -0.002), (0.0042, 0.004), (0.0016, 0.007), (0.0, 0.007)], 4)


@good('lamp_oil_clay', 'chandler', (0.138, 0.049, 0.092), 'a saucer oil lamp of fired clay with a pinched spout for the wick and a loop handle', weight=1.5, triangles=520)
def lamp_oil_clay(f: Frame) -> None:
    sides = 16 if f.detail == 0 else 10 if f.detail == 1 else 6
    body = [(0.0, 0.0), (0.03, 0.0), (0.04, 0.006), (0.044, 0.02), (0.046, 0.032), (0.04, 0.036), (0.034, 0.03), (0.03, 0.026), (0.0, 0.022)]
    if f.detail >= 2:
        lathe(f, 'terracotta', (-0.012, 0.0, 0.0), [(0.03, 0.0), (0.046, 0.032), (0.0, 0.034)], 5)
        blob(f, 'terracotta', (0.04, 0.02, 0.0), (0.03, 0.014, 0.014), columns=4, rows=2)
        return
    lathe(f, 'terracotta', (-0.012, 0.0, 0.0), body, sides)
    nose = [np.array([0.02, 0.026, 0.0]), np.array([0.04, 0.032, 0.0]), np.array([0.056, 0.038, 0.0])]
    tube(f, 'terracotta', nose, [0.013, 0.01, 0.0075], 6 if f.detail == 0 else 4, squash=0.55)
    tip = nose[-1] + (0.002, 0.0, 0.0)
    lathe(f, 'wick', tip + (0.0, -0.002, 0.0), [(0.0022, 0.0), (0.0022, 0.012), (0.0, 0.013)], 3)
    handle = smooth_path([np.array([-0.052, 0.03, 0.0]), np.array([-0.07, 0.03, 0.0]), np.array([-0.072, 0.012, 0.0]), np.array([-0.054, 0.006, 0.0])], 3)
    tube(f, 'terracotta', handle, 0.0055, 5 if f.detail == 0 else 3, squash=0.8)


@good('lantern_horn', 'chandler', (0.14, 0.338, 0.14), 'an iron lantern of four posts with horn panes, a hinged door, a domed lid and a ring to carry it, with a candle inside', weight=1.2, triangles=1000)
def lantern_horn(f: Frame) -> None:
    half = 0.056
    base_h = 0.02
    if f.detail >= 2:
        box(f, 'iron', (-half - 0.006, 0.0, -half - 0.006), (half + 0.006, 0.02, half + 0.006))
        box(f, 'glass_clear', (-half, 0.02, -half), (half, 0.23, half))
        lathe(f, 'iron', (0.0, 0.23, 0.0), [(0.07, 0.0), (0.0, 0.07)], 4)
        return
    box(f, 'iron', (-half - 0.006, 0.0, -half - 0.006), (half + 0.006, base_h, half + 0.006), bevel=0.003, grain=0)
    top = 0.235
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'iron', (sx * half - 0.004, base_h, sz * half - 0.004), (sx * half + 0.004, top, sz * half + 0.004), grain=1)
    pane_lo, pane_hi = base_h + 0.008, top - 0.008
    for sign in (-1, 1):
        f.quad('glass_clear', (-half, pane_lo, sign * half), (half, pane_lo, sign * half), (half, pane_hi, sign * half), (-half, pane_hi, sign * half))
        f.quad('glass_clear', (sign * half, pane_lo, half), (sign * half, pane_lo, -half), (sign * half, pane_hi, -half), (sign * half, pane_hi, half))
    for y in (base_h + 0.004, top - 0.004):
        for sign in (-1, 1):
            box(f, 'iron', (-half, y - 0.003, sign * half - 0.003), (half, y + 0.003, sign * half + 0.003), grain=0)
            box(f, 'iron', (sign * half - 0.003, y - 0.003, -half), (sign * half + 0.003, y + 0.003, half), grain=2)
    box(f, 'iron', (-half - 0.007, top, -half - 0.007), (half + 0.007, top + 0.01, half + 0.007), bevel=0.003, grain=0)
    lathe(f, 'iron', (0.0, top + 0.01, 0.0), [(0.07, 0.0), (0.06, 0.018), (0.032, 0.04), (0.018, 0.052), (0.02, 0.058), (0.0, 0.058)], 8 if f.detail == 0 else 6)
    carry = arc((0.0, top + 0.066, 0.0), 0.034, 0.0, math.pi, 8 if f.detail == 0 else 5, plane='xy')
    tube(f, 'iron', carry, 0.003, 4)
    if f.detail == 0:
        box(f, 'iron', (-0.012, base_h + 0.04, half), (0.012, base_h + 0.046, half + 0.006), grain=0)
    candle_wax(f, (0.0, base_h, 0.0), 0.12, 0.012, taper=0.14, wick=0.012, drips=2, columns=8)


@good('rope_coil_small', 'chandler', (0.232, 0.034, 0.179), 'a coil of three-strand hemp rope with a loose end', weight=2.0, circular=True, triangles=600)
def rope_coil_good(f: Frame) -> None:
    rope_coil(f, (0.0, 0.0, 0.0), 0.088, 0.04, 3.4, 0.0105, rise=0.014, end=0.05)


@good('soap_stack', 'chandler', (0.104, 0.085, 0.105), 'six bars of tallow soap stacked crosswise in three layers', weight=1.5, aligned=True, triangles=400)
def soap_stack(f: Frame) -> None:
    soap_pile(f, (0.0, 0.0, 0.0), 3)


@good('wax_pot', 'chandler', (0.135, 0.143, 0.132), 'a glazed clay pot of melted beeswax with a run of wax over the rim and a stirring stick in it', weight=1.0, circular=True, triangles=520)
def wax_pot(f: Frame) -> None:
    sides = 16 if f.detail == 0 else 10 if f.detail == 1 else 6
    outside = [(0.045, 0.0), (0.06, 0.012), (0.066, 0.05), (0.062, 0.09), (0.056, 0.11), (0.06, 0.118)]
    inside = [(0.052, 0.118), (0.048, 0.1), (0.0, 0.1)]
    glaze = ['terracotta'] + ['glaze_brown'] * 7
    if f.detail >= 2:
        lathe(f, 'glaze_brown', (0.0, 0.0, 0.0), [(0.045, 0.0), (0.066, 0.05), (0.06, 0.118), (0.0, 0.118)], 5)
        return
    lathe(f, 'terracotta', (0.0, 0.0, 0.0), [*outside, *inside], sides, materials=glaze)
    lathe(f, 'beeswax', (0.0, 0.0, 0.0), [(0.05, 0.1055), (0.0, 0.104)], sides)
    if f.detail >= 1:
        return
    drip = [np.array([0.0615, 0.118, 0.0]), np.array([0.0645, 0.108, 0.0]), np.array([0.0665, 0.095, 0.0]), np.array([0.066, 0.083, 0.0])]
    tube(f, 'beeswax', drip, [0.0018, 0.0028, 0.0026, 0.0036], 5, caps=True)
    tube(f, 'oak_mid', [np.array([0.0, 0.104, 0.0]), np.array([0.024, 0.14, 0.0])], 0.006, 5)
