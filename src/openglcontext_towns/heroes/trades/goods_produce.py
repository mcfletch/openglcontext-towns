"""Produce goods: baskets of apples, crates of onions and pears, cabbages, root vegetables and a basket of mixed vegetables."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import box
from openglcontext_towns.heroes.trades.containers import sack, slatted_crate, wicker_basket
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import blob, lathe, smooth_path, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()


def _detail(f: Frame, fine: int, medium: int, coarse: int) -> int:
    """``fine`` at detail 0, ``medium`` at detail 1 and ``coarse`` beyond."""
    return fine if f.detail == 0 else medium if f.detail == 1 else coarse


def apple(f: Frame, base: tuple[float, float, float], radius: float, material: str, stream: Stream) -> None:
    """An apple of ``radius`` standing on ``base``: broad shoulders, a dimple at the crown with a short stalk, a flat foot."""
    s = radius / 0.04
    if f.detail >= 2:
        blob(f, material, (base[0], base[1], base[2]), (radius, radius * 0.9, radius), columns=4, rows=2, base=base[1])
        return
    squash = stream.uniform(0.9, 1.06)
    profile = [(0.0, 0.004), (0.022, 0.0), (0.039, 0.02), (0.039, 0.046), (0.02, 0.066), (0.008, 0.062), (0.0, 0.057)]
    if f.detail == 1:
        profile = [profile[0], profile[1], profile[2], profile[4], profile[6]]
    lathe(f, material, base, [(r * s, h * s * squash) for r, h in profile], _detail(f, 8, 6, 4), crease=80.0)
    if f.detail == 0:
        lean = stream.uniform(-0.004, 0.004)
        top = np.array([base[0], base[1] + 0.058 * s * squash, base[2]])
        tube(f, 'oak_dark', [top, top + np.array([lean, 0.008 * s, 0.0]), top + np.array([lean * 2.0, 0.016 * s, lean])], 0.0014, 3, caps=False)


def pear(f: Frame, base: tuple[float, float, float], radius: float, material: str, stream: Stream) -> None:
    """A pear of ``radius`` at its belly standing on ``base``: a full bottom, a narrow neck and a stalk."""
    s = radius / 0.032
    if f.detail >= 2:
        blob(f, material, base, (radius * 0.9, radius * 1.3, radius * 0.9), columns=4, rows=2, base=base[1])
        return
    profile = [(0.0, 0.003), (0.016, 0.0), (0.03, 0.012), (0.032, 0.03), (0.024, 0.052), (0.015, 0.07), (0.013, 0.082), (0.008, 0.09), (0.0, 0.091)]
    if f.detail == 1:
        profile = [profile[0], profile[1], profile[3], profile[5], profile[7], profile[8]]
    lathe(f, material, base, [(r * s, h * s) for r, h in profile], _detail(f, 9, 6, 4), crease=80.0)
    if f.detail == 0:
        top = np.array([base[0], base[1] + 0.088 * s, base[2]])
        tube(f, 'oak_dark', [top, top + np.array([0.004, 0.012, 0.0]), top + np.array([0.01, 0.022, 0.0])], 0.0016, 3, caps=False)


def onion(f: Frame, base: tuple[float, float, float], radius: float, material: str, stream: Stream) -> None:
    """An onion of ``radius`` standing on ``base``: a round bulb drawn up into a dry neck, a tuft of roots below."""
    s = radius / 0.034
    if f.detail >= 2:
        blob(f, material, base, (radius, radius * 0.95, radius), columns=4, rows=2, base=base[1])
        return
    profile = [(0.0, 0.0), (0.009, 0.0), (0.024, 0.004), (0.034, 0.02), (0.033, 0.04), (0.022, 0.058), (0.008, 0.074), (0.0, 0.082)]
    if f.detail == 1:
        profile = [profile[0], profile[2], profile[3], profile[5], profile[7]]
    lathe(f, material, base, [(r * s, h * s) for r, h in profile], _detail(f, 8, 6, 4), crease=80.0)


def cabbage(f: Frame, centre: tuple[float, float, float], radius: float, stream: Stream) -> None:
    """A cabbage of ``radius`` resting at ``centre`` (the middle of the head), its outer leaves folded round a firm heart."""
    columns, rows = _detail(f, 12, 8, 5), _detail(f, 7, 5, 3)
    blob(f, 'cabbage', centre, (radius, radius * 0.88, radius), columns=columns, rows=rows, stream=stream, lump=0.07 if f.detail < 2 else 0.0, flat=0.1,
         turn=stream.uniform(0, 3))


def carrot(f: Frame, start: tuple[float, float, float], direction: tuple[float, float, float], length: float, stream: Stream) -> None:
    """A carrot from its shoulder at ``start`` along ``direction`` to its tip, with a short brush of green stalks above the shoulder."""
    d = np.asarray(direction, dtype='f8')
    d = d / np.linalg.norm(d)
    p = np.asarray(start, dtype='f8')
    sides = _detail(f, 6, 4, 3)
    tube(f, 'carrot', [p, p + d * length * 0.5, p + d * length], [0.0135, 0.0095, 0.0015], sides)
    if f.detail == 0:
        for k in range(3):
            a = 2 * math.pi * k / 3 + stream.uniform(0.0, 1.0)
            lean = np.array([math.cos(a) * 0.35, 0.0, math.sin(a) * 0.35]) - d * 0.9
            lean = lean / np.linalg.norm(lean)
            tube(f, 'greens', [p, p + lean * 0.03, p + lean * 0.06 + np.array([math.cos(a), 0.0, math.sin(a)]) * 0.01], 0.002, 3, caps=False)


def turnip(f: Frame, base: tuple[float, float, float], radius: float, material: str, stream: Stream) -> None:
    """A turnip of ``radius`` standing on ``base``: a round root drawn into a tail, its top tinted and ending in a stub of leaf-stalks."""
    s = radius / 0.04
    if f.detail >= 2:
        blob(f, material, base, (radius, radius * 0.85, radius), columns=4, rows=2, base=base[1])
        return
    profile = [(0.0, 0.0), (0.004, 0.012), (0.012, 0.026), (0.03, 0.036), (0.04, 0.052), (0.039, 0.07), (0.028, 0.083), (0.012, 0.09), (0.0, 0.091)]
    if f.detail == 1:
        profile = [profile[0], profile[2], profile[4], profile[5], profile[6], profile[8]]
    lathe(f, material, base, [(r * s, h * s) for r, h in profile], _detail(f, 8, 6, 4), crease=80.0)
    if f.detail == 0:
        top = np.array([base[0], base[1] + 0.088 * s, base[2]])
        for k in range(3):
            a = 2 * math.pi * k / 3
            tube(f, 'greens', [top, top + np.array([math.cos(a) * 0.01, 0.014, math.sin(a) * 0.01])], 0.0035, 3, caps=False)


def _ring(count: int, radius: float, y: float, phase: float = 0.0) -> list[tuple[float, float, float]]:
    """``count`` points round a circle of ``radius`` at height ``y``."""
    return [(radius * math.cos(phase + 2 * math.pi * k / count), y, radius * math.sin(phase + 2 * math.pi * k / count)) for k in range(count)]


def _apple_basket(f: Frame, material: str, stream: Stream) -> None:
    wicker_basket(f, (0.0, 0.0, 0.0), 0.17, 0.12, 0.12, handle=True, fill=0.0)
    if f.detail >= 2:
        blob(f, material, (0.0, 0.0, 0.0), (0.14, 0.06, 0.14), columns=6, rows=2, base=0.1)
        return
    # a filling of apples under the visible ones: a dome of the same colour
    fill = [(0.0, 0.03), (0.115, 0.04), (0.14, 0.08), (0.11, 0.1), (0.0, 0.106)]
    lathe(f, 'hay', (0.0, 0.0, 0.0), fill, _detail(f, 12, 8, 6), crease=90.0)
    spots = [*_ring(6, 0.108, 0.088, stream.uniform(0, 1)), *_ring(3, 0.05, 0.112, stream.uniform(0, 1))] if f.detail == 0 else [*_ring(6, 0.1, 0.1), (0.0, 0.125, 0.0)]
    for x, y, z in spots:
        apple(f, (x + stream.uniform(-0.006, 0.006), y + stream.uniform(-0.004, 0.004), z + stream.uniform(-0.006, 0.006)), stream.uniform(0.033, 0.041), material, stream)


@good('basket_apples_red', 'produce', (0.35, 0.29, 0.35), 'a wicker basket with a bow handle, heaped with red apples', weight=1.5, circular=True, triangles=1800)
def basket_apples_red(f: Frame) -> None:
    _apple_basket(f, 'apple_red', Stream('basket_apples_red'))


@good('basket_apples_green', 'produce', (0.35, 0.29, 0.35), 'a wicker basket with a bow handle, heaped with green apples', weight=1.5, circular=True, triangles=1800)
def basket_apples_green(f: Frame) -> None:
    _apple_basket(f, 'apple_green', Stream('basket_apples_green'))


def _jitter(stream: Stream, spread: float) -> float:
    return stream.uniform(-spread, spread)


def _crate_massing(f: Frame, produce: str, size: tuple[float, float, float], top: float) -> None:
    """The coarsest level of a crate of produce: a box of boards and a box of produce on it up to ``top``."""
    w, h, d = size
    box(f, 'oak_weathered', (-w / 2, 0.0, -d / 2), (w / 2, h * 0.7, d / 2))
    box(f, produce, (-w / 2 + 0.02, h * 0.7, -d / 2 + 0.02), (w / 2 - 0.02, top, d / 2 - 0.02))


def _crate_fill(f: Frame, material: str, size: tuple[float, float, float], depth: float) -> None:
    """A block of the crate's produce filling it to ``depth`` below the rim, so the gaps between the pieces on top are dark and not open."""
    w, h, d = size
    box(f, material, (-w / 2 + 0.04, 0.03, -d / 2 + 0.02), (w / 2 - 0.04, h - depth, d / 2 - 0.02))


@good('crate_onions', 'produce', (0.4, 0.247, 0.3), 'a slatted crate heaped with brown onions and a few red ones', weight=1.5, aligned=True, triangles=1800)
def crate_onions(f: Frame) -> None:
    size = (0.4, 0.2, 0.3)
    stream = Stream('crate_onions')
    if f.detail >= 2:
        _crate_massing(f, 'onion_skin', size, 0.24)
        return
    slatted_crate(f, (0.0, 0.0, 0.0), size, slats=2)
    _crate_fill(f, 'hay', size, 0.05)
    spots = [(x, z) for z in (-0.085, 0.0, 0.085) for x in (-0.13, -0.045, 0.045, 0.13)] if f.detail == 0 else [(x, z) for z in (-0.07, 0.07) for x in (-0.12, 0.0, 0.12)]
    for k, (x, z) in enumerate(spots):
        onion(f, (x + _jitter(stream, 0.012), 0.155 + stream.uniform(-0.006, 0.01), z + _jitter(stream, 0.012)), stream.uniform(0.03, 0.037),
              'onion_red' if k % 5 == 2 else 'onion_skin', stream)


@good('sack_onions', 'produce', (0.295, 0.39, 0.196), 'a burlap sack with its mouth rolled down, onions heaped in it', weight=1.0, triangles=1100)
def sack_onions(f: Frame) -> None:
    stream = Stream('sack_onions')
    sack(f, (0.0, 0.0, 0.0), 0.3, 0.3, stream, material='burlap_fine', contents='hay', turn=0.0)
    if f.detail >= 2:
        return
    cuff = [np.array([0.131 * math.cos(2 * math.pi * k / 12), 0.288, 0.081 * math.sin(2 * math.pi * k / 12)]) for k in range(12)]
    tube(f, 'burlap_fine', cuff, 0.017, _detail(f, 6, 4, 3), closed=True)
    spots = [(0.07 * math.cos(a), 0.07 * 0.55 * math.sin(a)) for a in (0.3, 1.5, 2.8, 4.0, 5.2)] if f.detail == 0 else [(-0.06, 0.0), (0.06, 0.0)]
    for x, z in spots:
        onion(f, (x, 0.282, z), stream.uniform(0.03, 0.036), 'onion_skin', stream)
    if f.detail == 0:
        onion(f, (0.0, 0.31, 0.0), 0.034, 'onion_red', stream)


@good('onion_plait', 'produce', (0.175, 0.46, 0.175), 'a plait of onions tied round a hemp rope, wider at the foot, the bulbs spiralling up it', weight=0.6, circular=True, triangles=1000)
def onion_plait(f: Frame) -> None:
    stream = Stream('onion_plait')
    if f.detail >= 2:
        lathe(f, 'onion_skin', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.05, 0.3), (0.02, 0.46), (0.0, 0.46)], 6, crease=0)
        return
    tube(f, 'hemp', [np.array([0.0, 0.03, 0.0]), np.array([0.004, 0.2, 0.003]), np.array([0.0, 0.38, 0.0]), np.array([-0.004, 0.46, 0.002])], 0.01, _detail(f, 6, 4, 3))
    count = _detail(f, 9, 6, 6)
    for k in range(count):
        a = 2.4 * k + 0.4
        t = k / (count - 1)
        reach = 0.06 * (1.0 - 0.55 * t)
        y = 0.0 + t * 0.34
        onion(f, (reach * math.cos(a), y, reach * math.sin(a)), 0.034 - 0.004 * t, 'onion_red' if k % 4 == 3 else 'onion_skin', stream)
    if f.detail == 0:
        for k in range(3):
            tube(f, 'greens', [np.array([0.0, 0.44, 0.0]), np.array([0.01 * (k - 1), 0.455, 0.008 * k - 0.008])], 0.003, 3, caps=False)


@good('crate_cabbages', 'produce', (0.46, 0.3, 0.34), 'a slatted crate of green cabbages', weight=1.5, aligned=True, triangles=1400)
def crate_cabbages(f: Frame) -> None:
    size = (0.46, 0.2, 0.34)
    stream = Stream('crate_cabbages')
    if f.detail >= 2:
        _crate_massing(f, 'cabbage', size, 0.3)
        return
    slatted_crate(f, (0.0, 0.0, 0.0), size, slats=2)
    _crate_fill(f, 'greens', size, 0.06)
    for x, z in ((-0.11, -0.065), (0.11, -0.065), (0.0, 0.07), (-0.11, 0.075), (0.115, 0.075)) if f.detail == 0 else ((-0.11, -0.06), (0.11, -0.06), (0.0, 0.07)):
        cabbage(f, (x + _jitter(stream, 0.01), 0.215 + stream.uniform(-0.01, 0.015), z + _jitter(stream, 0.01)), stream.uniform(0.085, 0.1), stream)


@good('cabbage_heap', 'produce', (0.38, 0.27, 0.36), 'a heap of seven cabbages, five on the bottom, two on top, with no container', weight=1.0, circular=True, triangles=1100)
def cabbage_heap(f: Frame) -> None:
    stream = Stream('cabbage_heap')
    if f.detail >= 2:
        blob(f, 'cabbage', (0.0, 0.0, 0.0), (0.19, 0.1, 0.19), columns=6, rows=2, base=0.0)
        blob(f, 'cabbage', (0.0, 0.0, 0.0), (0.1, 0.05, 0.1), columns=5, rows=2, base=0.17)
        return
    bottom = [(0.1 * math.cos(2 * math.pi * k / 5 + 0.4), 0.0, 0.1 * math.sin(2 * math.pi * k / 5 + 0.4)) for k in range(5)]
    for x, _y, z in bottom:
        cabbage(f, (x + _jitter(stream, 0.01), 0.07, z + _jitter(stream, 0.01)), stream.uniform(0.09, 0.1), stream)
    for x, z in ((-0.03, 0.025), (0.04, -0.035)) if f.detail < 2 else ((0.0, 0.0),):
        cabbage(f, (x, 0.2, z), stream.uniform(0.085, 0.095), stream)


def _roots(f: Frame, stream: Stream, turnips: int, carrots: int, top: float) -> None:
    """Turnips standing and carrots lying across them, over a basket's mouth at ``top``."""
    for k in range(turnips):
        a = 2 * math.pi * k / turnips + 0.5
        turnip(f, (0.06 * math.cos(a), top - 0.065, 0.06 * math.sin(a)), 0.036, 'turnip_purple' if k % 2 else 'turnip_white', stream)
    for k in range(carrots):
        a = 2 * math.pi * k / carrots + 0.2
        start = (-0.07 * math.cos(a), top - 0.02 + 0.008 * (k % 2), -0.07 * math.sin(a))
        carrot(f, start, (math.cos(a), 0.12 + 0.06 * (k % 2), math.sin(a)), stream.uniform(0.15, 0.19), stream)


@good('basket_roots', 'produce', (0.33, 0.16, 0.33), 'a wicker basket of purple-top and white turnips with carrots laid across them', weight=1.0, circular=True, triangles=1700)
def basket_roots(f: Frame) -> None:
    stream = Stream('basket_roots')
    wicker_basket(f, (0.0, 0.0, 0.0), 0.16, 0.12, 0.13, handle=False)
    if f.detail >= 2:
        blob(f, 'turnip_white', (0.0, 0.0, 0.0), (0.14, 0.028, 0.14), columns=6, rows=2, base=0.1)
        return
    lathe(f, 'hay', (0.0, 0.0, 0.0), [(0.0, 0.03), (0.11, 0.04), (0.135, 0.09), (0.0, 0.12)], _detail(f, 12, 8, 6), crease=90.0)
    _roots(f, stream, 4 if f.detail == 0 else 3, 5 if f.detail == 0 else 3, 0.13)


@good('basket_veg_mixed', 'produce', (0.35, 0.29, 0.35), 'a wicker basket with a bow handle holding a cabbage, turnips, onions, carrots and a bunch of greens', weight=1.5, circular=True, triangles=2000)
def basket_veg_mixed(f: Frame) -> None:
    stream = Stream('basket_veg_mixed')
    wicker_basket(f, (0.0, 0.0, 0.0), 0.17, 0.12, 0.12, handle=True)
    if f.detail >= 2:
        blob(f, 'greens', (0.0, 0.0, 0.0), (0.14, 0.06, 0.14), columns=6, rows=2, base=0.1)
        return
    lathe(f, 'greens', (0.0, 0.0, 0.0), [(0.0, 0.03), (0.115, 0.04), (0.14, 0.08), (0.0, 0.11)], _detail(f, 12, 8, 6), crease=90.0)
    cabbage(f, (-0.065, 0.165, -0.04), 0.07, stream)
    turnip(f, (0.07, 0.06, -0.06), 0.034, 'turnip_purple', stream)
    onion(f, (0.1, 0.075, 0.045), 0.032, 'onion_skin', stream)
    onion(f, (-0.09, 0.07, 0.07), 0.03, 'onion_red', stream)
    if f.detail == 0:
        turnip(f, (0.0, 0.07, 0.09), 0.033, 'turnip_white', stream)
        onion(f, (0.02, 0.1, -0.02), 0.03, 'onion_skin', stream)
        for k, a in enumerate((0.3, 1.2, 2.2, 3.4)):
            carrot(f, (-0.09 * math.cos(a), 0.11 + 0.01 * k, -0.09 * math.sin(a)), (math.cos(a), 0.1, math.sin(a)), stream.uniform(0.14, 0.18), stream)
        for k in range(3):
            base = np.array([0.0, 0.115, 0.0])
            a = 2 * math.pi * k / 3 + 0.8
            tube(f, 'greens', smooth_path([base, base + np.array([0.04 * math.cos(a), 0.04, 0.04 * math.sin(a)]), base + np.array([0.09 * math.cos(a), 0.05, 0.09 * math.sin(a)])], 2), 0.005,
                 4, caps=False)


@good('crate_pears', 'produce', (0.4, 0.26, 0.3), 'a slatted crate of green pears standing with their stalks up', weight=1.0, aligned=True, triangles=1700)
def crate_pears(f: Frame) -> None:
    size = (0.4, 0.2, 0.3)
    stream = Stream('crate_pears')
    if f.detail >= 2:
        _crate_massing(f, 'pear', size, 0.26)
        return
    slatted_crate(f, (0.0, 0.0, 0.0), size, slats=2)
    _crate_fill(f, 'hay', size, 0.05)
    spots = [(x, z) for z in (-0.06, 0.06) for x in (-0.135, -0.045, 0.045, 0.135)] if f.detail == 0 else [(x, z) for z in (-0.06, 0.06) for x in (-0.12, 0.0, 0.12)]
    for x, z in spots:
        pear(f, (x + _jitter(stream, 0.01), 0.14 + stream.uniform(0.0, 0.012), z + _jitter(stream, 0.01)), stream.uniform(0.028, 0.033), 'pear', stream)
