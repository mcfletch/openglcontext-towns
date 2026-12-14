"""Parts the chandler's props and goods are made of: dipped and moulded candles with wicks and drips, coils of rope and bars of soap.

Each draws into a :class:`~openglcontext_towns.frame.Frame` with its base centre at a point and reads ``frame.detail`` for how much to draw.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, box, obox
from openglcontext_towns.heroes.trades.shapes import lathe, tube

__all__ = ['candle_wax', 'dip', 'hanging_dips', 'wick_only', 'rope_coil', 'soap_bar', 'soap_pile', 'candle_radius_at']


def candle_radius_at(radius: float, taper: float, height: float, y: float) -> float:
    """The radius of a candle of base ``radius`` that narrows by the fraction ``taper`` over ``height``, ``y`` up from its base."""
    return radius * (1.0 - taper * min(max(y / height, 0.0), 1.0))


def candle_wax(f: Frame, base: Point, height: float, radius: float, *, material: str = 'tallow', taper: float = 0.18, wick: float = 0.014,
               drips: int = 0, columns: int = 10, simple: bool = False) -> None:
    """A smooth candle of wax with its base centre at ``base``: ``radius`` at the base, narrowing by the fraction ``taper`` toward the top.

    ``wick`` is the length of wick that stands above the wax (0 for none). ``drips`` runs that many runs of wax down the side, at detail 0. ``simple`` leaves out the pooled dish and the middle of the side, for a candle among many.
    The top is dished where the wax has pooled around the wick. Detail 1 halves the sides and leaves out the drips; detail 2 is a cone.
    """
    b = np.asarray(base, dtype='f8')
    top_r = radius * (1.0 - taper)
    if f.detail >= 2:
        lathe(f, material, b, [(radius, 0.0), (top_r, height), (0.0, height)], max(4, columns // 3))
        return
    sides = columns if f.detail == 0 else max(5, columns // 2)
    shoulder = top_r * 0.82
    profile = [(radius * 0.94, 0.0), (radius, height * 0.04), (candle_radius_at(radius, taper, height, height * 0.5), height * 0.5),
               (top_r, height * 0.97), (shoulder, height), (shoulder * 0.45, height - 0.0025), (0.0, height - 0.0035)]
    if simple:
        profile = [profile[0], profile[1], profile[3], profile[4], profile[6]] if f.detail == 0 else [profile[0], profile[3], profile[6]]
    lathe(f, material, b, profile, sides)
    if wick > 0.0 and f.detail < 2:
        top = b + np.array([0.0, height - 0.0035, 0.0])
        tube(f, 'wick', [top, top + np.array([0.0006, wick * 0.5, 0.0]), top + np.array([0.0022, wick, 0.0007])], 0.0009, 3, caps=False)
    if f.detail > 0:
        return
    for k in range(drips):
        around = 2 * math.pi * (k + 0.5) / max(drips, 1) + 0.9 * k
        length = height * (0.22 + 0.12 * ((k * 5) % 3))
        points = []
        for s in (0.0, 0.25, 0.55, 0.85, 1.0):
            y = height - 0.003 - length * s
            r = candle_radius_at(radius, taper, height, y) + 0.0012
            points.append(b + np.array([r * math.cos(around), y, r * math.sin(around)]))
        radii = [0.0012, 0.0022, 0.0024, 0.0027, 0.0034]
        tube(f, material, points, radii, 5, caps=False)


def wick_only(f: Frame, base: Point, length: float, *, radius: float = 0.0015) -> None:
    """A bare wick of twisted cotton hanging or standing from ``base`` for ``length`` metres."""
    b = np.asarray(base, dtype='f8')
    lathe(f, 'wick', b, [(radius, 0.0), (radius, length), (0.0, length)], 3)


def rope_coil(f: Frame, base: Point, outer: float, inner: float, turns: float, thickness: float, *, material: str = 'hemp', rise: float = 0.0,
              end: float = 0.0) -> None:
    """A coil of rope lying with its lowest side on ``base``: a spiral from ``outer`` to ``inner`` radius in ``turns``, ``thickness`` the rope's radius.

    ``rise`` is the height the spiral gains from the outer turn to the inner one, so a coil can be heaped. ``end`` is the length of
    the loose end that trails from the outer turn.
    """
    b = np.asarray(base, dtype='f8')
    per_turn = 16 if f.detail == 0 else 8 if f.detail == 1 else 3
    count = max(4, int(turns * per_turn))
    if f.detail >= 2:
        count = min(count, 8)
    sides = 5 if f.detail == 0 else 4 if f.detail == 1 else 3
    points = []
    radii: list[float] = []
    for k in range(count + 1):
        t = k / count
        a = 2 * math.pi * turns * t
        r = outer + (inner - outer) * t
        points.append(b + np.array([r * math.cos(a), thickness + rise * t, r * math.sin(a)]))
        radii.append(thickness * (0.9 if k % 2 and f.detail == 0 else 1.0))
    if end > 0.0 and f.detail < 2:
        first = points[0]
        outward = np.array([math.cos(0.0), 0.0, math.sin(0.0)])
        tail = [first + outward * end * s + np.array([0.0, 0.0, -end * 0.4 * s * s]) for s in (0.3, 0.6, 1.0)]
        points = tail[::-1] + points
        radii = [thickness] * 3 + radii
    tube(f, material, points, radii, sides)


def soap_bar(f: Frame, centre: Point, size: Point, *, yaw: float = 0.0, material: str = 'soap') -> None:
    """A bar of soap, a bevelled block of ``size`` (x, y, z) about ``centre``, turned ``yaw`` about the vertical."""
    c, s = math.cos(yaw), math.sin(yaw)
    axes = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    half = np.asarray(size, dtype='f8') / 2.0
    obox(f, material, centre, axes, half, bevel=0.004, grain=0)


def dip(f: Frame, top: Point, length: float, radius: float, *, material: str = 'tallow', columns: int = 6) -> None:
    """A dipped candle hanging from ``top`` (where its wick leaves the wax), ``length`` long and ``radius`` at its thick lower end.

    It is a cone with a bead of wax at the bottom, three surfaces fewer than :func:`candle_wax`, for the racks that hold dozens.
    A ``radius`` under 2 mm is a bare wick. Detail 1 uses fewer sides; detail 2 a single cone.
    """
    t = np.asarray(top, dtype='f8')
    base = t - np.array([0.0, length, 0.0])
    if radius < 0.002:
        lathe(f, 'wick', base, [(radius, 0.0), (radius, length), (0.0, length)], 3)
        return
    sides = columns if f.detail == 0 else max(4, columns - 2)
    if f.detail >= 2:
        lathe(f, material, base, [(radius, 0.0), (radius * 0.7, length), (0.0, length)], 4)
        return
    lathe(f, material, base, [(radius * 0.82, 0.0), (radius, 0.01), (radius * 0.72, length)], sides)


def hanging_dips(f: Frame, peg: Point, count: int, length: float, radius: float, *, material: str = 'tallow', spread: float = 0.026,
                 loop: bool = True) -> None:
    """``count`` dipped candles hanging from the horizontal peg or rod at ``peg`` (running along x) by their wicks, ``spread`` apart in x.

    A pair is joined by one wick looped over the peg. The wick loop is drawn at detail 0.
    """
    p = np.asarray(peg, dtype='f8')
    ends = [(k - (count - 1) / 2.0) * spread for k in range(count)]
    for dx in ends:
        dip(f, p + np.array([dx, -0.012, 0.0]), length, radius, material=material)
    if loop and f.detail == 0 and count >= 2:
        for a, b in zip(ends[::2], ends[1::2], strict=False):
            mid = (a + b) / 2.0
            half = (b - a) / 2.0
            pts = [p + np.array([mid + half * math.cos(t), -0.012 + 0.02 * math.sin(t) + 0.004, 0.0]) for t in (math.pi, 2.4, 1.6, 0.74, 0.0)]
            tube(f, 'wick', pts, 0.0012, 3, caps=False)


def soap_pile(f: Frame, base: Point, layers: int = 3, *, bar_size: Point = (0.1, 0.028, 0.048), gap: float = 0.0005) -> None:
    """Bars of soap stacked crosswise with a pair in each layer, standing on ``base`` (the centre of the pile's underside)."""
    b = np.asarray(base, dtype='f8')
    sx, sy, sz = (float(v) for v in bar_size)
    if f.detail >= 2:
        box(f, 'soap', b + np.array([-sx / 2, 0.0, -sx / 2]), b + np.array([sx / 2, layers * (sy + gap), sx / 2]))
        return
    for layer in range(layers):
        y = sy / 2 + layer * (sy + gap)
        for k in (-1, 1):
            offset = (sz / 2 + 0.002) * k
            if layer % 2 == 0:
                soap_bar(f, b + np.array([0.0, y, offset]), bar_size, yaw=0.03 * layer * k)
            else:
                soap_bar(f, b + np.array([offset, y, 0.0]), bar_size, yaw=math.pi / 2 - 0.04 * k)
