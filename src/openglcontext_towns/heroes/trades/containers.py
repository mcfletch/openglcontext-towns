"""Containers the trades' goods are carried and stored in: wicker baskets, slatted crates, sacks, and the heaps of small things they hold.

Each draws into a :class:`~openglcontext_towns.frame.Frame` with its base centred on a point, and reads ``frame.detail`` for how much to draw.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, box, disc
from openglcontext_towns.heroes.trades.shapes import arc, lumpiness, parametric, tube
from openglcontext_towns.rng import Stream

__all__ = ['wicker_basket', 'slatted_crate', 'sack', 'heap_points']


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


def wicker_basket(f: Frame, base: Point, top: float, bottom: float, height: float, *, handle: bool = False, material: str = 'wicker',
                  rim_material: str | None = None, lining: str | None = None, fill: float = 0.0) -> None:
    """A woven basket whose base centre is ``base``: ``top`` the radius of the mouth, ``bottom`` the radius of the floor, ``height`` the wall.

    It has a woven outer wall and inner wall, a rim of twisted withy and, with ``handle``, a bow over the top. ``lining`` is a cloth
    laid in it, to ``fill`` of the height (0 leaves the basket empty).
    """
    b = np.asarray(base, dtype='f8')
    columns = _count(f, 24, 12, 6)
    rows = _count(f, 4, 2, 1)

    def radius(v: float) -> float:
        # a gentle belly: the wall swells a little above the floor and draws in toward the mouth
        return bottom + (top - bottom) * v + 0.08 * (top - bottom + 0.05) * math.sin(math.pi * v)

    def outside(u: float, v: float) -> np.ndarray:
        stake = 0.0035 * math.cos(2 * math.pi * u * (columns // 2)) if f.detail == 0 else 0.0
        r = radius(v) + stake
        return b + np.array([r * math.cos(2 * math.pi * u), v * height, r * math.sin(2 * math.pi * u)])

    def inside(u: float, v: float) -> np.ndarray:
        r = radius(v) - 0.012
        return b + np.array([r * math.cos(2 * math.pi * u), 0.012 + v * (height - 0.012), r * math.sin(2 * math.pi * u)])

    def horizontal(sign: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda c, n: sign * np.array([c[0] - b[0], 0.0, c[2] - b[2]])

    parametric(f, material, outside, columns, rows, want=horizontal(1.0))
    if f.detail >= 2:
        # massing: the wall seen from outside and the floor seen from above
        disc(f, material, b + np.array([0.0, 0.012, 0.0]), bottom - 0.012, columns, up=True)
        return
    parametric(f, material, inside, columns, rows, want=horizontal(-1.0))
    disc(f, material, b + np.array([0.0, 0.0, 0.0]), bottom, columns, up=False)
    disc(f, material, b + np.array([0.0, 0.012, 0.0]), bottom - 0.012, columns, up=True)
    rim = arc(b + np.array([0.0, height, 0.0]), radius(1.0) - 0.006, 0.0, 2 * math.pi * (1 - 1 / columns), columns - 1, plane='xz')
    tube(f, rim_material or material, rim, 0.011 if f.detail == 0 else 0.013, 5 if f.detail == 0 else 4, closed=True)
    if handle and f.detail < 2:
        span = radius(1.0) - 0.006
        bow = arc(b + np.array([0.0, height, 0.0]), span, math.pi, 0.0, 10 if f.detail == 0 else 5, plane='xy')
        tube(f, rim_material or material, bow, 0.011, 5 if f.detail == 0 else 4)
    if lining is not None and fill > 0.0:
        level = 0.012 + (height - 0.012) * fill
        disc(f, lining, b + np.array([0.0, level, 0.0]), radius(fill) - 0.012, columns, up=True)


def slatted_crate(f: Frame, base: Point, size: Point, *, slats: int = 3, material: str = 'oak_weathered', post: str = 'oak_dark',
                  top: bool = False) -> None:
    """A crate of boards with corner posts, ``size`` wide, high and deep, its base centre at ``base``; ``top`` closes it with a lid of boards."""
    cx, cy, cz = (float(v) for v in base)
    w, h, d = (float(v) for v in size)
    x0, x1, z0, z1 = cx - w / 2, cx + w / 2, cz - d / 2, cz + d / 2
    p = min(0.035, w * 0.12, d * 0.12)
    t = 0.012
    count = slats if f.detail == 0 else max(1, slats - 1) if f.detail == 1 else 1
    gap = 0.008 if f.detail == 0 else 0.0
    board = (h - 0.02 - gap * (count - 1)) / count
    bevel = 0.003 if f.detail == 0 else 0.0
    box(f, material, (x0 + p, cy, z0 + p), (x1 - p, cy + 0.02, z1 - p), bevel=bevel, grain=0)
    for ix in (x0, x1 - p):
        for iz in (z0, z1 - p):
            box(f, post, (ix, cy, iz), (ix + p, cy + h, iz + p), bevel=bevel, grain=1)
    for k in range(count):
        y = cy + 0.02 + k * (board + gap)
        box(f, material, (x0 + p, y, z0), (x1 - p, y + board, z0 + t), bevel=bevel, grain=0)
        box(f, material, (x0 + p, y, z1 - t), (x1 - p, y + board, z1), bevel=bevel, grain=0)
        box(f, material, (x0, y, z0 + p), (x0 + t, y + board, z1 - p), bevel=bevel, grain=2)
        box(f, material, (x1 - t, y, z0 + p), (x1, y + board, z1 - p), bevel=bevel, grain=2)
    if top:
        box(f, material, (x0, cy + h, z0), (x1, cy + h + t, z1), bevel=bevel, grain=0)


def sack(f: Frame, base: Point, width: float, height: float, stream: Stream, *, material: str = 'burlap', tied: bool = False,
         contents: str | None = None, turn: float = 0.0) -> None:
    """A sack standing with its base centre at ``base``: ``width`` across the belly, ``height`` to the top of the neck or the rolled mouth.

    A ``tied`` sack is closed with a cord and a puckered neck; an open one has its mouth rolled down and ``contents`` (a material
    name) heaped in it.
    """
    b = np.asarray(base, dtype='f8')
    columns = _count(f, 14, 8, 6)
    rows = _count(f, 8, 5, 3)
    bump = lumpiness(stream, 0.06)
    depth = width * 0.62
    cs, sn = math.cos(turn), math.sin(turn)

    def body(u: float, v: float) -> np.ndarray:
        # a bag: broad at the base, fullest low down, drawn in at the neck (tied) or standing straight with a rolled mouth (open)
        if tied:
            swell = math.sin(math.pi * min(v / 0.82, 1.0) ** 0.8) if v < 0.82 else 0.0
            r = 0.5 * (0.25 + 0.75 * swell) if v < 0.82 else 0.5 * (0.11 - 0.05 * (v - 0.82) / 0.18)
            r = max(r, 0.5 * 0.06)
            if v < 0.1:
                r = max(r, 0.5 * 0.7 * (0.55 + 4.5 * v))
        else:
            r = 0.5 * (0.78 + 0.22 * math.sin(math.pi * min(v * 1.2, 1.0))) if v < 1.0 else 0.5 * 0.86
            if v < 0.06:
                r *= 0.82 + 3.0 * v
        r *= bump(u, v)
        x, z = r * width * math.cos(2 * math.pi * u), r * depth * math.sin(2 * math.pi * u)
        return b + np.array([x * cs + z * sn, v * height, -x * sn + z * cs])

    parametric(f, material, body, columns, rows, centre=b + np.array([0.0, height * 0.4, 0.0]))
    if tied:
        if f.detail < 2:
            neck = height * 0.82
            ring = arc(b + np.array([0.0, neck, 0.0]), width * 0.5 * 0.11 * 1.1, 0.0, 2 * math.pi * 0.95, 8, plane='xz')
            tube(f, 'hemp', ring, 0.006, 4, closed=True)
        return
    top_r = 0.5 * 0.86 * width
    if contents is not None:
        # the mouth is full: a heaped surface a little above the rim
        mound = [b + np.array([top_r * 0.9 * math.cos(2 * math.pi * k / columns) * cs + top_r * 0.62 * math.sin(2 * math.pi * k / columns) * sn, height - 0.01,
                              -top_r * 0.9 * math.cos(2 * math.pi * k / columns) * sn + top_r * 0.62 * math.sin(2 * math.pi * k / columns) * cs]) for k in range(columns)]
        peak = b + np.array([0.0, height + 0.03 * width, 0.0])
        for k in range(columns):
            from openglcontext_towns.heroes.furnishings_base import face
            face(f, contents, [mound[k], mound[(k + 1) % columns], peak], np.array([0.0, 1.0, 0.0]))


def heap_points(stream: Stream, radius: float, item: float, layers: int = 3, *, spacing: float = 0.92, jitter: float = 0.12) -> list[tuple[float, float, float]]:
    """Centres for a heap of round things of radius ``item`` filling a disc of ``radius``: a hexagonal layer, then smaller layers above it.

    Each layer is nested in the hollows of the one below, so the heap keeps its shape and the things touch without sinking into one
    another by more than a tenth of their width. Returns ``(x, y, z)`` with the lowest layer's centres at ``y = item``.
    """
    points: list[tuple[float, float, float]] = []
    step = 2.0 * item * spacing
    for layer in range(layers):
        reach = radius - item - layer * step * 0.9
        if reach < 0.0:
            break
        y = item + layer * step * 0.78
        offset = step / 2.0 if layer % 2 else 0.0
        rows = int(reach * 2 / (step * 0.866)) + 1
        for r in range(rows):
            z = -reach + r * step * 0.866 + (reach * 2 - (rows - 1) * step * 0.866) / 2
            shift = offset if r % 2 else 0.0
            x = -reach + shift
            while x <= reach + 1e-9:
                if math.hypot(x, z) <= reach + 1e-9:
                    points.append((x + stream.uniform(-jitter, jitter) * item, y + stream.uniform(-jitter, jitter) * item * 0.5, z + stream.uniform(-jitter, jitter) * item))
                x += step
    return points
