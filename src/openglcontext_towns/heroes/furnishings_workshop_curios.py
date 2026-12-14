"""Small parts shared by the workshop's models: skulls, guttering candles, cobwebs and books standing or lying."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, box, obox, revolve
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, tube

__all__ = ['skull', 'witch_candle', 'wax_pool', 'web', 'spin_y', 'tilt_z', 'standing_book', 'lying_book', 'BINDINGS']

#: The materials the books are bound in.
BINDINGS = ('ws_book_oxblood', 'ws_book_green', 'ws_book_blue', 'ws_book_tan', 'ws_book_black', 'ws_book_dun', 'ws_book_plum', 'ws_book_ochre', 'leather_studded', 'leather_black')


def spin_y(angle: float) -> np.ndarray:
    """The rows of the axes of a box turned ``angle`` radians about +y: its x, y and z axes as the model sees them."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def tilt_z(angle: float) -> np.ndarray:
    """The axes of a box leaning ``angle`` radians about +z (the top toward -x for a positive angle)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def skull(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, scale: float = 1.0, *, jaw: bool = True) -> None:
    """A human skull of 0.17 m standing on its jaw at ``(x, y, z)``, the face along the turned +z."""
    s = scale
    turn = spin_y(yaw)

    def at(px: float, py: float, pz: float) -> np.ndarray:
        return np.array([x, y, z]) + turn.T @ np.array([px, py, pz]) * s

    rows, count = (7, 10) if f.detail == 0 else (4, 6)
    ellipsoid(f, 'bone', at(0, 0.105, -0.005), (0.078 * s, 0.075 * s, 0.092 * s), axes=turn, count=count, rows=rows)
    if f.detail > 0:
        return
    ellipsoid(f, 'bone', at(0, 0.062, 0.05), (0.056 * s, 0.05 * s, 0.045 * s), axes=turn, count=8, rows=5)
    for sx in (-1, 1):
        ellipsoid(f, 'plain_dark', at(sx * 0.03, 0.098, 0.082), (0.022 * s, 0.024 * s, 0.014 * s), axes=turn, count=7, rows=4)
    obox(f, 'plain_dark', at(0, 0.071, 0.094), turn, (0.007 * s, 0.011 * s, 0.006 * s))
    if jaw:
        obox(f, 'bone', at(0, 0.03, 0.04), turn, (0.044 * s, 0.026 * s, 0.04 * s), bevel=0.004)
        for k in range(6):
            obox(f, 'candle_wax_old', at(-0.032 + k * 0.0128, 0.058, 0.078), turn, (0.005 * s, 0.007 * s, 0.004 * s))


def wax_pool(f: Frame, x: float, y: float, z: float, radius: float, *, material: str = 'ws_wax_black') -> None:
    """A pool of wax spread on a surface at ``(x, y, z)``, a flat blob with a lip."""
    if f.detail > 1:
        return
    n = 10 if f.detail == 0 else 6
    revolve(f, material, (x, y, z), [(radius, 0.0), (radius * 1.02, 0.004), (radius * 0.8, 0.007), (0.0, 0.007)], n)


def witch_candle(f: Frame, x: float, y: float, z: float, *, colour: str = 'violet', height: float = 0.09, radius: float = 0.017, tilt: float = 0.0) -> None:
    """A candle of black wax burnt down on ``(x, y, z)`` with a flame that is not candle-coloured, a pool and runs of wax."""
    n = 8 if f.detail == 0 else 5
    lean = math.sin(tilt)
    revolve(f, 'ws_wax_black', (x, y, z), [(radius * 1.15, 0.0), (radius, height * 0.1), (radius * 0.95, height), (radius * 0.55, height * 1.01), (0.0, height * 0.97)], n)
    if f.detail > 0:
        return
    wax_pool(f, x, y, z, radius * 2.2)
    box(f, 'ws_wax_black', (x + radius - 0.003, y + height * 0.3, z - 0.004), (x + radius + 0.005, y + height - 0.004, z + 0.004), bevel=0.0015)
    top = y + height
    revolve(f, 'ws_flame_' + colour, (x + lean * 0.02, top, z), [(0.0, 0.0), (0.0075, 0.004), (0.011, 0.016), (0.006, 0.03), (0.0, 0.046)], 6)


def web(f: Frame, corner: Point, a: Point, b: Point) -> None:
    """A cobweb in the corner ``corner`` spanned by the vectors ``a`` and ``b``: five strands fanned between them and two sagging threads across; drawn at detail 0 only."""
    if f.detail > 0:
        return
    c = np.asarray(corner, dtype='f8')
    va, vb = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    ends = [c + va * (1.0 - t) + vb * t for t in np.linspace(0.0, 1.0, 5)]
    for end in ends:
        tube(f, 'ws_web', [c, (c + end) / 2 + vb * 0.01, end], 0.0007, count=3, ends=False)
    for t in (0.45, 0.8):
        arc = [c + (ends[k] - c) * t for k in range(5)]
        tube(f, 'ws_web', [arc[0], arc[1] + vb * 0.01, arc[2] + vb * 0.015, arc[3] + vb * 0.01, arc[4]], 0.0006, count=3, ends=False)


def standing_book(f: Frame, material: str, x: float, y: float, z: float, thick: float, height: float, depth: float, *, lean: float = 0.0,
                  gilt: bool = True) -> None:
    """A book stood on its tail with the spine toward +z: its middle at ``x``, its tail on ``y`` and its spine at ``z``, leaning ``lean`` radians about z.

    At detail 1 the book is one box; at detail 0 it is two covers, a spine and the block of pages, with gilt bands on the spine.
    """
    axes = tilt_z(lean)
    base = np.array([x, y, z - depth / 2])
    centre = base + axes[1] * height / 2
    if f.detail > 0:
        obox(f, material, centre, axes, (thick / 2, height / 2, depth / 2))
        return
    t = 0.004
    for sign in (-1, 1):
        obox(f, material, centre + axes[0] * sign * (thick / 2 - t / 2), axes, (t / 2, height / 2, depth / 2), faces='xXyYzZ')
    obox(f, material, centre + axes[2] * (depth / 2 - t / 2), axes, (thick / 2 - t, height / 2, t / 2))
    obox(f, 'ws_book_pages', centre - axes[2] * t / 2, axes, (thick / 2 - t, height / 2 - 0.004, depth / 2 - t / 2), faces='yYZ')
    if gilt and thick > 0.032:
        for frac in (0.2, 0.8):
            p = centre + axes[2] * (depth / 2 + 0.0008) + axes[1] * (height * (frac - 0.5))
            half = np.array([thick / 2 - t - 0.002, 0.0045, 0.0])
            q = [p + axes[0] * -half[0] + axes[1] * -half[1], p + axes[0] * half[0] + axes[1] * -half[1],
                 p + axes[0] * half[0] + axes[1] * half[1], p + axes[0] * -half[0] + axes[1] * half[1]]
            f.quad('ws_gilt', *[tuple(v) for v in q])


def lying_book(f: Frame, material: str, centre: Point, size: tuple[float, float, float], yaw: float = 0.0, *, gilt: bool = False) -> None:
    """A closed book lying flat with its middle at ``centre``: ``size`` is the width across (the spine at its -x edge), thickness and length from head to tail."""
    w, t, d = size
    axes = spin_y(yaw)
    c = np.asarray(centre, dtype='f8')
    if f.detail > 0:
        obox(f, material, c, axes, (w / 2, t / 2, d / 2))
        return
    cover = 0.004
    for sign in (-1, 1):
        obox(f, material, c + axes[1] * sign * (t / 2 - cover / 2), axes, (w / 2, cover / 2, d / 2))
    obox(f, material, c - axes[0] * (w / 2 - cover / 2), axes, (cover / 2, t / 2 - cover, d / 2))
    obox(f, 'ws_book_pages', c + axes[0] * cover / 2, axes, (w / 2 - cover, t / 2 - cover, d / 2 - 0.004), faces='xXzZ')
    if gilt:
        top = c + axes[1] * (t / 2 + 0.0008)
        half = (w * 0.3, d * 0.3)
        q = [top + axes[0] * sx * half[0] + axes[2] * sz * half[1] for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        f.quad('ws_gilt', *[tuple(v) for v in q])
