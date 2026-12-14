"""Cloth for the draper's props and goods: folded stacks, wound bolts and sheets hung over a rail or an edge.

Each draws into a :class:`~openglcontext_towns.frame.Frame` and reads ``frame.detail``. The cloth materials are double sided and woven, and
a cloth is shaded as one smooth surface, so a fold reads as a soft turn and not as a facet.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, face, unit
from openglcontext_towns.heroes.trades.shapes import parametric

__all__ = ['sub_frame', 'folded_cloth', 'bolt_section', 'wound_bolt', 'cloth_sheet', 'over_rail_path', 'over_edge_path']


def sub_frame(f: Frame, position: Point, yaw: float = 0.0, *, detail: int | None = None) -> Frame:
    """A frame at the local ``position`` of ``f``, turned ``yaw`` about y, drawing into the same mesh at ``detail`` (that of ``f`` by default)."""
    return Frame(f.mesh, f.point(tuple(float(v) for v in position)), f.yaw + yaw, None, detail=f.detail if detail is None else detail)


def _fold_section(y0: float, y1: float, z0: float, z1: float, layers: int, bulge: float, round_off: float) -> list[tuple[float, float]]:
    """A loop of ``(y, z)`` points about a folded block: flat back, bottom and top, the front scalloped into ``layers`` folds."""
    r = round_off
    points = [(y0, z0 + r), (y0, z1 - r), (y0 + r * 0.45, z1 - r * 0.2)]
    low, high = y0 + r, y1 - r
    height = (high - low) / layers
    for k in range(layers):
        for t in (0.12, 0.5, 0.88):
            points.append((low + height * (k + t), z1 - bulge * (1.0 - math.sin(math.pi * t) ** 0.5)))
    points += [(y1 - r * 0.45, z1 - r * 0.2), (y1, z1 - r), (y1, z0 + r), (y1 - r, z0), (y0 + r, z0)]
    return points


def folded_cloth(f: Frame, material: str, lo: Point, hi: Point, *, layers: int = 3, tuck: float = 0.35, lay: float = 0.0, fine: bool = True) -> None:
    """A length of cloth folded into a flat block from ``lo`` to ``hi``, its folded edges scalloped along the front (+z).

    ``layers`` is how many folds show on the front and ``tuck`` how deep the creases between them run, as a share of one fold's
    height. The top and ends are rounded and the front edge waves a little along its length; ``lay`` turns the block about its
    own vertical axis by that many radians. Detail 1 shows one fold fewer. The block has five divisions along its length at
    detail 0 and three otherwise, and three when ``fine`` is false (a block seen among many others). Detail 2 is left to the
    caller's massing.
    """
    x0, y0, z0 = (float(v) for v in lo)
    x1, y1, z1 = (float(v) for v in hi)
    layers = layers if f.detail == 0 else max(1, layers - 1)
    height = (y1 - y0) / layers
    bulge = height * tuck
    section = _fold_section(y0, y1, z0, z1, layers, bulge, min(0.02, height * 0.3))
    count = len(section)
    rich = f.detail == 0 and fine
    xs = [x0, x0 + 0.012, (x0 + x1) / 2, x1 - 0.012, x1] if rich else [x0, (x0 + x1) / 2, x1]
    scale = [0.84, 1.0, 1.0, 1.0, 0.84] if rich else [0.88, 1.0, 0.88]
    cy, cz = (y0 + y1) / 2, (z0 + z1) / 2
    turn_c, turn_s = math.cos(lay), math.sin(lay)
    cx = (x0 + x1) / 2

    def place(x: float, y: float, z: float) -> np.ndarray:
        return np.array([cx + (x - cx) * turn_c + (z - cz) * turn_s, y, cz - (x - cx) * turn_s + (z - cz) * turn_c])

    def shape(u: float, v: float) -> np.ndarray:
        k = int(round(u * count)) % count
        row = int(round(v * (len(xs) - 1)))
        y, z = section[k]
        s = scale[row]
        wave = 0.004 * math.sin(xs[row] * 23.0 + y * 9.0) * (1.0 if z > z1 - 0.05 else 0.3)
        return place(xs[row], cy + (y - cy) * s, cz + (z - cz) * s + wave)

    parametric(f, material, shape, count, len(xs) - 1, centre=place(cx, cy, cz))
    if f.detail == 0:
        for row, direction in ((0, -1.0), (len(xs) - 1, 1.0)):
            ring = [shape(k / count, row / (len(xs) - 1)) for k in range(count)]
            face(f, material, ring, np.array([direction * turn_c, 0.0, -direction * turn_s]))


def bolt_section(u: float, half_width: float, half_thickness: float, roundness: float) -> tuple[float, float]:
    """The point ``(z, y)`` at fraction ``u`` round the oval section of a wound bolt, measured from its axis; ``u`` 0 is the front."""
    a = 2 * math.pi * u
    c, sn = math.cos(a), math.sin(a)
    return half_width * math.copysign(abs(c) ** roundness, c), half_thickness * math.copysign(abs(sn) ** roundness, sn)


def wound_bolt(f: Frame, material: str, length: float, half_width: float, half_thickness: float, *, board: str | None = 'oak_mid', roundness: float = 0.55,
               fine: bool = True, y: float | None = None, x: float = 0.0, z: float = 0.0, yaw: float = 0.0) -> None:
    """A bolt of cloth wound on a flat board, lying along x with its centre at ``(x, y, z)`` (``y`` the height of its axis, default its half thickness).

    The section is an oval ``half_width`` by ``half_thickness``: an ellipse at ``roundness`` 1 and a rounded rectangle toward 0.3.
    The board, where there is one (``board`` names its material), shows at each end as a rectangle in the middle of the wound layers.
    ``yaw`` turns the bolt about y. Detail 0 with ``fine`` false has a bolt of one division, as detail 1 does.
    """
    height = half_thickness if y is None else y
    g = sub_frame(f, (x, 0.0, z), yaw)
    rich = f.detail == 0 and fine
    columns = 16 if rich else 12 if f.detail == 0 else 8
    rows_x = [-length / 2, -length / 2 + 0.006, length / 2 - 0.006, length / 2] if rich else [-length / 2, length / 2]
    shrink = [0.8, 1.0, 1.0, 0.8] if rich else [0.9, 0.9]

    def section(u: float, s: float) -> tuple[float, float]:
        return bolt_section(u, half_width * s, half_thickness * s, roundness)

    def shape(u: float, v: float) -> np.ndarray:
        row = int(round(v * (len(rows_x) - 1)))
        a, b = section(u, shrink[row])
        return np.array([rows_x[row], height + b, a])

    parametric(g, material, shape, columns, len(rows_x) - 1, centre=np.array([0.0, height, 0.0]))
    for row, direction in ((0, -1.0), (len(rows_x) - 1, 1.0)):
        ring = [shape(k / columns, row / (len(rows_x) - 1)) for k in range(columns)]
        face(g, material, ring, np.array([direction, 0.0, 0.0]))
        if f.detail == 0 and board is not None:
            bx = rows_x[row] + direction * 0.002
            g.box(board, (bx - 0.002, height - half_thickness * 0.36, -half_width * 0.64), np.eye(3),
                  (0.004, half_thickness * 0.72, half_width * 1.28), faces='xX')


def cloth_sheet(f: Frame, material: str, path: Sequence[tuple[float, float]], x0: float, x1: float, *, facing: Point = (0.0, 0.0, 1.0),
                folds: float = 4.0, amplitude: float = 0.02, settle: float = 0.3, phase: float = 0.0,
                columns: int = 20, hem: float = 0.0) -> None:
    """A sheet of cloth from ``x0`` to ``x1`` along x, whose section follows ``path`` (``(y, z)`` points), pleated along its width.

    ``facing`` is the direction the cloth's face is shaded toward at the start of the path. The pleats are ``folds`` waves across
    the width, ``amplitude`` metres deep, growing from nothing at the highest point of the path to full depth ``settle`` metres
    below it; ``hem`` raises and lowers the lowest edge by up to that many metres. Detail 1 has half the columns.
    """
    points = [(float(y), float(z)) for y, z in path]
    first = np.array([0.0, points[1][1] - points[0][1], points[1][0] - points[0][0]])
    # the sheet's face is x cross the path's direction (0, dy, dz), which is (0, -dz, dy)
    normal = np.array([0.0, -first[2], first[1]])
    if float(np.dot(normal, np.asarray(facing, dtype='f8'))) < 0.0:
        points = points[::-1]
    rows = len(points) - 1
    top = max(y for y, _z in points)
    drop = max(top - min(y for y, _z in points), 1e-6)
    weights = [min(1.0, (top - y) / settle) for y, _z in points]
    columns = columns if f.detail == 0 else max(4, columns // 2)
    normals = []
    for i in range(rows + 1):
        a, b = points[max(i - 1, 0)], points[min(i + 1, rows)]
        direction = unit(np.array([b[0] - a[0], b[1] - a[1]]))
        normals.append((-direction[1], direction[0]))

    def shape(u: float, v: float) -> np.ndarray:
        i = int(round(v * rows))
        y, z = points[i]
        ny, nz = normals[i]
        wave = amplitude * weights[i] * math.sin(2 * math.pi * folds * u + phase + 1.7 * i / max(rows, 1))
        lift = hem * ((top - y) / drop) ** 3 * math.sin(2 * math.pi * folds * 0.7 * u + phase * 1.3)
        return np.array([x0 + (x1 - x0) * u, y + ny * wave + lift, z + nz * wave])

    parametric(f, material, shape, columns, rows, closed=False, want=lambda c, n: n, mapping='surface')


def over_rail_path(y: float, z: float, radius: float, front_drop: float, back_drop: float, steps: int = 4) -> list[tuple[float, float]]:
    """The section of a cloth hung over a round rail at height ``y`` and depth ``z``: up the front, over the top and down the back.

    ``front_drop`` and ``back_drop`` are the lengths hanging below the rail's underside on each side; ``steps`` is the number of
    points on each hanging side beyond the arc over the rail.
    """
    r = radius + 0.004
    arc = [(y + r * math.sin(a), z + r * math.cos(a)) for a in (math.radians(d) for d in range(0, 181, 45))]
    front = [(y - front_drop * k / steps, z + r + 0.006 * k) for k in range(steps, 0, -1)]
    back = [(y - back_drop * k / steps, z - r - 0.006 * k) for k in range(1, steps + 1)]
    return [*front, *[(y, z + r)], *arc[1:-1], (y, z - r), *back]


def over_edge_path(y: float, z_back: float, z_edge: float, drop: float, steps: int = 3) -> list[tuple[float, float]]:
    """The section of a cloth laid on a table at height ``y`` from depth ``z_back`` to the edge at ``z_edge`` and hanging ``drop`` below it."""
    flat = [(y, z_back + (z_edge - z_back) * k / steps) for k in range(steps)]
    bend = [(y - 0.012, z_edge + 0.006), (y - 0.035, z_edge + 0.016)]
    hang = [(y - 0.035 - (drop - 0.035) * k / steps, z_edge + 0.016 + 0.01 * k) for k in range(1, steps + 1)]
    return [*flat, *bend, *hang]
