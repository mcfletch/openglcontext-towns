"""Shapes for armour and for what hangs beside it: skins through sections, lathe surfaces on any axis, dents, studs, plates and blades.

A skin is a grid of points, rows along the part and columns round it. :func:`skin` draws one as quads with texture coordinates that
follow the surface, so a picture of stitched leather or plate keeps its scale on a curved breastplate. :func:`lathe` and
:func:`section_grid` make the grids; :func:`dent` pushes a grid in along its normals, which is where a harness gets its history.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import Point, face, unit
from opengl_towns.vecmath import cross

__all__ = ['POLE', 'Section', 'Dent', 'cardinal', 'lathe', 'section_grid', 'torso_section', 'surface_point', 'without_arc', 'skin', 'dent', 'stud', 'plate', 'bevelled_plate', 'blade_grid', 'basis', 'res']


#: What :func:`section_grid` reads: a function of height giving ``(half width, front, back, centre z, exponent, ridge)``.
Section = Callable[[float], tuple[float, float, float, float, float, float]]

#: The radius, in metres, a lathe gives a profile point on its axis.
POLE = 0.0015


@dataclass(frozen=True)
class Dent:
    """A round dent: its centre, its radius and how deep it goes, in metres. A negative depth is a bulge."""

    centre: tuple[float, float, float]
    radius: float
    depth: float


def res(f: Frame, full: int, *, floor: int = 3) -> int:
    """``full`` at detail 0 and half of it, not less than ``floor``, at detail 1."""
    return full if f.detail == 0 else max(floor, full // 2)


def cardinal(xs: Sequence[float], ys: Sequence[float], q: np.ndarray) -> np.ndarray:
    """A smooth curve through the points ``(xs, ys)`` (xs rising), sampled at ``q``: cubic Hermite with central-difference slopes."""
    x = np.asarray(xs, dtype='f8')
    y = np.asarray(ys, dtype='f8')
    slope = np.gradient(y, x)
    q = np.clip(np.asarray(q, dtype='f8'), x[0], x[-1])
    k = np.clip(np.searchsorted(x, q, side='right') - 1, 0, len(x) - 2)
    h = x[k + 1] - x[k]
    t = (q - x[k]) / h
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * y[k] + h10 * h * slope[k] + h01 * y[k + 1] + h11 * h * slope[k + 1]


def basis(axis: Point) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three unit vectors ``(u, v, axis)``: ``axis`` and two across it, ``u`` as near +x as the axis allows."""
    a = unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = unit(ref - a * float(np.dot(ref, a)))
    return u, cross(a, u), a


def lathe(origin: Point, axis: Point, profile: Sequence[tuple[float, float]], count: int, *, across: tuple[float, float] = (1.0, 1.0),
          phase: float = 0.0) -> np.ndarray:
    """The grid of a surface of revolution: one row for each ``(radius, distance along the axis)`` of ``profile``, ``count`` columns.

    ``across`` stretches the radius along the two directions across the axis (see :func:`basis`) to make an oval section. A radius of 0 is
    drawn as :data:`POLE` so that the quads at a pole keep four distinct corners and a normal.
    """
    o = np.asarray(origin, dtype='f8')
    u, v, a = basis(axis)
    angles = phase + 2 * np.pi * np.arange(count) / count
    ring = np.cos(angles)[:, None] * u * across[0] + np.sin(angles)[:, None] * v * across[1]
    return np.stack([o + a * y + ring * max(r, POLE) for r, y in profile])


def section_grid(rows: Sequence[float], columns: int, section: Section, *,
                 arc: tuple[float, float] | None = None, x0: float = 0.0) -> np.ndarray:
    """A grid of rounded sections at the heights ``rows``: ``section(y)`` gives ``(half width, front, back, centre z, exponent, ridge)``.

    Each section is a super-ellipse of the given exponent (2 is an ellipse, higher is boxier) with a raised ridge down the middle of the front.
    Angles run from +x (0) through the front, +z (pi / 2), to -x; ``arc`` limits the columns to ``(start, stop)`` radians, an open strip, where the
    default is the whole way round; ``x0`` moves the whole grid sideways.
    """
    grid = np.zeros((len(rows), columns, 3))
    angles = 2 * np.pi * np.arange(columns) / columns if arc is None else np.linspace(arc[0], arc[1], columns)
    for i, y in enumerate(rows):
        a, front, back, zc, e, ridge = section(y)
        c, s = np.cos(angles), np.sin(angles)
        x = a * np.sign(c) * np.abs(c) ** (2.0 / e)
        z = zc + np.where(s > 0, front, back) * np.sign(s) * np.abs(s) ** (2.0 / e)
        z = z + np.where(s > 0, ridge * np.exp(-((x / 0.09) ** 2)), 0.0)
        grid[i] = np.stack([x + x0, np.full(columns, y), z], axis=1)
    return grid


def surface_point(section: Section, x: float, y: float, lift: float = 0.0, *, x0: float = 0.0) -> np.ndarray:
    """The point on the front of the section at height ``y`` that is ``x`` across the centre line (which is at ``x0``), ``lift`` metres above the surface along z."""
    a, front, _back, zc, e, ridge = section(y)
    t = min(abs(x) / a, 0.999)
    return np.array([x + x0, y, zc + front * (1.0 - t**e) ** (1.0 / e) + ridge * math.exp(-((x / 0.09) ** 2)) + lift])


def without_arc(grid: np.ndarray, count: int, low: float, high: float, *, phase: float = 0.0) -> np.ndarray:
    """The columns of a lathe ``grid`` made with ``count`` columns and ``phase`` that are not between angles ``low`` and ``high`` (radians), in order round from ``high``."""
    angles = (phase + 2 * np.pi * np.arange(count) / count) % (2 * np.pi)
    keep = [k for k in range(count) if not low < angles[k] < high]
    return grid[:, sorted(keep, key=lambda k: (angles[k] - high) % (2 * np.pi))]


def torso_section(table: Sequence[tuple[float, ...]], *, z: float, grow: float = 0.0, ridge: float = 0.0, ridge_at: float = 0.0, exponent: float = 2.6) -> Section:
    """The section function for :func:`section_grid` through ``table`` rows of ``(y, half width, front depth, back depth)``, smooth between them.

    ``z`` is the centre of the sections, ``grow`` thickens every dimension, and a ridge of height ``ridge`` runs down the front around height ``ridge_at``.
    """
    ys = [row[0] for row in table]
    columns = [[row[k] for row in table] for k in (1, 2, 3)]

    def section(y: float) -> tuple[float, float, float, float, float, float]:
        a, front, back = (float(cardinal(ys, c, np.array([y]))[0]) for c in columns)
        return a + grow, front + grow, back + grow, z, exponent, ridge * math.exp(-(((y - ridge_at) / 0.16) ** 2))

    return section


def _normals(grid: np.ndarray, closed: bool) -> np.ndarray:
    along_rows = np.gradient(grid, axis=0)
    along_cols = (np.roll(grid, -1, axis=1) - np.roll(grid, 1, axis=1)) / 2.0 if closed else np.gradient(grid, axis=1)
    n = np.cross(along_cols, along_rows)
    length = np.linalg.norm(n, axis=2, keepdims=True)
    return n / np.maximum(length, 1e-12)


def dent(grid: np.ndarray, dents: Sequence[Dent], *, closed: bool = True, centres: np.ndarray | None = None) -> np.ndarray:
    """``grid`` with every :class:`Dent` pushed in along the surface normal, which points away from ``centres`` (the row means if omitted)."""
    if not dents:
        return grid
    n = _normals(grid, closed)
    mid = grid.mean(axis=1) if centres is None else np.asarray(centres, dtype='f8')
    sign = 1.0 if float(np.einsum('rcj,rcj->', n, grid - mid[:, None, :])) >= 0.0 else -1.0
    out = grid.copy()
    for d in dents:
        dist = np.linalg.norm(grid - np.asarray(d.centre), axis=2)
        out = out - sign * n * (d.depth * np.exp(-((dist / d.radius) ** 2)))[..., None]
    return out


def skin(f: Frame, material: str, grid: np.ndarray, *, closed: bool = True, centres: np.ndarray | None = None, scale: float = 0.7,
         flip: bool = False, offset: tuple[float, float] = (0.0, 0.0)) -> None:
    """Quads over ``grid`` (rows, columns, 3), wrapping the columns where ``closed``; faces point away from ``centres`` (the row means if omitted).

    Texture coordinates run along the surface, ``scale`` metres to a repeat; ``offset`` shifts them in repeats.
    """
    rows, cols = grid.shape[0], grid.shape[1]
    mid = grid.mean(axis=1) if centres is None else np.asarray(centres, dtype='f8')
    nxt = np.roll(grid, -1, axis=1)
    last = cols if closed else cols - 1
    step_u = np.linalg.norm(nxt - grid, axis=2)
    arc_u = np.concatenate([np.zeros((rows, 1)), np.cumsum(step_u[:, :last], axis=1)], axis=1) / scale + offset[0]
    step_v = np.linalg.norm(np.diff(grid, axis=0), axis=2)
    arc_v = np.concatenate([np.zeros((1, cols)), np.cumsum(step_v, axis=0)], axis=0) / scale + offset[1]
    for i in range(rows - 1):
        for j in range(last):
            k = (j + 1) % cols
            p = [grid[i, j], grid[i, k], grid[i + 1, k], grid[i + 1, j]]
            uv = [(arc_u[i, j], arc_v[i, j]), (arc_u[i, j + 1], arc_v[i, k]), (arc_u[i + 1, j + 1], arc_v[i + 1, k]), (arc_u[i + 1, j], arc_v[i + 1, j])]
            want = sum(p) / 4.0 - (mid[i] + mid[i + 1]) / 2.0
            if flip:
                want = -want
            normal = cross(p[1] - p[0], p[3] - p[0]) if float(np.linalg.norm(cross(p[1] - p[0], p[3] - p[0]))) > 1e-14 else cross(p[2] - p[0], p[3] - p[0])
            if float(np.dot(normal, want)) < 0.0:
                p, uv = [p[0], p[3], p[2], p[1]], [uv[0], uv[3], uv[2], uv[1]]
            f.quad(material, tuple(p[0]), tuple(p[1]), tuple(p[2]), tuple(p[3]), uv=uv)


def stud(f: Frame, point: Point, normal: Point, radius: float = 0.008, height: float = 0.006, material: str = 'brass') -> None:
    """A square-based, flat-topped stud on ``point`` standing off along ``normal``; left out at detail 1 and above."""
    if f.detail > 0:
        return
    p = np.asarray(point, dtype='f8')
    n = unit(normal)
    a, b, _ = basis(n)
    base = [p + (sx * a + sy * b) * radius for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    top = [q + n * height - (q - p) * 0.45 + 0.0 for q in base]
    face(f, material, top, n)
    for k in range(4):
        j = (k + 1) % 4
        side = [base[k], base[j], top[j], top[k]]
        face(f, material, side, sum(side) / 4.0 - (p + n * height / 2.0))


def _ear_clip(points: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles ``(i, j, k)``, counter-clockwise, over the simple polygon ``points`` (n, 2)."""
    n = len(points)
    area = sum(points[i, 0] * points[(i + 1) % n, 1] - points[(i + 1) % n, 0] * points[i, 1] for i in range(n))
    order = list(range(n)) if area > 0 else list(range(n))[::-1]
    out: list[tuple[int, int, int]] = []

    def inside(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        def side(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
            return float((p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1]))

        d1, d2, d3 = side(p, a, b), side(p, b, c), side(p, c, a)
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    guard = 0
    while len(order) > 3 and guard < 10 * n:
        guard += 1
        for k in range(len(order)):
            i, j, m = order[k - 1], order[k], order[(k + 1) % len(order)]
            a, b, c = points[i], points[j], points[m]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-12:
                continue
            if any(inside(points[o], a, b, c) for o in order if o not in (i, j, m)):
                continue
            out.append((i, j, m))
            order.pop(k)
            break
    if len(order) == 3:
        out.append((order[0], order[1], order[2]))
    return out


def plate(f: Frame, material: str, outline: Sequence[tuple[float, float]], frame_axes: tuple[Point, Point, Point], origin: Point, thickness: float,
          *, edge_material: str | None = None) -> None:
    """A flat plate over a simple polygon: ``outline`` in the plane of the first two ``frame_axes``, thick along the third, centred on ``origin``."""
    pts = np.asarray(outline, dtype='f8')
    ex, ey, ez = (np.asarray(a, dtype='f8') for a in frame_axes)
    o = np.asarray(origin, dtype='f8')
    half = ez * thickness / 2.0
    for s in (-1, 1):
        for i, j, k in _ear_clip(pts):
            tri = [o + ex * pts[m, 0] + ey * pts[m, 1] + s * half for m in (i, j, k)]
            face(f, material, tri, ez * s)
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        a = o + ex * pts[i, 0] + ey * pts[i, 1]
        b = o + ex * pts[j, 0] + ey * pts[j, 1]
        quad = [a - half, b - half, b + half, a + half]
        side = ex * (pts[j, 1] - pts[i, 1]) - ey * (pts[j, 0] - pts[i, 0])
        face(f, edge_material or material, quad, side)


def _inset(pts: np.ndarray, distance: float) -> tuple[np.ndarray, float]:
    """The polygon ``pts`` moved ``distance`` inward along its vertices' bisectors, and the sign of its winding (1 counter-clockwise)."""
    n = len(pts)
    area = sum(pts[i, 0] * pts[(i + 1) % n, 1] - pts[(i + 1) % n, 0] * pts[i, 1] for i in range(n))
    sign = 1.0 if area > 0 else -1.0
    out = np.zeros_like(pts)
    for i in range(n):
        e1, e2 = unit(pts[i] - pts[i - 1]), unit(pts[(i + 1) % n] - pts[i])
        n1, n2 = sign * np.array([-e1[1], e1[0]]), sign * np.array([-e2[1], e2[0]])
        bis = unit(n1 + n2)
        out[i] = pts[i] + bis * distance / max(0.4, float(np.dot(bis, n1)))
    return out, sign


def bevelled_plate(f: Frame, material: str, edge_material: str, outline: Sequence[tuple[float, float]], frame_axes: tuple[Point, Point, Point],
                   origin: Point, thickness: float, bevel: float) -> None:
    """A plate whose faces slope to a sharp edge along ``outline``: the edge is at the middle of the thickness and the full thickness is ``bevel`` in.

    The slope is drawn in ``edge_material`` and the flat of the plate in ``material``; ``frame_axes`` are as for :func:`plate`.
    """
    pts = np.asarray(outline, dtype='f8')
    inner, sign = _inset(pts, bevel)
    ex, ey, ez = (np.asarray(a, dtype='f8') for a in frame_axes)
    o = np.asarray(origin, dtype='f8')
    half = ez * thickness / 2.0
    n = len(pts)

    def at(p: np.ndarray, lift: np.ndarray | float = 0.0) -> np.ndarray:
        return o + ex * p[0] + ey * p[1] + lift

    for s in (-1, 1):
        for i, j, k in _ear_clip(inner):
            face(f, material, [at(inner[m], s * half) for m in (i, j, k)], ez * s)
        for i in range(n):
            j = (i + 1) % n
            outward = sign * (ex * (pts[j, 1] - pts[i, 1]) - ey * (pts[j, 0] - pts[i, 0]))
            face(f, edge_material, [at(pts[i]), at(pts[j]), at(inner[j], s * half), at(inner[i], s * half)], unit(outward) * bevel + ez * s * thickness)


def blade_grid(spine: Callable[[float], Point], widths: Callable[[float], float], thickness: Callable[[float], float], rows: int, *,
               across: Point | Callable[[float], Point] = (0.0, 0.0, 1.0), flat: Point | Callable[[float], Point] = (0.0, 1.0, 0.0)) -> np.ndarray:
    """A blade's skin: ``rows`` sections along the curve ``spine(s)``, ``s`` from 0 at the shoulder to 1 at the point.

    ``widths(s)`` is the half-width of the section along ``flat`` (edge to edge, in the plane of the blade's curve) and ``thickness(s)`` its half-thickness along
    ``across``; either direction may be a function of ``s``. Each section has six points: the two edges, and a shoulder and a ridge on each face, so a flat blade
    has a fuller.
    """
    grid = np.zeros((rows, 6, 3))
    shape = [(-1.0, 0.0), (-0.45, 1.0), (0.45, 1.0), (1.0, 0.0), (0.45, -1.0), (-0.45, -1.0)]
    for i in range(rows):
        s = i / (rows - 1)
        c = np.asarray(spine(s), dtype='f8')
        flat_v = unit(flat(s) if callable(flat) else flat)
        across_v = unit(across(s) if callable(across) else across)
        w, t = widths(s), thickness(s)
        for k, (a, b) in enumerate(shape):
            grid[i, k] = c + flat_v * w * a + across_v * t * b
    return grid
