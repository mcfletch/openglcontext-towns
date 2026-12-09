"""The registry of furnishings and the solid shapes they are drawn with.

A furnishing is a function that draws a model at the origin of a :class:`~opengl_towns.frame.Frame`: the origin on the floor and
centred on the footprint, the front toward +z, y up, metres. It reads ``frame.detail`` (0 everything, 1 medium, 2 massing) and
draws less as the number rises. The shapes here are what the models are made of: chamfered boxes and bars, extruded sections
(planks, rails), surfaces of revolution (turned legs, pots, barrels), grids of quads for cloth, chains, nails and pegs.

Every solid face is a quad or a polygon wound to face outward, whatever order its corners were given in, so a shape can be built
from points without working out its handedness.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.vecmath import cross

__all__ = ['FURNISHINGS', 'Furnishing', 'furnishing', 'Vec', 'box', 'bar', 'obox', 'extrude', 'plank', 'revolve', 'sheet', 'chain',
           'nail', 'massing', 'band', 'relief_panel', 'sides', 'unit', 'wedge', 'turned_leg', 'disc']

Vec = tuple[float, float, float]

EYE = np.eye(3)


@dataclass(frozen=True)
class Furnishing:
    """A furnishing: its name, the function that draws it, its size (width, height, depth in metres) and what is worth knowing of it."""

    name: str
    build: Callable[[Frame], None]
    size: tuple[float, float, float]
    notes: str


#: Every furnishing by name.
FURNISHINGS: dict[str, Furnishing] = {}


def furnishing(name: str, size: tuple[float, float, float], notes: str = '') -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the furnishing ``name`` of the given size."""

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        if name in FURNISHINGS:
            raise ValueError('furnishing %r is registered twice' % name)
        FURNISHINGS[name] = Furnishing(name, build, size, notes)
        return build

    return register


def unit(v: Sequence[float] | np.ndarray) -> np.ndarray:
    """``v`` scaled to length 1."""
    a = np.asarray(v, dtype='f8')
    length = float(np.linalg.norm(a))
    return a / length if length > 1e-12 else a


def sides(frame: Frame, count: int, *, floor: int = 5) -> int:
    """How many sides a round part gets: ``count`` at detail 0, half of it at detail 1."""
    return count if frame.detail == 0 else max(floor, count // 2)


def _face(f: Frame, material: str, points: Sequence[np.ndarray], want: np.ndarray, **keywords: object) -> None:
    """A quad (four points) or a polygon, reversed if its normal does not point along ``want``."""
    p = [np.asarray(x, dtype='f8') for x in points]
    normal = cross(p[1] - p[0], p[2] - p[0])
    if float(np.dot(normal, want)) < 0.0:
        p = [p[0], *p[:0:-1]]
    if len(p) == 4:
        f.quad(material, tuple(p[0]), tuple(p[1]), tuple(p[2]), tuple(p[3]), **keywords)
    else:
        f.polygon(material, [tuple(x) for x in p], **keywords)


def _grain_axes(normal: np.ndarray, grain: np.ndarray, fallback: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The texture's u and v directions on a face with ``normal``: v follows ``grain`` projected onto the face."""
    v = grain - normal * float(np.dot(grain, normal))
    if float(np.linalg.norm(v)) < 0.3:
        v = fallback - normal * float(np.dot(fallback, normal))
    v = unit(v)
    return unit(cross(v, normal)), v


def obox(f: Frame, material: str, centre: Sequence[float], axes: np.ndarray, half: Sequence[float], *, bevel: float = 0.0,
         grain: int = 0, faces: str = 'xXyYzZ') -> None:
    """A box of half-sizes ``half`` along the rows of ``axes`` (unit, right-handed) about ``centre``, its edges chamfered by ``bevel``.

    The chamfer is left out at detail 1 and above. ``grain`` is the axis the wood runs along.
    """
    c = np.asarray(centre, dtype='f8')
    ax = np.asarray(axes, dtype='f8')
    h = np.asarray(half, dtype='f8')
    if bevel <= 0.0 or f.detail > 0:
        f.box(material, c - ax.T @ h, ax, tuple(2 * h), long_axis=grain, faces=faces)
        return
    b = min(bevel, float(h.min()) * 0.95)

    def vertex(s: tuple[int, int, int], k: int) -> np.ndarray:
        p = c.copy()
        for i in range(3):
            p = p + ax[i] * s[i] * (h[i] if i == k else h[i] - b)
        return p

    def emit(points: list[np.ndarray]) -> None:
        centroid = sum(points) / len(points)
        want = centroid - c
        n = unit(cross(points[1] - points[0], points[2] - points[0]))
        u, v = _grain_axes(n, ax[grain], ax[(grain + 1) % 3])
        _face(f, material, points, want, u_axis=u, v_up=v)

    names = 'xyz'
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        for sk in (-1, 1):
            if (names[k].upper() if sk > 0 else names[k]) not in faces:
                continue
            pts = []
            for si, sj in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s = [0, 0, 0]
                s[k], s[i], s[j] = sk, si, sj
                pts.append(vertex((s[0], s[1], s[2]), k))
            emit(pts)
    for k in range(3):
        for j in range(k + 1, 3):
            m = 3 - k - j
            for sk in (-1, 1):
                for sj in (-1, 1):
                    quad = []
                    for sm, face in ((-1, k), (1, k), (1, j), (-1, j)):
                        s = [0, 0, 0]
                        s[k], s[j], s[m] = sk, sj, sm
                        quad.append(vertex((s[0], s[1], s[2]), face))
                    emit(quad)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                emit([vertex((sx, sy, sz), 0), vertex((sx, sy, sz), 1), vertex((sx, sy, sz), 2)])


def box(f: Frame, material: str, lo: Sequence[float], hi: Sequence[float], *, bevel: float = 0.0, grain: int = 1,
        faces: str = 'xXyYzZ') -> None:
    """An axis-aligned box from ``lo`` to ``hi``, chamfered by ``bevel`` at detail 0; ``grain`` is the axis the wood runs along (0 x, 1 y, 2 z)."""
    lo_a, hi_a = np.asarray(lo, dtype='f8'), np.asarray(hi, dtype='f8')
    if bevel <= 0.0 or f.detail > 0:
        f.box(material, lo_a, EYE, tuple(hi_a - lo_a), long_axis=grain, faces=faces)
        return
    obox(f, material, (lo_a + hi_a) / 2, EYE, (hi_a - lo_a) / 2, bevel=bevel, grain=grain, faces=faces)


def bar(f: Frame, material: str, a: Sequence[float], b: Sequence[float], width: float, depth: float, *, bevel: float = 0.0,
        up: Sequence[float] = (0.0, 1.0, 0.0), faces: str = 'xXyYzZ') -> None:
    """A square-ended bar from ``a`` to ``b``, ``depth`` along ``up`` (made perpendicular to the bar) and ``width`` across it."""
    pa, pb = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    e0 = unit(pb - pa)
    ref = np.asarray(up, dtype='f8')
    if abs(float(np.dot(ref, e0))) > 0.98:
        ref = np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = unit(ref - e0 * float(np.dot(ref, e0)))
    e2 = cross(e0, e1)
    obox(f, material, (pa + pb) / 2, np.stack([e0, e1, e2]), (float(np.linalg.norm(pb - pa)) / 2, depth / 2, width / 2), bevel=bevel,
         grain=0, faces=faces)


def extrude(f: Frame, materials: str | Sequence[str], section: Sequence[tuple[float, float]], origin: Sequence[float],
            e1: Sequence[float], e2: Sequence[float], run: Sequence[float], *, caps: tuple[bool, bool] = (True, True),
            grain: Sequence[float] | None = None) -> None:
    """A section drawn in the plane of ``e1`` and ``e2`` at ``origin``, swept along ``run``; the grain follows ``run``.

    ``section`` is a loop of (s, t) points; a cap is a fan from its first point, so a concave section must be star-shaped about it.
    ``materials`` is one name, or one for each edge of the loop (the edge from point i to point i + 1). ``grain`` is the direction of
    the wood where it is not along ``run``.
    """
    o = np.asarray(origin, dtype='f8')
    a, b = unit(e1), unit(e2)
    r = np.asarray(run, dtype='f8')
    points = [o + s * a + t * b for s, t in section]
    count = len(points)
    mids = [materials] * count if isinstance(materials, str) else list(materials)
    centre = sum(points) / count + r / 2
    wood = unit(r) if grain is None else unit(grain)
    for i in range(count):
        j = (i + 1) % count
        quad = [points[i], points[j], points[j] + r, points[i] + r]
        want = sum(quad) / 4 - centre
        n = unit(cross(quad[1] - quad[0], quad[3] - quad[0]))
        u, v = _grain_axes(n, wood, a)
        _face(f, mids[i], quad, want, u_axis=u, v_up=v)
    for end, (shift, flip) in zip(caps, ((0.0, -1.0), (1.0, 1.0)), strict=True):
        if not end:
            continue
        ring = [p + r * shift for p in points]
        _face(f, mids[0], ring, unit(r) * flip, u_axis=a, v_up=b)


def plank(f: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, *, cup: float = 0.004,
          chamfer: float = 0.012, worn: Sequence[tuple[float, float]] = (), worn_front: bool = True, worn_back: bool = False,
          worn_material: str = 'oak_mid', notches: Sequence[tuple[float, float, float]] = (), patch: tuple[float, float, str] | None = None) -> None:
    """A plank along x with a dished top and chamfered top edges, drawn from ``y0`` to ``y1`` (before the dish) and ``z0`` to ``z1``.

    ``worn`` lists x ranges where the top edges are worn pale; ``worn_front`` and ``worn_back`` say which edges. ``notches`` are
    ``(x, width, depth)`` bites out of the front edge, and ``patch`` ``(x0, x1, material)`` a replaced length in another wood.
    At detail 1 and above the plank is a plain box.
    """
    if f.detail > 0:
        box(f, material, (x0, y0, z0), (x1, y1, z1), grain=0)
        return
    cuts = sorted({x0, x1, *[x for w in worn for x in w], *[v for n in notches for v in (n[0], n[0] + n[1])],
                   *([patch[0], patch[1]] if patch else [])})
    cuts = [x for x in cuts if x0 <= x <= x1]
    segments = []
    for left, right in zip(cuts, cuts[1:], strict=False):
        mid = (left + right) / 2
        notch = max([d for x, w, d in notches if x <= mid <= x + w], default=0.0)
        wood = patch[2] if patch and patch[0] <= mid <= patch[1] else material
        segments.append((left, right, z1 - notch, wood, any(a <= mid <= b for a, b in worn)))
    e, bb = chamfer, 0.004
    for index, (left, right, front, wood, is_worn) in enumerate(segments):
        zc = (z0 + front) / 2
        edge_front = worn_material if is_worn and worn_front else wood
        edge_back = worn_material if is_worn and worn_back else wood
        section = [(zc, y0), (front - bb, y0), (front, y0 + bb), (front, y1 - e + cup), (front - e, y1 + cup),
                   (zc + (front - e - zc) * 0.55, y1 + cup * 0.2), (zc, y1), (zc - (zc - z0 - e) * 0.55, y1 + cup * 0.2),
                   (z0 + e, y1 + cup), (z0, y1 - e + cup), (z0, y0 + bb), (z0 + bb, y0)]
        mats = [wood, wood, wood, edge_front, edge_front, wood, wood, edge_back, edge_back, wood, wood, wood]
        before = segments[index - 1][2] if index else None
        after = segments[index + 1][2] if index + 1 < len(segments) else None
        extrude(f, mats, section, (left, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (right - left, 0, 0),
                caps=(before != front, after != front))


def revolve(f: Frame, material: str, origin: Sequence[float], profile: Sequence[tuple[float, float]], count: int = 12, *,
            axis: Sequence[float] = (0.0, 1.0, 0.0), phase: float = 0.0, materials: Sequence[str] | None = None) -> None:
    """A surface of revolution about ``axis`` through ``origin``, with ``count`` sides.

    ``profile`` is a list of (radius, distance along the axis) points. The outside is on the right of the direction of travel: go
    up the outside of a pot, in across the rim, down the inside. ``materials`` gives one material for each profile segment.
    """
    o = np.asarray(origin, dtype='f8')
    a = unit(axis)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = unit(ref - a * float(np.dot(ref, a)))
    w = cross(a, u)
    angles = [phase + 2 * math.pi * k / count for k in range(count)]
    dirs = [u * math.cos(t) + w * math.sin(t) for t in angles]

    def ring(r: float, y: float) -> list[np.ndarray]:
        return [o + a * y + d * r for d in dirs]

    for index, ((r0, y0), (r1, y1)) in enumerate(zip(profile, profile[1:], strict=False)):
        if abs(r0) < 1e-9 and abs(r1) < 1e-9:
            continue
        low, high = ring(r0, y0), ring(r1, y1)
        mat = material if materials is None else materials[index]
        for k in range(count):
            j = (k + 1) % count
            mid = unit(dirs[k] + dirs[j])
            want = mid * (y1 - y0) - a * (r1 - r0)
            if abs(r0) < 1e-9:
                _face(f, mat, [low[0], high[j], high[k]], want)
            elif abs(r1) < 1e-9:
                _face(f, mat, [low[j], low[k], high[0]], want)
            else:
                _face(f, mat, [low[j], low[k], high[k], high[j]], want)


def disc(f: Frame, material: str, centre: Sequence[float], radius: float, count: int = 12, *, up: bool = True) -> None:
    """A flat disc facing up (or down)."""
    c = np.asarray(centre, dtype='f8')
    ring = [c + np.array([math.cos(2 * math.pi * k / count), 0.0, math.sin(2 * math.pi * k / count)]) * radius for k in range(count)]
    _face(f, material, ring, np.array([0.0, 1.0 if up else -1.0, 0.0]), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, 1.0))


def turned_leg(f: Frame, material: str, x: float, z: float, y0: float, y1: float, radius: float, *, count: int = 10, base: float = 1.0) -> None:
    """A lathe-turned leg from ``y0`` to ``y1``: a square block at the top, a vase swelling, a ring and a tapering foot."""
    h = y1 - y0
    r = radius
    profile = [(r * 0.8 * base, 0.0), (r * 0.85, h * 0.05), (r * 0.7, h * 0.12), (r * 0.62, h * 0.28), (r, h * 0.42), (r * 1.05, h * 0.5),
               (r * 0.72, h * 0.62), (r * 0.78, h * 0.68), (r * 0.7, h * 0.74), (r * 0.9, h * 0.8), (r, h * 0.97), (r * 0.0, h)]
    if f.detail > 0:
        profile = [(r * 0.8, 0.0), (r * 0.62, h * 0.28), (r, h * 0.45), (r * 0.72, h * 0.62), (r, h * 0.95), (0.0, h)]
    revolve(f, material, (x, y0, z), profile, count)


def wedge(f: Frame, material: str, p: Sequence[float], size: float = 0.05) -> None:
    """A small pale wedge (a pyramid on a block) driven through a slot, standing up from ``p``."""
    x, y, z = p
    box(f, material, (x - size * 0.2, y, z - size * 0.4), (x + size * 0.2, y + size * 0.6, z + size * 0.4), bevel=0.003, grain=1)
    if f.detail == 0:
        _face(f, material, [np.array([x - size * 0.2, y + size * 0.6, z - size * 0.4]), np.array([x + size * 0.2, y + size * 0.6, z - size * 0.4]),
                            np.array([x + size * 0.15, y + size, z])], np.array([0.0, 1.0, -0.5]))


def sheet(f: Frame, material: str, grid: np.ndarray, uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> None:
    """A surface of quads over ``grid`` (columns, rows, 3), columns left to right and rows bottom to top, with a picture over the whole.

    ``uv`` is (u at the left, v at the top, u at the right, v at the bottom) of the picture.
    """
    nu, nv = grid.shape[0] - 1, grid.shape[1] - 1
    u0, v0, u1, v1 = uv
    for i in range(nu):
        for j in range(nv):
            ua, ub = u0 + (u1 - u0) * i / nu, u0 + (u1 - u0) * (i + 1) / nu
            va, vb = v1 + (v0 - v1) * j / nv, v1 + (v0 - v1) * (j + 1) / nv
            f.quad(material, tuple(grid[i, j]), tuple(grid[i + 1, j]), tuple(grid[i + 1, j + 1]), tuple(grid[i, j + 1]),
                   uv=[(ua, va), (ub, va), (ub, vb), (ua, vb)])


def chain(f: Frame, a: Sequence[float], b: Sequence[float], *, link: float = 0.04, material: str = 'iron') -> None:
    """A chain of iron links hanging between ``a`` and ``b``; at detail 1 a single rod, at detail 2 nothing."""
    pa, pb = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    length = float(np.linalg.norm(pb - pa))
    if f.detail >= 2 or length < 1e-3:
        return
    if f.detail == 1:
        bar(f, material, pa, pb, 0.012, 0.012)
        return
    count = max(1, int(length / (link * 0.78)))
    step = (pb - pa) / count
    along = unit(step)
    for k in range(count):
        c = pa + step * (k + 0.5)
        turn = (k % 2) * (math.pi / 2)
        ref = np.array([math.cos(turn), 0.0, math.sin(turn)])
        e1 = unit(ref - along * float(np.dot(ref, along)))
        if float(np.linalg.norm(e1)) < 0.5:
            e1 = np.array([1.0, 0.0, 0.0])
        e2 = cross(along, e1)
        obox(f, material, c, np.stack([along, e1, e2]), (link / 2, 0.011, 0.0035))


def nail(f: Frame, p: Sequence[float], *, size: float = 0.014, material: str = 'iron') -> None:
    """The head of an iron nail, a small square box centred on ``p``; left out at detail 1 and above."""
    if f.detail > 0:
        return
    x, y, z = p
    f.box(material, np.array([x - size / 2, y - size / 2, z - size / 2]), EYE, (size, size, size * 0.6))


def massing(f: Frame, *parts: tuple[str, Sequence[float], Sequence[float]]) -> None:
    """The coarsest level: each ``(material, lo, hi)`` is one box, its underside left out where it rests on the floor."""
    for material, lo, hi in parts:
        faces = 'xXYzZ' if lo[1] < 0.02 else 'xXyYzZ'
        f.box(material, np.asarray(lo, dtype='f8'), EYE, tuple(np.asarray(hi, dtype='f8') - np.asarray(lo, dtype='f8')), faces=faces)


def band(f: Frame, x0: float, x1: float, y0: float, y1: float, z: float, *, material: str = 'relief_band', tile: float = 4.0) -> None:
    """A strip of runic relief on a face looking along +z at depth ``z``: one picture of the strip spans ``tile`` times its height."""
    if f.detail > 0:
        return
    repeat = max(1.0, round((x1 - x0) / ((y1 - y0) * tile)))
    f.quad(material, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), uv=[(0.0, 1.0), (repeat, 1.0), (repeat, 0.0), (0.0, 0.0)])


def relief_panel(f: Frame, name: str, cx: float, cy: float, z: float, width: float, *, frame_material: str = 'oak_dark',
                 moulding: float = 0.03, depth: float = 0.02) -> None:
    """A carved picture, 2 wide by 3 high, sunk in a moulded frame; the picture faces +z at depth ``z``.

    ``name`` is the relief material (``relief_dragon``). The frame is four chamfered bars, and the panel sits ``depth`` behind its face.
    At detail 1 and above only the panel is drawn.
    """
    height = width * 1.5
    x0, x1, y0, y1 = cx - width / 2, cx + width / 2, cy - height / 2, cy + height / 2
    f.quad(name, (x0, y0, z - depth), (x1, y0, z - depth), (x1, y1, z - depth), (x0, y1, z - depth),
           uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    if f.detail > 0:
        return
    m, d = moulding, depth + 0.012
    box(f, frame_material, (x0 - m, y0 - m, z - depth - 0.005), (x1 + m, y0, z - depth - 0.005 + d), bevel=0.006, grain=0)
    box(f, frame_material, (x0 - m, y1, z - depth - 0.005), (x1 + m, y1 + m, z - depth - 0.005 + d), bevel=0.006, grain=0)
    box(f, frame_material, (x0 - m, y0, z - depth - 0.005), (x0, y1, z - depth - 0.005 + d), bevel=0.006, grain=1)
    box(f, frame_material, (x1, y0, z - depth - 0.005), (x1 + m, y1, z - depth - 0.005 + d), bevel=0.006, grain=1)
