"""Roofs grown from a footprint: every sloped face is the part of the plan that one edge's plane rules.

A roof over a convex outline is the lower envelope of one plane per edge, each rising inward from its edge at its
own slope and starting at its own height. The part of the plan where an edge's plane is lowest is that edge's face,
and it is found by clipping the outline with one half-plane for each other edge, so any convex outline gets a
roof: the rectangle a gable, a hip, a half-hip or a gambrel, and a trapezoid or a chamfered corner the same.
An edge that is given no plane is a gable end: the roof meets it at a wall that :func:`gable_profile` describes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.vecmath import cross

__all__ = ['EdgePlane', 'Roof', 'gable_profile', 'build_roof', 'rectangle_roof']

Point = tuple[float, float]


@dataclass(frozen=True)
class EdgePlane:
    """The plane of one outline edge: it rises ``slope`` metres per metre inward, starting ``lift`` metres above the base."""

    slope: float
    lift: float = 0.0


@dataclass(frozen=True)
class Roof:
    """What :func:`build_roof` made: the highest point and the sloped faces as (edge, 3D polygon) pairs."""

    ridge: float
    faces: tuple[tuple[int, np.ndarray], ...]


def _clip(poly: np.ndarray, a: np.ndarray, b: float) -> np.ndarray:
    """``poly`` cut to the half-plane ``a . p <= b`` (Sutherland-Hodgman on one line)."""
    out: list[np.ndarray] = []
    n = len(poly)
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        fp, fq = float(np.dot(a, p) - b), float(np.dot(a, q) - b)
        if fp <= 1e-9:
            out.append(p)
        if (fp < -1e-9 and fq > 1e-9) or (fp > 1e-9 and fq < -1e-9):
            out.append(p + (q - p) * (fp / (fp - fq)))
    return np.array(out) if len(out) >= 3 else np.zeros((0, 2))


def _normals(poly: np.ndarray) -> np.ndarray:
    """The inward unit normal of each edge."""
    edges = np.roll(poly, -1, axis=0) - poly
    area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
    unit = edges / np.maximum(np.linalg.norm(edges, axis=1, keepdims=True), 1e-12)
    n = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
    return n if area > 0 else -n


def _heights(points: np.ndarray, poly: np.ndarray, planes: list[EdgePlane | None],
             knee: tuple[float, float] | None) -> np.ndarray:
    """The roof's height above the base at each of ``points`` (n, 2): the lowest of the edges' planes there."""
    normals = _normals(poly)
    best = np.full(len(points), np.inf)
    for i, plane in enumerate(planes):
        if plane is None:
            continue
        d = (points - poly[i]) @ normals[i]
        if knee is None:
            z = plane.lift + plane.slope * d
        else:
            d0, upper = knee
            z = plane.lift + plane.slope * np.minimum(d, d0) + upper * np.maximum(d - d0, 0.0)
        best = np.minimum(best, z)
    return best


def gable_profile(poly: np.ndarray, planes: list[EdgePlane | None], edge: int, *, knee: tuple[float, float] | None = None,
                  inset: float = 0.0, samples: int = 33) -> tuple[np.ndarray, np.ndarray]:
    """The roof's height along an edge: (points (n, 2) along it, heights (n,)), the edge moved ``inset`` metres inward.

    A gable wall is built under this line; where the edge has a plane with a ``lift`` the line stops at that height.
    """
    normals = _normals(poly)
    a = poly[edge] + normals[edge] * inset
    b = poly[(edge + 1) % len(poly)] + normals[edge] * inset
    t = np.linspace(0.0, 1.0, samples)
    points = a[None, :] + (b - a)[None, :] * t[:, None]
    heights = _heights(points, poly, [p if k != edge else None for k, p in enumerate(planes)], knee)
    own = planes[edge]
    if own is not None:
        heights = np.minimum(heights, own.lift)
    return points, heights


def build_roof(frame: Frame, poly: np.ndarray, planes: list[EdgePlane | None], base_y: float, *, tile: str, edge_material: str,
               thick: float = 0.11, knee: tuple[float, float] | None = None, cell: float = 0.5) -> Roof:
    """Mesh the roof over ``poly`` (n, 2) of (x, z) points, its eaves at ``base_y``, one face per edge with a plane.

    ``knee`` is ``(distance, upper_slope)``: the planes change to that slope that many metres in from the edge, which makes
    a gambrel or a mansard of equal edge slopes. Each face is a sheet of ``tile``, with a soffit of ``edge_material`` under it
    and a fascia along its outline edge.
    """
    poly = np.asarray(poly, dtype='f8')
    normals = _normals(poly)
    n = len(poly)
    faces: list[tuple[int, np.ndarray]] = []
    ridge = 0.0
    for i, plane in enumerate(planes):
        if plane is None:
            continue
        region = poly
        for j, other in enumerate(planes):
            if j == i or other is None or len(region) < 3:
                continue
            a = plane.slope * normals[i] - other.slope * normals[j]
            b = (other.lift - plane.lift) + plane.slope * float(normals[i] @ poly[i]) - other.slope * float(normals[j] @ poly[j])
            region = _clip(region, a, b) if float(np.linalg.norm(a)) > 1e-12 else (region if b >= 0 else np.zeros((0, 2)))
        if len(region) < 3:
            continue
        pieces = [region]
        if knee is not None:
            d0 = knee[0]
            d = (region - poly[i]) @ normals[i]
            low = _clip(region, -normals[i], -(float(normals[i] @ poly[i]) + d0)) if float(np.max(d)) > d0 else region
            high = _clip(region, normals[i], float(normals[i] @ poly[i]) + d0) if float(np.max(d)) > d0 else np.zeros((0, 2))
            pieces = [p for p in (low, high) if len(p) >= 3]
        for piece in pieces:
            z = base_y + _heights(piece, poly, [p if k == i else None for k, p in enumerate(planes)], knee)
            pts = np.column_stack([piece[:, 0], z, piece[:, 1]])
            area_y = float(cross(pts[1] - pts[0], pts[2] - pts[1])[1])
            if abs(area_y) < 1e-9:
                continue
            if area_y < 0:
                pts = pts[::-1]
            ridge = max(ridge, float(np.max(z)) - base_y)
            faces.append((i, pts))
            along = poly[(i + 1) % n] - poly[i]
            u = np.array([along[0], 0.0, along[1]]) / max(float(np.linalg.norm(along)), 1e-9)
            up = np.array([normals[i][0], plane.slope, normals[i][1]])
            up /= float(np.linalg.norm(up))
            frame.polygon(tile, [tuple(p) for p in pts], u_axis=u, v_up=up)
            frame.polygon(edge_material, [tuple(p - np.array([0.0, thick, 0.0])) for p in pts[::-1]], u_axis=u)
    # a fascia along each edge where its face reaches the edge: the sheet's thickness at its lower edge. An edge whose plane starts above
    # the eaves (the end of a half-hip) has its face over only the part of the edge where that plane is the lowest
    for i, plane in enumerate(planes):
        if plane is None:
            continue
        reach = _reach(poly, i, [pts for edge, pts in faces if edge == i])
        if reach is None:
            continue
        (ax, az), (bx, bz) = _along(poly, i, reach[0]), _along(poly, i, reach[1])
        a3 = np.array([ax, base_y + plane.lift, az])
        b3 = np.array([bx, base_y + plane.lift, bz])
        drop = np.array([0.0, thick, 0.0])
        frame.quad(edge_material, tuple(b3 - drop), tuple(a3 - drop), tuple(a3), tuple(b3), cell=cell)
    return Roof(ridge, tuple(faces))


def _along(poly: np.ndarray, edge: int, t: float) -> np.ndarray:
    """The point a fraction ``t`` of the way along outline edge ``edge``."""
    a, b = poly[edge], poly[(edge + 1) % len(poly)]
    return a + (b - a) * t


def _reach(poly: np.ndarray, edge: int, faces: list[np.ndarray]) -> tuple[float, float] | None:
    """The stretch of outline edge ``edge``, as fractions of its length, that its ``faces`` touch, or None where they do not reach it."""
    a, b = poly[edge], poly[(edge + 1) % len(poly)]
    along = b - a
    length = float(np.linalg.norm(along))
    if length < 1e-9:
        return None
    unit = along / length
    normal = np.array([-unit[1], unit[0]])
    touching: list[float] = []
    for pts in faces:
        flat = pts[:, [0, 2]]
        on = flat[np.abs((flat - a) @ normal) < 1e-6]
        touching.extend(float((p - a) @ unit) / length for p in on)
    if len(touching) < 2:
        return None
    low, high = max(min(touching), 0.0), min(max(touching), 1.0)
    return (low, high) if high - low > 1e-6 else None


def roof_rise(kind: str, span: float, over: float, pitch: float) -> float:
    """How far the ridge of a roof of ``kind`` over ``span`` metres of wall stands above the tops of the walls, with eaves ``over`` metres out.

    A gable or half-hip rises to ``tan(pitch)`` over half the span; a gambrel steepens its lower part, to the knee. The eaves reach
    ``over`` past the walls and ``over * tan(pitch)`` below their tops.
    """
    if kind == 'gambrel':
        half = span / 2.0 + over
        lower, upper = math.tan(math.radians(min(pitch + 20.0, 78.0))), math.tan(math.radians(max(pitch - 22.0, 12.0)))
        return half * (GAMBREL_KNEE * lower + (1.0 - GAMBREL_KNEE) * upper) - over * math.tan(math.radians(pitch))
    return span / 2.0 * math.tan(math.radians(pitch))


#: How far across a gambrel's half span its steep lower slope runs, before it breaks to the shallow upper one.
GAMBREL_KNEE = 0.42


def rectangle_roof(frame: Frame, *, x0: float, x1: float, z_back: float, z_front: float, y_plate: float, over: float,
                   gable_over: float, pitch: float, kind: str, tile: str, edge_material: str, thick: float = 0.11,
                   wall_material: str | None = None) -> Roof:
    """A roof over a rectangle with its ridge along x: ``kind`` is ``half_hip`` or ``gambrel``.

    The eaves run along the front and back (``over`` metres past the walls) and the ends are gables (``gable_over`` past).
    A half-hip's ends rise from a wall to a little hip; a gambrel breaks to a shallower slope part way up. The gable walls
    are meshed in ``wall_material`` when it is given. Heights are measured from ``y_plate``, the top of the walls.
    """
    tanp = math.tan(math.radians(pitch))
    poly = np.array([[x0 - gable_over, z_back - over], [x1 + gable_over, z_back - over], [x1 + gable_over, z_front + over],
                     [x0 - gable_over, z_front + over]])
    base = y_plate - over * tanp
    half = (z_front - z_back) / 2 + over
    knee: tuple[float, float] | None = None
    if kind == 'gambrel':
        lower, upper = math.tan(math.radians(min(pitch + 20.0, 78.0))), math.tan(math.radians(max(pitch - 22.0, 12.0)))
        knee = (half * GAMBREL_KNEE, upper)
        planes: list[EdgePlane | None] = [EdgePlane(lower), None, EdgePlane(lower), None]
    else:
        peak = half * tanp
        planes = [EdgePlane(tanp), EdgePlane(11.0, lift=peak * 0.58), EdgePlane(tanp), EdgePlane(11.0, lift=peak * 0.58)]
    roof = build_roof(frame, poly, planes, base, tile=tile, edge_material=edge_material, thick=thick, knee=knee)
    if wall_material is not None:
        for edge in (1, 3):
            pts, heights = gable_profile(poly, planes, edge, knee=knee, inset=gable_over)
            if float(np.max(heights)) <= 0.0:
                continue
            ring = [(p[0], y_plate, p[1]) for p in pts[[0, -1]]] + [(p[0], base + h, p[1]) for p, h in zip(pts[::-1], heights[::-1])]
            ring = [(x, max(y, y_plate), z) for x, y, z in ring]
            side = 1.0 if edge == 1 else -1.0
            # the ring's winding is the sum over all its edges: its first three points can lie on one line
            around = np.array(ring)
            normal = cross(around - around.mean(axis=0), np.roll(around, -1, axis=0) - around.mean(axis=0)).sum(axis=0)
            if float(normal[0]) * side < 0:
                ring = ring[::-1]
            frame.polygon(wall_material, ring, u_axis=np.array([0.0, 0.0, 1.0]))
    return roof
