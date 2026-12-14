"""The apse's wall as facets: where a ray from the centre of the semicircle meets each flat face, and the windows cut to each face.

The apse is a half circle of ``apse_facets`` flat faces. A window is described by angles (``theta``, measured from the south end of the half circle to the
north) and heights, so it is the same angular opening on every skin of the wall: an inner and an outer skin of different radii are joined by a lining along
radial lines. :func:`clip_outline` cuts a window's outline to the angles of one facet, and :func:`ray_to_chord` finds where each of its points falls on
that facet.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import Outline
from openglcontext_towns.parts import WallFrame

__all__ = ['facet_length', 'facet_holes', 'facet_angles', 'ray_to_chord', 'clip_outline', 'facet_frame', 'polar_point', 'angle_of_s', 'split_edge']


def facet_angles(plan: CathedralPlan) -> list[tuple[float, float]]:
    """The angular range ``(start, end)`` of each facet from the south end of the half circle (0) to the north (pi)."""
    step = math.pi / plan.apse_facets
    return [(k * step, (k + 1) * step) for k in range(plan.apse_facets)]


def polar_point(plan: CathedralPlan, radius: float, theta: float, y: float) -> np.ndarray:
    """The point at ``radius`` and angle ``theta`` of the semicircle at height ``y``: ``theta`` 0 is toward +x and pi / 2 toward the east, -z."""
    cx, cz = plan.apse_centre
    return np.array([cx + radius * math.cos(theta), y, cz - radius * math.sin(theta)])


def ray_to_chord(theta: float, facet: tuple[float, float], radius: float) -> tuple[float, float]:
    """Where the ray from the apse's centre at ``theta`` meets the chord of ``facet`` of a wall with vertices at ``radius``.

    Returns the distance along the chord from its start and the distance from the centre along the ray.
    """
    a, b = facet
    mid = (a + b) / 2.0
    half = (b - a) / 2.0
    apothem = radius * math.cos(half)
    along = apothem * math.tan(theta - mid)
    reach = apothem / math.cos(theta - mid)
    return (radius * math.sin(half) + along, reach)


def angle_of_s(s: float, facet: tuple[float, float], radius: float) -> float:
    """The angle ``theta`` of the point at distance ``s`` along the chord of ``facet``; the inverse of the first value of :func:`ray_to_chord`."""
    a, b = facet
    mid = (a + b) / 2.0
    half = (b - a) / 2.0
    apothem = radius * math.cos(half)
    return mid + math.atan((s - radius * math.sin(half)) / apothem)


def clip_outline(outline: Outline, theta0: float, theta1: float) -> list[tuple[float, float]]:
    """``outline`` (points ``(theta, t)``) cut to ``theta0 <= theta <= theta1``; empty if none of it lies there."""
    def cut(points: list[tuple[float, float]], bound: float, keep_above: bool) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for k, p in enumerate(points):
            q = points[(k + 1) % len(points)]
            p_in = p[0] >= bound if keep_above else p[0] <= bound
            q_in = q[0] >= bound if keep_above else q[0] <= bound
            if p_in:
                out.append(p)
            if p_in != q_in and abs(q[0] - p[0]) > 1e-12:
                u = (bound - p[0]) / (q[0] - p[0])
                out.append((bound, p[1] + u * (q[1] - p[1])))
        return out

    points = cut(list(outline), theta0, True)
    if not points:
        return []
    points = cut(points, theta1, False)
    if len(points) < 3:
        return []
    return points


def facet_frame(plan: CathedralPlan, index: int, radius: float, *, inward: bool = False) -> WallFrame:
    """The face ``index`` of the wall whose vertices lie at ``radius``, seen from outside (``s`` runs from the south end), or from inside with ``inward``."""
    a, b = facet_angles(plan)[index]
    start, end = polar_point(plan, radius, a, 0.0), polar_point(plan, radius, b, 0.0)
    if inward:
        return WallFrame(tuple(end), tuple((start - end) / np.linalg.norm(start - end)))
    return WallFrame(tuple(start), tuple((end - start) / np.linalg.norm(end - start)))


def split_edge(p: tuple[float, float], q: tuple[float, float], angles: Sequence[float]) -> list[tuple[float, float]]:
    """The points of the edge from ``p`` to ``q`` with a point added wherever it crosses one of ``angles``: the pieces each lie within one facet."""
    points = [p]
    lo, hi = sorted((p[0], q[0]))
    for angle in sorted(angles, reverse=p[0] > q[0]):
        if lo + 1e-12 < angle < hi - 1e-12:
            u = (angle - p[0]) / (q[0] - p[0])
            points.append((angle, p[1] + u * (q[1] - p[1])))
    points.append(q)
    return points


def facet_length(plan: CathedralPlan, radius: float) -> float:
    """The length of the chord of each facet of a wall whose vertices lie at ``radius``."""
    a, b = facet_angles(plan)[0]
    return 2.0 * radius * math.sin((b - a) / 2.0)


def facet_holes(plan: CathedralPlan, index: int, radius: float) -> list[list[tuple[float, float]]]:
    """The pieces of the apse windows that fall on facet ``index`` of the skin at ``radius``, as outlines in the facet's ``s`` and ``t`` seen from outside."""
    facet = facet_angles(plan)[index]
    holes = []
    for w in range(plan.apse_windows):
        piece = clip_outline(plan.apse_window(w).outline(14), facet[0], facet[1])
        if piece:
            holes.append([(ray_to_chord(theta, facet, radius)[0], t) for theta, t in piece])
    return holes
