"""Walls with openings of any outline: arched windows, round windows, doorways.

A wall face is a rectangle in the wall's own coordinates, ``s`` along it and ``t`` up it, with closed outlines cut out of it. :func:`wall_quads`
cuts the rectangle into horizontal strips at every height where an outline has a corner; within a strip each outline's two sides are straight,
so the wall between them is a trapezoid. The quads cover the rectangle less the outlines exactly. :func:`skin` draws them on a
:class:`~openglcontext_towns.parts.WallFrame` and :func:`lining` draws the faces that join an opening's outline on one skin to the same outline on another,
so a window is the same size and place inside and out with a lining between.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import WallFrame
from openglcontext_towns.vecmath import cross

__all__ = ['region_quads', 'skin_region', 'shifted_outline', 'ring_quads', 'draw_ring', 'outline_sides', 'EPSILON', 'wall_quads', 'skin', 'lining', 'mirrored', 'outline_area', 'wall_frame', 'inner_frame', 'Quad', 'Outline']

Point2 = tuple[float, float]
Outline = Sequence[Point2]
Quad = tuple[Point2, Point2, Point2, Point2]

EPSILON = 1e-7


def outline_area(outline: Outline) -> float:
    """The area an outline encloses, positive when it runs counter-clockwise."""
    pairs = zip(outline, [*outline[1:], outline[0]], strict=True)
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in pairs) / 2.0


def mirrored(outline: Outline, width: float) -> list[Point2]:
    """The outline as seen from the other side of a wall ``width`` wide: ``s`` runs the other way, and the order is reversed to stay counter-clockwise."""
    return [(width - s, t) for s, t in reversed(list(outline))]


def outline_sides(outline: Outline, t_a: float, t_b: float) -> tuple[Point2, Point2] | None:
    """The left and right sides of ``outline`` across the strip between ``t_a`` and ``t_b`` as ``(s at t_a, s at t_b)`` each, or None where it does not reach."""
    mid = (t_a + t_b) / 2.0
    crossings = []
    for (s0, t0), (s1, t1) in zip(outline, [*outline[1:], outline[0]], strict=True):
        if abs(t1 - t0) < EPSILON or not min(t0, t1) < mid < max(t0, t1):
            continue
        slope = (s1 - s0) / (t1 - t0)
        crossings.append((s0 + (mid - t0) * slope, (s0 + (t_a - t0) * slope, s0 + (t_b - t0) * slope)))
    if len(crossings) < 2:
        return None
    crossings.sort(key=lambda c: c[0])
    return crossings[0][1], crossings[-1][1]


def wall_quads(s_range: tuple[float, float], t_range: tuple[float, float], holes: Sequence[Outline] = ()) -> list[Quad]:
    """The trapezoids that cover the rectangle ``s_range`` by ``t_range`` except the ``holes``, each ``(lower left, lower right, upper right, upper left)``.

    Each hole is a closed outline of ``(s, t)`` points that is convex across any horizontal line (an arch, a circle, a rectangle) and lies within the rectangle.
    """
    s_lo, s_hi = s_range
    t_lo, t_hi = t_range
    return region_quads([(s_lo, t_lo), (s_hi, t_lo), (s_hi, t_hi), (s_lo, t_hi)], holes)


def region_quads(region: Outline, holes: Sequence[Outline] = ()) -> list[Quad]:
    """The trapezoids that cover ``region`` (a counter-clockwise outline convex across any horizontal line, such as a wall with an arched top) except the ``holes`` in it."""
    t_lo, t_hi = min(t for _, t in region), max(t for _, t in region)
    heights = sorted({*(t for _, t in region), *(t for hole in holes for _, t in hole if t_lo < t < t_hi)})
    quads: list[Quad] = []
    for t_a, t_b in zip(heights, heights[1:], strict=False):
        if t_b - t_a < EPSILON:
            continue
        bounds = outline_sides(region, t_a, t_b)
        if bounds is None:
            continue
        spans = [(sides, hole) for hole in holes if (sides := outline_sides(hole, t_a, t_b)) is not None]
        spans.sort(key=lambda item: item[0][0][0] + item[0][0][1])
        (left_a, left_b), (right_a, right_b) = bounds
        edge_a, edge_b = left_a, left_b
        for (left, right), _hole in spans:
            if left[0] - edge_a > EPSILON or left[1] - edge_b > EPSILON:
                quads.append(((edge_a, t_a), (left[0], t_a), (left[1], t_b), (edge_b, t_b)))
            edge_a, edge_b = right
        if right_a - edge_a > EPSILON or right_b - edge_b > EPSILON:
            quads.append(((edge_a, t_a), (right_a, t_a), (right_b, t_b), (edge_b, t_b)))
    return quads


def skin_region(frame: Frame, material: str, wall: WallFrame, region: Outline, holes: Sequence[Outline] = (), *, depth: float = 0.0, cell: float | None = None) -> int:
    """Draw the face of ``wall`` over ``region`` with ``holes`` cut out; returns the quads drawn."""
    quads = region_quads(region, holes)
    for (a, b, c, d) in quads:
        frame.quad(material, wall.at(*a, depth), wall.at(*b, depth), wall.at(*c, depth), wall.at(*d, depth), u_axis=wall.right, v_up=wall.up, cell=cell)
    return len(quads)


def ring_quads(outer: Outline, inner: Outline) -> list[Quad]:
    """The trapezoids that fill the ring between two outlines, ``inner`` within ``outer``: the flat face of one step of a stepped opening."""
    heights = sorted({t for _, t in outer} | {t for _, t in inner})
    quads: list[Quad] = []
    for t_a, t_b in zip(heights, heights[1:], strict=False):
        if t_b - t_a < EPSILON:
            continue
        sides_outer = outline_sides(outer, t_a, t_b)
        if sides_outer is None:
            continue
        (la, lb), (ra, rb) = sides_outer
        sides_inner = outline_sides(inner, t_a, t_b)
        if sides_inner is None:
            quads.append(((la, t_a), (ra, t_a), (rb, t_b), (lb, t_b)))
            continue
        (ila, ilb), (ira, irb) = sides_inner
        if ila - la > EPSILON or ilb - lb > EPSILON:
            quads.append(((la, t_a), (ila, t_a), (ilb, t_b), (lb, t_b)))
        if ra - ira > EPSILON or rb - irb > EPSILON:
            quads.append(((ira, t_a), (ra, t_a), (rb, t_b), (irb, t_b)))
    return quads


def draw_ring(frame: Frame, material: str, wall: WallFrame, outer: Outline, inner: Outline, depth: float) -> None:
    """Draw the ring between ``outer`` and ``inner`` on ``wall``, ``depth`` metres along its normal."""
    for (a, b, c, d) in ring_quads(outer, inner):
        frame.quad(material, wall.at(*a, depth), wall.at(*b, depth), wall.at(*c, depth), wall.at(*d, depth), u_axis=wall.right, v_up=wall.up)


def shifted_outline(outline: Outline, ds: float) -> list[Point2]:
    """``outline`` moved ``ds`` along the wall."""
    return [(s + ds, t) for s, t in outline]


def wall_frame(origin: Sequence[float], right: Sequence[float]) -> WallFrame:
    """A wall face seen from the side its normal points to: ``right`` runs along ``s``, up is +y, and the normal is ``right`` cross ``up``."""
    return WallFrame(tuple(origin), tuple(right))


def inner_frame(outer: WallFrame, width: float, thickness: float) -> WallFrame:
    """The other face of the wall whose outer face is ``outer``, ``width`` long and ``thickness`` thick: seen from behind, so ``s`` runs the other way."""
    origin = outer.origin + outer.right * width - outer.normal * thickness
    return WallFrame(tuple(origin), tuple(-outer.right))


def skin(frame: Frame, material: str, wall: WallFrame, s_range: tuple[float, float], t_range: tuple[float, float], holes: Sequence[Outline] = (), *,
         depth: float = 0.0, cell: float | None = None) -> int:
    """Draw the face of ``wall`` over ``s_range`` and ``t_range`` with ``holes`` cut out, ``depth`` metres along the normal; returns the quads drawn.

    The texture is laid by position along ``s`` and ``t`` so neighbouring faces of one material continue each other's pattern.
    """
    quads = wall_quads(s_range, t_range, holes)
    for (a, b, c, d) in quads:
        frame.quad(material, wall.at(*a, depth), wall.at(*b, depth), wall.at(*c, depth), wall.at(*d, depth), u_axis=wall.right, v_up=wall.up, cell=cell)
    return len(quads)


def lining(frame: Frame, material: str, wall: WallFrame, outline: Outline, d_front: float, d_back: float, *, skip_sill: bool = False) -> None:
    """The faces that line an opening between the plane ``d_front`` and the plane ``d_back`` metres along the normal, facing into the opening.

    ``outline`` is counter-clockwise on ``wall``; ``skip_sill`` leaves out a horizontal bottom edge (where a threshold or a sill is drawn instead).
    """
    count = len(outline)
    points = list(outline)
    for k in range(count):
        (s0, t0), (s1, t1) = points[k], points[(k + 1) % count]
        if skip_sill and abs(t0 - t1) < EPSILON and t0 <= min(t for _, t in points) + EPSILON:
            continue
        if math.hypot(s1 - s0, t1 - t0) < EPSILON:
            continue
        inward = wall.right * (-(t1 - t0)) + wall.up * (s1 - s0)
        corners = [wall.at(s0, t0, d_front), wall.at(s1, t1, d_front), wall.at(s1, t1, d_back), wall.at(s0, t0, d_back)]
        normal = cross(corners[1] - corners[0], corners[3] - corners[0])
        if float(np.dot(normal, inward)) < 0.0:
            corners = [corners[1], corners[0], corners[3], corners[2]]
        along = corners[1] - corners[0]
        frame.quad(material, tuple(corners[0]), tuple(corners[1]), tuple(corners[2]), tuple(corners[3]), u_axis=along / max(float(np.linalg.norm(along)), EPSILON), v_up=wall.normal)
