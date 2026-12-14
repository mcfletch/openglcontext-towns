"""Glass and its tracery in an arched or round opening.

The glass is one sheet in the middle of the wall. Its outside is the dark leaded glass every window shows to the street, its inside the window's
picture, mirrored so that the picture reads the right way round from the nave. Both are cut to the opening's outline in strips, so the sheet fits
the opening exactly.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.plan import Opening
from openglcontext_towns.heroes.cathedral.walls import EPSILON, Outline, Quad, outline_sides
from openglcontext_towns.parts import WallFrame

__all__ = ['hole_quads', 'glaze', 'bars', 'oculus']

OUTSIDE_GLASS = 'glass_leaded'


def hole_quads(outline: Outline) -> list[Quad]:
    """The trapezoids that fill an outline, in strips between its corner heights."""
    heights = sorted({t for _, t in outline})
    quads: list[Quad] = []
    for t_a, t_b in zip(heights, heights[1:], strict=False):
        if t_b - t_a < EPSILON:
            continue
        sides = outline_sides(outline, t_a, t_b)
        if sides is None:
            continue
        (la, lb), (ra, rb) = sides
        quads.append(((la, t_a), (ra, t_a), (rb, t_b), (lb, t_b)))
    return quads


def glaze(frame: Frame, wall: WallFrame, outline: Outline, picture: str, depth: float, *, outside: str = OUTSIDE_GLASS,
          u_of: Callable[[float], float] | None = None, t_range: tuple[float, float] | None = None) -> None:
    """Fill ``outline`` on ``wall`` with glass ``depth`` metres along the normal (negative is into the wall): ``outside`` faces out, ``picture`` faces in.

    The picture is stretched over the outline's bounding rectangle; the outside material tiles by position. ``u_of`` and ``t_range`` give the picture's extent where
    the outline is one piece of a window that spans several faces: ``u_of(s)`` is the picture's ``u`` (0 to 1 from the left as seen from outside) at ``s``.
    """
    s_low, s_high = min(s for s, _ in outline), max(s for s, _ in outline)
    t_low, t_high = t_range or (min(t for _, t in outline), max(t for _, t in outline))

    def uv(s: float, t: float, mirror: bool) -> tuple[float, float]:
        u = u_of(s) if u_of is not None else (s - s_low) / (s_high - s_low)
        return (1.0 - u if mirror else u, (t_high - t) / (t_high - t_low))

    for (a, b, c, d) in hole_quads(outline):
        p = [wall.at(*q, depth) for q in (a, b, c, d)]
        frame.quad(outside, *[tuple(x) for x in p], u_axis=wall.right, v_up=wall.up)
        inward = [tuple(p[1]), tuple(p[0]), tuple(p[3]), tuple(p[2])]
        coords = [uv(*q, True) for q in (b, a, d, c)]
        frame.quad(picture, *inward, uv=coords)


def bars(frame: Frame, material: str, wall: WallFrame, window: Opening, depth: float, *, lights: int, bar: float = 0.1, thick: float = 0.3, transom: float | None = None) -> None:
    """The mullions that divide ``window`` into ``lights`` and, where ``transom`` gives a height, a transom across it, centred on the glass at ``depth``."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    top = window.spring + window.rise * 0.55
    for k in range(1, lights):
        s = window.left + window.width * k / lights
        frame.box(material, wall.at(s - bar / 2.0, window.sill, depth - thick / 2.0), axes, (bar, top - window.sill, thick), long_axis=1)
    if transom is not None:
        frame.box(material, wall.at(window.left, transom - bar / 4.0, depth - thick / 2.0), axes, (window.width, bar / 2.0, thick), long_axis=0)


def oculus(frame: Frame, material: str, wall: WallFrame, centre: tuple[float, float], radius: float, depth: float, *, sides: int = 12, bar: float = 0.07, thick: float = 0.28) -> None:
    """A ring of ``sides`` straight bars: the round tracery in the head of a window."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    for k in range(sides):
        a0, a1 = 2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides
        p0 = np.array([centre[0] + radius * math.cos(a0), centre[1] + radius * math.sin(a0)])
        p1 = np.array([centre[0] + radius * math.cos(a1), centre[1] + radius * math.sin(a1)])
        mid = (p0 + p1) / 2.0
        length = float(np.linalg.norm(p1 - p0))
        angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        c, s = math.cos(angle), math.sin(angle)
        local = np.array([[c * axes[0] + s * axes[1]], [-s * axes[0] + c * axes[1]], [axes[2]]]).reshape(3, 3)
        origin = wall.at(mid[0], mid[1], depth) - local[0] * length / 2.0 - local[1] * bar / 2.0 - local[2] * thick / 2.0
        frame.box(material, origin, local, (length + bar * 0.5, bar, thick), long_axis=0)
