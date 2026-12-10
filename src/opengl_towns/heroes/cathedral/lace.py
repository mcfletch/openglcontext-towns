"""Lace as geometry: the net of pierced stone that stands before a window and the fringe of cusped leaves that hangs in the head of an arch.

Both are cut-out pictures on quads (``lace_net`` and ``lace_fringe``): the openings are real, so the glass or the far side shows through, and the net tiles by position so it fits any outline.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.cathedral.glazing import hole_quads
from opengl_towns.heroes.cathedral.walls import Outline
from opengl_towns.parts import WallFrame

__all__ = ['overlay', 'fringe', 'NET', 'FRINGE', 'FRINGE_DEPTH']

NET, FRINGE = 'lace_net', 'lace_fringe'
#: How far the fringe hangs inward from the curve of its arch, and the width of a repeat of the fringe's picture.
FRINGE_DEPTH = 0.75
REPEAT = 1.2


def overlay(frame: Frame, wall: WallFrame, outline: Outline, depth: float, *, material: str = NET, u_of: Callable[[float], float] | None = None) -> None:
    """Fill ``outline`` on ``wall`` with a net of lace ``depth`` metres along the wall's normal: one double-sided sheet, the net's picture laid by position.

    ``u_of`` is unused by the net, which tiles by position; it is accepted so a window that spans several faces is drawn by the same call.
    """
    del u_of
    for (a, b, c, d) in hole_quads(outline):
        frame.quad(material, wall.at(*a, depth), wall.at(*b, depth), wall.at(*c, depth), wall.at(*d, depth), u_axis=wall.right, v_up=wall.up)


def fringe(frame: Frame, wall: WallFrame, arch: Sequence[tuple[float, float]], depth: float, *, t_min: float = 0.0, hang: float = FRINGE_DEPTH) -> None:
    """Hang the fringe of cusped leaves from the curve ``arch`` (points ``(s, t)`` left to right, concave down) toward its inside, ``depth`` metres along the wall's normal.

    Parts of the curve lower than ``t_min`` are left bare, so a walker's head clears it.
    """
    pts = [np.array(p, dtype='f8') for p in arch]
    run = 0.0
    for k in range(len(pts) - 1):
        p, q = pts[k], pts[k + 1]
        length = float(np.linalg.norm(q - p))
        if length < 1e-9:
            continue
        u0, u1 = run / REPEAT, (run + length) / REPEAT
        run += length
        if min(p[1], q[1]) < t_min:
            continue
        tangent = (q - p) / length
        inward = np.array([tangent[1], -tangent[0]])
        # the fringe hangs down: its inward direction has a negative height component
        if inward[1] > 0.0:
            inward = -inward
        scale = hang * (0.65 + 0.35 * math.sin(math.pi * (k + 0.5) / (len(pts) - 1)))
        p2, q2 = p + inward * scale, q + inward * scale
        frame.quad(FRINGE, wall.at(p2[0], p2[1], depth), wall.at(q2[0], q2[1], depth), wall.at(q[0], q[1], depth), wall.at(p[0], p[1], depth), uv=[(u0, 1.0), (u1, 1.0), (u1, 0.0), (u0, 0.0)])
