"""Pointed-arch masonry: arches, mouldings, lancet windows and doorways for stone buildings.

An arched opening is cut as a rectangle by :func:`~openglcontext_towns.parts.wall_panel` (kind
``'arch'``, which has no rectangular reveal) and filled here: the spandrels between the
rectangle and the curve, the curved reveal, mouldings, glass or a door.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import Opening, WallFrame, beam
from openglcontext_towns.vecmath import cross

__all__ = ['vault', 'pointed_arch', 'arch_height', 'arch_opening', 'lancet_window', 'gothic_doorway', 'arch_rect', 'facing']

Point2 = tuple[float, float]


def pointed_arch(s0: float, s1: float, t_spring: float, sharp: float = 1.0, n: int = 10) -> tuple[list[Point2], float]:
    """Points along a two-centred pointed arch from the left springing to the right, and its apex height.

    ``sharp`` of 1 is the equilateral arch; larger values are the taller, narrower lancet.
    """
    span = s1 - s0
    half = span / 2
    radius = span * sharp
    rise = math.sqrt(max(radius * radius - (radius - half) ** 2, 1e-9))
    theta_apex = math.acos(-(radius - half) / radius)
    centre = s0 + radius
    left = []
    for k in range(n + 1):
        theta = math.pi - (math.pi - theta_apex) * k / n
        left.append((centre + radius * math.cos(theta), t_spring + radius * math.sin(theta)))
    mid = (s0 + s1) / 2
    right = [(2 * mid - s, t) for s, t in reversed(left[:-1])]
    return left + right, t_spring + rise


def vault(frame: Frame, wall: WallFrame, s0: float, s1: float, t_spring: float, depth: float, *, material: str, sharp: float = 1.0) -> None:
    """The inside of a pointed arch carried through ``depth`` metres behind ``wall``: the curved ceiling of a passage, facing down into it."""
    pts, apex = pointed_arch(s0, s1, t_spring, sharp, 10)
    inside = wall.at((s0 + s1) / 2, (t_spring + apex) / 2 - 0.5, -depth / 2)
    for (sa, ta), (sb, tb) in zip(pts[:-1], pts[1:]):
        facing(frame, material, [wall.at(sa, ta, 0), wall.at(sb, tb, 0), wall.at(sb, tb, -depth), wall.at(sa, ta, -depth)], inside, cell=2.0)


def arch_height(s: float, s0: float, s1: float, t_spring: float, sharp: float = 1.0) -> float:
    """The height of the arch's underside at position ``s`` (the springing height outside the span)."""
    span = s1 - s0
    radius = span * sharp
    mid = (s0 + s1) / 2
    if s < s0 or s > s1:
        return t_spring
    x = s if s <= mid else 2 * mid - s
    centre = s0 + radius
    return t_spring + math.sqrt(max(radius * radius - (x - centre) ** 2, 0.0))


def arch_rect(s0: float, s1: float, t0: float, t_spring: float, sharp: float = 1.0) -> Opening:
    """The rectangle to cut from the wall for an arched opening."""
    _, apex = pointed_arch(s0, s1, t_spring, sharp, 2)
    return Opening(s0, t0, s1, apex, 'arch')


def facing(frame: Frame, material: str, pts: Sequence[np.ndarray], toward: np.ndarray, **kw: object) -> None:
    """A quad of four corners wound so that it faces the point ``toward``."""
    a, b, c, d = pts
    normal = cross(b - a, d - a)
    if float(np.dot(normal, toward - a)) < 0:
        a, b, c, d = b, a, d, c
    frame.quad(material, a, b, c, d, **kw)


def arch_opening(frame: Frame, wall: WallFrame, s0: float, s1: float, t0: float, t_spring: float, *,
                 stone: str = 'stone_blocks', sharp: float = 1.0, reveal: float = 0.35, glass: str | None = None,
                 mouldings: int = 2, moulding_stone: str | None = None, mullion: bool = True,
                 hood: bool = False, jamb_shafts: bool = False) -> float:
    """Fill the rectangle cut for an arched opening; returns the apex height.

    Draws the spandrels, the curved reveal, ``mouldings`` rings of moulding around the head
    (and down the jambs), optionally a hood mould with label stops, glass with a mullion and a
    small circle of tracery, and shafts beside the jambs.
    """
    n = wall.normal
    pts, apex = pointed_arch(s0, s1, t_spring, sharp, 10)
    ms = moulding_stone or stone
    u_axis, v_up = wall.right, wall.up
    # spandrels: the stone between the rectangle and the curve
    half = len(pts) // 2
    for i in range(half):
        (sa, ta), (sb, tb) = pts[i], pts[i + 1]
        frame.quad(stone, wall.at(s0, ta, 0), wall.at(sa, ta, 0), wall.at(sb, tb, 0), wall.at(s0, tb, 0), cell=2.0,
                   u_axis=u_axis, v_up=v_up)
    for i in range(half, len(pts) - 1):
        (sa, ta), (sb, tb) = pts[i], pts[i + 1]
        # the points come down the right-hand side, so the lower edge is the second: wound from it to face out
        frame.quad(stone, wall.at(sb, tb, 0), wall.at(s1, tb, 0), wall.at(s1, ta, 0), wall.at(sa, ta, 0), cell=2.0,
                   u_axis=u_axis, v_up=v_up)
    # the quads above can leave a sliver where the curve is vertical; that is behind the reveal
    centre = wall.at((s0 + s1) / 2, (t0 + apex) / 2, -reveal / 2)
    for (sa, ta), (sb, tb) in zip(pts[:-1], pts[1:]):
        facing(frame, stone, [wall.at(sa, ta, 0), wall.at(sb, tb, 0), wall.at(sb, tb, -reveal),
                               wall.at(sa, ta, -reveal)], centre, cell=2.0)
    for s in (s0, s1):
        facing(frame, stone, [wall.at(s, t0, 0), wall.at(s, t_spring, 0), wall.at(s, t_spring, -reveal),
                               wall.at(s, t0, -reveal)], centre, cell=2.0)
    facing(frame, stone, [wall.at(s0, t0, 0), wall.at(s1, t0, 0), wall.at(s1, t0, -reveal), wall.at(s0, t0, -reveal)],
            centre, cell=2.0)
    # mouldings: rings around the head, stepping out from the wall
    for ring in range(mouldings):
        grow = 0.09 * (ring + 1)
        rp, _ = pointed_arch(s0 - grow, s1 + grow, t_spring, sharp, 10)
        for (sa, ta), (sb, tb) in zip(rp[:-1], rp[1:]):
            beam(frame, ms, wall.at(sa, ta, 0.02 + 0.015 * ring), wall.at(sb, tb, 0.02 + 0.015 * ring), 0.08, 0.05 + 0.03 * (mouldings - ring),
                 n, extend=0.01)
        for s in (s0 - grow, s1 + grow):
            beam(frame, ms, wall.at(s, t0, 0.02 + 0.015 * ring), wall.at(s, t_spring, 0.02 + 0.015 * ring), 0.08,
                 0.05 + 0.03 * (mouldings - ring), n)
    if hood:
        grow = 0.09 * (mouldings + 1) + 0.04
        rp, hood_apex = pointed_arch(s0 - grow, s1 + grow, t_spring, sharp, 10)
        for (sa, ta), (sb, tb) in zip(rp[:-1], rp[1:]):
            beam(frame, ms, wall.at(sa, ta, 0.05), wall.at(sb, tb, 0.05), 0.14, 0.12, n, extend=0.015)
        for s, d in ((s0 - grow, -1), (s1 + grow, 1)):
            frame.box(ms, wall.at(s - 0.12 + (0.12 if d > 0 else 0), t_spring - 0.3, 0.0),
                      np.stack([wall.right, wall.up, wall.normal]), (0.12, 0.3, 0.16))
    if jamb_shafts:
        for s in (s0 - 0.1, s1 + 0.1):
            p = wall.at(s, t0, 0.05)
            from openglcontext_towns.parts import prism
            prism(frame, stone, tuple(p), 0.065, t_spring - t0, sides=6, cap=False)
            frame.box(ms, wall.at(s - 0.09, t_spring - 0.04, 0.0), np.stack([wall.right, wall.up, wall.normal]),
                      (0.18, 0.1, 0.18))
    if glass:
        glass_depth = -reveal * 0.55
        outline = [(s0, t0), (s1, t0), *reversed(pts)]
        frame.polygon(glass, [wall.at(s, t, glass_depth) for s, t in outline], u_axis=wall.right, v_up=wall.up)
        if mullion:
            mid = (s0 + s1) / 2
            beam(frame, ms, wall.at(mid, t0, glass_depth + 0.03), wall.at(mid, apex - 0.12, glass_depth + 0.03), 0.07, 0.08, n)
            tz = t_spring + (apex - t_spring) * 0.15
            beam(frame, ms, wall.at(s0, tz, glass_depth + 0.03), wall.at(s1, tz, glass_depth + 0.03), 0.05, 0.06, n)
            ring_r = min((s1 - s0) * 0.17, (apex - t_spring) * 0.22)
            cy = apex - 0.32 - ring_r
            for k in range(8):
                a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
                beam(frame, ms, wall.at(mid + ring_r * math.cos(a0), cy + ring_r * math.sin(a0), glass_depth + 0.03),
                     wall.at(mid + ring_r * math.cos(a1), cy + ring_r * math.sin(a1), glass_depth + 0.03), 0.04, 0.05, n)
    return apex


def lancet_window(frame: Frame, wall: WallFrame, centre: float, width: float, t0: float, t_spring: float, *,
                  stone: str = 'stone_blocks', glass: str = 'glass', sharp: float = 1.35, reveal: float = 0.3,
                  louvres: bool = False, mouldings: int = 1) -> float:
    """A tall pointed window with its surround; returns the apex height. With ``louvres`` it is a belfry slot."""
    s0, s1 = centre - width / 2, centre + width / 2
    if louvres:
        apex = arch_opening(frame, wall, s0, s1, t0, t_spring, stone=stone, sharp=sharp, reveal=reveal,
                            glass='plain_dark', mouldings=mouldings, mullion=False)
        d = -reveal * 0.45
        t = t0 + 0.12
        while t < t_spring + 0.35:
            beam(frame, 'oak_dark', wall.at(s0 + 0.03, t, d), wall.at(s1 - 0.03, t, d + 0.12), 0.07, 0.04, wall.up)
            t += 0.2
        return apex
    return arch_opening(frame, wall, s0, s1, t0, t_spring, stone=stone, sharp=sharp, reveal=reveal, glass=glass,
                        mouldings=mouldings)


def gothic_doorway(frame: Frame, wall: WallFrame, centre: float, width: float, t_spring: float, *,
                   stone: str = 'stone_blocks', sharp: float = 1.15, reveal: float = 0.55, door_mat: str = 'door_oak',
                   iron: str = 'iron', threshold: str = 'stone_step') -> float:
    """A deep pointed doorway: moulded orders, jamb shafts, a hood mould and two plank leaves.

    The wall must have been cut with ``arch_rect(centre - width/2, centre + width/2, 0, t_spring, sharp)``.
    """
    s0, s1 = centre - width / 2, centre + width / 2
    axes = np.stack([wall.right, wall.up, wall.normal])
    apex = arch_opening(frame, wall, s0, s1, 0.0, t_spring, stone=stone, sharp=sharp, reveal=reveal, glass=None,
                        mouldings=3, hood=True, jamb_shafts=True)
    # the leaves: planks standing in the recess, each as tall as the arch allows
    back = -reveal + 0.1
    plank = 0.14
    count = max(6, round(width / plank))
    pw = width / count
    for k in range(count):
        sc = s0 + (k + 0.5) * pw
        top = arch_height(sc, s0, s1, t_spring, sharp) - 0.06
        frame.box(door_mat, wall.at(s0 + k * pw + 0.004, 0.04, back), axes, (pw - 0.008, max(top - 0.04, 0.1), 0.06),
                  long_axis=1)
    mid = centre
    beam(frame, 'oak_dark', wall.at(mid, 0.04, back + 0.07), wall.at(mid, arch_height(mid, s0, s1, t_spring, sharp) - 0.06,
                                                                      back + 0.07), 0.05, 0.03, wall.normal)
    for t in (0.5, 1.25, 2.0):
        if t < t_spring + 0.3:
            beam(frame, 'oak_dark', wall.at(s0 + 0.03, t, back + 0.065), wall.at(s1 - 0.03, t, back + 0.065), 0.14, 0.03,
                 wall.normal)
            beam(frame, iron, wall.at(s0 + 0.03, t + 0.02, back + 0.09), wall.at(s0 + width * 0.43, t + 0.02, back + 0.09),
                 0.07, 0.015, wall.normal)
            beam(frame, iron, wall.at(s1 - 0.03, t + 0.02, back + 0.09), wall.at(s1 - width * 0.43, t + 0.02, back + 0.09),
                 0.07, 0.015, wall.normal)
    for side in (-1, 1):
        hx = mid + side * 0.2
        frame.box(iron, wall.at(hx - 0.07, 1.05, back + 0.075), axes, (0.14, 0.14, 0.02))
        for k in range(8):
            a = 2 * math.pi * k / 8
            frame.box(iron, wall.at(hx + 0.055 * math.cos(a) - 0.012, 1.05 + 0.055 * math.sin(a) - 0.012, back + 0.09),
                      axes, (0.024, 0.024, 0.02))
    frame.box(threshold, wall.at(s0 - 0.2, -0.1, -reveal), axes, (width + 0.4, 0.18, reveal + 0.55))
    frame.box(threshold, wall.at(s0 - 0.5, -0.3, 0.3), axes, (width + 1.0, 0.36, 0.5))
    return apex
