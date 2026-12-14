"""Edged tools and small forged ware drawn in a pose: knife, sickle, billhook, hand axe, strap hinge and the cooking pot.

The functions take the pose conventions of :mod:`~openglcontext_towns.heroes.trades.smithy_tools`: the tool lies in local x and y with local z
its thickness. A good lays them flat on a counter and the hung-goods frame stands them against a board.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, Pose
from openglcontext_towns.heroes.trades.shapes import arc, lathe, tube
from openglcontext_towns.heroes.trades.smithy_tools import (
    IRON,
    STEEL,
    blade,
    handle,
    prism,
    rivet_head,
    rod,
    rolled_eye,
    sub_pose,
)

__all__ = ['knife', 'sickle', 'billhook', 'hand_axe', 'strap_hinge', 'pot', 'HINGE_LENGTH', 'HINGE_EYE']

#: The length of a strap hinge's strap and the radius of its eye, in metres.
HINGE_LENGTH = 0.29
HINGE_EYE = 0.0105


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


def knife(f: Frame, pose: Pose) -> None:
    """A knife with its ash handle's butt at the pose origin and the blade's point at y = 0.26: a forged blade, an iron bolster and two rivets."""
    handle(f, pose, 0.118, 0.0125, sides=_count(f, 8, 6, 4), swell=0.12)
    prism(f, pose, IRON, [(-0.0135, 0.115), (0.0135, 0.115), (0.0135, 0.126), (-0.0135, 0.126)], -0.0075, 0.0075, chamfer=0.002)
    spine = [(-0.0125, 0.126), (-0.0125, 0.19), (-0.009, 0.232), (0.0, 0.26)]
    edge = [(0.0125, 0.126), (0.0125, 0.188), (0.0105, 0.228), (0.0, 0.26)]
    blade(f, pose, STEEL, spine, edge, 0.004)
    if f.detail == 0:
        for y in (0.03, 0.075):
            rivet_head(f, pose, (0.0, y, 0.0116), 0.0045)


def _crescent(a0: float, a1: float, outer: float, widest: float, steps: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """The spine on a circle of radius ``outer`` and the edge inside it, from angle ``a0`` to ``a1``, narrowing to nothing at the tip."""
    spine, edge = [], []
    for k in range(steps + 1):
        s = k / steps
        a = a0 + (a1 - a0) * s
        width = widest * (1.0 - s ** 2.6) * (0.65 + 0.35 * math.sin(math.pi * min(1.0, s * 3)))
        spine.append((outer * math.cos(a), outer * math.sin(a)))
        edge.append(((outer - width) * math.cos(a), (outer - width) * math.sin(a)))
    return spine, edge


def sickle(f: Frame, pose: Pose) -> None:
    """A sickle: a crescent of radius 0.12 about the pose origin from angle 0 to 225 degrees, its tang and handle running down from the heel at x = 0.12."""
    spine, edge = _crescent(0.0, math.radians(225), 0.12, 0.036, _count(f, 16, 8, 4))
    blade(f, pose, STEEL, spine, edge, 0.0035)
    grip = sub_pose(pose, (0.12, 0.0, 0.0), math.pi)
    tube(f, IRON, [grip.point((0.0, 0.0, 0.0)), grip.point((0.0, 0.05, 0.0))], 0.005, 4)
    handle(f, sub_pose(grip, (0.0, 0.03, 0.0)), 0.095, 0.0118, sides=_count(f, 8, 6, 4), swell=0.1)


def _hawkbill(radius: float, straight: float, sweep: float, widest: float, steps: int) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """A blade running straight for ``straight`` along its right-hand side, then curving left through ``sweep`` radians to a point.

    The spine is the outside of the curve; the edge is inside it, ``widest`` away at the heel and nothing at the point.
    """
    spine = [(radius, 0.0), (radius, straight / 2)]
    turns = [0.0, 0.0]
    for k in range(steps + 1):
        a = sweep * k / steps
        spine.append((radius * math.cos(a), straight + radius * math.sin(a)))
        turns.append(a)
    edge = []
    for k, ((x, y), a) in enumerate(zip(spine, turns, strict=True)):
        width = widest * (1.0 - (k / (len(spine) - 1)) ** 2.2) ** 0.9
        edge.append((x - width * math.cos(a), y - width * math.sin(a)))
    return spine, edge


def billhook(f: Frame, pose: Pose) -> None:
    """A billhook: a hawkbill blade curving to a hooked point, with its iron socket and ash handle running down from the heel at x = 0.105."""
    spine, edge = _hawkbill(0.105, 0.05, math.radians(105), 0.048, _count(f, 12, 6, 3))
    blade(f, pose, STEEL, spine, edge, 0.0045)
    grip = sub_pose(pose, (0.105 - 0.024, 0.0, 0.0), math.pi)
    handle(f, grip, 0.19, 0.0125, sides=_count(f, 8, 6, 4), swell=0.1)
    prism(f, sub_pose(pose, (0.081, 0.0, 0.0)), IRON, [(0.0, -0.002), (0.0245, -0.002), (0.0245, 0.055), (0.0, 0.055)], -0.0075, 0.0075, chamfer=0.002)


def hand_axe(f: Frame, pose: Pose, length: float = 0.37) -> None:
    """A hand axe: an ash handle from the butt at the pose origin to ``length``, the head across its top with the steel bit toward +x."""
    handle(f, pose, length - 0.01, 0.011, sides=_count(f, 8, 6, 4), swell=0.12, flare=1.1, oval=0.75)
    head_y = length - 0.05
    pose.box(f, IRON, (-0.034, head_y - 0.027, -0.0165), (0.02, head_y + 0.027, 0.0165), bevel=0.0025, grain=1)
    spine = [(0.02, head_y + (k - 2) * 0.0135, 0.0) for k in range(5)]
    edge = [(0.075 + 0.016 * math.cos(math.pi * (k - 2) / 4), head_y + (k - 2) * 0.034, 0.0) for k in range(5)]
    blade(f, pose, STEEL, spine, edge, 0.033, tip=False)
    if f.detail == 0:
        pose.box(f, IRON, (-0.037, head_y - 0.02, -0.0125), (-0.034, head_y + 0.02, 0.0125))


def strap_hinge(f: Frame, pose: Pose, *, thick: float = 0.005) -> None:
    """A strap hinge along local +x from its eye at x = 0 to the fishtail at x = :data:`HINGE_LENGTH`, plate mid-plane at local z = 0.

    The strap rolls down (toward -z) into an eye of radius :data:`HINGE_EYE` pinned with a steel rod, and three rivet heads stand on
    its upper face.
    """
    # the plate is concave at the fishtail, so it is cut into the long taper and the tail, each convex
    outline = [(0.0, -0.0165), (0.12, -0.0135), (0.2, -0.0105), (0.236, -0.0075), (0.262, -0.0185), (0.29, 0.0), (0.262, 0.0185), (0.236, 0.0075), (0.2, 0.0105),
               (0.12, 0.0135), (0.0, 0.0165)]
    prism(f, pose, IRON, outline[:4] + outline[-4:], -thick / 2, thick / 2, chamfer=0.0015)
    prism(f, pose, IRON, outline[3:8], -thick / 2, thick / 2, chamfer=0.0015)
    if f.detail >= 2:
        return
    # the eye's frame has its x along the strap, its y up from the plate and its z across the strap's width
    eye = Pose(pose.point((0.0, 0.0, -HINGE_EYE)), pose.rotation @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]))
    rolled_eye(f, eye, (0.0, 0.0, 0.0), HINGE_EYE, 0.033, thickness=thick, start=math.pi / 2, sweep=5.6)
    if f.detail == 0:
        rod(f, eye, STEEL, [(0.0, 0.0, -0.0185), (0.0, 0.0, 0.0185)], 0.0045, 6)
    for x in (0.07, 0.15, 0.22):
        rivet_head(f, pose, (x, 0.0, thick / 2), 0.0058)


def pot(f: Frame, base: Point) -> None:
    """A small three-legged iron pot standing on ``base``: 0.2 across the lugs, 0.14 to the rim, a sooty inside and a bail handle over the mouth."""
    bx, by, bz = base
    columns = _count(f, 18, 10, 6)
    profile = [(0.0, 0.034), (0.055, 0.034), (0.088, 0.062), (0.1, 0.1), (0.093, 0.138), (0.0945, 0.143), (0.0905, 0.146), (0.087, 0.14), (0.094, 0.1), (0.083, 0.066),
               (0.05, 0.042), (0.0, 0.042)]
    lathe(f, IRON, (bx, by, bz), profile, columns, materials=[IRON] * 8 + ['soot'] * 3)
    origin = np.array([bx, by, bz])
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.5
        top = origin + np.array([0.062 * math.cos(a), 0.05, 0.062 * math.sin(a)])
        foot = origin + np.array([0.08 * math.cos(a), 0.0, 0.08 * math.sin(a)])
        tube(f, IRON, [top, (top + foot) / 2 + np.array([0.0, 0.006, 0.0]), foot], [0.011, 0.008, 0.0065], _count(f, 6, 4, 3), squash=0.9)
    for sign in (-1.0, 1.0):
        f.box(IRON, origin + np.array([sign * 0.099 - 0.006, 0.118, -0.009]), np.eye(3), (0.012, 0.016, 0.018))
    bail = arc(origin + np.array([0.0, 0.126, 0.0]), 0.099, 0.0, math.pi, _count(f, 14, 8, 4), plane='xy')
    tube(f, IRON, bail, 0.0034, _count(f, 6, 4, 3), caps=True)
