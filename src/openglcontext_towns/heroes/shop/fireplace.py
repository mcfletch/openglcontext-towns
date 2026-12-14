"""The chimney breast of the shop and the workshop above it: a dressed-stone stack with a hearth a metre across, a flagstone apron with a stone kerb, an oak mantel set in stone sockets, a stone collar where the stack passes the ceiling boards, and the joins to the plaster walls.

The stack stands in the left party wall and projects 0.6 m into the room. Its figures are the plan's (:attr:`~openglcontext_towns.heroes.shop.plan.ShopPlan.breast`,
``firebox``, ``hearth``); :func:`fireplace` draws one storey of it from the floor at ``y0`` to the ceiling ``height`` above, so the shop and the workshop share one
stack. The timbers that meet it (joists, trimmers, header, wall plate) are :mod:`openglcontext_towns.heroes.shop.timbers`.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.timbers import COLLAR
from openglcontext_towns.parts import EYE

__all__ = ['fireplace', 'kerb_stones', 'MANTEL_HEIGHT', 'LINTEL', 'KERB', 'FLOOR']

#: The underside of the mantel oak above the floor, the lintel's depth, the kerb's width and the plank floor's height above ``y0``.
MANTEL_HEIGHT = 1.46
LINTEL = 0.22
KERB = 0.07
FLOOR = 0.02

Rect = tuple[float, float, float, float]


def kerb_stones(hearth: tuple[float, float, float, float, float], x_face: float, *, width: float = KERB) -> list[Rect]:
    """``(x0, x1, z0, z1)`` of each stone of the kerb round the apron's front and sides, from the breast's face ``x_face``; each is 0.3 to 0.5 m long, 6 mm apart.

    The front run goes the apron's width and a side run from the breast to the front run's end; the stones of a run are of unequal length.
    """
    _x0, x1, z0, z1, _rise = hearth
    out: list[Rect] = []
    joint = 0.006

    def run(a: float, b: float) -> list[tuple[float, float]]:
        count = max(1, round((b - a) / 0.4))
        weights = [1.0 + 0.25 * ((k * 5) % 3 - 1) for k in range(count)]
        total = sum(weights)
        edges = [a]
        for w in weights:
            edges.append(edges[-1] + (b - a) * w / total)
        return [(lo + joint / 2.0, hi - joint / 2.0) for lo, hi in zip(edges, edges[1:], strict=False)]

    for lo, hi in run(z0, z1):
        out.append((x1 - width, x1, lo, hi))
    for lo, hi in run(x_face, x1 - width):
        out.append((lo, hi, z0, z0 + width))
        out.append((lo, hi, z1 - width, z1))
    return out


def fireplace(frame: Frame, plan: ShopPlan, *, y0: float = 0.0, height: float | None = None, hearth: bool = True) -> None:
    """One storey of the stack from the floor at ``y0``: the breast, the firebox lined in sooted stone, the lintel, mantel and collar, and with ``hearth`` the flagstone apron and its kerb."""
    x0, x1, z0, z1 = plan.breast
    zc = plan.fire_z
    fz0, fz1, box_h, depth = plan.firebox
    top = y0 + (plan.ground_clear if height is None else height)
    base = y0
    jamb_top = base + box_h + LINTEL
    inner = x0 - depth
    floor_y = base + 0.12
    stone, quoin, dark = 'ashlar_pale', 'ashlar', 'fieldstone_sooted'
    # the breast in dressed stone: a jamb each side of the firebox, the lintel across it and the masonry over it to the ceiling
    frame.box(stone, np.array([x0, base, z0]), EYE, (x1 - x0, jamb_top - base, fz0 - z0), cell=1.0, faces='XzZ')
    frame.box(stone, np.array([x0, base, fz1]), EYE, (x1 - x0, jamb_top - base, z1 - fz1), cell=1.0, faces='XzZ')
    frame.box(stone, np.array([x0, jamb_top, z0]), EYE, (x1 - x0, top - jamb_top, z1 - z0), cell=1.0, faces='XzZ')
    # the lintel: one stone, resting 0.17 on each jamb and standing 0.035 proud of the face
    frame.box('stone_grey', np.array([x0, base + box_h, fz0 - 0.17]), EYE, (x1 - x0 + 0.035, LINTEL, fz1 - fz0 + 0.34), cell=1.0, faces='XyYzZ')
    # the firebox: the tunnel through the breast and 0.45 into the party wall, every face sooted
    frame.quad(dark, (inner, floor_y, fz1), (inner, floor_y, fz0), (inner, base + box_h, fz0), (inner, base + box_h, fz1))
    frame.quad(dark, (inner, floor_y, fz0), (x1, floor_y, fz0), (x1, base + box_h, fz0), (inner, base + box_h, fz0))
    frame.quad(dark, (x1, floor_y, fz1), (inner, floor_y, fz1), (inner, base + box_h, fz1), (x1, base + box_h, fz1))
    frame.quad(dark, (inner, base + box_h, fz0), (x1, base + box_h, fz0), (x1, base + box_h, fz1), (inner, base + box_h, fz1))
    frame.quad('hearth_flag', (inner, floor_y, fz1), (x1 - 0.1, floor_y, fz1), (x1 - 0.1, floor_y, fz0), (inner, floor_y, fz0), u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    # the sill: a stone step from the apron up to the firebox's floor
    apron = base + FLOOR + plan.hearth[4]
    frame.box(quoin, np.array([x1 - 0.1, base, fz0]), EYE, (0.12, floor_y - base, fz1 - fz0), faces='XyYzZ')
    if hearth:
        _apron(frame, plan, base, apron)
    if frame.detail >= 2:
        return
    _soot(frame, x1, zc, jamb_top, top)
    _mantel(frame, plan, base)
    _plinth_and_quoins(frame, plan, base, top)
    _collar(frame, plan, top)
    _scribes(frame, plan, base, top)


def _apron(frame: Frame, plan: ShopPlan, base: float, apron: float) -> None:
    """The flagstone apron before the fire, edged with a kerb of dressed stones set on a dark bed."""
    x0, x1, z0, z1, _rise = plan.hearth
    face = plan.breast[1]
    flag_x = face - 0.02
    frame.quad('hearth_flag', (flag_x, apron, z1 - KERB), (x1 - KERB, apron, z1 - KERB), (x1 - KERB, apron, z0 + KERB), (flag_x, apron, z0 + KERB),
               u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]), offset=(0.31, 0.17))
    if frame.detail >= 2:
        return
    top = apron + 0.015
    # the bed under the kerb shows as a dark joint between its stones
    for rect in ((x1 - KERB, x1, z0, z1), (face, x1 - KERB, z0, z0 + KERB), (face, x1 - KERB, z1 - KERB, z1)):
        frame.box('plain_dark', np.array([rect[0], base, rect[2]]), EYE, (rect[1] - rect[0], top - base - 0.004, rect[3] - rect[2]), faces='XzZ')
    for ax0, ax1, az0, az1 in kerb_stones(plan.hearth, face):
        frame.box('stone_warm', np.array([ax0, base, az0]), EYE, (ax1 - ax0, top - base, az1 - az0), faces='XzZyY', cell=1.0)


def _soot(frame: Frame, x1: float, zc: float, jamb_top: float, top: float) -> None:
    """The soot stain over the opening: three courses narrowing as the smoke rises."""
    y = jamb_top
    for half, rise in ((0.86, 0.3), (0.62, 0.34), (0.4, 0.36)):
        frame.quad('ashlar_sooted', (x1 + 0.008, y, zc + half), (x1 + 0.008, y, zc - half), (x1 + 0.008, min(y + rise, top - 0.4), zc - half), (x1 + 0.008, min(y + rise, top - 0.4), zc + half))
        y += rise
        if y > top - 0.4:
            break


def _mantel(frame: Frame, plan: ShopPlan, base: float) -> None:
    """The mantel: an oak beam across the breast whose ends enter a stone block each, charred where it is nearest the fire."""
    x1, zc = plan.breast[1], plan.fire_z
    y = base + MANTEL_HEIGHT
    span = 0.7
    # the sockets, one at each end
    for sign in (-1.0, 1.0):
        z = zc + sign * (span - 0.15)
        lo, hi = sorted((z, z + sign * 0.26))
        frame.box('stone_grey', np.array([x1 - 0.02, y - 0.08, lo]), EYE, (0.22, 0.32, hi - lo), faces='XyYzZ', cell=1.0)
    frame.box('oak_dark', np.array([x1 - 0.06, y, zc - span]), EYE, (0.2, 0.16, 2 * span), long_axis=2, faces='XyYzZ')
    # the beam's underside and the face under its edge are black from the fire
    frame.box('ws_char', np.array([x1 + 0.139, y - 0.003, zc - span + 0.3]), EYE, (0.003, 0.04, 2 * span - 0.6), faces='X')
    frame.box('ws_char', np.array([x1 - 0.03, y - 0.003, zc - span + 0.3]), EYE, (0.17, 0.003, 2 * span - 0.6), faces='y')


def _plinth_and_quoins(frame: Frame, plan: ShopPlan, base: float, top: float) -> None:
    """A stone plinth round the breast's foot and quoins up its two outer corners, so the stack stands against the plaster as masonry and not as a raw edge."""
    x0, x1, z0, z1 = plan.breast
    fz0, fz1 = plan.firebox[0], plan.firebox[1]
    for lo, hi in ((z0, fz0 - 0.17), (fz1 + 0.17, z1)):
        frame.box('ashlar', np.array([x0, base, lo - 0.03]), EYE, (x1 - x0 + 0.03, 0.12, hi - lo + 0.06), faces='XyYzZ', cell=1.0)
    if frame.detail > 0:
        return
    course = 0.3
    count = int((top - base - 0.2) / course)
    for sign, corner in ((-1.0, z0), (1.0, z1)):
        for k in range(count):
            y = base + 0.12 + k * course
            long_x = k % 2 == 0
            xa = x1 - (0.34 if long_x else 0.17)
            za = corner - sign * (0.17 if long_x else 0.34)
            zb = corner + sign * 0.02
            lo, hi = sorted((za, zb))
            frame.box('ashlar', np.array([xa, y, lo]), EYE, (x1 + 0.02 - xa, course - 0.012, hi - lo), faces='XzZy', cell=1.0)


def _collar(frame: Frame, plan: ShopPlan, top: float) -> None:
    """The stone collar and the iron band where the stack passes the ceiling: three stepped courses under the boards, a band of iron below them and a charred margin on the boards round it."""
    x0, x1, z0, z1 = plan.breast
    steps = 3 if frame.detail == 0 else 1
    for k in range(steps):
        out = COLLAR * (k + 1) / steps
        y = top - 0.06 * (steps - k)
        frame.box('ashlar', np.array([x0, y, z0 - out]), EYE, (x1 - x0 + out, 0.06, z1 - z0 + 2 * out), faces='yXzZ', cell=1.0)
    band = top - 0.3
    for lo, hi in ((z0 - 0.012, z1 + 0.012),):
        frame.box('iron', np.array([x0, band, lo]), EYE, (x1 - x0 + 0.012, 0.04, hi - lo), faces='XzZyY', cell=1.0)
    for sign in (-1.0, 1.0):
        frame.box('iron', np.array([x1 + 0.012, band - 0.015, plan.fire_z + sign * 0.9 - 0.025]), EYE, (0.02, 0.07, 0.05))
    # the boards round the collar are scorched: a margin the collar's width, dark toward the stone
    for a0, b0, a1, b1 in ((x1 + COLLAR, z0 - COLLAR - 0.12, x1 + COLLAR + 0.14, z1 + COLLAR + 0.12), (x0, z0 - COLLAR - 0.14, x1 + COLLAR, z0 - COLLAR),
                           (x0, z1 + COLLAR, x1 + COLLAR, z1 + COLLAR + 0.14)):
        frame.quad('ws_char', (a0, top - 0.004, b0), (a1, top - 0.004, b0), (a1, top - 0.004, b1), (a0, top - 0.004, b1))


def _scribes(frame: Frame, plan: ShopPlan, base: float, top: float) -> None:
    """A narrow oak batten up each side of the stack where it meets the wall, covering the ends of the skirting and the dado rail."""
    x0, _x1, z0, z1 = plan.breast
    for lo in (z0 - 0.055, z1):
        frame.box('oak_dark', np.array([x0, base, lo]), EYE, (0.1, top - base - 0.2, 0.055), long_axis=1, faces='XzZ')
