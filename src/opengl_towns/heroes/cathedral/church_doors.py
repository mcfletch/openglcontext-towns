"""The church's doors: the two leaves of the great doors, the wicket in the left one and the pointed door from the south aisle to the cloister walk.

Each leaf is built once with its origin at the foot of its hinge edge and its outer face toward +z; shut it stands in its opening and open it is turned about
its hinge. The great doors are two storeys high, planks of dark oak bound with silvery straps and studs. The left leaf (as seen from the plaza) has the wicket
cut in it; ``solid`` leaves it filled with the wicket's own door, shut, for the leaf as it is carried round when the great doors stand open.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.cathedral.glazing import hole_quads
from opengl_towns.heroes.cathedral.plan import CathedralPlan, Opening
from opengl_towns.heroes.cathedral.walls import wall_quads
from opengl_towns.heroes.furnishings_base import revolve

__all__ = ['build_great_leaf', 'build_wicket', 'build_cloister_leaf', 'wicket_hole', 'STRAP_ROWS', 'OPEN_ANGLE', 'WICKET_FROM_HINGE']

EYE = np.eye(3)
#: The heights of the nine bands of silver that bind a leaf of the great doors; the picture ``door_silver`` shows them at the same places.
STRAP_ROWS = tuple(0.55 + k * 0.94 for k in range(9))
#: How far the great leaves swing open, in degrees from shut.
OPEN_ANGLE = 92.0
#: How far from the hinge edge of the left leaf the wicket begins.
WICKET_FROM_HINGE = 1.0


def wicket_hole(plan: CathedralPlan) -> list[tuple[float, float]]:
    """The wicket's opening in the left leaf, as ``(u, y)`` with ``u`` measured from the leaf's hinge edge."""
    p = plan.portal
    u0 = WICKET_FROM_HINGE
    return [(u0, 0.0), (u0 + p.wicket_width, 0.0), (u0 + p.wicket_width, p.wicket_height), (u0, p.wicket_height)]


def _leaf_x(side: float, u: float) -> float:
    """The leaf's local ``x`` at distance ``u`` from the hinge: the right leaf runs along -x from its hinge and the left leaf along +x."""
    return -side * u


def build_great_leaf(f: Frame, plan: CathedralPlan, *, side: float, wicket: bool = False, solid: bool = False) -> None:
    """A leaf of the great doors; ``side`` is +1 for the right leaf (hinged at the right jamb seen from the plaza) and -1 for the left.

    ``wicket`` cuts the wicket's opening in the leaf (the left leaf only); ``solid`` fills it with the wicket door, shut.
    """
    p = plan.portal
    w, h, t = p.leaf_width, p.leaf_height, p.leaf_thickness
    hole = wicket_hole(plan) if wicket and not solid else None
    picture = 'door_silver'

    def uv(u: float, y: float, back: bool) -> tuple[float, float]:
        pu = (1.0 - u / w) if side > 0 else (u / w)
        return ((1.0 - pu) if back else pu, 1.0 - y / h)

    for (a, b, c, d) in wall_quads((0.0, w), (0.0, h), [hole] if hole else []):
        corners = [(_leaf_x(side, u), y) for u, y in (a, b, c, d)]
        front = [(x, y, 0.0) for x, y in corners]
        coords = [uv(u, y, False) for u, y in (a, b, c, d)]
        if side > 0:
            f.quad(picture, front[1], front[0], front[3], front[2], uv=[coords[1], coords[0], coords[3], coords[2]])
        else:
            f.quad(picture, *front, uv=coords)
        back = [(x, y, -t) for x, y in corners]
        coords = [uv(u, y, True) for u, y in (a, b, c, d)]
        if side > 0:
            f.quad(picture, back[0], back[1], back[2], back[3], uv=coords)
        else:
            f.quad(picture, back[1], back[0], back[3], back[2], uv=[coords[1], coords[0], coords[3], coords[2]])
    # the edges: hinge, free edge, top and bottom, and the reveal of the wicket's opening
    hinge_x, free_x = 0.0, _leaf_x(side, w)
    lo, hi = sorted((hinge_x, free_x))
    f.box('door_oak', np.array([lo, 0.0, -t]), EYE, (hi - lo, h, t), faces='xXYy', long_axis=1)
    if hole:
        x0, x1 = sorted((_leaf_x(side, hole[0][0]), _leaf_x(side, hole[1][0])))
        f.box('door_oak', np.array([x0, 0.0, -t]), EYE, (x1 - x0, hole[2][1], t), faces='xXY', long_axis=1)
    if f.detail >= 2:
        return
    # the straps stand a little proud of the planks, and the studs on them
    for y in STRAP_ROWS:
        for lo_u, hi_u in ((0.0, w),) if not hole or y > hole[2][1] + 0.1 else ((0.0, hole[0][0]), (hole[1][0], w)):
            x0, x1 = sorted((_leaf_x(side, lo_u), _leaf_x(side, hi_u)))
            f.box('silver', np.array([x0, y - 0.06, 0.0]), EYE, (x1 - x0, 0.12, 0.02), faces='xXyYZ')
    if f.detail == 0:
        for y in STRAP_ROWS:
            if hole and y < hole[2][1] + 0.1:
                continue
            for k in range(8):
                u = 0.22 + k * (w - 0.44) / 7.0
                revolve(f, 'silver', (_leaf_x(side, u), y, 0.02), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.01), (0.025, 0.035), (0.0, 0.04)], 6, axis=(0.0, 0.0, 1.0))
        # the hinge straps reach out over the jamb
        for y in STRAP_ROWS[1::2]:
            x = _leaf_x(side, -0.25)
            lo_x, hi_x = sorted((x, hinge_x))
            f.box('silver', np.array([lo_x, y - 0.07, 0.0]), EYE, (hi_x - lo_x, 0.14, 0.03))
    if solid and wicket:
        _wicket_filling(f, plan, side)


def _wicket_filling(f: Frame, plan: CathedralPlan, side: float) -> None:
    """The wicket door shut in the left leaf, as part of the leaf's own mesh."""
    p = plan.portal
    hole = wicket_hole(plan)
    t = p.leaf_thickness
    x0, x1 = sorted((_leaf_x(side, hole[0][0]), _leaf_x(side, hole[1][0])))
    f.box('door_oak', np.array([x0 + 0.01, 0.0, -t + 0.02]), EYE, (x1 - x0 - 0.02, hole[2][1] - 0.02, t - 0.04), faces='xXyYzZ', long_axis=1)
    for y in (0.4, 1.0, 1.7):
        f.box('silver', np.array([x0 + 0.01, y - 0.05, 0.0]), EYE, (x1 - x0 - 0.02, 0.1, 0.02))
    f.box('silver', np.array([(x0 + x1) / 2.0 - 0.06, 1.05, 0.0]), EYE, (0.12, 0.12, 0.05))


def build_wicket(f: Frame, plan: CathedralPlan) -> None:
    """The wicket door: oak planks with three silver straps and an iron ring, hinged at its left edge seen from the plaza, so its origin is at the foot of its hinge edge and it runs along +x."""
    p = plan.portal
    w, h, t = p.wicket_width - 0.04, p.wicket_height - 0.02, p.leaf_thickness - 0.06
    f.box('door_oak', np.array([0.0, 0.0, -t]), EYE, (w, h, t), long_axis=1)
    for y in (0.4, 1.0, 1.7):
        f.box('silver', np.array([0.0, y - 0.05, 0.0]), EYE, (w, 0.1, 0.02), faces='xXyYZ')
    if f.detail >= 2:
        return
    # the strap hinges reach back over the leaf, a ring hangs from a plate at the free edge
    f.box('silver', np.array([w - 0.16, 1.0, 0.0]), EYE, (0.12, 0.12, 0.05))
    if f.detail == 0:
        for k in range(10):
            a = 2.0 * math.pi * k / 10.0
            f.box('silver', np.array([w - 0.1 + 0.07 * math.cos(a) - 0.01, 0.98 + 0.07 * math.sin(a) - 0.01, 0.04]), EYE, (0.02, 0.02, 0.025))
        for y in (0.4, 1.0, 1.7):
            for k in range(4):
                f.box('silver', np.array([0.12 + k * 0.2 - 0.02, y - 0.02, 0.02]), EYE, (0.04, 0.04, 0.02))


def cloister_outline(plan: CathedralPlan) -> list[tuple[float, float]]:
    """The cloister door's opening as ``(u, y)`` from the hinge edge: the plan's pointed door, measured from one jamb."""
    door = plan.cloister_door()
    return [(s + door.width / 2.0, t) for s, t in door.outline(10)]


def build_cloister_leaf(f: Frame, plan: CathedralPlan) -> None:
    """The cloister door: one pointed leaf of oak planks bound with iron, hinged at the right jamb seen from outside, running along -x from the hinge, its outer face toward +z."""
    door: Opening = plan.cloister_door()
    w, t = door.width, 0.1
    outline = cloister_outline(plan)
    for (a, b, c, d) in hole_quads(outline):
        pts = [(-u, y) for u, y in (a, b, c, d)]
        # the leaf stands in its pointed jamb, planks running up it
        f.quad('door_oak', (pts[1][0], pts[1][1], 0.0), (pts[0][0], pts[0][1], 0.0), (pts[3][0], pts[3][1], 0.0), (pts[2][0], pts[2][1], 0.0))
        f.quad('door_oak', (pts[0][0], pts[0][1], -t), (pts[1][0], pts[1][1], -t), (pts[2][0], pts[2][1], -t), (pts[3][0], pts[3][1], -t))
    if f.detail >= 2:
        return
    for y in (0.45, 1.3, 2.05):
        f.box('iron', np.array([-w, y - 0.07, 0.0]), EYE, (w, 0.14, 0.02), faces='xXyYZ')
    f.box('iron', np.array([-0.35, 1.05, 0.0]), EYE, (0.1, 0.18, 0.05))
    if f.detail == 0:
        for k in range(6):
            f.box('iron', np.array([-0.2 - k * 0.24 - 0.02, 1.28, 0.02]), EYE, (0.04, 0.04, 0.02))
