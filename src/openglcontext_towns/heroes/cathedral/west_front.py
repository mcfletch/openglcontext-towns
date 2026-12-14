"""The west front between the towers: the great portal, the rose window and the gable, from outside.

The portal is a pointed opening that steps in through four orders to the leaves, each order a flat ring face joined by a reveal to the next, with a roll
moulding on the edge of every ring. The door opening is square-headed under a lintel; over it the tympanum is carved with the goddess. The frame is the
church's: the west face is the plane ``z = 0``, the middle section spans ``x`` from the north tower's inner face to the south tower's.
:func:`build_west_openings` draws the part of the front that is seen from inside the church.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import glazing, lace, mouldings, tracery
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan, Opening
from openglcontext_towns.heroes.cathedral.walls import Outline, draw_ring, lining, skin, wall_frame
from openglcontext_towns.heroes.furnishings_base import face, revolve
from openglcontext_towns.heroes.tavern.exterior_trim import carved_quad
from openglcontext_towns.parts import WallFrame

__all__ = ['build_west_front', 'build_west_openings', 'portal_outline', 'front_wall', 'RING_STEP', 'GABLE_APEX', 'portal_reach']

MARBLE, PLINTH, CARVED = 'marble_white', 'marble_plinth', 'marble_carved'
#: The depth of each step of the portal, in metres.
RING_STEP = 0.22
#: The height of the apex of the gable over the front.
GABLE_APEX = 31.6
PLINTH_HEIGHT = 0.9


def front_wall(plan: CathedralPlan) -> WallFrame:
    """The west face between the towers: ``s`` from the north tower's inner face (0) to the south tower's, the normal facing the plaza."""
    return wall_frame((-plan.nave_half, 0.0, 0.0), (1.0, 0.0, 0.0))


def portal_outline(plan: CathedralPlan, order: int) -> list[tuple[float, float]]:
    """The outline of the opening of ``order`` (0 is the door's own, the highest is the outermost), in the front's ``s`` and ``t``."""
    arch = plan.portal.order_arch(order)
    shift = plan.nave_half
    return [(s + shift, t) for s, t in Opening('order', 0.0, arch.span, 0.0, arch.spring, arch.rise).outline(16)]


def _shifted(outline: Outline, ds: float) -> list[tuple[float, float]]:
    return [(s + ds, t) for s, t in outline]


def build_west_front(f: Frame, plan: CathedralPlan) -> None:
    """The middle of the west front at the detail ``f.detail``."""
    wall = front_wall(plan)
    width = 2.0 * plan.nave_half
    p = plan.portal
    outer = portal_outline(plan, p.orders)
    rose = _shifted(plan.rose.outline(), plan.nave_half)
    if f.detail >= 2:
        skin(f, plan.look.wall, wall, (0.0, width), (0.0, plan.cornice), [], cell=6.0)
        _gable(f, plan, wall)
        glazing.glaze(f, wall, rose, 'glass_leaded', 0.02, outside='glass_leaded')
        f.quad('stair_dark', wall.at(plan.nave_half - 2.0, 0.0, 0.03), wall.at(plan.nave_half + 2.0, 0.0, 0.03), wall.at(plan.nave_half + 2.0, 8.6, 0.03), wall.at(plan.nave_half - 2.0, 8.6, 0.03))
        return
    skin(f, PLINTH, wall, (0.0, width), (0.0, PLINTH_HEIGHT), [outer])
    skin(f, plan.look.wall, wall, (0.0, width), (PLINTH_HEIGHT, plan.cornice), [outer, rose], cell=3.0)
    _portal(f, plan, wall)
    if plan.look.lace:
        around = tracery.portal_lace(p.outer.offset(0.1), PLINTH_HEIGHT, portal_reach(plan))
        tracery.dress(f, wall, tracery.shifted(around, plan.nave_half), 0.09, thickness=0.14, back=False)
    _rose(f, plan, wall, rose)
    _gable(f, plan, wall)
    reach = p.outer.span / 2.0 + 0.05
    for s0, s1 in ((0.0, plan.nave_half - reach), (plan.nave_half + reach, width)):
        mouldings.along_wall(f, 'marble_plinth', wall, s0, s1, PLINTH_HEIGHT, mouldings.PLINTH_CAP, caps=False)
    mouldings.along_wall(f, CARVED, wall, 0.0, width, 14.9, mouldings.STRING, caps=False)
    carved_quad(f, wall.at(0.0, 15.05, 0.0), wall.at(width, 15.05, 0.0), wall.up, 0.34, material='relief_leaves', tile=1.0, normal=wall.normal, lift=0.0)
    mouldings.along_wall(f, CARVED, wall, 0.0, width, 15.45, mouldings.STRING, caps=False)
    mouldings.along_wall(f, CARVED, wall, 0.0, width, plan.cornice, mouldings.CORNICE, caps=False)
    carved_quad(f, wall.at(0.0, plan.cornice - 0.55, 0.0), wall.at(width, plan.cornice - 0.55, 0.0), wall.up, 0.2, material='relief_leaves', tile=1.0, normal=wall.normal, lift=0.125)


def build_west_openings(f: Frame, plan: CathedralPlan) -> None:
    """What the church sees of the west front from inside: the passage behind the great doors and the rose window."""
    wall = front_wall(plan)
    _passage(f, plan, wall)
    _rose_light(f, plan, wall, _shifted(plan.rose.outline(), plan.nave_half))


def _portal(f: Frame, plan: CathedralPlan, wall: WallFrame) -> None:
    """The stepped orders, the lintel, the tympanum and the passage to the inside."""
    p = plan.portal
    outlines = [portal_outline(plan, k) for k in range(p.orders + 1)]
    for j in range(1, p.orders + 1):
        outer, inner = outlines[p.orders + 1 - j], outlines[p.orders - j]
        lining(f, MARBLE, wall, outer, -RING_STEP * (j - 1), -RING_STEP * j, skip_sill=True)
        draw_ring(f, MARBLE, wall, outer, inner, -RING_STEP * j)
        if f.detail == 0:
            mouldings.around(f, CARVED, wall, inner, mouldings.ARCHIVOLT, depth=-RING_STEP * j, grow=0.02)
    inner_depth = -RING_STEP * p.orders
    lining(f, MARBLE, wall, outlines[0], inner_depth, p.leaf_z - 0.02, skip_sill=True)
    _passage(f, plan, wall)
    axes = np.stack([wall.right, wall.up, wall.normal])
    left = plan.nave_half - p.width / 2.0
    # the lintel and the carved tympanum over it
    lintel = 0.36
    f.box(CARVED, wall.at(left - 0.02, p.leaf_height, p.leaf_z - 0.02), axes, (p.width + 0.04, lintel, 0.4), faces='xXyYZ', long_axis=0)
    _tympanum(f, plan, wall, inner_depth + 0.04, lintel)
    if f.detail >= 1:
        return
    _jamb_niches(f, plan)
    # the shafts at the jambs of the innermost orders, with their capitals
    for side in (-1.0, 1.0):
        for k in range(1, 3):
            x = plan.nave_half + side * (p.width / 2.0 + p.order_width * k - 0.02)
            z = -RING_STEP * (p.orders + 1 - k) + 0.07
            revolve(f, CARVED, (x - plan.nave_half, 0.0, z), [(0.0, 0.0), (0.09, 0.0), (0.09, 0.25), (0.06, 0.3), (0.06, p.leaf_height - 0.25), (0.09, p.leaf_height - 0.2), (0.11, p.leaf_height), (0.0, p.leaf_height)], 8)


def _passage(f: Frame, plan: CathedralPlan, wall: WallFrame) -> None:
    """The way through the wall behind the leaves, seen from inside: its lining, and the threshold with the worn step before the doors."""
    p = plan.portal
    left, right = plan.nave_half - p.width / 2.0, plan.nave_half + p.width / 2.0
    lining(f, MARBLE, wall, [(left, 0.0), (right, 0.0), (right, p.leaf_height), (left, p.leaf_height)], p.leaf_z, -plan.west_wall, skip_sill=True)
    axes = np.stack([wall.right, wall.up, wall.normal])
    f.box(PLINTH, wall.at(left - 0.1, 0.0, -plan.west_wall), axes, (p.width + 0.2, 0.05, plan.west_wall + 0.6), faces='xXyYzZ')


def _jamb_niches(f: Frame, plan: CathedralPlan) -> None:
    """A pedestal under, and a canopy over, each of the portal's jamb figures."""
    eye = np.eye(3)
    for x, _y, z, _yaw in plan.portal_statues():
        f.box(CARVED, np.array([x - 0.2, 0.0, z - 0.14]), eye, (0.4, 0.7, 0.34), long_axis=1)
        f.box(CARVED, np.array([x - 0.21, 3.1, z - 0.14]), eye, (0.42, 0.14, 0.34), long_axis=0)
        apex = np.array([x, 3.55, z + 0.03])
        base = [np.array([x - 0.21, 3.24, z - 0.14]), np.array([x + 0.21, 3.24, z - 0.14]), np.array([x + 0.21, 3.24, z + 0.2]), np.array([x - 0.21, 3.24, z + 0.2])]
        for k in range(4):
            a, b = base[k], base[(k + 1) % 4]
            face(f, CARVED, [a, b, apex], (a + b) / 2.0 - np.array([x, 3.24, z + 0.03]) + np.array([0.0, 0.4, 0.0]))


def _tympanum(f: Frame, plan: CathedralPlan, wall: WallFrame, depth: float, lintel: float) -> None:
    """The panel in the arch over the lintel, cut to the arch in strips: a carving of the goddess, or in the elvish church silver tracery
    over a painted sky."""
    p = plan.portal
    arch = p.order_arch(0)
    base = p.leaf_height + lintel
    top = arch.crown
    outline = [(plan.nave_half + s, t) for s, t in Opening('t', 0.0, arch.span, p.leaf_height, arch.spring, arch.rise).outline(16)]
    for (a, b, c, d) in glazing.hole_quads(outline):
        if min(a[1], b[1], c[1], d[1]) < base - 1e-9:
            a, b, c, d = (a[0], max(a[1], base)), (b[0], max(b[1], base)), c, d
        corners = [wall.at(*q, depth) for q in (a, b, c, d)]

        if plan.look.lace:
            f.quad('vault_plaster', *[tuple(x) for x in corners], u_axis=wall.right, v_up=wall.up)
            continue

        def uv(q: tuple[float, float]) -> tuple[float, float]:
            return ((q[0] - (plan.nave_half - arch.span / 2.0)) / arch.span, (top - q[1]) / (top - p.leaf_height))

        f.quad('relief_goddess', *[tuple(x) for x in corners], uv=[uv(q) for q in (a, b, c, d)])
    if plan.look.lace:
        lacing = tracery.head_lace(arch, base + tracery.PENDANT, bar=0.1)
        tracery.dress(f, wall, tracery.shifted(lacing, plan.nave_half), depth + 0.04, material='silver', thickness=0.06, back=False)


def _rose(f: Frame, plan: CathedralPlan, wall: WallFrame, rose: Outline) -> None:
    """The rose window: lining, glass, ring and spokes of tracery, and a roll moulding round it."""
    _rose_light(f, plan, wall, rose)
    if plan.look.lace:
        lace.wheel(f, wall, (plan.nave_half, plan.rose.spring), plan.rose.width / 2.0 - 0.03, -plan.west_wall / 2.0 + 0.1)
    if f.detail < 1:
        _rose_surround(f, wall, rose)


def _rose_light(f: Frame, plan: CathedralPlan, wall: WallFrame, rose: Outline) -> None:
    """The rose as both sides of the wall see it: its lining, its glass and, in the gothic church, the stone rings and spokes that cross the glass."""
    thickness = plan.west_wall
    lining(f, MARBLE, wall, rose, 0.0, -thickness)
    glazing.glaze(f, wall, rose, plan.rose.glass, -thickness / 2.0)
    centre = (plan.nave_half, plan.rose.spring)
    r = plan.rose.width / 2.0
    if plan.look.lace or f.detail >= 1:
        return
    for radius in (r * 0.97, r * 0.62, r * 0.22):
        glazing.oculus(f, CARVED, wall, centre, radius, -thickness / 2.0, sides=24, bar=0.09)
    axes = np.stack([wall.right, wall.up, wall.normal])
    spokes = 12
    for k in range(spokes):
        a = 2.0 * math.pi * k / spokes
        p0 = np.array([centre[0] + r * 0.22 * math.cos(a), centre[1] + r * 0.22 * math.sin(a)])
        p1 = np.array([centre[0] + r * 0.97 * math.cos(a), centre[1] + r * 0.97 * math.sin(a)])
        length = float(np.linalg.norm(p1 - p0))
        c, s = math.cos(a), math.sin(a)
        local = np.array([c * axes[0] + s * axes[1], -s * axes[0] + c * axes[1], axes[2]])
        mid = (p0 + p1) / 2.0
        origin = wall.at(mid[0], mid[1], -thickness / 2.0) - local[0] * length / 2.0 - local[1] * 0.04 - local[2] * 0.14
        f.box(CARVED, origin, local, (length, 0.08, 0.28), long_axis=0)


def _rose_surround(f: Frame, wall: WallFrame, rose: Outline) -> None:
    mouldings.around(f, CARVED, wall, rose, mouldings.ARCHIVOLT, closed=True)
    mouldings.around(f, CARVED, wall, rose, mouldings.HOOD, closed=True, grow=0.26)


def portal_reach(plan: CathedralPlan) -> float:
    """How far the elvish portal's lace spreads beyond the outermost order, in the room the front leaves it."""
    return min(1.3, plan.nave_half - plan.portal.outer.span / 2.0 - 0.1)


def _gable_lace(f: Frame, plan: CathedralPlan, wall: WallFrame) -> None:
    """A wheel of tracery in the gable, as large as its triangle holds, and a row of leaves up each slope."""
    half, rise = plan.nave_half, GABLE_APEX - plan.cornice
    radius = half * rise / (half + math.hypot(half, rise))
    tracery.dress(f, wall, tracery.wheel_lace((half, plan.cornice + radius), radius * 0.86, petals=8), 0.07, thickness=0.1, back=False)
    for start, end in (((0.0, plan.cornice), (half, GABLE_APEX)), ((half, GABLE_APEX), (2.0 * half, plan.cornice))):
        tracery.dress(f, wall, tracery.crest_lace(start, end), 0.0, thickness=0.1)


def _gable(f: Frame, plan: CathedralPlan, wall: WallFrame) -> None:
    """The gable over the front: a marble triangle with a coping along its slopes and a gilt star at the apex."""
    left, right, mid = wall.at(0.0, plan.cornice, 0.0), wall.at(2.0 * plan.nave_half, plan.cornice, 0.0), wall.at(plan.nave_half, GABLE_APEX, 0.0)
    face(f, MARBLE, [left, right, mid], wall.normal, u_axis=wall.right, v_up=wall.up)
    if f.detail >= 2:
        return
    if plan.look.lace:
        _gable_lace(f, plan, wall)
    for a, b in ((left, mid), (mid, right)):
        mouldings.curve(f, CARVED, [a, b], wall.normal * 0.0 + np.array([0.0, 0.0, 1.0]), mouldings.COPING)
    f.box('gilt', mid + np.array([-0.07, 0.0, -0.07]), np.eye(3), (0.14, 0.5, 0.14))
