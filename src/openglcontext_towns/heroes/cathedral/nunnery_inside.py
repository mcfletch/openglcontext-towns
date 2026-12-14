"""The inside of the nunnery: limewashed walls on a stained skirting, scrubbed plank and flag floors worn along the ways people walk, exposed beams, the hall's stair, the hearths and the stairwell's rail.

Each floor is one shell, drawn at two levels of detail (0 and 1) in the range's frame. A wall is drawn from the room's side by a
:class:`~openglcontext_towns.heroes.cathedral.nunnery_walls.Face` whose normal points into the room, with the plan's openings cut in the same place as in the
outer face, so a window or a door is the same hole seen from either side. The reveal of an opening through the outer wall belongs to the exterior;
the reveal of an opening through a partition is drawn here, once.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, UPPER, NunneryPlan
from openglcontext_towns.heroes.cathedral.nunnery_plan import Opening as PlanOpening
from openglcontext_towns.heroes.cathedral.nunnery_walls import (
    Face,
    axes_of,
    lining,
    outer_face,
    partition_faces,
    plane,
)
from openglcontext_towns.heroes.trim import ARCHITRAVE, SKIRTING, line, opening
from openglcontext_towns.parts import EYE, Opening, beam

__all__ = ['build_ground_shell', 'build_upper_shell', 'cut_rect']

WALL = 'nun_limewash'
FLAGS = ('hall', 'kitchen', 'larder')
UP = np.array([0.0, 1.0, 0.0])
#: The breadth of a worn path and the shades its strips go through, edge to middle.
WORN_STRIPS = (0.84, 0.92, 1.0, 0.92, 0.84)
#: The height the ground floor is drawn at: a centimetre above the ground the site lays outside.
GROUND_FLOOR = 0.01


def cut_rect(x0: float, x1: float, z0: float, z1: float, holes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """The rectangle ``x0..x1`` by ``z0..z1`` less each hole, as the rectangles that remain."""
    pieces = [(x0, x1, z0, z1)]
    for hx0, hx1, hz0, hz1 in holes:
        left: list[tuple[float, float, float, float]] = []
        for a, b, c, d in pieces:
            if hx1 <= a or hx0 >= b or hz1 <= c or hz0 >= d:
                left.append((a, b, c, d))
                continue
            cuts = ((a, hx0, c, d), (hx1, b, c, d), (max(a, hx0), min(b, hx1), c, hz0), (max(a, hx0), min(b, hx1), hz1, d))
            left += [piece for piece in cuts if piece[1] > piece[0] and piece[3] > piece[2]]
        pieces = left
    return pieces


def _runs(length: float, openings: list[Opening], height: float, margin: float = 0.0) -> list[tuple[float, float]]:
    """The stretches of a wall at ``height`` that no opening crosses."""
    out, start = [], 0.0
    for o in sorted(openings, key=lambda o: o.s0):
        if o.t0 - 0.01 <= height <= o.t1 + 0.01:
            if o.s0 - margin > start:
                out.append((start, o.s0 - margin))
            start = max(start, o.s1 + margin)
    if length > start:
        out.append((start, length))
    return out


def _face(frame: Frame, plan: NunneryPlan, face: Face, openings: list[PlanOpening], level: int, *, reveal: float | None = None) -> None:
    """One wall face of ``level`` from the floor to the beams: plaster with its openings cut, a skirting, and a casing round each opening.

    ``reveal`` is the thickness of the wall where the lining of its openings is drawn from this face (a partition's).
    """
    base = plan.floor_height(level)
    height = plan.clear(level)
    cut = face.openings(openings, base)
    plane(frame, WALL, face, 0.0, height, cut)
    n = face.wall.normal
    if reveal is not None:
        for plan_opening, o in zip(openings, cut, strict=True):
            lining(frame, WALL, face, o, reveal, sill=plan_opening.kind != 'door')
    if frame.detail >= 1:
        return
    for a, b in _runs(face.length, cut, 0.0, 0.08):
        if b - a > 0.05:
            line(frame, 'oak_dark', face.wall.at(a, 0.0, 0.0).tolist(), face.wall.at(b, 0.0, 0.0).tolist(), SKIRTING, n.tolist())
    for plan_opening, o in zip(openings, cut, strict=True):
        if plan_opening.kind == 'hearth':
            continue
        opening(frame, 'oak_dark', face.wall, o.s0, o.t0, o.s1, o.t1, ARCHITRAVE, offset=0.0, sill=plan_opening.kind != 'door')
        if plan_opening.kind in ('window', 'slit', 'hatch'):
            # a board across the foot of the reveal, worn pale along its front edge
            frame.box('oak_dark', face.wall.at(o.s0 - 0.04, o.t0 - 0.0, -0.3), axes_of(face), (o.s1 - o.s0 + 0.08, 0.035, 0.36), faces='xXyYzZ')


def _outer_walls(frame: Frame, plan: NunneryPlan, level: int) -> None:
    base = plan.floor_height(level)
    for name in ('north', 'south', 'west', 'east'):
        face = outer_face(plan, name, inside=True, base=base)
        _face(frame, plan, face, plan.openings_in(name, level), level)


def _partitions(frame: Frame, plan: NunneryPlan, level: int) -> None:
    """Both faces of every partition of ``level``; the first face draws the lining of its openings."""
    base = plan.floor_height(level)
    for wall in plan.walls(level):
        if wall.level != level:
            continue
        positive, negative = partition_faces(wall, base)
        openings = plan.openings_in(wall.name, level)
        _face(frame, plan, positive, openings, level, reveal=wall.thickness)
        _face(frame, plan, negative, openings, level, reveal=None)


def _floor(frame: Frame, material: str, x0: float, x1: float, z0: float, z1: float, y: float) -> None:
    frame.quad(material, (x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0), cell=3.0, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))


def _thresholds(frame: Frame, plan: NunneryPlan, level: int) -> None:
    """The board in each doorway of a partition of ``level``, which floors the thickness of the wall between the two rooms."""
    y = GROUND_FLOOR if level == GROUND else plan.floor_height(level)
    for wall in plan.walls(level):
        if wall.level != level:
            continue
        for o in plan.openings_in(wall.name, level):
            if o.kind != 'door':
                continue
            along = (o.centre - o.width / 2.0, o.centre + o.width / 2.0)
            across = (wall.pos - wall.thickness / 2.0, wall.pos + wall.thickness / 2.0)
            (x0, x1), (z0, z1) = (along, across) if wall.axis == 'x' else (across, along)
            _floor(frame, 'oak_weathered', x0, x1, z0, z1, y)


def _ceiling(frame: Frame, plan: NunneryPlan, level: int, x0: float, x1: float, z0: float, z1: float, *, hole: tuple[float, float, float, float] | None = None, spacing: float = 1.5) -> None:
    """Limewashed boards seen from below with a row of oak beams across the room (along x) and, in a wide room, a summer beam down the middle (along z); ``hole`` is left open."""
    y = plan.floor_height(level) + plan.clear(level)
    for a, b, c, d in cut_rect(x0, x1, z0, z1, [] if hole is None else [hole]):
        frame.quad(WALL, (a, y, c), (b, y, c), (b, y, d), (a, y, d), cell=3.0, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, 1.0]))
    step = spacing if frame.detail == 0 else spacing * 2.0
    count = max(1, round((z1 - z0) / step))
    for k in range(count):
        z = z0 + (k + 0.5) * (z1 - z0) / count
        if hole is not None and hole[2] - 0.1 <= z <= hole[3] + 0.1:
            segments = [(x0, hole[0])]
        else:
            segments = [(x0, x1)]
        for a, b in segments:
            beam(frame, 'oak_dark', np.array([a, y - 0.12, z]), np.array([b, y - 0.12, z]), 0.17, 0.24, -UP)
    if frame.detail == 0 and x1 - x0 > 5.0 and z1 - z0 > 4.0:
        beam(frame, 'oak_dark', np.array([(x0 + x1) / 2.0, y - 0.15, z0]), np.array([(x0 + x1) / 2.0, y - 0.15, z1]), 0.24, 0.3, -UP)


def _worn(frame: Frame, material: str, plan: NunneryPlan, level: int) -> None:
    """The floor polished where people walk: five strips along each way of the plan, lightest in the middle."""
    y = (GROUND_FLOOR if level == GROUND else plan.floor_height(level)) + 0.004
    for lane in plan.lanes(level):
        for (ax, az), (bx, bz) in lane.segments():
            dx, dz = bx - ax, bz - az
            length = float(np.hypot(dx, dz))
            if length < 1e-6:
                continue
            ux, uz = dx / length, dz / length
            px, pz = -uz, ux
            width = 0.2
            for k, shade in enumerate(WORN_STRIPS):
                off0, off1 = (k - 2.5) * width, (k - 1.5) * width
                a0, a1 = (ax + px * off0, az + pz * off0), (ax + px * off1, az + pz * off1)
                b0, b1 = (bx + px * off0, bz + pz * off0), (bx + px * off1, bz + pz * off1)
                frame.quad(material, (a0[0], y, a0[1]), (b0[0], y, b0[1]), (b1[0], y, b1[1]), (a1[0], y, a1[1]), color=(shade, shade, shade), u_axis=np.array([1.0, 0.0, 0.0]),
                           v_up=np.array([0.0, 0.0, -1.0]))


def _hearth(frame: Frame, plan: NunneryPlan) -> None:
    """Each fireplace: a recess through the wall's thickness and into its stack, sooted stone, a raised hearth and an apron, an oak mantel beam and a shelf above it."""
    for h in plan.hearths():
        x = plan.x_in
        back = plan.x_out + h.stack_out - 0.2
        z0, z1 = h.z - h.width / 2.0, h.z + h.width / 2.0
        up = h.height
        y = h.floor
        for z, want in ((z0, 1.0), (z1, -1.0)):
            pts = [(x, 0.0, z), (back, 0.0, z), (back, up, z), (x, up, z)] if want > 0 else [(back, 0.0, z), (x, 0.0, z), (x, up, z), (back, up, z)]
            frame.quad('fieldstone_sooted', *pts, cell=2.0)
        frame.quad('fieldstone_sooted', (back, 0.0, z0), (back, 0.0, z1), (back, up, z1), (back, up, z0), cell=2.0)
        frame.quad('scorch', (x, up, z0), (back, up, z0), (back, up, z1), (x, up, z1))
        frame.quad('hearth_flag', (x - 0.0, y, z1), (back, y, z1), (back, y, z0), (x, y, z0), u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
        if frame.detail >= 1:
            continue
        # the raised apron before the fire
        frame.box('hearth_flag', np.array([x - 0.45, 0.0, z0 - 0.12]), EYE, (0.45, y, z1 - z0 + 0.24), faces='xYzZ')
        # the mantel beam over the opening and the shelf on it, and the corbels under its ends
        frame.box('oak_dark', np.array([x - 0.16, up, z0 - 0.25]), EYE, (0.16, 0.24, z1 - z0 + 0.5), faces='xXyYzZ', long_axis=2)
        frame.box('oak_mid', np.array([x - 0.26, up + 0.24, z0 - 0.35]), EYE, (0.26, 0.05, z1 - z0 + 0.7), faces='xXyYzZ', long_axis=2)
        for z in (z0 - 0.25, z1 + 0.09):
            frame.box('stone_warm', np.array([x - 0.1, up - 0.3, z]), EYE, (0.1, 0.3, 0.16), faces='xyYzZ')


def _stair(frame: Frame, plan: NunneryPlan) -> None:
    """The hall's stair: solid oak treads with a worn path and a darker foot, a string and a rail on the room side."""
    stair = plan.stair
    x0, x1 = stair.x0, stair.x1
    for n in range(1, stair.treads + 1):
        za, zb = stair.tread_z(n)
        top = stair.tread_top(n)
        frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (x1 - x0, top - 0.035, za - zb), faces='xzZ', long_axis=2)
        frame.box('oak_mid', np.array([x0, top - 0.035, zb]), EYE, (x1 - x0, 0.035, za - zb + 0.03), faces='xyYzZ', long_axis=0)
    if frame.detail >= 1:
        return
    rise_total = stair.total_rise
    # a dark stain on the lowest treads, where wet boots stand
    for n in range(1, min(8, stair.treads) + 1):
        za, zb = stair.tread_z(n)
        top = stair.tread_top(n)
        frame.quad('stain', (x0 + 0.2, top + 0.003, za), (x1 - 0.2, top + 0.003, za), (x1 - 0.2, top + 0.003, zb), (x0 + 0.2, top + 0.003, zb))
    # the string along the room side, and a rail on posts
    a = np.array([x0 - 0.02, 0.0, stair.foot])
    b = np.array([x0 - 0.02, rise_total - stair.rise, stair.top])
    beam(frame, 'oak_dark', a + np.array([0.0, 0.1, 0.0]), b + np.array([0.0, 0.1, 0.0]), 0.04, 0.3, UP, both_sides=True)
    rail = 0.95
    for k in range(0, stair.treads + 1, 3):
        za = stair.foot - k * stair.going
        top = stair.height_at(za - 0.01) if k else 0.0
        frame.box('oak_dark', np.array([x0 - 0.05, top, za - 0.04]), EYE, (0.07, rail + 0.1, 0.07), long_axis=1)
    beam(frame, 'oak_mid', a + np.array([0.0, rail + 0.1, 0.0]), b + np.array([0.0, rail + 0.1, 0.0]), 0.07, 0.07, UP)


def _stairwell_edges(frame: Frame, plan: NunneryPlan) -> None:
    """The thickness of the floor round the stairwell, and the rail along its two open edges."""
    x0, x1, z0, z1 = plan.stairwell
    low, top = plan.ground_clear, plan.floor_up
    for p, q in (((x0, z1), (x0, z0)), ((x0, z0), (x1, z0)), ((x1, z1), (x0, z1))):
        frame.quad('oak_weathered', (p[0], low, p[1]), (q[0], low, q[1]), (q[0], top, q[1]), (p[0], top, p[1]))
    if frame.detail >= 2:
        return
    rail = 1.0
    posts = [(x0, z1), (x0, (z0 + z1) / 2.0), (x0, z0 + 0.04)]
    for x, z in posts:
        frame.box('oak_dark', np.array([x - 0.04, top, z - 0.04]), EYE, (0.08, rail, 0.08), long_axis=1)
    beam(frame, 'oak_mid', np.array([x0, top + rail, z0 + 0.04]), np.array([x0, top + rail, z1]), 0.07, 0.07, UP)
    if frame.detail == 0:
        beam(frame, 'oak_dark', np.array([x0, top + 0.5, z0 + 0.04]), np.array([x0, top + 0.5, z1]), 0.04, 0.04, UP)
        for z in np.linspace(z0 + 0.2, z1 - 0.2, 6):
            frame.box('oak_dark', np.array([x0 - 0.015, top, z - 0.015]), EYE, (0.03, rail, 0.03), long_axis=1)
    beam(frame, 'oak_mid', np.array([x0, top + rail, z1]), np.array([x1, top + rail, z1]), 0.07, 0.07, UP)
    frame.box('oak_dark', np.array([x1 - 0.08, top, z1 - 0.04]), EYE, (0.08, rail, 0.08), long_axis=1)


def build_ground_shell(frame: Frame, plan: NunneryPlan) -> None:
    """The ground floor's shell at ``frame.detail`` 0 or 1."""
    _outer_walls(frame, plan, GROUND)
    _partitions(frame, plan, GROUND)
    for room in plan.level_rooms(GROUND):
        flags = room.name in FLAGS
        _floor(frame, 'nun_flags' if flags else 'nun_planks', room.x0, room.x1, room.z0, room.z1, GROUND_FLOOR)
        hole = plan.stairwell if room.name == 'hall' else None
        _ceiling(frame, plan, GROUND, room.x0, room.x1, room.z0, room.z1, hole=hole, spacing=1.4)
    _thresholds(frame, plan, GROUND)
    if frame.detail == 0:
        _worn(frame, 'nun_planks_worn', plan, GROUND)
    _hearth(frame, plan)
    _stair(frame, plan)


def build_upper_shell(frame: Frame, plan: NunneryPlan) -> None:
    """The upper floor's shell at ``frame.detail`` 0 or 1, with the stairwell's edges and rail."""
    _outer_walls(frame, plan, UPPER)
    _partitions(frame, plan, UPPER)
    up = plan.floor_up
    hole = plan.stairwell
    for room in plan.level_rooms(UPPER):
        hole_here = hole if room.name == 'landing' else None
        for a, b, c, d in cut_rect(room.x0, room.x1, room.z0, room.z1, [] if hole_here is None else [hole_here]):
            _floor(frame, 'nun_planks', a, b, c, d, up)
        _ceiling(frame, plan, UPPER, room.x0, room.x1, room.z0, room.z1, spacing=1.45)
    _thresholds(frame, plan, UPPER)
    if frame.detail == 0:
        _worn(frame, 'nun_planks_worn', plan, UPPER)
    _stairwell_edges(frame, plan)
