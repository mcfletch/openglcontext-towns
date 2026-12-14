"""The upper floor: five rooms round the chimney stack, under a boarded ceiling, in the broken part of the tower.

Where the old wall survives the rooms are bounded by bare stone; where the wall was rebuilt in timber, a deep window seat
of the old stone runs under large windows. The rooms are bounded by radial partitions plastered both sides, each with a door
on the stack side.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import TAU, Gap, arc_gap, polar, ring_face, ring_floor
from openglcontext_towns.heroes.stonework import stone_relief
from openglcontext_towns.heroes.tavern.exterior_trim import spans_outside
from openglcontext_towns.heroes.tavern.framing import timbered_face
from openglcontext_towns.heroes.tavern.plan import UPPER_SPLAY_WIDTH, TavernPlan, wrap
from openglcontext_towns.heroes.tavern.tower import _arcs_between, bay_window, bressumer, broken_top, plate
from openglcontext_towns.heroes.trim import CROWN, NOSING, PLINTH, SKIRTING, loop, ring
from openglcontext_towns.parts import EYE, Opening, WallFrame, beam
from openglcontext_towns.rng import Stream

__all__ = ['build_upstairs', 'ceiling_height', 'room_angles', 'post_footprint', 'DOOR_WIDTH']

DOOR_WIDTH = 0.95
#: Half the width of the carved band on the post at each end of an arc of old stone, and how far the post's middle stands in from the wall.
POST_HALF = 0.16
POST_INSET = 0.15


def ceiling_height(plan: TavernPlan) -> float:
    """The height of the boards over the upper rooms."""
    return plan.upper_floor + 4.05


def room_angles(plan: TavernPlan) -> list[float]:
    """The angle of each partition between the five rooms; the room between two lies at the angle midway."""
    return [wrap(math.radians(a)) for a in (-105.0, -35.0, 40.0, 112.0, 176.0)]


def post_footprint(angle: float) -> tuple[float, float]:
    """How far the post at ``angle`` stands in from the wall, and half its width along the wall; the post is square to the axes, not to the wall."""
    spread = POST_HALF * (abs(math.sin(angle)) + abs(math.cos(angle)))
    return POST_INSET + spread, spread


def build_upstairs(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The floor, ceiling, walls and partitions of the rooms."""
    y0 = plan.upper_floor
    top = ceiling_height(plan)
    stack = 1.5
    r = plan.r_in
    step = math.radians(4.0 if frame.detail == 0 else 8.0)
    ring_floor(frame, 'floor_worn', stack, r, y0, step=math.radians(6.0), boards=(0.0, 1.0))
    # the floor and the walls are chords of different lengths: a strip just under their joint closes the slivers between them
    ring_floor(frame, 'oak_dark', r - 0.05, r + 0.05, y0 - 0.006, step=math.radians(6.0))
    ring_floor(frame, 'oak_weathered', stack, plan.outer_radius(plan.stone_top) - 0.3, top, up=False, step=math.radians(6.0), boards=(1.0, 0.0))
    survivors = plan.survivors
    gap = arc_gap(plan.mural_stair[1], 1.15, r, y0, y0 + 2.1)
    doorways = [arc_gap(route.door, route.door_width, r, y0, y0 + route.door_height) for route in plan.secret_routes]
    splays = [arc_gap(angle, UPPER_SPLAY_WIDTH, r, *plan.upper_splay) for angle in plan.upper_slits()]
    # the inside of the old wall: stone to its broken top where it survives, a window seat where it does not
    for a0, a1 in survivors:
        ring_face(frame, 'fieldstone_sooted', r, r, y0, plan.stone_top + 2.8, [gap, *doorways, *splays], outward=False, a0=a0, a1=a1, step=step,
                  top=lambda a: min(broken_top(plan, a), top), relief=stone_relief() if frame.detail == 0 else None)
        ring_face(frame, 'plaster_cream', r, r, plan.stone_top + 2.1, top, outward=False, a0=a0, a1=a1, step=math.radians(8.0))
        _survivor_trim(frame, plan, a0, a1, y0, top, [*doorways, gap])
    seat = plan.stone_top
    for b0, b1 in _arcs_between(survivors):
        ring_face(frame, 'oak_mid', r, r, y0, seat, outward=False, a0=b0, a1=b1, step=step)
        ring_floor(frame, 'oak_weathered', r, plan.outer_radius(seat) - 0.3, seat, a0=b0, a1=b1, step=step)
        ring(frame, 'oak_dark', r, y0, SKIRTING, a0=b0, a1=b1, step=step)
        ring(frame, 'oak_dark', r, seat, NOSING, a0=b0, a1=b1, step=step)
        _timber_inside(frame, plan, b0, b1, top, stream.child('inside', round(b0 * 100)))
        _seat_ends(frame, plan, b0, b1, seat, top)
    # partitions
    for angle in room_angles(plan):
        _partition(frame, plan, angle, y0, top, stream)
    _king_ring(frame, plan, top)
    octagon = [(1.5 * math.sin(2 * math.pi * k / 8), 1.5 * math.cos(2 * math.pi * k / 8)) for k in range(8)]
    loop(frame, 'stone_blocks', octagon, y0, PLINTH, outward=True)
    loop(frame, 'oak_dark', octagon, top, CROWN, outward=True)


def _seat_ends(frame: Frame, plan: TavernPlan, b0: float, b1: float, seat: float, top: float) -> None:
    """The broken end of the old wall at each end of a window seat: stone from the room's face to behind the timber bays."""
    near, far = plan.r_in, plan.outer_radius(plan.stone_top) - 0.3
    for angle, first, second in ((b0, far, near), (b1, near, far)):
        frame.quad('fieldstone_sooted', polar(first, angle, seat), polar(second, angle, seat), polar(second, angle, top), polar(first, angle, top))


def _timber_inside(frame: Frame, plan: TavernPlan, b0: float, b1: float, top: float, stream: Stream) -> None:
    """The inner skin of the timber bays of one arc, in plaster, pierced where the outer bay is and lined through to its glass."""
    ledge = plan.outer_radius(plan.stone_top) - 0.3
    radius = ledge - 0.2
    count = max(1, round((b1 - b0) * ledge / 2.0))
    base = plan.stone_top
    sill, head = bressumer(plan)[1], plate(plan)[0]
    for k in range(count):
        left = b0 + (b1 - b0) * k / count
        right = b0 + (b1 - b0) * (k + 1) / count
        origin = polar(radius, right, base)
        along = polar(radius, left, base) - origin
        wall = WallFrame(origin, along)
        width = float(np.linalg.norm(along))
        outer_origin = polar(ledge, left, sill)
        outer_along = polar(ledge, right, sill) - outer_origin
        outer = WallFrame(outer_origin, outer_along)
        outer_width = float(np.linalg.norm(outer_along))
        source = bay_window(outer_width, head - sill)
        openings = []
        if source is not None:
            # the room side runs the other way along the arc, from the bay's right edge, and starts lower
            scale = width / outer_width
            rise = sill - base
            window = Opening((outer_width - source.s1) * scale, source.t0 + rise, (outer_width - source.s0) * scale, source.t1 + rise, 'window')
            openings.append(window)
            _reveal(frame, wall, window, outer, source)
        timbered_face(frame, wall, width, top - base, openings, stream.child('bay', k), skirting=False, dado=None)


def _reveal(frame: Frame, wall: WallFrame, window: Opening, outer: WallFrame, source: Opening) -> None:
    """The plaster lining of a window through the thickness of a bay, from the room's face to the glass 2 cm behind the outside face."""
    inner = [wall.at(window.s0, window.t0, 0.0), wall.at(window.s1, window.t0, 0.0), wall.at(window.s1, window.t1, 0.0), wall.at(window.s0, window.t1, 0.0)]
    behind = [outer.at(source.s1, source.t0, -0.02), outer.at(source.s0, source.t0, -0.02),
              outer.at(source.s0, source.t1, -0.02), outer.at(source.s1, source.t1, -0.02)]
    for k in range(4):
        j = (k + 1) % 4
        quad = (inner[k], inner[j], behind[j], behind[k])
        frame.quad('plaster_cream', *quad)
        frame.quad('plaster_cream', *quad[::-1])


def _partition(frame: Frame, plan: TavernPlan, angle: float, y0: float, top: float, stream: Stream) -> None:
    """A radial timber-framed wall from the stack to the outer wall, plastered between the timbers on both faces, a door in it near the stack."""
    start, end = 1.55, plan.r_in
    length = end - start
    origin = polar(start, angle, y0)
    radial = polar(1.0, angle, 0.0)
    height = top - y0
    door = Opening(0.7, 0.0, 0.7 + DOOR_WIDTH, 2.05, 'door')
    for side in (-1, 1):
        across = np.array([radial[2], 0.0, -radial[0]]) * side
        face_origin = origin + across * 0.1
        if side > 0:
            wall = WallFrame(face_origin + radial * length, -radial)
            openings = [Opening(length - door.s1, 0.0, length - door.s0, 2.05, 'door')]
        else:
            wall = WallFrame(face_origin, radial)
            openings = [door]
        timbered_face(frame, wall, length, height, openings, stream.child('face', side), plaster='plaster_sage' if side < 0 else 'plaster_cream')
    _room_door(frame, origin + radial * 0.7, radial)


def _room_door(frame: Frame, hinge: np.ndarray, radial: np.ndarray) -> None:
    """The door of a room, standing a little open: oak planks on iron straps and a ring handle, hinged at the edge nearer the outer wall."""
    swing = math.radians(62.0)
    across = np.array([radial[2], 0.0, -radial[0]])
    direction = radial * math.cos(swing) + across * math.sin(swing)
    axes = np.stack([direction, np.array([0.0, 1.0, 0.0]), np.cross(direction, np.array([0.0, 1.0, 0.0])) * -1.0])
    frame.box('door_oak', hinge, axes, (DOOR_WIDTH, 2.02, 0.05), long_axis=1)
    for y in (0.3, 1.0, 1.7):
        frame.box('iron', hinge + np.array([0.0, y, 0.0]), axes, (DOOR_WIDTH, 0.1, 0.056))


def _survivor_trim(frame: Frame, plan: TavernPlan, a0: float, a1: float, y0: float, top: float, doorways: list[Gap]) -> None:
    """Where the old stone wall meets the floor, the ceiling and the timber: a skirting that stops at each doorway, a cornice, and a timber post at each end that covers the join."""
    r = plan.r_in
    step = math.radians(5.0)
    for b0, b1 in spans_outside((a0, a1), [(g.a0, g.a1) for g in doorways]):
        ring(frame, 'oak_dark', r, y0, SKIRTING, a0=b0, a1=b1, step=step)
    ring(frame, 'oak_dark', r, top, CROWN, a0=a0, a1=a1, step=step)
    for angle in (a0, a1):
        p = polar(r - POST_INSET, angle, y0)
        frame.box('oak_dark', p - np.array([0.15, 0.0, 0.15]), EYE, (0.3, top - y0, 0.3), long_axis=1)
        frame.box('relief_band', p - np.array([POST_HALF, -0.9, POST_HALF]), EYE, (2 * POST_HALF, 0.5, 2 * POST_HALF), faces='xXzZ', long_axis=1)


def _king_ring(frame: Frame, plan: TavernPlan, top: float) -> None:
    """Radial ceiling joists, the tie beams of the roof, with a stone collar where the stack goes through."""
    for k in range(20):
        angle = TAU * k / 20
        a, b = polar(1.6, angle, top - 0.0), polar(plan.r_in + 1.5, angle, top - 0.0)
        beam(frame, 'oak_dark', a, b, 0.3, 0.3, np.array([0.0, -1.0, 0.0]))
