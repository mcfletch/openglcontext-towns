"""The hidden way out of the tower's upper floor: a stair in the thickness of the old wall from the family's room to a postern at the foot of the tower.

A route (:class:`~openglcontext_towns.heroes.tavern.plan.SecretRoute`) is, from the top: a doorway in the stone of the room, a short
passage and a landing turn in the wall, a corridor along the wall to a round shaft, a winding stair of thirty-two steps round a
newel, and an opening at the foot to a low postern in the outer face. The doorway is closed by a leaf dressed as furniture, a
bookcase; the postern is closed by a leaf faced in fieldstone. Each leaf is a model placed shut or swung open, like the front door's.
The postern leaf is also the stable's rear door, at another size.

The stair, corridor and doorway are drawn by :func:`build_stairs` into the interior; the scuffs on the floor that betray the door
by :func:`build_tells`; the passage through the outer wall by :func:`build_postern` into the exterior. The leaves are
:func:`build_bookcase_leaf` and :func:`build_postern_leaf`, and :func:`leaf_pose` says where each stands shut and open.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import band, bar, box, face, nail, revolve
from openglcontext_towns.heroes.masonry import Gap, reveal
from openglcontext_towns.heroes.tavern.plan import (
    NEWEL_RADIUS,
    SHAFT_RADIUS,
    SecretRoute,
    TavernPlan,
    Tread,
    wrap,
)
from openglcontext_towns.parts import EYE, prism
from openglcontext_towns.rng import Stream

__all__ = ['build_stairs', 'build_tells', 'build_postern', 'build_bookcase_leaf', 'build_postern_leaf', 'leaf_pose', 'LeafPose',
           'LEAF_WIDTH', 'LEAF_HEIGHT', 'LEAF_DEPTH', 'POSTERN_LEAF', 'LEAD_HEIGHT', 'zone_extent']

UP = np.array([0.0, 1.0, 0.0])

#: The clear height of the corridor and the stair's head, from the upper floor.
LEAD_HEIGHT = 2.2
#: A hinged leaf in a room: width along the wall, height, and depth into the room. The postern's leaf: width, height, thickness.
LEAF_WIDTH = 1.15
LEAF_HEIGHT = 2.12
LEAF_DEPTH = 0.30
POSTERN_LEAF = (0.78, 1.84, 0.12)
#: How far behind the outer face the postern's leaf stands, and how far a leaf swings open.
POSTERN_SET_BACK = 0.08
#: How far the tower's plinth stands out of its face.
PLINTH_REACH = 0.28
SWING = math.radians(88.0)


def _facing(frame: Frame, material: str, corners: list[np.ndarray] | tuple[np.ndarray, ...], toward: np.ndarray, *,
            u_axis: np.ndarray | None = None) -> None:
    """A quad ``p0 p1 p2 p3`` (``p0 p1`` its lower edge) turned to face ``toward``; the picture's axes are fixed whichever way it turns.

    The picture runs along ``u_axis`` (the first edge by default) and up the face: up the wall, or along the floor at right angles to ``u_axis``.
    """
    p = [np.asarray(c, dtype='f8') for c in corners]
    normal = np.cross(p[1] - p[0], p[3] - p[0])
    along = p[1] - p[0] if u_axis is None else np.asarray(u_axis, dtype='f8')
    flat = abs(float(normal[1])) > 0.9 * float(np.linalg.norm(normal))
    v_up = np.cross(normal, along) if flat else UP
    if float(normal @ toward) < 0.0:
        p = [p[1], p[0], p[3], p[2]]
    frame.quad(material, *[tuple(c) for c in p], u_axis=along, v_up=v_up)


def _tangent(route: SecretRoute, psi: float) -> np.ndarray:
    """The unit direction of increasing ``psi`` about the shaft's axis, as ``(x, 0, z)``."""
    _, outward, across = route.frame()
    flat = -math.sin(psi) * outward + math.cos(psi) * across
    return np.array([flat[0], 0.0, flat[1]])


def _radial(route: SecretRoute, psi: float) -> np.ndarray:
    _, outward, across = route.frame()
    flat = math.cos(psi) * outward + math.sin(psi) * across
    return np.array([flat[0], 0.0, flat[1]])


def build_stairs(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The corridors, shafts, steps and passages of every route, drawn from inside."""
    for route in plan.secret_routes:
        sides = 24 if frame.detail == 0 else 16
        _shaft_wall(frame, route, sides)
        _floor(frame, route, sides)
        _newel(frame, route)
        for tread in route.treads():
            _tread(frame, route, tread)
        _cap(frame, route, sides)
        _corridor(frame, route)
        _passage(frame, route)
        if frame.detail == 0:
            _niche(frame, route)
            _webs(frame, route, stream.child(route.name))


def _breaks(route: SecretRoute, sides: int) -> list[float]:
    """The angles about the axis at which the shaft's wall is cut into columns: evenly, and at every edge of an opening."""
    values = {wrap(2.0 * math.pi * k / sides - math.pi) for k in range(sides)}
    values.add(wrap(route.psi_of(route.corridor_mouth(-route.lead_width / 2.0))))
    values.add(wrap(route.psi_of(route.corridor_mouth(route.lead_width / 2.0))))
    values.update((-route.foot_half_angle, route.foot_half_angle))
    ordered = sorted(values)
    merged = [ordered[0]]
    for v in ordered[1:]:
        if v - merged[-1] > 1e-6:
            merged.append(v)
    return merged


def _shaft_wall(frame: Frame, route: SecretRoute, sides: int) -> None:
    """The wall of the shaft in rough stone, open at the foot toward the postern and at the landing toward the corridor."""
    top = route.upper_floor + LEAD_HEIGHT
    rows = sorted({0.0, route.postern_height, 2.6, 4.0, route.upper_floor, top})
    mouth = sorted(wrap(route.psi_of(route.corridor_mouth(side * route.lead_width / 2.0))) for side in (-1.0, 1.0))
    angles = _breaks(route, sides)
    for a, b in zip(angles, [*angles[1:], angles[0] + 2.0 * math.pi], strict=True):
        mid = wrap((a + b) / 2.0)
        in_foot = abs(mid) < route.foot_half_angle
        in_mouth = mouth[0] < mid < mouth[1]
        for low, high in zip(rows, rows[1:], strict=False):
            if (in_foot and high <= route.postern_height + 1e-6) or (in_mouth and low >= route.upper_floor - 1e-6):
                continue
            corners = [route.point(a, SHAFT_RADIUS, low), route.point(b, SHAFT_RADIUS, low), route.point(b, SHAFT_RADIUS, high), route.point(a, SHAFT_RADIUS, high)]
            _facing(frame, 'stone_rubble', corners, -_radial(route, mid), u_axis=_tangent(route, mid))


def _floor(frame: Frame, route: SecretRoute, sides: int) -> None:
    """The flagged floor of the shaft's foot and the way out under the postern's arch."""
    ring = [route.point(2.0 * math.pi * k / sides, SHAFT_RADIUS, 0.012) for k in range(sides)]
    face(frame, 'stone_step', ring, UP, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    half = route.postern_width / 2.0
    inner = route.axis_radius + math.sqrt(SHAFT_RADIUS ** 2 - half ** 2)
    out = _passage_points(route, inner, route.r_out + 0.05, half, 0.012)
    _facing(frame, 'stone_step', [out[0], out[1], out[2], out[3]], UP, u_axis=np.array([math.cos(route.postern), 0.0, -math.sin(route.postern)]))


def _passage_points(route: SecretRoute, r0: float, r1: float, half: float, y: float) -> list[np.ndarray]:
    """The corners of a strip along the postern's radial line from radius ``r0`` to ``r1``, ``half`` either side of it, at height ``y``."""
    radial = np.array([math.sin(route.postern), 0.0, math.cos(route.postern)])
    across = np.array([math.cos(route.postern), 0.0, -math.sin(route.postern)])
    base = np.array([0.0, y, 0.0])
    return [base + radial * r0 - across * half, base + radial * r0 + across * half, base + radial * r1 + across * half, base + radial * r1 - across * half]


def _tread(frame: Frame, route: SecretRoute, tread: Tread) -> None:
    """One step: a wedge of stone from the newel to the wall, its top, riser, stepped underside and far end."""
    r0, r1 = NEWEL_RADIUS, SHAFT_RADIUS
    y1, y0 = tread.top, tread.top - route.rise
    s, e = tread.start, tread.end
    turn = route.turn
    top = [route.point(s, r0, y1), route.point(s, r1, y1), route.point(e, r1, y1), route.point(e, r0, y1)]
    _facing(frame, 'stone_step', top, UP, u_axis=_radial(route, s))
    low = [route.point(s, r0, y0), route.point(s, r1, y0), route.point(e, r1, y0), route.point(e, r0, y0)]
    _facing(frame, 'stone_dark', low, -UP, u_axis=_radial(route, s))
    riser = [route.point(s, r0, y0), route.point(s, r1, y0), route.point(s, r1, y1), route.point(s, r0, y1)]
    _facing(frame, 'stone_step', riser, -turn * _tangent(route, s), u_axis=_radial(route, s))
    end = [route.point(e, r0, y0), route.point(e, r1, y0), route.point(e, r1, y1), route.point(e, r0, y1)]
    _facing(frame, 'stone_dark', end, turn * _tangent(route, e), u_axis=_radial(route, e))


def _newel(frame: Frame, route: SecretRoute) -> None:
    """The stone post the steps wind round, on a base and under a capital."""
    x, z = route.axis
    top = route.upper_floor + LEAD_HEIGHT
    sides = 14 if frame.detail == 0 else 8
    prism(frame, 'stone_blocks', (x, 0.0, z), NEWEL_RADIUS, top, sides=sides, cap=False)
    if frame.detail == 0:
        prism(frame, 'stone_blocks', (x, 0.0, z), NEWEL_RADIUS + 0.07, 0.22, sides=sides, radius_top=NEWEL_RADIUS + 0.02)
        prism(frame, 'stone_blocks', (x, top - 0.22, z), NEWEL_RADIUS + 0.02, 0.22, sides=sides, radius_top=NEWEL_RADIUS + 0.07)


def _cap(frame: Frame, route: SecretRoute, sides: int) -> None:
    """The soffit over the shaft: a low dome of dark stone."""
    top = route.upper_floor + LEAD_HEIGHT
    x, z = route.axis
    rise = 0.35
    ring = [route.point(2.0 * math.pi * k / sides, SHAFT_RADIUS, top) for k in range(sides)]
    apex = np.array([x, top + rise, z])
    for k in range(sides):
        j = (k + 1) % sides
        face(frame, 'stone_dark', [ring[k], ring[j], apex], -UP)


def _lead_point(route: SecretRoute, s: float, w: float, y: float) -> np.ndarray:
    """The point ``s`` metres along the corridor from its corner toward the passage's far side and ``w`` toward the room, at height ``y``."""
    corner, ell = np.array(route.corner), route.lead_direction
    p = corner + ell * s + route.inward * w
    return np.array([p[0], y, p[1]])


def _corridor(frame: Frame, route: SecretRoute) -> None:
    """The corridor from the shaft's mouth to its dead end: floor, roof, the outer wall, the room-side wall with the passage in it, and the end wall."""
    half = route.lead_width / 2.0
    y0, top = route.upper_floor, route.upper_floor + LEAD_HEIGHT
    outer_mouth, inner_mouth = route.corridor_mouth(-half), route.corridor_mouth(half)

    def at(point: np.ndarray, y: float) -> np.ndarray:
        return np.array([point[0], y, point[1]])

    ell = np.array([route.lead_direction[0], 0.0, route.lead_direction[1]])
    inward = np.array([route.inward[0], 0.0, route.inward[1]])
    floor = [at(outer_mouth, y0), at(inner_mouth, y0), _lead_point(route, half, half, y0), _lead_point(route, half, -half, y0)]
    _facing(frame, 'stone_step', floor, UP, u_axis=ell)
    roof = [at(outer_mouth, top), at(inner_mouth, top), _lead_point(route, half, half, top), _lead_point(route, half, -half, top)]
    _facing(frame, 'stone_dark', roof, -UP, u_axis=ell)
    # the wall on the outer side, then on the room's side up to the passage, over it, and the end
    wall = [at(outer_mouth, y0), _lead_point(route, half, -half, y0), _lead_point(route, half, -half, top), at(outer_mouth, top)]
    _facing(frame, 'stone_rubble', wall, inward, u_axis=ell)
    wall = [at(inner_mouth, y0), _lead_point(route, -half, half, y0), _lead_point(route, -half, half, top), at(inner_mouth, top)]
    _facing(frame, 'stone_rubble', wall, -inward, u_axis=ell)
    head = route.door_height
    wall = [_lead_point(route, -half, half, y0 + head), _lead_point(route, half, half, y0 + head), _lead_point(route, half, half, top),
            _lead_point(route, -half, half, top)]
    _facing(frame, 'stone_rubble', wall, -inward, u_axis=ell)
    wall = [_lead_point(route, half, -half, y0), _lead_point(route, half, half, y0), _lead_point(route, half, half, top), _lead_point(route, half, -half, top)]
    _facing(frame, 'stone_rubble', wall, -ell, u_axis=inward)


def _passage(frame: Frame, route: SecretRoute) -> None:
    """The passage through the thickness of the room's wall from the corridor to the doorway in the room's face, lined in stone."""
    half = route.door_width / 2.0
    y0 = route.upper_floor
    wall_radius = math.hypot(route.axis_radius - route.lead_width / 2.0, half)
    behind = Gap(route.door - math.asin(half / wall_radius), route.door + math.asin(half / wall_radius), y0, y0 + route.door_height)
    face = Gap(route.door - math.asin(half / route.r_in), route.door + math.asin(half / route.r_in), y0, y0 + route.door_height)
    reveal(frame, 'stone_warm', behind, wall_radius, face, route.r_in)


def _niche(frame: Frame, route: SecretRoute) -> None:
    """A recess in the corridor's outer wall near the corner, for a candle: stone sides, back, sill and head."""
    half = route.lead_width / 2.0
    y0 = route.upper_floor + 1.25
    height, width, depth = 0.4, 0.32, 0.28
    s = 0.15
    out = -np.array([route.inward[0], 0.0, route.inward[1]])
    ell = np.array([route.lead_direction[0], 0.0, route.lead_direction[1]])
    p = [_lead_point(route, s + sign * width / 2.0, -half, y0) for sign in (-1.0, 1.0)]
    q = [c + out * depth for c in p]
    up = np.array([0.0, height, 0.0])
    _facing(frame, 'stone_warm', [p[0], q[0], q[0] + up, p[0] + up], ell, u_axis=out)
    _facing(frame, 'stone_warm', [p[1], q[1], q[1] + up, p[1] + up], -ell, u_axis=out)
    _facing(frame, 'stone_dark', [q[0], q[1], q[1] + up, q[0] + up], -out, u_axis=ell)
    _facing(frame, 'stone_warm', [p[0], p[1], q[1], q[0]], UP, u_axis=ell)
    _facing(frame, 'stone_warm', [p[0] + up, p[1] + up, q[1] + up, q[0] + up], -UP, u_axis=ell)


def _webs(frame: Frame, route: SecretRoute, stream: Stream) -> None:
    """Cobwebs in the corners where the corridor's roof meets its walls: a fan of strands from the corner to the wall and the roof."""
    half = route.lead_width / 2.0
    top = route.upper_floor + LEAD_HEIGHT
    for corner_s, corner_w in ((half - 0.02, -half + 0.02), (-half + 0.02, -half + 0.02)):
        root = _lead_point(route, corner_s, corner_w, top - 0.02)
        for k in range(6):
            reach = stream.child('web', corner_s, k).uniform(0.25, 0.5)
            slide = stream.child('slide', corner_s, k).uniform(-0.2, 0.2)
            into = np.array([route.inward[0], 0.0, route.inward[1]]) * (reach * (0.4 + 0.12 * k))
            along = np.array([route.lead_direction[0], 0.0, route.lead_direction[1]]) * (reach * 0.3 * (k - 2.5) / 2.5 + slide)
            tip = root + into + along + np.array([0.0, -reach * 0.5 * (k % 3) / 2.0 - 0.06, 0.0])
            bar(frame, 'linen', root, tip, 0.004, 0.004)


@dataclass(frozen=True)
class LeafPose:
    """Where a leaf's model stands: its position, and its turn about +y shut and swung open."""

    position: tuple[float, float, float]
    shut: float
    open: float
    #: A leaf that swings up about a horizontal hinge turns this far about its own x axis when open, before the turn about +y.
    open_pitch: float = 0.0


def leaf_pose(plan: TavernPlan, route: SecretRoute, which: str) -> LeafPose:
    """The pose of ``route``'s ``'door'`` in its room, or its ``'postern'`` in the outer face.

    The door's model has its hinge at the origin, running along +x, its room face toward +z; it stands with its back on the
    wall's tangent plane at the doorway, hinged on the side of larger tower angle. The postern's model has the hinge foot at the
    origin, its outer face at z = 0 and its body behind; it stands recessed in the passage, hinged on the side of smaller tower
    angle, and swings outward.
    """
    if which == 'door':
        across = np.array([math.cos(route.door), 0.0, -math.sin(route.door)])
        base = np.array([route.r_in * math.sin(route.door), route.upper_floor, route.r_in * math.cos(route.door)])
        hinge = base + across * LEAF_WIDTH / 2.0
        yaw = route.door + math.pi
        return LeafPose((float(hinge[0]), float(hinge[1]), float(hinge[2])), yaw, yaw - SWING)
    if which == 'postern':
        radius = plan.outer_radius(0.9) - POSTERN_SET_BACK
        across = np.array([math.cos(route.postern), 0.0, -math.sin(route.postern)])
        base = np.array([radius * math.sin(route.postern), 0.0, radius * math.cos(route.postern)])
        hinge = base - across * (POSTERN_LEAF[0] / 2.0 + 0.01)
        return LeafPose((float(hinge[0]), float(hinge[1]), float(hinge[2])), route.postern, route.postern - SWING)
    raise KeyError(which)


def zone_extent(route: SecretRoute) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """The centre and size of an axis-aligned box that holds the route's shaft, corridor and passage from the floor to the roof."""
    points: list[np.ndarray] = []
    axis = np.array(route.axis)
    for centre, direction, length, width in route.lead_rects():
        across = np.array([direction[1], -direction[0]])
        for s in (-length / 2.0, length / 2.0):
            for t in (-width / 2.0, width / 2.0):
                points.append(centre + direction * s + across * t)
    for k in range(16):
        angle = 2.0 * math.pi * k / 16
        points.append(axis + SHAFT_RADIUS * np.array([math.sin(angle), math.cos(angle)]))
    flat = np.array(points)
    low, high = flat.min(axis=0) - 0.2, flat.max(axis=0) + 0.2
    height = route.upper_floor + LEAD_HEIGHT + 0.5
    return (float((low[0] + high[0]) / 2.0), height / 2.0, float((low[1] + high[1]) / 2.0)), (float(high[0] - low[0]), height, float(high[1] - low[1]))


def build_tells(frame: Frame, plan: TavernPlan) -> None:
    """The scuffs of a door that is opened often: pale arcs on the floor where each room door's free edge sweeps, drawn as thin strips on the boards."""
    if frame.detail > 0:
        return
    for route in plan.secret_routes:
        pose = leaf_pose(plan, route, 'door')
        hinge = np.array(pose.position)
        along = np.array([-math.cos(pose.shut), 0.0, math.sin(pose.shut)])
        into = np.array([math.sin(pose.shut), 0.0, math.cos(pose.shut)])
        for k, (radius, width, start) in enumerate(((LEAF_WIDTH - 0.04, 0.012, 0.0), (LEAF_WIDTH - 0.1, 0.008, 0.1), (LEAF_WIDTH - 0.01, 0.006, 0.05))):
            steps = 14
            for i in range(steps):
                if (i + k) % 5 == 4:
                    continue
                a0 = start + (SWING - start) * i / steps
                a1 = start + (SWING - start) * (i + 1) / steps
                p0 = hinge + (along * math.cos(a0) + into * math.sin(a0)) * radius
                p1 = hinge + (along * math.cos(a1) + into * math.sin(a1)) * radius
                out0 = (along * math.cos(a0) + into * math.sin(a0)) * width
                out1 = (along * math.cos(a1) + into * math.sin(a1)) * width
                lift = np.array([0.0, 0.003, 0.0])
                _facing(frame, 'oak_weathered', [p0 - out0 + lift, p1 - out1 + lift, p1 + out1 + lift, p0 + out0 + lift], UP)


def build_postern(frame: Frame, plan: TavernPlan) -> None:
    """The passage through the outer wall at the foot: sill, cheeks and head in dressed stone from the face to the shaft's wall, and a lintel on the face."""
    if frame.detail >= 2:
        return
    for route in plan.secret_routes:
        half = route.postern_width / 2.0
        h = route.postern_height
        inner = route.axis_radius + math.sqrt(SHAFT_RADIUS ** 2 - half ** 2)
        across = np.array([math.cos(route.postern), 0.0, -math.sin(route.postern)])
        face0, face1 = plan.outer_radius(0.0), plan.outer_radius(h)

        def corner(radius: float, side: float, y: float, route: SecretRoute = route, half: float = half) -> np.ndarray:
            return _passage_corner(route, radius, side * half, y)

        for side in (-1.0, 1.0):
            _facing(frame, 'stone_warm', [corner(inner, side, 0.0), corner(face0, side, 0.0), corner(face1, side, h), corner(inner, side, h)], -side * across,
                    u_axis=np.array([math.sin(route.postern), 0.0, math.cos(route.postern)]))
        _facing(frame, 'stone_warm', [corner(inner, -1.0, h), corner(inner, 1.0, h), corner(face1, 1.0, h), corner(face1, -1.0, h)], -UP, u_axis=across)
        _facing(frame, 'stone_step', [corner(inner, -1.0, 0.0), corner(inner, 1.0, 0.0), corner(face0, 1.0, 0.0), corner(face0, -1.0, 0.0)], UP, u_axis=across)
        _lintel(frame, plan, route)


def _passage_corner(route: SecretRoute, radius: float, across: float, y: float) -> np.ndarray:
    """The point ``across`` metres to the side of the postern's radial line, ``radius`` from the tower's axis and ``y`` high."""
    radial = np.array([math.sin(route.postern), 0.0, math.cos(route.postern)])
    side = np.array([math.cos(route.postern), 0.0, -math.sin(route.postern)])
    return radial * radius + side * across + np.array([0.0, y, 0.0])


def _lintel(frame: Frame, plan: TavernPlan, route: SecretRoute) -> None:
    """A square stone lintel over the postern and a sill stone, in the face's own stone so the opening reads as masonry and not as a door."""
    half = route.postern_width / 2.0 + 0.14
    h = route.postern_height
    radius = plan.outer_radius(h) - 0.03
    across = np.array([math.cos(route.postern), 0.0, -math.sin(route.postern)])
    radial = np.array([math.sin(route.postern), 0.0, math.cos(route.postern)])
    axes = np.stack([across, UP, radial])
    origin = radial * radius - across * half + np.array([0.0, h, 0.0])
    frame.box('stone_blocks', origin, axes, (2.0 * half, 0.2, 0.1), long_axis=0, faces='xXyYZ')


def _stone_leaf(frame: Frame, lo: np.ndarray, hi: np.ndarray, material: str, faces: str = 'xXyYzZ', long_axis: int = 1) -> None:
    frame.box(material, lo, EYE, tuple(hi - lo), faces=faces, long_axis=long_axis)


def build_postern_leaf(frame: Frame, size: tuple[float, float, float] = POSTERN_LEAF, *, plinth: bool = False) -> None:
    """The postern's leaf: a slab faced in fieldstone with a dark seam round it, oak planks and two iron straps behind, and one polished stone for the hand.

    The origin is the foot of the hinge edge, the leaf runs along +x, its fieldstone face at z = 0 and its body behind. ``size`` is its width, height and thickness. With ``plinth`` the foot of the leaf carries the stone of the tower's plinth across the doorway, so that the shut door leaves no notch in it.
    """
    w, h, t = size
    _stone_leaf(frame, np.array([0.0, 0.0, -t]), np.array([w, h, -0.02]), 'oak_dark', 'xXyYzZ')
    frame.box('fieldstone', np.array([0.0, 0.0, -0.02]), EYE, (w, h, 0.02), faces='Z')
    frame.quad('stone_blocks', (0.0, 0.0, -0.02), (w, 0.0, -0.02), (w, h, -0.02), (0.0, h, -0.02), u_axis=np.array([1.0, 0.0, 0.0]))
    # the seam: a dark line round the face, drawn as four thin boards
    seam = 0.012
    for lo, hi in (((-0.005, -0.005, -0.014), (w + 0.005, seam, 0.002)), ((-0.005, h - seam, -0.014), (w + 0.005, h + 0.005, 0.002)),
                   ((-0.005, 0.0, -0.014), (seam, h, 0.002)), ((w - seam, 0.0, -0.014), (w + 0.005, h, 0.002))):
        frame.box('opening_dark', np.array(lo), EYE, tuple(np.array(hi) - np.array(lo)), faces='xXyYZ')
    if plinth:
        frame.box('stone_blocks', np.array([-0.1, 0.0, 0.0]), EYE, (w + 0.2, 0.45, PLINTH_REACH), long_axis=0)
    # the stone worn smooth where a hand has pushed it
    frame.box('stone_warm', np.array([w - 0.3, h * 0.55, -0.005]), EYE, (0.14, 0.12, 0.012), faces='xXyYZ')
    for y in (0.2 * h, 0.8 * h):
        frame.box('iron', np.array([0.0, y, -t - 0.02]), EYE, (w, 0.12, 0.02))
        frame.box('iron', np.array([-0.04, y - 0.03, -t * 0.5 - 0.05]), EYE, (0.1, 0.18, 0.1))
    if frame.detail == 0:
        nail(frame, (0.1, 0.4, -t - 0.025), size=0.02)
        nail(frame, (w - 0.1, 0.4, -t - 0.025), size=0.02)


#: The books on the family's shelves.
_BOOKS = ('leather', 'leather_black', 'leather', 'leather_stitched', 'velvet_green', 'wool_grey', 'leather_studded', 'velvet_blue', 'leather_black', 'wool_red')
#: The stretches of a shelf, by shelf, that hold curios and so no books.
_CURIO_SPANS = {2: ((0.1, 0.62),), 3: ((0.2, 0.4), (0.8, 0.98))}


def build_bookcase_leaf(frame: Frame, *, latch: bool = True) -> None:
    """The family's door: a carved oak bookcase 1.15 wide, 2.12 high and 0.3 deep, hinged on iron pins; its latch is the carved wyvern's eye in the frieze.

    Without ``latch`` the case is its twin, a plain bookcase with neither the polished eye nor the rubbed edge.

    The origin is the foot of the hinge edge on the wall's plane, the case runs along +x and stands out toward +z.
    """
    w, h, d = LEAF_WIDTH, LEAF_HEIGHT, LEAF_DEPTH
    if frame.detail >= 2:
        box(frame, 'oak_mid', (0.0, 0.0, 0.0), (w, h, d), grain=1)
        return
    rng = np.random.default_rng(1707)
    box(frame, 'oak_dark', (0.0, 0.0, 0.0), (w, h, 0.03), grain=1)
    for x0, x1 in ((0.0, 0.07), (w - 0.07, w)):
        box(frame, 'oak_mid', (x0, 0.1, 0.0), (x1, h - 0.22, d), bevel=0.008, grain=1)
    box(frame, 'oak_dark', (0.0, 0.0, 0.0), (w, 0.12, d + 0.02), bevel=0.01, grain=0)
    box(frame, 'oak_mid', (-0.02, h - 0.22, 0.0), (w + 0.02, h - 0.16, d + 0.04), bevel=0.01, grain=0)
    box(frame, 'oak_dark', (-0.02, h - 0.16, 0.0), (w + 0.02, h, d + 0.06), bevel=0.012, grain=0)
    if frame.detail == 0:
        band(frame, 0.06, w - 0.06, h - 0.15, h - 0.04, d + 0.0615)
    # shelves and books
    for index, y in enumerate((0.12, 0.55, 0.97, 1.4, h - 0.22)):
        box(frame, 'oak_mid', (0.07, y, 0.02), (w - 0.07, y + 0.03, d - 0.02), bevel=0.004, grain=0)
        if index == 4 or frame.detail > 1:
            continue
        x = 0.1
        room = 0.37 if index < 3 else 0.34
        while x < w - 0.12:
            clear = next((hi for lo, hi in _CURIO_SPANS.get(index, ()) if lo <= x < hi), None)
            if clear is not None:
                x = clear
                continue
            width = float(rng.uniform(0.028, 0.07))
            height = float(rng.uniform(0.18, room - 0.05))
            if x + width > w - 0.09:
                break
            lean = index == 1 and 0.55 < x < 0.62
            material = _BOOKS[int(rng.integers(0, len(_BOOKS)))]
            if index == 2 and 0.5 < x < 0.58:
                material = 'brass'
            if frame.detail == 0 or width > 0.04:
                box(frame, material, (x, y + 0.03, 0.05 + float(rng.uniform(0.0, 0.03))), (x + width, y + 0.03 + height, d - 0.04 - float(rng.uniform(0.0, 0.03))),
                    bevel=0.003 if not lean else 0.0, grain=1)
            x += width + float(rng.uniform(0.0, 0.012))
    _curios(frame, w, d)
    # the latch: the wyvern's eye, a brass boss in a carved ring, polished by the thumbs that press it
    cx, cy = w * 0.5, h - 0.105
    if not latch:
        return
    revolve(frame, 'brass', (cx, cy, d + 0.06), [(0.0, 0.0), (0.022, 0.004), (0.026, 0.012), (0.014, 0.02), (0.0, 0.022)], 10 if frame.detail == 0 else 6, axis=(0.0, 0.0, 1.0))
    revolve(frame, 'oak_mid', (cx, cy, d + 0.055), [(0.0, 0.0), (0.045, 0.0), (0.05, 0.006), (0.044, 0.012), (0.0, 0.012)], 10 if frame.detail == 0 else 6, axis=(0.0, 0.0, 1.0))
    # hands have rubbed the free edge pale
    box(frame, 'oak_weathered', (w - 0.071, 0.95, d - 0.004), (w - 0.002, 1.25, d + 0.004), grain=1)
    for y in (0.3, 1.0, 1.75):
        box(frame, 'iron', (-0.025, y, -0.01), (0.03, y + 0.14, 0.06), bevel=0.004, grain=1)


def _curios(frame: Frame, w: float, d: float) -> None:
    """What the keeper brought out of the nest: a claw and a fang on the shelf at eye height, a candle stub, a jar and a skull-sized stone."""
    y = 0.97 + 0.03
    # the fang, an ivory cone
    revolve(frame, 'candle', (0.2, y, 0.15), [(0.0, 0.0), (0.03, 0.0), (0.022, 0.12), (0.01, 0.22), (0.0, 0.26)], 8 if frame.detail == 0 else 5)
    # the claw: three tapering bars curving up and over
    pts = [np.array(p) for p in ((0.78, y + 0.0, 0.15), (0.8, y + 0.1, 0.15), (0.84, y + 0.18, 0.15), (0.9, y + 0.22, 0.15), (0.95, y + 0.21, 0.15))]
    for a, b, width in zip(pts, pts[1:], (0.04, 0.032, 0.024, 0.016), strict=False):
        bar(frame, 'leather_black', a, b, width, width, bevel=0.0)
    revolve(frame, 'candle', (0.58, y, 0.15), [(0.0, 0.0), (0.02, 0.0), (0.02, 0.06), (0.0, 0.06)], 6)
    revolve(frame, 'candle_wax_old', (0.3, 1.4 + 0.03, 0.15), [(0.0, 0.0), (0.03, 0.0), (0.03, 0.09), (0.0, 0.09)], 8 if frame.detail == 0 else 5)
    revolve(frame, 'clay_pot', (0.9, 1.4 + 0.03, 0.15), [(0.0, 0.0), (0.05, 0.0), (0.065, 0.08), (0.04, 0.16), (0.03, 0.17), (0.0, 0.17)], 10 if frame.detail == 0 else 6)


