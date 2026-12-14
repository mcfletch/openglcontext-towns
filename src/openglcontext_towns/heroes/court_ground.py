"""The ground of the Wyvern's Nest's court: grass, the street, the cobbled forecourt, trodden earth, paths, ruts and puddles.

The ground is one flat model in the tavern's frame, drawn as layers a centimetre or two apart: grass at the bottom, trodden earth
over it where people and animals go, cobbles over that, and the wear of wheels and water on top. Each patch has an irregular
edge so that cobbles run out into earth and earth into grass without a straight line between them.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court import EAST_X, FRONT_Z, REAR_Z, THICKNESS, WEST_X
from openglcontext_towns.rng import Stream

__all__ = ['build_ground', 'wobbly_rect', 'GRASS_Y', 'TRODDEN_Y', 'COBBLE_Y', 'RUT_Y', 'PUDDLE_Y']

#: Heights of the layers, metres: grass lowest, then trodden earth, cobbles, ruts, and water on top.
GRASS_Y, STREET_Y, TRODDEN_Y, PATH_Y, COBBLE_Y, THRESHOLD_Y, RUT_Y, PUDDLE_Y = -0.06, -0.04, -0.05, -0.04, -0.03, -0.022, -0.02, -0.014

Point = tuple[float, float]


def wobbly_rect(x0: float, z0: float, x1: float, z1: float, stream: Stream, *, jitter: float = 0.35, step: float = 1.0, round_corners: float = 0.0) -> list[Point]:
    """The outline of a rectangle as (x, z) points going clockwise seen from above, every ``step`` metres, each moved up to ``jitter`` metres in or out.

    ``round_corners`` cuts each corner back by that distance, which makes a patch of earth look trodden rather than laid.
    """
    c = round_corners
    corners = [(x0 + c, z1), (x1 - c, z1), (x1, z1 - c), (x1, z0 + c), (x1 - c, z0), (x0 + c, z0), (x0, z0 + c), (x0, z1 - c)] if c else [(x0, z1), (x1, z1), (x1, z0), (x0, z0)]
    points: list[Point] = []
    for k, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1])):
        length = math.dist(a, b)
        count = max(1, round(length / step))
        nx, nz = (b[1] - a[1]) / max(length, 1e-9), -(b[0] - a[0]) / max(length, 1e-9)
        for i in range(count):
            t = i / count
            s = stream.child('edge', k, i)
            j = s.uniform(-jitter, jitter)
            points.append((a[0] + (b[0] - a[0]) * t + nx * j, a[1] + (b[1] - a[1]) * t + nz * j))
    return points


def _fan(frame: Frame, material: str, outline: Sequence[Point], y: float, *, color: tuple[float, float, float] | None = None) -> None:
    """A patch of ground: triangles from the middle of ``outline`` to each of its edges, facing up, the texture running along the world's x and z."""
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, list(outline[1:]) + [outline[0]]))
    points = list(outline) if area < 0 else list(outline)[::-1]
    cx = sum(p[0] for p in points) / len(points)
    cz = sum(p[1] for p in points) / len(points)
    extra = {} if color is None else {'color': color}
    for a, b in zip(points, points[1:] + points[:1]):
        frame.polygon(material, [(cx, y, cz), (a[0], y, a[1]), (b[0], y, b[1])], u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]), **extra)


def _ellipse(cx: float, cz: float, rx: float, rz: float, stream: Stream, *, turn: float = 0.0, count: int = 18, wobble: float = 0.12) -> list[Point]:
    """The outline of an irregular ellipse, clockwise from above."""
    c, s = math.cos(turn), math.sin(turn)
    out: list[Point] = []
    for k in range(count):
        a = -2 * math.pi * k / count
        r = 1.0 + stream.child('e', k).uniform(-wobble, wobble)
        x, z = rx * r * math.cos(a), rz * r * math.sin(a)
        out.append((cx + x * c - z * s, cz + x * s + z * c))
    return out


def _lane(centre: Sequence[Point], width: float, stream: Stream, *, jitter: float = 0.2) -> list[Point]:
    """The outline of a strip ``width`` wide along the polyline ``centre``, its edges wavering by ``jitter``; clockwise from above."""
    pts = np.asarray(centre, dtype='f8')
    along = np.gradient(pts, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    side = np.stack([along[:, 1], -along[:, 0]], axis=1)
    left, right = [], []
    for k, (p, n) in enumerate(zip(pts, side)):
        s = stream.child('lane', k)
        left.append(tuple(p + n * (width / 2 + s.uniform(-jitter, jitter))))
        right.append(tuple(p - n * (width / 2 + s.uniform(-jitter, jitter))))
    return [(float(a), float(b)) for a, b in left + right[::-1]]


def _lane_points(a: Point, b: Point, count: int) -> list[Point]:
    return [(a[0] + (b[0] - a[0]) * k / count, a[1] + (b[1] - a[1]) * k / count) for k in range(count + 1)]


def build_ground(frame: Frame) -> None:
    """Every layer of the ground: see the module's description."""
    stream = Stream(0x6a0d, 'ground')
    half = 90.0
    inner_x0, inner_x1 = WEST_X + THICKNESS / 2, EAST_X - THICKNESS / 2
    inner_z1 = FRONT_Z - THICKNESS / 2
    frame.quad('grass', (-half, GRASS_Y, half), (half, GRASS_Y, half), (half, GRASS_Y, -half), (-half, GRASS_Y, -half), cell=30.0)
    # the street, and its verge
    frame.quad('cobble_grey', (-45.0, STREET_Y, 30.0), (45.0, STREET_Y, 30.0), (45.0, STREET_Y, FRONT_Z + 0.2), (-45.0, STREET_Y, FRONT_Z + 0.2), cell=6.0)
    _fan(frame, 'dirt_dark', wobbly_rect(-45.0, 30.0, 45.0, 31.6, stream.child('verge'), jitter=0.25, step=2.0), STREET_Y - 0.002)
    # trodden earth where people and animals go: the forecourt's margins, the way along the tower's flanks, the stable's front, the rear court
    for name, material, rect in (('forecourt', 'grass_dry', (inner_x0 + 0.6, 9.5, inner_x1 - 0.6, inner_z1)), ('stable-front', 'yard_mud', (inner_x0 + 0.2, -9.2, -12.3, -1.5)),
                                 ('rear-court', 'yard_mud', (inner_x0 + 0.2, -22.0, -3.0, -9.5)), ('rear-east', 'grass_dry', (1.0, -23.0, 18.0, -12.0)),
                                 ('annex-way', 'grass_dry', (11.0, 5.5, 20.5, 9.5))):
        _fan(frame, material, wobbly_rect(*rect, stream.child(name), jitter=0.5, step=1.2, round_corners=1.2), TRODDEN_Y)
    _fan(frame, 'grass_dry', _lane(_lane_points((-13.0, 10.0), (-16.0, -3.0), 5), 3.4, stream.child('west-lane')), TRODDEN_Y)
    # the cobbled forecourt, and the cobbles that run through the gate to the street
    _fan(frame, 'cobble_warm', wobbly_rect(-11.5, 11.0, 11.5, inner_z1 - 0.05, stream.child('cobbles'), jitter=0.3, step=1.0), COBBLE_Y)
    _fan(frame, 'cobble_warm', wobbly_rect(-3.0, inner_z1 - 1.0, 3.0, FRONT_Z + 1.2, stream.child('throat'), jitter=0.1, step=1.0), COBBLE_Y + 0.002)
    # the gate's threshold is worn to earth by hooves and wheels, with the ruts of carts running in toward the porch
    _fan(frame, 'dirt_dark', wobbly_rect(-2.4, 20.0, 2.4, FRONT_Z + 1.0, stream.child('threshold'), jitter=0.3, step=0.8, round_corners=0.8), THRESHOLD_Y)
    for k, x in enumerate((-0.95, 0.95)):
        track = [(x + 0.1 * math.sin(z * 0.7 + k), z) for z in np.linspace(FRONT_Z + 1.0, 14.0, 12)]
        _fan(frame, 'cobble_wet', _lane(track, 0.42, stream.child('rut', k), jitter=0.04), RUT_Y)
    for k, (x, z, rx, rz) in enumerate(((0.95, 21.8, 0.7, 0.3), (-0.95, 19.2, 0.55, 0.26), (0.9, 16.6, 0.45, 0.22), (-1.3, 23.9, 0.5, 0.25))):
        _fan(frame, 'puddle', _ellipse(x, z, rx, rz, stream.child('puddle', k)), PUDDLE_Y)
    # the gravel way from the tower's yard door to the garden gate, and the board path's run out through the rear gate
    frame.quad('gravel', (-2.0, PATH_Y, -12.0), (2.0, PATH_Y, -12.0), (2.0, PATH_Y, -22.0), (-2.0, PATH_Y, -22.0), cell=4.0)
    _fan(frame, 'gravel', wobbly_rect(-1.3, REAR_Z - 0.4, 1.3, -47.2, stream.child('rear-path'), jitter=0.12, step=0.8), PATH_Y)
    _fan(frame, 'dirt_dark', wobbly_rect(-3.2, REAR_Z - 5.0, 3.2, REAR_Z - 0.5, stream.child('rear-apron'), jitter=0.4, step=1.0, round_corners=1.0), PATH_Y)
    _fan(frame, 'dirt_dark', wobbly_rect(EAST_X + 0.4, -22.6, EAST_X + 3.6, -17.4, stream.child('postern-apron'), jitter=0.3, step=0.8, round_corners=0.8), PATH_Y)
    # the foot of the wall: a strip of long grass along its outside, left by the scythe
    for k, (a, b) in enumerate((((WEST_X - 0.6, REAR_Z - 0.6), (WEST_X - 0.6, FRONT_Z)), ((WEST_X, REAR_Z - 0.6), (EAST_X + 0.6, REAR_Z - 0.6)),
                                ((EAST_X + 0.6, REAR_Z), (EAST_X + 0.6, FRONT_Z)))):
        _fan(frame, 'grass_dry', _lane(_lane_points(a, b, 24), 1.6, stream.child('foot', k), jitter=0.25), GRASS_Y + 0.004)
