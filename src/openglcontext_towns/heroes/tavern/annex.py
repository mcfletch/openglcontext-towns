"""The annex on the east flank: a corridor and two private rooms on fieldstone, a store above in timber and plaster, under a slate gable.

The corridor runs from the passage in the tower wall to a back door. Each private room has a settle, a small table and a
hatch to the corridor for service. The inside is in :mod:`openglcontext_towns.heroes.tavern.annex_inside`. The store above has a hoist door in the gable end.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.tavern.exterior_trim import (
    CASING,
    LINTEL,
    PLINTH_BASE,
    bracket,
    carved_quad,
    casement,
    finial,
    path_run,
    quoins,
    run,
    spike,
    strap_hinge,
    studs,
)
from openglcontext_towns.heroes.trim import FASCIA, NOSING, Profile
from openglcontext_towns.parts import (
    Opening,
    WallFrame,
    beam,
    chimney,
    gable_infill,
    gable_roof,
    prism,
    timber_frame,
    wall_panel,
)
from openglcontext_towns.rng import Stream

__all__ = ['Annex', 'BACKING', 'build_annex_exterior', 'window_openings']


class Annex:
    """The annex's dimensions, in the tavern's frame (x east, z toward the street)."""

    x0 = 10.0
    x1 = 22.0
    z0 = -5.0
    z1 = 5.0
    lower = 2.9
    upper = 2.6
    corridor = 0.8
    pitch = 40.0

    @classmethod
    def top(cls) -> float:
        return cls.lower + cls.upper

    @classmethod
    def rooms(cls) -> list[tuple[float, float, float, float]]:
        """The two private rooms as (x0, x1, z0, z1) inside the walls: north of the corridor and south of it."""
        t = 0.45
        x0, x1 = 12.1, cls.x1 - t
        return [(x0, x1, cls.corridor + 0.1, cls.z1 - t), (x0, x1, cls.z0 + t, -cls.corridor - 0.1)]


def _faces() -> list[tuple[str, WallFrame, float]]:
    a = Annex
    return [('north', WallFrame((a.x0, 0.0, a.z1), (1, 0, 0)), a.x1 - a.x0),
            ('south', WallFrame((a.x1, 0.0, a.z0), (-1, 0, 0)), a.x1 - a.x0),
            ('east', WallFrame((a.x1, 0.0, a.z1), (0, 0, -1)), a.z1 - a.z0)]


#: The plan of the annex's walls, clockwise from above, running into the tower at its west end.
OUTLINE = [(Annex.x0, Annex.z1), (Annex.x1, Annex.z1), (Annex.x1, Annex.z0), (Annex.x0, Annex.z0)]
#: The jetty bearer under the timber storey: a chamfered underside and a flat face.
JETTY: Profile = [(0.0, -0.12), (0.08, -0.12), (0.2, 0.0), (0.22, 0.0), (0.22, 0.36), (0.0, 0.36)]
LOWER_WINDOWS = ((3.0, 4.1), (7.2, 8.3))


def lower_window_spans(face: str) -> list[tuple[float, float]]:
    """The x range each ground-floor window of the ``'north'`` or ``'south'`` face covers, in the building's frame, lowest first."""
    wall = next(w for name, w, _ in _faces() if name == face)
    spans = []
    for s0, s1 in LOWER_WINDOWS:
        xs = sorted((float(wall.at(s0, 0.0)[0]), float(wall.at(s1, 0.0)[0])))
        spans.append((xs[0], xs[1]))
    return sorted(spans)


#: How far behind the face of the wall a window's dark backing stands, between the reveal and the inner face of the room's wall.
BACKING = 0.38


def _openings(name: str, width: float) -> tuple[list[Opening], list[Opening]]:
    """The ground floor's openings and the timber storey's of the ``name`` face, ``width`` long."""
    if name == 'east':
        return [Opening(width / 2 - 0.6, 0.0, width / 2 + 0.6, 2.2, 'door')], [Opening(width / 2 - 0.5, 0.2, width / 2 + 0.5, 1.9, 'door')]
    return ([Opening(s0, 0.9, s1, 2.0, 'window') for s0, s1 in LOWER_WINDOWS],
            [Opening(2.0, 0.8, 3.1, 2.0, 'window'), Opening(6.0, 0.8, 7.1, 2.0, 'window')])


def window_openings() -> list[tuple[str, WallFrame, Opening]]:
    """Every window of the wing: its face, the frame of its storey's wall and the opening in it."""
    out = []
    for name, wall, width in _faces():
        lower, upper = _openings(name, width)
        upper_wall = WallFrame(wall.at(0, Annex.lower), wall.right)
        out += [(name, where, o) for where, openings in ((wall, lower), (upper_wall, upper)) for o in openings if o.kind == 'window']
    return out


def _backing(frame: Frame, wall: WallFrame, o: Opening, margin: float) -> None:
    """A dark face behind a window, turned outward, so that it shows from outside and is not seen from the room. ``margin`` is how far
    it reaches past the opening each way, to meet a slanting look."""
    s0, s1, t0, t1 = o.s0 - margin, o.s1 + margin, o.t0 - margin, o.t1 + margin
    frame.quad('plain_dark', wall.at(s0, t0, -BACKING), wall.at(s1, t0, -BACKING), wall.at(s1, t1, -BACKING), wall.at(s0, t1, -BACKING),
               cell=9.0)


def build_annex_exterior(frame: Frame, stream: Stream) -> None:
    """Both storeys' outer walls with their plinth, quoins, jetty bearer, corner posts and window and door trim, the roof with its fascia, rafter ends and bargeboards, the hoist, the chimney and the back door."""
    a = Annex
    for name, wall, width in _faces():
        lower, upper = _openings(name, width)
        wall_panel(frame, 'fieldstone', wall, width, a.lower, lower, reveal=0.3, reveal_material='stone_warm')
        upper_wall = WallFrame(wall.at(0, a.lower), wall.right)
        timber_frame(frame, upper_wall, width, a.upper, upper, stream.child('upper', name), timber='oak_dark', plaster='plaster_cream',
                     style='close' if name == 'east' else 'panel', post=0.18)
        for o in lower:
            if o.kind == 'window':
                casement(frame, wall, o)
                _backing(frame, wall, o, 0.2)
        for o in upper:
            if o.kind == 'window':
                casement(frame, upper_wall, o)
                _backing(frame, upper_wall, o, 0.6)     # the timber wall is a single face with no reveal
        if name == 'east':
            _back_door(frame, wall, width, lower[0])
            _hoist(frame, upper_wall, width, upper[0])
    _walls_trim(frame)
    roof = gable_roof(frame, tile='slate_heavy', edge='roof_edge', x0=a.x0, x1=a.x1, z_back=a.z0, z_front=a.z1, y_eave=a.top(), ridge_axis='x',
                      pitch=a.pitch, eave_over=0.5, gable_over=0.35, ridge_cap='slate_heavy_ridge', cell=1.0)
    if frame.detail < 2:
        for front in (True, False):
            gable_infill(frame, plaster='plaster_cream', timber='oak_dark', x0=a.x0, x1=a.x1, z_back=a.z0, z_front=a.z1, y_eave=a.top(),
                         ridge_axis='x', pitch=a.pitch, front=front, stream=stream.child('gable', int(front)), framed=True)
        chimney(frame, material='fieldstone', cap='stone_blocks', x=a.x0 + 2.6, z=0.0, y0=a.lower, y1=a.top() + roof['ridge'] + 0.9, size=(0.9, 0.9), pots=2,
                pot_mat='clay_pot')
        _eaves(frame, roof['ridge'])
        _chimney_flashing(frame, a.x0 + 2.6, a.top() + roof['ridge'])


def _inside_tower(x: float, z: float) -> bool:
    """True of the middle of a wall segment that lies in the thickness of the tower's wall."""
    return x < Annex.x0 + 0.9


def _walls_trim(frame: Frame) -> None:
    """The plinth, the quoined corners, the jetty bearer with its brackets and carved face, and the timber corner posts."""
    a = Annex
    if frame.detail > 1:
        return
    path_run(frame, 'stone_blocks', OUTLINE, 0.0, PLINTH_BASE, skip=_inside_tower)
    corners = (((a.x1, 0.0, a.z1), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)), ((a.x1, 0.0, a.z0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    quoins(frame, 'stone_warm', corners, 0.46, a.lower - 0.02, course=0.36, long=0.55, short=0.28)
    path_run(frame, 'oak_dark', OUTLINE, a.lower, JETTY, skip=_inside_tower)
    if frame.detail == 0:
        for p0, p1, up, normal in (((a.x0 + 0.9, a.lower, a.z1), (a.x1 - 0.3, a.lower, a.z1), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                                   ((a.x1, a.lower, a.z1 - 0.3), (a.x1, a.lower, a.z0 + 0.3), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
                                   ((a.x1 - 0.3, a.lower, a.z0), (a.x0 + 0.9, a.lower, a.z0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))):
            carved_quad(frame, np.array(p0) + np.array(normal) * 0.222, np.array(p1) + np.array(normal) * 0.222, np.array(up), 0.36, normal=np.array(normal))
    # corner posts above the jetty, with a foot block and a cap, and brackets under the bearer at intervals
    for x, z in ((a.x1, a.z1), (a.x1, a.z0)):
        sx, sz = (1.0 if x > a.x0 else -1.0), (1.0 if z > 0 else -1.0)
        origin = np.array([x - 0.17 + 0.03 * sx, a.lower + 0.36, z - 0.17 + 0.03 * sz])
        frame.box('oak_dark', origin, np.eye(3), (0.34, a.upper - 0.36 - 0.1, 0.34), long_axis=1, faces='xXzZ')
        frame.box('oak_mid', origin + np.array([-0.03, a.upper - 0.46, -0.03]), np.eye(3), (0.4, 0.1, 0.4))
    if frame.detail == 0:
        for k in range(7):
            x = a.x0 + 1.4 + k * 1.65
            for z, normal in ((a.z1, (1.0, 0.0, 0.0)), (a.z0, (1.0, 0.0, 0.0))):
                out = np.array([0.0, 0.0, 1.0 if z > 0 else -1.0])
                bracket(frame, 'oak_dark', np.array([x, a.lower - 0.12, z + out[2] * 0.0]), out, np.array(normal), 0.2, 0.34, 0.1)
        for z in (-3.3, 3.3):
            bracket(frame, 'oak_dark', np.array([a.x1, a.lower - 0.12, z]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.2, 0.34, 0.1)


def _back_door(frame: Frame, wall: WallFrame, width: float, o: Opening) -> None:
    """The back door of the corridor: the plank leaf in its reveal, a casing, a carved oak lintel, strap hinges and a stone step with a nosing."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    frame.box('door_oak', wall.at(o.s0, 0.0, -0.2), axes, (o.s1 - o.s0, 2.2, 0.07), long_axis=1)
    for sign, s in ((-1.0, o.s0), (1.0, o.s1)):
        run(frame, 'oak_mid', wall.at(s, 0.0, 0.0), wall.at(s, o.t1, 0.0), CASING, wall.normal, sign * wall.right)
    a, b = wall.at(o.s0 - 0.2, o.t1, 0.0), wall.at(o.s1 + 0.2, o.t1, 0.0)
    run(frame, 'oak_dark', a, b, LINTEL, wall.normal, wall.up)
    if frame.detail == 0:
        carved_quad(frame, a + wall.normal * 0.1, b + wall.normal * 0.1, wall.up, 0.1, normal=wall.normal, lift=0.002)
        for t in (0.5, 1.6):
            strap_hinge(frame, wall, o.s0 + 0.05, t, 0.55, depth=-0.12, width=0.09)
            studs(frame, wall.at(o.s0 + 0.7, t, -0.115), wall.at(o.s1 - 0.1, t, -0.115), 4, wall.normal, 0.04)
    centre = (o.s0 + o.s1) / 2
    frame.box('stone_step', wall.at(centre - 0.8, 0.0, 0.0), axes, (1.6, 0.14, 0.55))
    run(frame, 'stone_warm', wall.at(centre - 0.8, 0.12, 0.55), wall.at(centre + 0.8, 0.12, 0.55), NOSING, wall.normal)


def _hoist(frame: Frame, wall: WallFrame, width: float, o: Opening) -> None:
    """The loft door's casing and the hoist: the beam over the door braced from the wall, an iron wall plate, a pulley and a rope with a hook."""
    run_s = [(-1.0, o.s0), (1.0, o.s1)]
    for sign, s in run_s:
        run(frame, 'oak_mid', wall.at(s, o.t0, 0.0), wall.at(s, o.t1, 0.0), CASING, wall.normal, sign * wall.right)
    a, b = wall.at(o.s0 - 0.2, o.t1, 0.0), wall.at(o.s1 + 0.2, o.t1, 0.0)
    run(frame, 'oak_dark', a, b, LINTEL, wall.normal, wall.up)
    frame.box('door_oak', wall.at(o.s0, o.t0, -0.05), np.stack([wall.right, wall.up, wall.normal]), (o.s1 - o.s0, o.t1 - o.t0, 0.05), long_axis=1)
    centre = width / 2
    x = Annex.x1
    y_beam = Annex.lower + 2.35
    z = Annex.z1 - centre
    if frame.detail > 0:
        return
    carved_quad(frame, a + wall.normal * 0.1, b + wall.normal * 0.1, wall.up, 0.1, normal=wall.normal, lift=0.002)
    beam(frame, 'oak_dark', np.array([x + 0.02, y_beam - 0.4, z]), np.array([x + 0.78, y_beam, z]), 0.1, 0.12, np.array([0.0, 0.0, 1.0]))
    frame.box('iron', np.array([x - 0.0, y_beam - 0.12, z - 0.15]), np.eye(3), (0.025, 0.44, 0.3))
    end = x + 0.93
    frame.box('iron', np.array([end - 0.04, y_beam - 0.2, z - 0.09]), np.eye(3), (0.08, 0.2, 0.03))
    frame.box('iron', np.array([end - 0.04, y_beam - 0.2, z + 0.06]), np.eye(3), (0.08, 0.2, 0.03))
    wheel = [np.array([end + 0.1 * math.sin(k * math.tau / 12), y_beam - 0.12 + 0.1 * math.cos(k * math.tau / 12), z]) for k in range(12)]
    frame.polygon('iron', wheel)
    frame.polygon('iron', wheel[::-1])
    frame.box('linen', np.array([end + 0.09, y_beam - 1.9, z - 0.012]), np.eye(3), (0.02, 1.78, 0.024))
    frame.box('iron', np.array([end + 0.07, y_beam - 2.05, z - 0.02]), np.eye(3), (0.06, 0.16, 0.04))


def _eaves(frame: Frame, ridge: float) -> None:
    """A fascia and rafter ends along each eave, and a carved bargeboard with pendants and a finial on the east gable."""
    a = Annex
    tan = math.tan(math.radians(a.pitch))
    x_a, x_b = a.x0 - 0.35, a.x1 + 0.35
    y_edge = a.top() - 0.5 * tan
    for sign in (-1.0, 1.0):
        z = sign * (a.z1 + 0.5)
        run(frame, 'oak_dark', (x_a, y_edge - 0.25, z), (x_b, y_edge - 0.25, z), FASCIA, (0.0, 0.0, sign))
        count = 20 if frame.detail == 0 else 10
        for k in range(count):
            x = a.x0 + 0.3 + (a.x1 - a.x0 - 0.6) * k / (count - 1)
            under = a.top() - 0.11 - 0.06
            beam(frame, 'oak_dark', np.array([x, under, sign * (a.z1 - 0.05)]), np.array([x, y_edge - 0.11 - 0.06, sign * (a.z1 + 0.45)]), 0.09, 0.1, np.array([0.0, 1.0, 0.0]))
    x = x_b + 0.02
    apex = a.top() + ridge
    for sign in (-1.0, 1.0):
        z = sign * (a.z1 + 0.5)
        run(frame, 'oak_dark', (x, y_edge - 0.2, z), (x, apex - 0.2, 0.0), FASCIA, (1.0, 0.0, 0.0))
        frame.box('oak_dark', np.array([x - 0.05, y_edge - 0.62, z - 0.07]), np.eye(3), (0.12, 0.42, 0.14), faces='xXyYzZ')
    if frame.detail == 0:
        finial(frame, 'oak_dark', (x, apex + 0.02, 0.0), 0.42, 0.06)
        prism(frame, 'oak_dark', (x + 0.04, apex - 0.62, 0.0), 0.03, 0.34, sides=6, radius_top=0.08, cap=True)
        spike(frame, 'oak_dark', (x + 0.04, apex - 0.74, 0.0), 0.05, -0.14)


def _chimney_flashing(frame: Frame, x: float, y_ridge: float) -> None:
    """Lead flashing where the stack leaves the roof: an apron up the stack on each slope."""
    tan = math.tan(math.radians(Annex.pitch))
    run_z, rise = 0.55, 0.55 * tan
    for sign in (-1.0, 1.0):
        pts = [np.array([x - 0.62, y_ridge + 0.02, sign * 0.0]), np.array([x + 0.62, y_ridge + 0.02, sign * 0.0]),
               np.array([x + 0.62, y_ridge + 0.02 - rise, sign * run_z]), np.array([x - 0.62, y_ridge + 0.02 - rise, sign * run_z])]
        if sign > 0:
            frame.quad('lead', pts[0], pts[3], pts[2], pts[1])
        else:
            frame.quad('lead', pts[0], pts[1], pts[2], pts[3])
