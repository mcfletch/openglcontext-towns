"""The nunnery range from outside: limewashed plaster over a pale stone plinth, small deep-set windows, stone quoins and a string course, a slate roof and two chimney stacks on the east face.

Everything is in the range's frame (:mod:`openglcontext_towns.heroes.cathedral.nunnery_plan`). Level 0 draws every dressing, level 1 the walls with their
openings, linings, glass and a block sill and lintel to each window, and level 2 a plain box and the roof. The stand-in fills every opening with dark
and nothing else.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, NunneryPlan, Opening
from openglcontext_towns.heroes.cathedral.nunnery_walls import Face, axes_of, lining, outer_face, plane
from openglcontext_towns.heroes.tavern.exterior_trim import LINTEL, SILL, SURROUND, case, quoins, run
from openglcontext_towns.heroes.trim import Profile
from openglcontext_towns.parts import EYE, beam, gable_roof, prism

__all__ = ['build_exterior', 'build_standin', 'LIME', 'STONE', 'PLINTH', 'STRING', 'PLINTH_CAP']

LIME, STONE, PLINTH = 'nun_limewash', 'ashlar_pale', 'nun_plinth'
SLATE, SLATE_RIDGE, EDGE = 'slate_heavy', 'slate_heavy_ridge', 'roof_edge'
#: The string course at the floor line: a flat underside and a bevelled top.
STRING: Profile = [(0.0, 0.0), (0.08, 0.0), (0.1, 0.05), (0.1, 0.11), (0.04, 0.15), (0.0, 0.15)]
#: The cap of the plinth: a splay back to the wall.
PLINTH_CAP: Profile = [(0.0, 0.0), (0.07, 0.0), (0.07, 0.04), (0.03, 0.09), (0.0, 0.1)]
WALLS = ('north', 'south', 'west', 'east')


def _breaks(face: Face, plan: NunneryPlan, name: str) -> list[tuple[float, float]]:
    """The stretches of ``name``'s face at the ground that no doorway interrupts."""
    doors = sorted((face.opening(o).s0 - 0.05, face.opening(o).s1 + 0.05) for o in plan.openings_in(name, GROUND) if o.kind in ('door', 'hearth'))
    out, start = [], 0.0
    for a, b in doors:
        if a > start:
            out.append((start, a))
        start = max(start, b)
    if face.length > start:
        out.append((start, face.length))
    return out


def _walls(frame: Frame, plan: NunneryPlan) -> None:
    """The four outer faces from the ground to the wall plate with every opening cut and lined, and the stone plinth."""
    for name in WALLS:
        face = outer_face(plan, name, inside=False)
        openings = face.openings(plan.openings_in(name))
        if frame.detail >= 2:
            plane(frame, LIME, face, 0.0, plan.plate)
            continue
        plane(frame, PLINTH, face, 0.0, plan.plinth, openings)
        plane(frame, LIME, face, plan.plinth, plan.plate, openings)
        for plan_opening, o in zip(plan.openings_in(name), openings, strict=True):
            if plan_opening.kind != 'hearth':
                lining(frame, LIME, face, o, plan.wall, sill=plan_opening.kind != 'door')
    _gables(frame, plan)


def _gables(frame: Frame, plan: NunneryPlan) -> None:
    """The two triangles of wall under the roof's ends, each with a dark louvre."""
    x, plate, ridge = plan.x_out, plan.plate, plan.ridge
    z = plan.z_out
    frame.polygon(LIME, [(-x, plate, z), (x, plate, z), (0.0, ridge, z)], u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 1.0, 0.0]))
    frame.polygon(LIME, [(x, plate, -z), (-x, plate, -z), (0.0, ridge, -z)], u_axis=np.array([-1.0, 0.0, 0.0]), v_up=np.array([0.0, 1.0, 0.0]))
    if frame.detail >= 2:
        return
    for sign in (1.0, -1.0):
        zz = sign * (z + 0.004)
        pts = [(-0.3, plate + 1.0, zz), (0.3, plate + 1.0, zz), (0.3, plate + 2.0, zz), (-0.3, plate + 2.0, zz)]
        frame.quad('opening_dark', *(pts if sign > 0 else pts[::-1]), u_axis=np.array([1.0, 0.0, 0.0]))
        if frame.detail == 0:
            for k in range(5):
                frame.box('oak_weathered', np.array([-0.34, plate + 1.05 + k * 0.19, z if sign > 0 else -z - 0.06]), EYE, (0.68, 0.05, 0.06))


def _dressings(frame: Frame, plan: NunneryPlan) -> None:
    """The plinth's cap, the string course, the quoins and the stone round every window and door."""
    for name in WALLS:
        face = outer_face(plan, name, inside=False)
        n = face.wall.normal
        for a, b in _breaks(face, plan, name):
            run(frame, STONE, face.wall.at(a, plan.plinth, 0.0), face.wall.at(b, plan.plinth, 0.0), PLINTH_CAP, n, face.wall.up)
        run(frame, STONE, face.wall.at(0.0, plan.floor_up - 0.2, 0.0), face.wall.at(face.length, plan.floor_up - 0.2, 0.0), STRING, n, face.wall.up)
        for o in plan.openings_in(name):
            _surround(frame, plan, face, o)
    corners = [((plan.x_out, 0.0, plan.z_out), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)), ((-plan.x_out, 0.0, plan.z_out), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
               ((plan.x_out, 0.0, -plan.z_out), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), ((-plan.x_out, 0.0, -plan.z_out), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    quoins(frame, STONE, corners, plan.plinth, plan.plate - 0.3, course=0.4, long=0.6, short=0.3)


def _surround(frame: Frame, plan: NunneryPlan, face: Face, o: Opening) -> None:
    """The dressed stone of an opening: a chamfered band round it and, for a window, a sill and a lintel; a doorway has a worn step."""
    if o.kind == 'hearth':
        return
    wall = face.wall
    p = face.opening(o)
    n = wall.normal
    if o.kind == 'door':
        case(frame, STONE, wall, p.s0, p.t0, p.s1, p.t1, SURROUND, sill=False)
        run(frame, STONE, wall.at(p.s0 - 0.12, p.t1 + 0.06, 0.0), wall.at(p.s1 + 0.12, p.t1 + 0.06, 0.0), LINTEL, n, wall.up)
        step_depth = 0.55 if o.name == 'north-door' else 0.4
        width = p.s1 - p.s0 + 0.4
        frame.box('stone_step', wall.at(p.s0 - 0.2, 0.0, 0.0), axes_of(face), (width, 0.1, step_depth), faces='xXyYZ')
        return
    case(frame, STONE, wall, p.s0, p.t0, p.s1, p.t1, SURROUND, sill=False)
    run(frame, STONE, wall.at(p.s0 - 0.1, p.t1 + 0.06, 0.0), wall.at(p.s1 + 0.1, p.t1 + 0.06, 0.0), LINTEL, n, wall.up)
    run(frame, STONE, wall.at(p.s0 - 0.1, p.t0, 0.0), wall.at(p.s1 + 0.1, p.t0, 0.0), SILL, n, wall.up)


def _windows(frame: Frame, plan: NunneryPlan) -> None:
    """The glass and its frame set in the middle of the wall's thickness: lead cames and an oak frame, and iron bars across the ground-floor windows."""
    depth = plan.wall / 2.0
    for name in WALLS:
        face = outer_face(plan, name, inside=False)
        wall = face.wall
        for o in plan.openings_in(name):
            if o.kind not in ('window', 'slit'):
                continue
            p = face.opening(o)
            frame.quad('glass_clear', wall.at(p.s0, p.t0, -depth), wall.at(p.s1, p.t0, -depth), wall.at(p.s1, p.t1, -depth), wall.at(p.s0, p.t1, -depth), cell=2.0)
            if frame.detail >= 1:
                continue
            f = 0.045
            for t in (p.t0 + f / 2, p.t1 - f / 2, p.t0 + (p.t1 - p.t0) * 0.62):
                beam(frame, 'oak_dark', wall.at(p.s0, t, -depth), wall.at(p.s1, t, -depth), f, 0.06, wall.normal, both_sides=True)
            for s in (p.s0 + f / 2, (p.s0 + p.s1) / 2.0, p.s1 - f / 2):
                beam(frame, 'oak_dark', wall.at(s, p.t0, -depth), wall.at(s, p.t1, -depth), f if s != (p.s0 + p.s1) / 2.0 else 0.03, 0.06, wall.normal, both_sides=True)
            if o.level == GROUND and o.kind == 'window':
                for k in range(3):
                    s = p.s0 + (k + 1) * (p.s1 - p.s0) / 4.0
                    beam(frame, 'iron', wall.at(s, p.t0 - 0.02, 0.0 - 0.06), wall.at(s, p.t1 + 0.02, -0.06), 0.02, 0.02, wall.normal)


def _roof(frame: Frame, plan: NunneryPlan) -> None:
    """The gabled slate roof with its eaves and rake boards and a ridge of capped slates."""
    gable_roof(frame, tile=SLATE, edge=EDGE, x0=-plan.x_out, x1=plan.x_out, z_back=-plan.z_out, z_front=plan.z_out, y_eave=plan.plate, ridge_axis='z', pitch=plan.pitch,
               eave_over=plan.eave_over, gable_over=plan.gable_over, ridge_cap=SLATE_RIDGE if frame.detail < 2 else None, cell=1.0 if frame.detail == 0 else 4.0)


def _stacks(frame: Frame, plan: NunneryPlan) -> None:
    """The two chimney breasts against the east face and the flues that rise from them: wide to the ground floor's ceiling, a corbelled step, then a narrow flue to the top with a cap and two pots."""
    x = plan.x_out
    for h in plan.hearths():
        z0, z1 = h.z - h.stack_wide / 2.0, h.z + h.stack_wide / 2.0
        top = plan.floor_up - 0.2
        faces = 'XyYzZ'
        frame.box(STONE, np.array([x, 0.0, z0]), EYE, (h.stack_out, top, z1 - z0), faces=faces, long_axis=1)
        flue = 0.35
        if frame.detail >= 2:
            frame.box(STONE, np.array([x, top, h.z - flue]), EYE, (0.6, h.top - top, 2 * flue), faces=faces, long_axis=1)
            continue
        frame.box(STONE, np.array([x, top, z0 + 0.25]), EYE, (h.stack_out - 0.2, 0.18, z1 - z0 - 0.5), faces=faces)
        frame.box(STONE, np.array([x, top + 0.18, h.z - flue - 0.1]), EYE, (0.7, 0.15, 2 * flue + 0.2), faces=faces)
        frame.box(STONE, np.array([x, top + 0.33, h.z - flue]), EYE, (0.6, h.top - top - 0.33, 2 * flue), faces=faces, long_axis=1)
        for grow, y in ((0.06, h.top - 0.34), (0.1, h.top - 0.17)):
            frame.box('stone_warm', np.array([x, y, h.z - flue - grow]), EYE, (0.6 + grow, 0.17, 2 * flue + 2 * grow), faces=faces)
        if frame.detail == 0:
            for dz in (-0.14, 0.14):
                prism(frame, 'clay_pot', (x + 0.3, h.top, h.z + dz), 0.1, 0.38, sides=8, radius_top=0.085)


def _door_fittings(frame: Frame, plan: NunneryPlan) -> None:
    """The hood over the porter's door, with a bracket for its lamp, and a worn threshold in every doorway."""
    face = outer_face(plan, 'north', inside=False)
    wall = face.wall
    door = plan.opening('north-door')
    p = face.opening(door)
    mid = (p.s0 + p.s1) / 2.0
    # a pent hood on two oak brackets: a slate slope that falls away from the wall, its underside and its edge board
    hood_t = door.head + 0.55
    reach = 0.85
    half = (p.s1 - p.s0) / 2.0 + 0.5
    for sign in (-1.0, 1.0):
        s = mid + sign * (half - 0.1)
        beam(frame, 'oak_dark', wall.at(s, hood_t - 0.6, 0.02), wall.at(s, hood_t - 0.05, reach - 0.05), 0.1, 0.1, wall.up)
        frame.box('oak_dark', wall.at(s - 0.05, hood_t - 0.6, 0.0), axes_of(face), (0.1, 0.6, 0.1))
    frame.quad(SLATE, wall.at(mid - half, hood_t, reach), wall.at(mid + half, hood_t, reach), wall.at(mid + half, hood_t + 0.35, 0.0), wall.at(mid - half, hood_t + 0.35, 0.0), cell=1.0)
    frame.quad('oak_weathered', wall.at(mid - half, hood_t + 0.3, 0.0), wall.at(mid + half, hood_t + 0.3, 0.0), wall.at(mid + half, hood_t - 0.05, reach), wall.at(mid - half, hood_t - 0.05, reach))
    frame.quad(EDGE, wall.at(mid - half, hood_t - 0.08, reach), wall.at(mid + half, hood_t - 0.08, reach), wall.at(mid + half, hood_t, reach), wall.at(mid - half, hood_t, reach))
    # the lamp's bracket
    lamp = next(lamp for lamp in plan.lanterns() if lamp.name == 'door-lantern')
    top = lamp.y + 0.67
    x = lamp.x
    beam(frame, 'iron', np.array([x, top, plan.z_out]), np.array([x, top, plan.z_out + 0.45]), 0.03, 0.03, np.array([0.0, 1.0, 0.0]))
    beam(frame, 'iron', np.array([x, top - 0.3, plan.z_out]), np.array([x, top, plan.z_out + 0.4]), 0.02, 0.02, np.array([1.0, 0.0, 0.0]))


def build_exterior(frame: Frame, plan: NunneryPlan) -> None:
    """The range from outside at ``frame.detail``."""
    _walls(frame, plan)
    _roof(frame, plan)
    _stacks(frame, plan)
    if frame.detail >= 2:
        return
    _dressings(frame, plan)
    _windows(frame, plan)
    if frame.detail == 0:
        _door_fittings(frame, plan)


def build_standin(frame: Frame, plan: NunneryPlan) -> None:
    """A dark panel in every opening of the outer walls: what a camera far from the range sees through a window or a doorway, where the rooms are not drawn."""
    for name in WALLS:
        face = outer_face(plan, name, inside=False)
        wall = face.wall
        for o in plan.openings_in(name):
            if o.kind == 'hearth':
                continue
            p = face.opening(o)
            d = -plan.wall * 0.7
            frame.quad('opening_dark', wall.at(p.s0, p.t0, d), wall.at(p.s1, p.t0, d), wall.at(p.s1, p.t1, d), wall.at(p.s0, p.t1, d))
