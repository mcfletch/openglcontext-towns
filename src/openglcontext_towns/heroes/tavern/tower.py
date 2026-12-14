"""The outside of the tower: the fieldstone drum with its slits, the porch and door, the broken upper stage of stone and timber, and the roof.

Everything here is drawn when the building is seen from outside. What is inside the wall (the room, the stairs in the
thickness of the wall) is in :mod:`openglcontext_towns.heroes.tavern.inside`. The ground stage is original fieldstone with a
batter; the upper stage keeps four arcs of the old wall with broken tops, and between them timber-framed bays in
thinner walls carry large windows. A streak of soot runs up the front arc from where the wyrm broke the wall.

From the ground up the stone stage has a plinth with a moulded cap, quoined porch piers and dressed slits. A corbelled string
course closes the stone at 8.1 m and carries a carved oak bressumer, on which the timber bays stand between corner posts with
brackets under a carved top plate. The eaves have a soffit with rafter ends, a fascia, a gutter and two rain spouts; lead rolls run
up the cone to a flashed stack with a moulded cap. The mouldings and ironwork are in :mod:`openglcontext_towns.heroes.tavern.exterior_trim`.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import (
    TAU,
    Gap,
    arc_gap,
    polar,
    reveal,
    revolve,
    ring_band,
    ring_face,
    ring_floor,
    wedge,
)
from openglcontext_towns.heroes.stonework import stone_relief
from openglcontext_towns.heroes.tavern import exterior_trim as xt
from openglcontext_towns.heroes.tavern.plan import (
    UPPER_SLIT_WIDTH,
    UPPER_SPLAY_WIDTH,
    Alcove,
    TavernPlan,
    Window,
    wrap,
)
from openglcontext_towns.heroes.trim import CORNICE, FASCIA, NOSING, STRING_COURSE, Profile
from openglcontext_towns.parts import EYE, Opening, WallFrame, beam, prism, timber_frame, wall_panel
from openglcontext_towns.props import bracket_lantern
from openglcontext_towns.rng import Stream

__all__ = ['build_exterior', 'SCORCH', 'broken_top', 'PORCH_REACH', 'PORCH_CLEAR']

#: The angle of the streak of soot on the front arc.
SCORCH = math.radians(14.0)
STEP = math.radians(2.0)
#: The width of a stained-glass window's opening at the outside face; it splays to the window's own width inside.
SLIT = 0.9
#: An arrow slit: its width at the outside face, its sill and head there, and the sill, head and width of its splay in the back of the alcove.
ARROW_WIDTH = 0.22
ARROW = (1.45, 2.1)
ARROW_BACK = (1.35, 2.2)
ARROW_SPLAY = 0.55
#: A lining's end in a room reaches this far past the rim of the opening, and stands this far out of the room's face, so that the
#: two cross. They are weathered apart, and an end that only meets the face leaves a crack to see out through.
LAP = 0.04
PROUD = 0.025
#: How far the porch stands out from the tower's face, and half the width between its piers.
PORCH_REACH = 1.5
PORCH_CLEAR = 1.5
#: The roof's profile as (radius, height above ``TavernPlan.eaves``) from the eaves up to the stack.
ROOF = [(12.9, -0.05), (12.3, 0.35), (10.5, 1.5), (8.2, 3.5), (5.3, 5.9), (3.0, 7.6), (1.7, 8.4)]
#: How far the carved plate and sill beams stand proud of the bays' plane.
BEAM_FRONT = 0.4


def roof_profile(plan: TavernPlan) -> list[tuple[float, float]]:
    """The roof's profile as (radius, height) from the eaves up to the stack."""
    return [(radius, plan.eaves + rise) for radius, rise in ROOF]


def bressumer(plan: TavernPlan) -> tuple[float, float]:
    """The foot and top of the carved sill beam that stands over the string course."""
    return (plan.stone_top + 0.3, plan.stone_top + 0.7)


def plate(plan: TavernPlan) -> tuple[float, float]:
    """The foot and top of the carved plate under the eaves. Its top is the height of the soffit."""
    return (plan.eaves - 0.5, plan.eaves - 0.18)


def band_sill(plan: TavernPlan) -> tuple[float, float]:
    """The foot and top of the timber sill of the band that stands on the plaster patch over a surviving arc."""
    return (plan.stone_top + 3.4, plan.stone_top + 3.6)


def broken_top(plan: TavernPlan, angle: float, seed: int = 0) -> float:
    """The height of the original wall's broken top at ``angle``: a run of teeth 2.25 to 3.4 m above the string course."""
    cell = round(angle / math.radians(2.0))
    value = Stream(plan.seed + seed, 'break').child(cell).uniform(0.0, 1.0)
    slow = 0.5 + 0.5 * math.sin(angle * 3.1 + 1.3)
    return plan.stone_top + 2.25 + 1.15 * (0.55 * slow + 0.45 * value)


def build_exterior(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The tower as seen from outside, at the frame's detail."""
    stone_stage(frame, plan, stream)
    upper_stage(frame, plan, stream)
    roof(frame, plan, stream)
    portal(frame, plan, stream)
    if frame.detail < 2:
        _yard_door(frame, plan)


def _wall_material(plan: TavernPlan) -> Callable[[float, float], str]:
    def choose(angle: float, y: float) -> str:
        # a streak of soot that widens as it rises from the break, ragged at its edges
        rise = min(max((y - 3.2) / 5.5, 0.0), 1.0)
        width = math.radians(1.0 + 3.2 * rise + 0.8 * math.sin(y * 2.3))
        if y > 3.2 and abs(wrap(angle - SCORCH)) < width:
            return 'fieldstone_sooted'
        return 'fieldstone'
    return choose


def _scaled(profile: Profile, k: float) -> list[tuple[float, float]]:
    return [(out * k, along * k) for out, along in profile]


#: The heights of the outside wall built in relief, from the top of the plinth to above what a walker comes close to, and the
#: side of its cells in metres, longer than indoors, where the walls are nearer.
RELIEF_BAND = (0.45, 3.4)
RELIEF_CELL = 0.09


def stone_stage(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The outside of the lower wall from the plinth to the top of the stone, pierced by the slits and the yard door."""
    r0, r1 = plan.outer_radius(0.0), plan.outer_radius(plan.stone_top)
    mean = (r0 + r1) / 2.0
    if frame.detail >= 2:
        ring_face(frame, _wall_material(plan), r0, r1, 0.0, plan.stone_top, [arc_gap(0.0, plan.door_width, mean, 0.0, plan.door_height)],
                  step=math.radians(12.0))
        return
    gaps = [arc_gap(w.angle, SLIT, mean, w.sill, w.head) for w in plan.windows()]
    gaps.extend(arc_gap(angle, ARROW_WIDTH, mean, *ARROW) for angle in plan.arrow_slits())
    gaps.append(arc_gap(plan.stable_door, 1.3, mean, 0.0, 2.25))
    gaps.append(arc_gap(plan.passage, 1.5, mean, 0.0, 2.3))
    gaps.append(arc_gap(0.0, plan.door_width, mean, 0.0, plan.door_height))
    gaps.extend(arc_gap(route.postern, route.postern_width, mean, 0.0, route.postern_height) for route in plan.secret_routes)
    step = STEP if frame.detail == 0 else math.radians(4.0)
    ring_face(frame, _wall_material(plan), r0, r1, 0.0, plan.stone_top, gaps, step=step, rows=[0.5, 2.5],
              relief=replace(stone_relief(), cell=RELIEF_CELL) if frame.detail == 0 else None, relief_between=RELIEF_BAND)
    _plinth(frame, plan, r0)
    for w in plan.windows():
        _slit(frame, plan, w, mean)
    for alcove in plan.alcoves():
        _alcove_slit(frame, plan, alcove, mean)


def _plinth(frame: Frame, plan: TavernPlan, r0: float) -> None:
    """The plinth, a course of dressed stone with a splayed, dripping cap, broken at every doorway so that a walker passes."""
    door = math.radians(3.0)
    posterns = [(route.postern - (route.postern_width / 2.0 + 0.3) / plan.r_out, route.postern + (route.postern_width / 2.0 + 0.3) / plan.r_out)
                for route in plan.secret_routes]
    doorways = [(angle - width / 2.0 / plan.r_out, angle + width / 2.0 / plan.r_out) for angle, width in ((0.0, plan.door_width), (plan.passage, 1.5))]
    openings = posterns + doorways
    for a0, a1 in xt.spans_outside((-math.pi + door, math.pi - door), openings):
        ring_band(frame, 'stone_blocks', r0, r0 + 0.2, -0.3, 0.45, a0=a0, a1=a1, step=math.radians(3.0))
    ends = [(math.pi - door, 1.0), (-math.pi + door, -1.0)]
    for a0, a1 in openings:
        ends += [(a0, 1.0), (a1, -1.0)]
    for angle, facing in ends:
        wedge(frame, 'stone_blocks', r0, r0 + 0.2, angle, -0.3, 0.45, facing=facing)
    skips = [(-math.radians(13.0), math.radians(13.0)), (math.radians(66.0), math.radians(114.0)),
             (math.radians(177.0), math.pi), (-math.pi, -math.radians(177.0)), *posterns]
    step = math.radians(3.0 if frame.detail == 0 else 6.0)
    for a0, a1 in xt.spans_outside((-math.pi, math.pi), skips):
        xt.arc_run(frame, 'stone_warm', plan.outer_radius(0.45), 0.45, xt.PLINTH_CAP, a0=a0, a1=a1, step=step)


def _dress(frame: Frame, wall: WallFrame, s0: float, t0: float, s1: float, t1: float, k: float, *, jambs: bool) -> None:
    """A stone slit's dressings on a flat frame: a moulded sill, a moulded lintel and, where ``jambs``, a chamfered surround; ``k`` scales them."""
    n = wall.normal
    reach = 0.14 * k + 0.06
    xt.run(frame, 'stone_warm', wall.at(s0 - reach, t0, 0.0), wall.at(s1 + reach, t0, 0.0), _scaled(xt.SILL, k), n, wall.up)
    top = t1 + (0.15 * k if jambs else 0.0)
    xt.run(frame, 'stone_warm', wall.at(s0 - reach, top, 0.0), wall.at(s1 + reach, top, 0.0), _scaled(xt.LINTEL, k), n, wall.up)
    if jambs:
        xt.case(frame, 'stone_warm', wall, s0, t0, s1, t1, _scaled(xt.SURROUND, k), sill=False)


def _lapped(angle: float, half: float, sill: float, head: float, radius: float, *, floor: bool = False) -> Gap:
    """The room end of a lining in a face of ``radius``: the opening ``half`` an angle to each side of ``angle``, grown by :data:`LAP`.

    With ``floor`` its sill is a threshold, which dips just under the room's floor.
    """
    lap = LAP / radius
    return Gap(angle - half - lap, angle + half + lap, sill - (0.008 if floor else LAP), head + LAP)


def _slit(frame: Frame, plan: TavernPlan, window: Window, radius: float) -> None:
    """One stained-glass window of the mezzanine: the pane set back in the opening, a dressed stone surround, and the splay of the reveal to the room."""
    angle, sill, head, glass = window.angle, window.sill, window.head, window.glass
    half = math.asin(SLIT / 2 / radius)
    depth = radius - 0.35
    p = [polar(depth, angle - half, sill), polar(depth, angle + half, sill), polar(depth, angle + half, head), polar(depth, angle - half, head)]
    # the picture is as wide as the window is inside; the opening shows its middle
    crop = (SLIT / (head - sill)) / (0.95 / 1.7)
    u0, u1 = 0.5 - crop / 2, 0.5 + crop / 2
    frame.quad(glass, p[0], p[1], p[2], p[3], uv=[(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
    # the same picture facing the room, 5 mm inward; its u runs the other way so the picture reads the right way round from inside
    q = [polar(depth - 0.005, angle - half, sill), polar(depth - 0.005, angle + half, sill),
         polar(depth - 0.005, angle + half, head), polar(depth - 0.005, angle - half, head)]
    frame.quad(glass, q[1], q[0], q[3], q[2], uv=[(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
    outer = Gap(angle - half, angle + half, sill, head)
    r_in = plan.r_in
    inner_half = math.asin(window.width / 2 / r_in)
    # dressed stone from the outside face to the glass, the wall's own stone in the splay to the room
    reveal(frame, 'stone_warm', outer, plan.outer_radius(sill), outer, depth, r_head=plan.outer_radius(head))
    reveal(frame, 'fieldstone', outer, depth, _lapped(angle, inner_half, sill - 0.25, head + 0.1, r_in), r_in - PROUD)
    wall = xt.slope_stand(angle, plan.outer_radius(sill), sill, plan.batter)
    _dress(frame, wall, -SLIT / 2, 0.0, SLIT / 2, head - sill, 1.0, jambs=frame.detail == 0)


def _stop(frame: Frame, radius: float, angle: float, half: float, y0: float, y1: float) -> None:
    """The dark plug that closes an arrow slit at ``radius``, drawn from both sides so the room cannot be seen through it from outside."""
    corners = [polar(radius, angle + half, y0), polar(radius, angle - half, y0), polar(radius, angle - half, y1), polar(radius, angle + half, y1)]
    frame.quad('opening_dark', *corners)
    frame.quad('opening_dark', *corners[::-1])


def _alcove_slit(frame: Frame, plan: TavernPlan, alcove: Alcove, radius: float) -> None:
    """The arrow slit through the back of an alcove: a throat at the outside face, a dark stop behind it and the splay from there to the alcove's back wall."""
    angle = alcove.angle
    y0, y1 = ARROW
    half = math.asin(ARROW_WIDTH / 2 / radius)
    throat = radius - 0.35
    gap = Gap(angle - half, angle + half, y0, y1)
    reveal(frame, 'stone_warm', gap, plan.outer_radius(y0), gap, throat, r_head=plan.outer_radius(y1))
    _stop(frame, throat, angle, half, y0, y1)
    far = alcove_back(plan, alcove)
    back_half = math.asin(ARROW_SPLAY / 2 / far)
    reveal(frame, 'fieldstone_sooted', gap, throat, _lapped(angle, back_half, *ARROW_BACK, far), far - PROUD)
    wall = xt.slope_stand(angle, plan.outer_radius(y0), y0, plan.batter)
    _dress(frame, wall, -ARROW_WIDTH / 2, 0.0, ARROW_WIDTH / 2, y1 - y0, 0.55, jambs=frame.detail == 0)


def _upper_slit(frame: Frame, plan: TavernPlan, angle: float, radius: float) -> None:
    """An arrow slit through the old wall of the upper stage: a throat at the outside face, a dark stop behind it and the splay from there to the room."""
    y0, y1 = plan.upper_slit
    half = math.asin(UPPER_SLIT_WIDTH / 2 / radius)
    throat = radius - 0.35
    gap = Gap(angle - half, angle + half, y0, y1)
    reveal(frame, 'stone_warm', gap, radius, gap, throat)
    _stop(frame, throat, angle, half, y0, y1)
    inner_half = math.asin(UPPER_SPLAY_WIDTH / 2 / plan.r_in)
    reveal(frame, 'fieldstone_sooted', gap, throat, _lapped(angle, inner_half, *plan.upper_splay, plan.r_in), plan.r_in - PROUD)
    _dress(frame, xt.slope_stand(angle, radius, y0, 0.0), -UPPER_SLIT_WIDTH / 2, 0.0, UPPER_SLIT_WIDTH / 2, y1 - y0, 0.55, jambs=frame.detail == 0)


def alcove_back(plan: TavernPlan, alcove: Alcove) -> float:
    """The radial distance of the back wall of ``alcove`` from the tower's axis."""
    return math.sqrt(plan.r_in ** 2 - (alcove.width / 2) ** 2) + alcove.depth


def _arcs_between(survivors: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The arcs of the circle the ``survivors`` leave open, as (start, end) angles with end after start."""
    ordered = sorted((wrap(a), wrap(a) + (b - a)) for a, b in survivors)
    gaps = []
    for (_a0, a1), (b0, _b1) in zip(ordered, ordered[1:] + [(ordered[0][0] + TAU, 0.0)]):
        if b0 - a1 > math.radians(3.0):
            gaps.append((a1, b0))
    return gaps


def bay_window(width: float, height: float) -> Opening | None:
    """The window of a bay ``width`` by ``height``, measured from the bay's left edge and foot; the room side of the bay is pierced to match."""
    if height > 2.5:
        margin = min(0.5, 0.25 * width)
        return Opening(margin, 0.65, width - margin, 2.6, 'window')
    if height > 1.0:
        return Opening(width / 2 - 0.3, 0.3, width / 2 + 0.3, height - 0.3, 'window')
    return None


def _bay(frame: Frame, plan: TavernPlan, stream: Stream, radius: float, left: float, right: float, y0: float, y1: float,
         openings: bool) -> None:
    """One flat bay of timber and plaster standing on the circle of ``radius`` between two angles."""
    origin = polar(radius, left, y0)
    along = polar(radius, right, y0) - origin
    wall = WallFrame(origin, along)
    width = float(np.linalg.norm(along))
    height = y1 - y0
    items = []
    window = bay_window(width, height)
    if openings and window is not None:
        items.append(window)
    key = stream.child('bay', round(left * 1000))
    timber_frame(frame, wall, width, height, items, key, timber='oak_dark', plaster='plaster_worn' if 'plaster_worn' in frame.mesh.materials else 'plaster_cream',
                 style='close' if key.uniform() < 0.4 else 'panel', post=0.2)
    for o in items:
        _casement(frame, wall, o)


def _casement(frame: Frame, wall: WallFrame, o: Opening) -> None:
    """A leaded casement with a moulded casing, a sill, a carved lintel and iron stays, set at the face of the plaster."""
    xt.casement(frame, wall, o)


def _post(frame: Frame, radius: float, angle: float, y0: float, y1: float, *, sides: tuple[bool, bool]) -> None:
    """A corner post covering the join of two bays, or of a bay and the stone, with a foot, a cap and a carved bracket to the plate on each side in ``sides``."""
    tangent, radial = xt.tangent_of(angle), xt.radial_of(angle)
    axes = np.stack([tangent, xt.UP, radial])
    centre = polar(radius, angle, 0.0)
    frame.box('oak_dark', centre - tangent * 0.13 - radial * 0.15 + np.array([0.0, y0, 0.0]), axes, (0.26, y1 - y0, 0.3), long_axis=1, faces='xXzZ')
    for y, h in ((y0, 0.12), (y1 - 0.12, 0.12)):
        frame.box('oak_mid', centre - tangent * 0.17 - radial * 0.19 + np.array([0.0, y, 0.0]), axes, (0.34, h, 0.38), faces='xXyYzZ')
    if frame.detail > 1:
        return
    corner = centre + radial * 0.1 + np.array([0.0, y1 - 0.12, 0.0])
    for sign, wanted in zip((-1.0, 1.0), sides):
        if wanted:
            xt.bracket(frame, 'oak_dark', corner + tangent * 0.17 * sign, tangent * sign, radial, 0.5, 0.42, 0.1)


def _corbel(frame: Frame, angle: float, radius: float, y: float, *, width: float = 0.34, drop: float = 0.66, reach: float = 0.26, steps: int = 3) -> None:
    """A stepped stone corbel under the string course at ``angle``, its top at ``y`` and its upper step the longest, with a carved strip on its face."""
    tangent, radial = xt.tangent_of(angle), xt.radial_of(angle)
    axes = np.stack([tangent, xt.UP, radial])
    h = drop / steps
    for k in range(steps):
        out = reach * (steps - k) / steps
        w = width * (1.0 - 0.16 * k)
        top = y - k * h
        base = polar(radius - 0.05, angle, top - h) - tangent * w / 2
        faces = 'xXyYz' if k == 0 and frame.detail == 0 else 'xXyYzZ'
        frame.box('stone_warm', base, axes, (w, h, out + 0.05), faces=faces)
        if k == 0 and frame.detail == 0:
            p0 = polar(radius + out, angle, top - h) - tangent * w / 2
            xt.carved_quad(frame, p0, p0 + tangent * w, xt.UP, h, normal=radial, lift=0.003)


def _bays_ring(frame: Frame, plan: TavernPlan, stream: Stream, ledge: float, gaps: list[tuple[float, float]]) -> None:
    """The tall bays in each gap between the surviving arcs, with their corner posts, corbels and sill beam."""
    y0, y1 = bressumer(plan)[1], plate(plan)[0]
    for b0, b1 in gaps:
        count = max(1, round((b1 - b0) * ledge / 2.0))
        edges = [b0 + (b1 - b0) * k / count for k in range(count + 1)]
        for left, right in zip(edges, edges[1:]):
            _bay(frame, plan, stream, ledge, left, right, y0, y1, openings=True)
        for k, angle in enumerate(edges):
            _post(frame, ledge, angle, y0, y1, sides=(k < count, k > 0))
            _corbel(frame, angle, plan.outer_radius(plan.stone_top), plan.stone_top)
        _bressumer(frame, plan, ledge, b0, b1)


def _bressumer(frame: Frame, plan: TavernPlan, ledge: float, a0: float, a1: float) -> None:
    """The heavy sill beam the bays stand on: a carved face, a top and a foot, resting on the string course."""
    y0, y1 = bressumer(plan)
    front = ledge + BEAM_FRONT - 0.05
    step = math.radians(5.0 if frame.detail == 0 else 10.0)
    xt.carved_ring(frame, front, y0, y1, a0=a0, a1=a1, step=step)
    ring_floor(frame, 'oak_dark', ledge - 0.2, front, y1, up=True, a0=a0, a1=a1, step=step)
    ring_floor(frame, 'oak_dark', ledge - 0.2, front, y0, up=False, a0=a0, a1=a1, step=step)
    xt.arc_run(frame, 'oak_mid', front, y1 - 0.02, NOSING, a0=a0, a1=a1, step=step)
    wedge(frame, 'oak_dark', ledge - 0.2, front, a0, y0, y1, facing=-1.0)
    wedge(frame, 'oak_dark', ledge - 0.2, front, a1, y0, y1, facing=1.0)


def upper_stage(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The stage above the stone: arcs of the old wall with broken tops, timber bays between them, and a carved plate under the eaves."""
    r = plan.outer_radius(plan.stone_top)
    survivors = plan.survivors
    step = STEP if frame.detail == 0 else math.radians(5.0 if frame.detail == 1 else 12.0)
    material = _wall_material(plan)
    patch, crest = plan.stone_top + 2.1, plan.stone_top + 3.5
    slits = [arc_gap(angle, UPPER_SLIT_WIDTH, r, *plan.upper_slit) for angle in plan.upper_slits()] if frame.detail < 2 else []
    for a0, a1 in survivors:
        ring_face(frame, material, r, r, plan.stone_top, crest, slits, a0=a0, a1=a1, step=step,
                  top=lambda a: broken_top(plan, a))
        # repair: plaster patched into the gaps between the broken teeth and the timber band
        ring_face(frame, 'plaster_damaged', r - 0.06, r - 0.06, patch, crest, a0=a0, a1=a1, step=math.radians(6.0 if frame.detail < 2 else 20.0))
        if frame.detail < 2:
            _rubble_cap(frame, plan, a0, a1)
        for angle, facing in ((a0, -1.0), (a1, 1.0)):
            wedge(frame, 'fieldstone', plan.r_in, r, angle, plan.stone_top, broken_top(plan, angle), facing=facing)
    if frame.detail < 2:
        for angle in plan.upper_slits():
            _upper_slit(frame, plan, angle, r)
    string_step = math.radians((3.0, 6.0, 12.0)[frame.detail])
    xt.arc_run(frame, 'stone_warm', r, plan.stone_top, STRING_COURSE, step=string_step)
    if frame.detail >= 2:
        for b0, b1 in _arcs_between(survivors):
            ring_face(frame, 'plaster_cream', r - 0.3, r - 0.3, plan.stone_top, plan.eaves, a0=b0, a1=b1, step=math.radians(15.0))
        ring_face(frame, 'plaster_cream', r - 0.3, r - 0.3, crest, plan.eaves, step=math.radians(15.0))
        return
    ledge_radius = r - 0.3
    _bays_ring(frame, plan, stream, ledge_radius, _arcs_between(survivors))
    # the band of timber and plaster above the broken stone, on a carved sill, with a drip course under the patch
    for a0, a1 in survivors:
        xt.arc_run(frame, 'stone_warm', r, patch, xt.DRIP, a0=a0, a1=a1, step=math.radians(3.0 if frame.detail == 0 else 6.0))
        _band_sill(frame, plan, ledge_radius, a0, a1)
        count = max(1, round((a1 - a0) / math.radians(10.0)))
        for k in range(count):
            _bay(frame, plan, stream, ledge_radius, a0 + (a1 - a0) * k / count, a0 + (a1 - a0) * (k + 1) / count, band_sill(plan)[1], plate(plan)[0],
                 openings=False)
    _plate(frame, plan, ledge_radius)


def _band_sill(frame: Frame, plan: TavernPlan, ledge: float, a0: float, a1: float) -> None:
    """The timber sill that the band over a surviving arc stands on, flush with the plaster patch under it."""
    y0, y1 = band_sill(plan)
    front = ledge + 0.28
    step = math.radians(5.0 if frame.detail == 0 else 10.0)
    xt.carved_ring(frame, front, y0, y1, a0=a0, a1=a1, step=step)
    ring_floor(frame, 'oak_dark', ledge - 0.2, front, y1, up=True, a0=a0, a1=a1, step=step)
    ring_floor(frame, 'oak_dark', ledge - 0.2, front, y0, up=False, a0=a0, a1=a1, step=step)
    wedge(frame, 'oak_dark', ledge - 0.2, front, a0, y0, y1, facing=-1.0)
    wedge(frame, 'oak_dark', ledge - 0.2, front, a1, y0, y1, facing=1.0)


def _plate(frame: Frame, plan: TavernPlan, ledge: float) -> None:
    """The carved top plate all round under the soffit, a cove under it and the posts' tops landing on it."""
    y0, y1 = plate(plan)
    front = ledge + BEAM_FRONT - 0.05
    step = math.radians(5.0 if frame.detail == 0 else 10.0)
    xt.carved_ring(frame, front, y0, y1, step=step)
    ring_floor(frame, 'oak_dark', ledge - 0.2, front, y0, up=False, step=step)
    xt.arc_run(frame, 'oak_dark', front - 0.2, y0, CORNICE, step=step)


def _rubble_cap(frame: Frame, plan: TavernPlan, a0: float, a1: float) -> None:
    """The top of a broken wall: a rough sloped surface of stone between the teeth, drawn column by column."""
    r_out = plan.outer_radius(plan.stone_top)
    count = max(1, math.ceil((a1 - a0) / STEP))
    for k in range(count):
        left = a0 + (a1 - a0) * k / count
        right = a0 + (a1 - a0) * (k + 1) / count
        yl, yr = broken_top(plan, left), broken_top(plan, right)
        frame.quad('stone_rubble', polar(plan.r_in, left, yl), polar(plan.r_in, right, yr), polar(r_out, right, yr), polar(r_out, left, yl))


def _roof_height(plan: TavernPlan, radius: float) -> float:
    """The height of the roof's surface at ``radius``, read from its profile."""
    profile = roof_profile(plan)
    for (r_a, y_a), (r_b, y_b) in zip(profile, profile[1:]):
        if r_b <= radius <= r_a:
            return y_a + (y_b - y_a) * (r_a - radius) / (r_a - r_b)
    return profile[-1][1]


def roof(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The conical slate roof with its bell-cast eaves, the soffit, fascia and gutter, the lead rolls, the dormers and the flashed stone stack."""
    profile = roof_profile(plan)
    revolve(frame, 'slate_heavy', profile, step=math.radians(7.5 if frame.detail == 0 else 15.0))
    r_edge, y_edge = profile[0]
    if frame.detail >= 2:
        xt.arc_run(frame, 'oak_dark', r_edge - 0.04, y_edge - 0.25, FASCIA, step=math.radians(15.0))
    else:
        _eaves(frame, plan)
        _lead_rolls(frame, plan)
    if frame.detail == 0:
        for angle in _dormer_angles():
            _dormer(frame, plan, angle)
    _stack(frame, plan)


def _eaves(frame: Frame, plan: TavernPlan) -> None:
    """The soffit with its rafter ends, the fascia and drip, the gutter on iron brackets and the two rain spouts."""
    r_edge, y_edge = roof_profile(plan)[0]
    soffit = plate(plan)[1]
    fine = frame.detail == 0
    step = math.radians(5.0 if fine else 10.0)
    ring_floor(frame, 'oak_weathered', 11.5, r_edge - 0.02, soffit, up=False, step=step)
    xt.arc_run(frame, 'oak_dark', r_edge - 0.04, y_edge - 0.25, FASCIA, step=step)
    xt.arc_run(frame, 'lead', r_edge + 0.04, y_edge - 0.24, xt.GUTTER, step=step)
    count = 128 if fine else 64
    for k in range(count):
        angle = TAU * k / count
        tangent, radial = xt.tangent_of(angle), xt.radial_of(angle)
        axes = np.stack([tangent, xt.UP, radial])
        frame.box('oak_dark', polar(11.75, angle, soffit - 0.12) - tangent * 0.05, axes, (0.1, 0.12, 1.1), long_axis=2, faces='xXyzZ')
        if fine:
            frame.box('oak_dark', polar(12.74, angle, soffit - 0.16) - tangent * 0.07, axes, (0.14, 0.16, 0.1), faces='xXyzZ')
    if not fine:
        for angle in _spout_angles():
            _spout(frame, plan, angle)
        return
    for k in range(26):
        angle = TAU * (k + 0.5) / 26
        tangent, radial = xt.tangent_of(angle), xt.radial_of(angle)
        axes = np.stack([tangent, xt.UP, radial])
        frame.box('iron', polar(r_edge - 0.05, angle, y_edge - 0.27) - tangent * 0.03, axes, (0.06, 0.03, 0.34))
        frame.box('iron', polar(r_edge + 0.01, angle, y_edge - 0.37) - tangent * 0.03, axes, (0.06, 0.4, 0.025))
    for angle in _spout_angles():
        _spout(frame, plan, angle)


def _spout_angles() -> list[float]:
    return [math.radians(24.0), math.radians(-150.0)]


def _spout(frame: Frame, plan: TavernPlan, angle: float) -> None:
    """An iron downpipe from the gutter, under the eaves and down the stone, held off it by brackets and ending in a shoe."""
    r_edge, y_edge = roof_profile(plan)[0]
    radial, tangent = xt.radial_of(angle), xt.tangent_of(angle)
    wall_r = 12.1
    size = 0.09
    fine = frame.detail == 0
    top = polar(r_edge + 0.1, angle, y_edge - 0.34)
    head = polar(r_edge + 0.1, angle, y_edge - 0.55)
    bend = polar(wall_r, angle, plan.stone_top + 3.55)
    foot = polar(wall_r, angle, 0.75)
    xt.pipe(frame, top, head, size * 1.7, tangent)
    xt.pipe(frame, head, bend, size, tangent)
    xt.pipe(frame, bend, foot, size, radial)
    shoe = polar(wall_r + 0.32, angle, 0.5)
    xt.pipe(frame, foot, shoe, size, tangent)
    if not fine:
        return
    for y in np.arange(plan.stone_top + 2.8, 1.0, -1.45):
        face = plan.outer_radius(float(y))
        a = polar(face, angle, float(y))
        b = polar(wall_r, angle, float(y))
        xt.iron_bar(frame, a, b, 0.045, 0.025, xt.UP)
        xt.iron_bar(frame, b - tangent * 0.07, b + tangent * 0.07, 0.03, 0.12, radial)
        xt.iron_bar(frame, a - tangent * 0.06, a + tangent * 0.06, 0.04, 0.03, radial)


def _dormer_angles() -> list[float]:
    return [math.radians(18.0) + k * TAU / 7.0 for k in range(7)]


def _lead_rolls(frame: Frame, plan: TavernPlan) -> None:
    """A roll up each rafter line of the cone, 15 degrees apart, left out where a dormer stands."""
    dormers = _dormer_angles()
    for k in range(24):
        angle = math.radians(15.0 * k)
        near = frame.detail == 0 and any(abs(wrap(angle - d)) < math.radians(6.5) for d in dormers)
        profile = roof_profile(plan)
        for (ra, ya), (rb, yb) in zip(profile, profile[1:]):
            if near and rb < 10.6 and ra > 8.0:
                continue
            beam(frame, 'iron', polar(ra, angle, ya), polar(rb, angle, yb), 0.07, 0.05, xt.UP)


def _stack(frame: Frame, plan: TavernPlan) -> None:
    """The stone stack through the apex: a lead flashing apron where it leaves the roof, a corbelled moulded cap and four pots."""
    e = plan.eaves
    prism(frame, 'fieldstone', (0.0, e + 3.7, 0.0), 1.55, 6.3, sides=8, radius_top=1.4, cap=False)
    if frame.detail >= 2:
        prism(frame, 'stone_blocks', (0.0, e + 9.9, 0.0), 1.7, 0.35, sides=8, cap=True)
        return
    # the apron: a cone of lead from the roof's top edge up the stack
    revolve(frame, 'lead', [(1.78, e + 8.32), (1.62, e + 8.7), (1.42, e + 8.92)], step=math.radians(15.0))
    prism(frame, 'lead', (0.0, e + 8.9, 0.0), 1.45, 0.08, sides=8, radius_top=1.43, cap=False)
    # the cap: a cove corbelled out, a plain course and a drip slab
    prism(frame, 'stone_warm', (0.0, e + 9.45, 0.0), 1.42, 0.3, sides=8, radius_top=1.66, cap=False)
    prism(frame, 'stone_blocks', (0.0, e + 9.75, 0.0), 1.72, 0.18, sides=8, cap=False)
    prism(frame, 'stone_warm', (0.0, e + 9.93, 0.0), 1.82, 0.1, sides=8, cap=True)
    if frame.detail == 0:
        for k in range(4):
            angle = math.pi / 4 + k * math.pi / 2
            x, z = 0.95 * math.sin(angle), 0.95 * math.cos(angle)
            prism(frame, 'clay_pot', (x, e + 10.03, z), 0.19, 0.55, sides=8, radius_top=0.16, cap=False)
            prism(frame, 'clay_pot', (x, e + 10.58, z), 0.22, 0.08, sides=8, radius_top=0.22, cap=True)


def portal(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The stone porch before the door: two quoined piers with moulded feet and caps, a round arch of voussoirs under a hood moulding and a carved keystone, the carved lintel, a pent roof, and the passage through the wall."""
    mean = plan.outer_radius(1.0)
    r_face = plan.outer_radius(2.0)
    if frame.detail >= 2:
        for sign in (-1, 1):
            frame.box('stone_blocks', np.array([sign * 1.5 - (0.95 if sign < 0 else 0.0), -0.05, r_face - 0.4]), EYE, (0.95, 4.4, 1.9))
        frame.box('stone_blocks', np.array([-2.45, 2.5, r_face - 0.4]), EYE, (4.9, 1.9, 1.9))
        return
    fine = frame.detail == 0
    # dressed stone from the porch to the door's leaves, the wall's own stone from there to the room
    leaves = mean - 0.75
    at_leaves = arc_gap(0.0, plan.door_width, leaves, 0.0, plan.door_height)
    reveal(frame, 'stone_warm', arc_gap(0.0, plan.door_width, mean, 0.0, plan.door_height), mean, at_leaves, leaves)
    reveal(frame, 'fieldstone', at_leaves, leaves, _lapped(0.0, plan.door_width / 2.0 / plan.r_in, 0.0, plan.door_height, plan.r_in, floor=True), plan.r_in - PROUD)
    _doorway(frame, plan, r_face)
    projection = PORCH_REACH
    pier = 0.95
    clear = PORCH_CLEAR
    z_back, z_front = r_face - 0.4, r_face + projection
    for sign in (-1, 1):
        x0 = sign * clear - (pier if sign < 0 else 0.0)
        frame.box('stone_blocks', np.array([x0, -0.05, z_back]), EYE, (pier, 4.4, projection + 0.4))
        frame.box('stone_blocks', np.array([x0 - 0.06, 4.35, z_back]), EYE, (pier + 0.12, 0.14, projection + 0.5))
        _pier_mouldings(frame, sign, clear, pier, z_back, z_front)
    # the arch: voussoir blocks round a semicircle, springing from the piers
    count = 13 if fine else 7
    spring = 2.5
    for k in range(count):
        a0 = math.pi * k / count
        a1 = math.pi * (k + 1) / count
        mid = (a0 + a1) / 2
        r_in_, r_out_ = clear, clear + 0.5
        centre = (-math.cos(mid) * (r_in_ + r_out_) / 2, spring + math.sin(mid) * (r_in_ + r_out_) / 2)
        c, s = math.cos(mid), math.sin(mid)
        axes = np.array([[s, c, 0.0], [-c, s, 0.0], [0.0, 0.0, 1.0]])
        width = (r_out_ - r_in_)
        length = 2 * math.pi * ((r_in_ + r_out_) / 2) / count * 0.97
        origin = np.array([centre[0], centre[1], z_back]) - axes[0] * length / 2 - axes[1] * width / 2
        frame.box('stone_blocks' if k % 3 else 'stone_warm', origin, axes, (length, width, projection + 0.42))
    _arch_dressing(frame, clear, spring, z_front + 0.02)
    _porch_roof(frame, plan, r_face, clear, pier, z_front)
    if frame.detail == 0:
        for sign in (-1, 1):
            bracket_lantern(frame, (sign * (clear + pier * 0.5), 3.0, r_face + projection + 0.02), (0.0, 0.0, 1.0), 0.35)
            x = sign * (clear + pier * 0.5)
            xt.iron_bar(frame, (x, 2.6, z_front + 0.01), (x, 3.0, z_front + 0.35), 0.03, 0.03, (1.0, 0.0, 0.0))
            xt.cresset(frame, (sign * clear, 2.2, r_face + 0.7), (-sign, 0.0, 0.0), 0.38)


def _doorway(frame: Frame, plan: TavernPlan, r_face: float) -> None:
    """The oak lintel with its carved face and corner brackets, the casing of each jamb with iron bands, and the stone step with a nosing."""
    w, h = plan.door_width, plan.door_height
    frame.box('oak_dark', np.array([-w / 2 - 0.15, h, r_face - 1.0]), EYE, (w + 0.3, 0.35, 1.2), long_axis=0, faces='xXyYz')
    xt.carved_quad(frame, np.array([-w / 2 - 0.15, h, r_face + 0.2]), np.array([w / 2 + 0.15, h, r_face + 0.2]), xt.UP, 0.35,
                   normal=np.array([0.0, 0.0, 1.0]), lift=0.002)
    frame.box('stone_step', np.array([-w / 2 - 0.05, -0.02, r_face - 2.4]), EYE, (w + 0.1, 0.14, 2.4))
    _tympanum(frame, r_face + 0.02, h + 0.35)
    z_nose = r_face
    xt.run(frame, 'oak_mid', (-w / 2 - 0.05, 0.1, z_nose), (w / 2 + 0.05, 0.1, z_nose), NOSING, (0.0, 0.0, 1.0))
    wall = xt.slope_stand(0.0, plan.outer_radius(0.0), 0.0, plan.batter)
    for sign in (-1.0, 1.0):
        xt.run(frame, 'oak_mid', wall.at(sign * w / 2, 0.0, 0.0), wall.at(sign * w / 2, h, 0.0), xt.CASING, wall.normal, sign * wall.right)
        if frame.detail == 0:
            for t in (0.45, 1.3, 2.15):
                xt.iron_bar(frame, wall.at(sign * (w / 2 + 0.02), t, 0.085), wall.at(sign * (w / 2 + 0.17), t, 0.085), 0.07, 0.02, wall.normal)
                xt.studs(frame, wall.at(sign * (w / 2 + 0.05), t, 0.09), wall.at(sign * (w / 2 + 0.14), t, 0.09), 2, wall.normal, 0.04)
            xt.studs(frame, np.array([sign * 0.9, h + 0.175, r_face + 0.2]), np.array([sign * 0.6, h + 0.175, r_face + 0.2]), 3, np.array([0.0, 0.0, 1.0]), 0.04)
            xt.bracket(frame, 'oak_dark', np.array([sign * (w / 2 + 0.15), h, r_face + 0.12]), np.array([-sign, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.3, 0.28, 0.1)


def _tympanum(frame: Frame, z: float, sill: float) -> None:
    """The oak lunette between the lintel at ``sill`` and the porch arch, with a carved wyvern panel in the middle of it."""
    clear, spring = 1.5, 2.5
    start = math.asin((sill - spring) / clear)
    steps = 14 if frame.detail == 0 else 8
    arc = [start + (math.pi - 2.0 * start) * k / steps for k in range(steps + 1)]
    outline = [np.array([clear * math.cos(a), spring + clear * math.sin(a), z]) for a in arc]
    frame.polygon('oak_dark', outline)
    if frame.detail == 0:
        low, high, half = sill + 0.06, sill + 0.88, 0.275
        frame.quad('relief_wyvern', np.array([-half, low, z + 0.012]), np.array([half, low, z + 0.012]), np.array([half, high, z + 0.012]),
                   np.array([-half, high, z + 0.012]), uv=[(0, 1), (1, 1), (1, 0), (0, 0)])


def _pier_mouldings(frame: Frame, sign: int, clear: float, pier: float, z_back: float, z_front: float) -> None:
    """The moulded foot and capital of one pier, and the quoins up its outer front corner."""
    x_in, x_out = sign * clear, sign * (clear + pier)
    if sign > 0:
        outline = [(x_in, z_back + 0.3), (x_in, z_front), (x_out, z_front), (x_out, z_back + 0.3)]
    else:
        outline = [(x_out, z_back + 0.3), (x_out, z_front), (x_in, z_front), (x_in, z_back + 0.3)]
    xt.path_run(frame, 'stone_warm', outline, -0.05, xt.FOOT)
    xt.path_run(frame, 'stone_warm', outline, 4.35, xt.CAPITAL)
    corner = np.array([x_out, 0.0, z_front])
    xt.quoin_corner(frame, 'stone_warm', corner, np.array([-sign, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.2 if frame.detail else 0.15, 4.2,
                    first=0 if sign > 0 else 1, course=0.4 if frame.detail else 0.36)


def _arch_dressing(frame: Frame, clear: float, spring: float, z: float) -> None:
    """The hood moulding over the arch and a carved keystone."""
    radius = clear + 0.5
    steps = 18 if frame.detail == 0 else 10
    angles = [math.pi * k / steps for k in range(steps + 1)]
    pts = [np.array([radius * math.cos(a), spring + radius * math.sin(a), z]) for a in angles]
    n = np.array([0.0, 0.0, 1.0])
    xt.moulding(frame, 'stone_warm', pts, [n] * len(pts), [np.array([math.cos(a), math.sin(a), 0.0]) for a in angles], xt.LABEL)
    top = spring + clear
    frame.box('stone_warm', np.array([-0.24, top - 0.12, z - 0.45]), EYE, (0.48, 0.74, 0.45 + 0.06), faces='xXyYZ')
    if frame.detail == 0:
        frame.quad('relief_dragon', np.array([-0.2, top - 0.06, z + 0.062]), np.array([0.2, top - 0.06, z + 0.062]), np.array([0.2, top + 0.52, z + 0.062]),
                   np.array([-0.2, top + 0.52, z + 0.062]), uv=[(0, 1), (1, 1), (1, 0), (0, 0)])


def _porch_roof(frame: Frame, plan: TavernPlan, r_face: float, clear: float, pier: float, z_front: float) -> None:
    """The pent roof: a plate on the piers, a carved beam across the front, planked cheeks, rafters, a soffit, a fascia and verge boards, with a lead flashing at the wall."""
    half = clear + pier + 0.2
    edge, back = z_front + 0.38, r_face - 0.9
    y_edge, slope = 4.97, 0.275
    y_back = y_edge + (edge - back) * slope

    def height(z: float) -> float:
        return y_edge + (edge - z) * slope

    frame.box('oak_dark', np.array([-half + 0.05, 4.49, back + 0.05]), EYE, (2 * half - 0.1, 0.26, z_front - back - 0.05), long_axis=0, faces='xXyYz')
    front = z_front + 0.3
    frame.box('oak_dark', np.array([-half, 4.49, z_front - 0.1]), EYE, (2 * half, 0.3, front - z_front + 0.1), long_axis=0, faces='xXyY')
    xt.carved_quad(frame, np.array([-half, 4.49, front]), np.array([half, 4.49, front]), xt.UP, 0.3, normal=np.array([0.0, 0.0, 1.0]), lift=0.002)
    frame.quad('slate_heavy', np.array([-half - 0.1, y_edge, edge]), np.array([half + 0.1, y_edge, edge]), np.array([half + 0.1, y_back, back]),
               np.array([-half - 0.1, y_back, back]), cell=1.0)
    thick = 0.12
    frame.quad('oak_weathered', np.array([-half, y_edge - thick, edge]), np.array([-half, y_back - thick, back]), np.array([half, y_back - thick, back]),
               np.array([half, y_edge - thick, edge]))
    # planked cheeks closing the sides between the plate and the soffit
    for sign in (-1, 1):
        x = sign * (half - 0.05)
        pts = [np.array([x, 4.75, back]), np.array([x, 4.75, front]), np.array([x, height(front) - thick, front]), np.array([x, y_back - thick, back])]
        if sign > 0:
            frame.quad('oak_weathered', pts[1], pts[0], pts[3], pts[2])
        else:
            frame.quad('oak_weathered', pts[0], pts[1], pts[2], pts[3])
    # the fascia along the front and a verge board down each side
    xt.run(frame, 'oak_dark', (-half - 0.1, y_edge - 0.23, edge), (half + 0.1, y_edge - 0.23, edge), FASCIA, (0.0, 0.0, 1.0))
    for sign in (-1, 1):
        x = sign * (half + 0.1)
        xt.run(frame, 'oak_dark', (x, y_edge - 0.23, edge), (x, y_back - 0.23, back), FASCIA, (float(sign), 0.0, 0.0))
    # rafters under the soffit and carved brackets under the overhang beside each pier
    for x in (-1.9, 0.0, 1.9):
        beam(frame, 'oak_dark', np.array([x, y_edge - thick - 0.06, edge - 0.02]), np.array([x, y_back - thick - 0.06, back + 0.02]), 0.1, 0.12, xt.UP)
    if frame.detail == 0:
        for sign in (-1, 1):
            for z in (r_face + 0.5, r_face + 1.2):
                xt.bracket(frame, 'oak_dark', np.array([sign * (clear + pier + 0.06), 4.35, z]), np.array([float(sign), 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.17,
                           0.3, 0.1)
        _flashing(frame, plan, half + 0.1, height)


def _flashing(frame: Frame, plan: TavernPlan, half: float, height: Callable[[float], float]) -> None:
    """Lead along the line where the pent roof meets the curved wall: a strip up the wall and a strip down the slates."""
    r_wall = plan.outer_radius(5.6)
    xs = [-half + 2 * half * k / 12 for k in range(13)]
    zs = [math.sqrt(r_wall ** 2 - x * x) for x in xs]
    lift = 0.012
    join = [np.array([x, height(z) + lift, z]) for x, z in zip(xs, zs)]
    down = [np.array([x, height(z + 0.3) + lift, z + 0.3]) for x, z in zip(xs, zs)]
    up = [np.array([x, height(z) + 0.15, z + 0.004]) for x, z in zip(xs, zs)]
    for i in range(12):
        frame.quad('lead', join[i + 1], join[i], down[i], down[i + 1])
        frame.quad('lead', join[i], join[i + 1], up[i + 1], up[i])


def _yard_door(frame: Frame, plan: TavernPlan) -> None:
    """The plank door in the rear wall that opens on the yard, set into the thickness of the wall: a stone reveal, a casing and carved lintel, strap hinges and a stone step with a nosing."""
    angle = plan.stable_door
    radial = xt.radial_of(angle)
    across = xt.tangent_of(angle)
    axes = np.array([across, [0.0, 1.0, 0.0], radial])
    mean = (plan.outer_radius(0.0) + plan.outer_radius(plan.stone_top)) / 2.0
    rho = plan.outer_radius(1.0) - 0.45
    gap = arc_gap(angle, 1.3, mean, 0.0, 2.25)
    reveal(frame, 'stone_warm', gap, mean, gap, rho + 0.1)
    width = 1.3 * (rho + 0.05) / mean
    base = radial * rho - across * width / 2
    frame.box('door_oak', base, axes, (width, 2.25, 0.1), long_axis=1)
    wall = xt.slope_stand(angle, plan.outer_radius(0.0), 0.0, plan.batter)
    half = 0.65
    for sign in (-1.0, 1.0):
        xt.run(frame, 'oak_mid', wall.at(sign * half, 0.0, 0.0), wall.at(sign * half, 2.25, 0.0), xt.CASING, wall.normal, sign * wall.right)
    top = 2.25
    lintel_a, lintel_b = wall.at(-half - 0.2, top, 0.0), wall.at(half + 0.2, top, 0.0)
    xt.run(frame, 'oak_dark', lintel_a, lintel_b, xt.LINTEL, wall.normal, wall.up)
    if frame.detail == 0:
        xt.carved_quad(frame, lintel_a + wall.normal * 0.1, lintel_b + wall.normal * 0.1, wall.up, 0.1, normal=wall.normal, lift=0.002)
    for y in (0.35, 1.1, 1.85):
        origin = base + radial * 0.1 + np.array([0.0, y, 0.0])
        frame.box('iron', origin, axes, (width, 0.12, 0.025))
        if frame.detail == 0:
            door_wall = WallFrame(radial * (rho + 0.125) + np.array([0.0, 0.0, 0.0]), across)
            xt.strap_hinge(frame, door_wall, -width / 2, y + 0.06, 0.4, side=1.0, width=0.09)
            xt.studs(frame, door_wall.at(-width / 2 + 0.55, y + 0.06, 0.01), door_wall.at(width / 2 - 0.1, y + 0.06, 0.01), 4, door_wall.normal, 0.04)
    step_origin = radial * (rho - 0.1) - across * 0.75 + np.array([0.0, -0.02, 0.0])
    frame.box('stone_step', step_origin, axes, (1.5, 0.14, 1.15))
    nose = radial * (rho + 1.05)
    xt.run(frame, 'stone_warm', nose - across * 0.75 + np.array([0.0, 0.07, 0.0]), nose + across * 0.75 + np.array([0.0, 0.07, 0.0]), NOSING, radial)


def _dormer(frame: Frame, plan: TavernPlan, angle: float) -> None:
    """A small gabled dormer on the roof, facing out, with a leaded casement: a front wall with corner posts, two cheeks, a slate roof with fascia boards, carved bargeboards and a finial."""
    radial = xt.radial_of(angle)
    tangent = xt.tangent_of(angle)
    r_front, r_back, half = 9.75, 8.5, 0.65
    wall_top = eave = plan.eaves + 3.55
    ridge = wall_top + 0.55
    base = _roof_height(plan, r_front) - 0.45

    def at(radius: float, across: float, y: float) -> np.ndarray:
        return radial * radius + tangent * across + np.array([0.0, y, 0.0])

    wall = WallFrame(at(r_front, -half, base), tangent)
    width, height = 2 * half, wall_top - base
    window = Opening(0.28, height - 1.05, width - 0.28, height - 0.2, 'window')
    wall_panel(frame, 'plaster_cream', wall, width, height, [window], reveal=0.1)
    xt.casement(frame, wall, window, lintel=False, casing=0.6)
    axes = np.stack([tangent, xt.UP, radial])
    for sign in (-1, 1):
        x = sign * half
        # the cheek faces outward on the outside and inward on the roof room's side
        outer = [at(r_back, x, base - 0.5), at(r_front, x, base), at(r_front, x, wall_top), at(r_back, x, wall_top)]
        frame.quad('plaster_cream', *(outer if sign < 0 else outer[::-1]))
        frame.quad('plaster_cream', *(outer[::-1] if sign < 0 else outer))
        # a corner post at the front, and a wall plate along the top of the cheek
        frame.box('oak_dark', at(r_front - 0.03, x - 0.06, base + 0.45), axes, (0.12, wall_top - base - 0.45, 0.12), long_axis=1, faces='xXzZ')
        frame.box('oak_dark', at(r_back, x - 0.06, wall_top - 0.1), axes, (0.12, 0.12, r_front - r_back), long_axis=2, faces='xXyYZ')
        # a stud mid-way along the cheek and a rail across its lower third divide the plaster into panels
        middle = (r_front + r_back) / 2.0
        frame.box('oak_dark', at(middle, x - 0.06, base + 0.2), axes, (0.1, wall_top - base - 0.2, 0.1), long_axis=1, faces='xXzZ')
        frame.box('oak_dark', at(r_back, x - 0.06, base + (wall_top - base) * 0.4), axes, (0.12, 0.1, r_front - r_back), long_axis=2, faces='xXyYZ')
    # the gable end and the two slopes of the little roof
    frame.polygon('plaster_cream', [at(r_front, -half - 0.05, wall_top), at(r_front, half + 0.05, wall_top), at(r_front, 0.0, ridge)])
    over = 0.18
    for sign in (-1, 1):
        a, b = at(r_front + over, sign * (half + 0.18), eave - 0.12), at(r_back, sign * (half + 0.18), eave - 0.12)
        c, d = at(r_back, 0.0, ridge), at(r_front + over, 0.0, ridge)
        if sign > 0:
            frame.quad('slate_heavy', a, b, c, d, cell=1.0)
        else:
            frame.quad('slate_heavy', b, a, d, c, cell=1.0)
        # a fascia under the slope's lower edge and a carved bargeboard up the front gable
        xt.run(frame, 'oak_dark', at(r_front + over, sign * (half + 0.18), eave - 0.32), at(r_back, sign * (half + 0.18), eave - 0.32), FASCIA, tangent * sign)
        low, high = at(r_front + over, sign * (half + 0.18), eave - 0.3), at(r_front + over, 0.0, ridge - 0.22)
        xt.run(frame, 'oak_dark', low, high, FASCIA, radial)
        frame.box('oak_dark', at(r_front + over - 0.05, sign * (half + 0.18) - 0.05, eave - 0.52), axes, (0.1, 0.24, 0.1), faces='xXyYzZ')
    xt.finial(frame, 'oak_dark', tuple(at(r_front + over, 0.0, ridge - 0.04)), 0.4, 0.06)
    # a moulded timber sill where the dormer's wall meets the slates
    xt.run(frame, 'oak_dark', at(r_front + 0.02, -half - 0.08, base + 0.38), at(r_front + 0.02, half + 0.08, base + 0.38), xt.DRIP, radial)
