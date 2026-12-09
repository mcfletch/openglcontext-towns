"""The outside of the tower: the fieldstone drum with its slits, the porch and door, the broken upper stage of stone and timber, and the roof.

Everything here is drawn when the building is seen from outside. What is inside the wall (the room, the stairs in the
thickness of the wall) is in :mod:`opengl_towns.heroes.tavern.inside`. The ground stage is original fieldstone with a
batter; the upper stage keeps four arcs of the old wall with broken tops, and between them timber-framed bays in
thinner walls carry large windows. A streak of soot runs up the front arc from where the wyrm broke the wall.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.masonry import TAU, Gap, arc_gap, polar, reveal, revolve, ring_band, ring_face, wedge
from opengl_towns.heroes.tavern.plan import TavernPlan, wrap
from opengl_towns.parts import EYE, Opening, WallFrame, beam, prism, timber_frame, wall_panel
from opengl_towns.props import bracket_lantern
from opengl_towns.rng import Stream

__all__ = ['build_exterior', 'SCORCH', 'broken_top']

#: The angle of the streak of soot on the front arc.
SCORCH = math.radians(14.0)
STEP = math.radians(2.0)
#: The width of a stained-glass window's opening at the outside face; it splays to the window's own width inside.
SLIT = 0.7
ROOF = [(12.9, 10.5), (12.3, 10.95), (10.5, 12.3), (8.2, 14.3), (5.3, 16.7), (3.0, 18.4), (1.7, 19.2)]


def broken_top(plan: TavernPlan, angle: float, seed: int = 0) -> float:
    """The height of the original wall's broken top at ``angle``: a run of teeth between 8.5 and 9.6 m."""
    cell = round(angle / math.radians(2.0))
    value = Stream(plan.seed + seed, 'break').child(cell).uniform(0.0, 1.0)
    slow = 0.5 + 0.5 * math.sin(angle * 3.1 + 1.3)
    return 8.45 + 1.15 * (0.55 * slow + 0.45 * value)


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


def stone_stage(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The outside of the lower wall from the plinth to the top of the stone, pierced by the slits and the yard door."""
    r0, r1 = plan.outer_radius(0.0), plan.outer_radius(plan.stone_top)
    mean = (r0 + r1) / 2.0
    if frame.detail >= 2:
        ring_face(frame, _wall_material(plan), r0, r1, 0.0, plan.stone_top, [arc_gap(0.0, plan.door_width, mean, 0.0, plan.door_height)],
                  step=math.radians(12.0))
        return
    gaps = [arc_gap(w.angle, SLIT, mean, w.sill, w.head) for w in plan.windows()]
    gaps.append(arc_gap(plan.stable_door, 1.3, mean, 0.0, 2.25))
    gaps.append(arc_gap(plan.passage, 1.5, mean, 0.0, 2.3))
    gaps.append(arc_gap(0.0, plan.door_width, mean, 0.0, plan.door_height))
    # arrow slits that carry no glass: the keep's original openings, the few that were not widened
    for k in range(10):
        angle = wrap(math.radians(10.0) + k * TAU / 10.0 + 0.11)
        if all(abs(wrap(angle - g.a0 - (g.a1 - g.a0) / 2)) > math.radians(9.0) for g in gaps):
            gaps.append(arc_gap(angle, 0.22, mean, 1.5, 2.9))
    step = STEP if frame.detail == 0 else math.radians(4.0)
    ring_face(frame, _wall_material(plan), r0, r1, 0.0, plan.stone_top, gaps, step=step, rows=[0.5, 2.5])
    # the plinth, a stepped course of dressed stone
    ring_band(frame, 'stone_blocks', r0, r0 + 0.2, -0.3, 0.45, step=math.radians(3.0))
    for w in plan.windows():
        _slit(frame, plan, w.angle, w.sill, w.head, w.glass, mean)


def _slit(frame: Frame, plan: TavernPlan, angle: float, sill: float, head: float, glass: str, radius: float) -> None:
    """The glazed slit of one stained-glass window: the pane set back in the opening, a dressed stone surround, and the splay of the reveal to the room."""
    half = math.asin(SLIT / 2 / radius)
    depth = radius - 0.35
    p = [polar(depth, angle - half, sill), polar(depth, angle + half, sill), polar(depth, angle + half, head), polar(depth, angle - half, head)]
    # the picture is as wide as the window is inside; the opening shows its middle
    crop = (SLIT / (head - sill)) / (0.95 / 1.7)
    u0, u1 = 0.5 - crop / 2, 0.5 + crop / 2
    frame.quad(glass, p[0], p[1], p[2], p[3], uv=[(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
    outer = Gap(angle - half, angle + half, sill, head)
    r_in = plan.r_in
    inner_half = math.asin(0.475 / r_in)
    reveal(frame, 'stone_warm', outer, radius, Gap(angle - inner_half, angle + inner_half, sill - 0.25, head + 0.1), r_in)
    if frame.detail == 0:
        for y, h in ((sill - 0.1, 0.1), (head, 0.18)):
            centre = polar(radius + 0.02, angle, y)
            axes = np.array([[math.cos(angle), 0.0, -math.sin(angle)], [0, 1, 0], [math.sin(angle), 0.0, math.cos(angle)]])
            frame.box('stone_blocks', centre - axes[0] * 0.5, axes, (1.0, h, 0.22))


def _arcs_between(survivors: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The arcs of the circle the ``survivors`` leave open, as (start, end) angles with end after start."""
    ordered = sorted((wrap(a), wrap(a) + (b - a)) for a, b in survivors)
    gaps = []
    for (_a0, a1), (b0, _b1) in zip(ordered, ordered[1:] + [(ordered[0][0] + TAU, 0.0)]):
        if b0 - a1 > math.radians(3.0):
            gaps.append((a1, b0))
    return gaps


def _bay(frame: Frame, plan: TavernPlan, stream: Stream, radius: float, left: float, right: float, y0: float, y1: float,
         openings: bool) -> None:
    """One flat bay of timber and plaster standing on the circle of ``radius`` between two angles."""
    origin = polar(radius, left, y0)
    along = polar(radius, right, y0) - origin
    wall = WallFrame(origin, along)
    width = float(np.linalg.norm(along))
    height = y1 - y0
    items = []
    if openings and height > 2.5:
        items.append(Opening(0.3, 0.75, width - 0.3, 3.0, 'window'))
    elif openings and height > 1.0:
        items.append(Opening(width / 2 - 0.3, 0.3, width / 2 + 0.3, height - 0.3, 'window'))
    key = stream.child('bay', round(left * 1000))
    timber_frame(frame, wall, width, height, items, key, timber='oak_dark', plaster='plaster_worn' if 'plaster_worn' in frame.mesh.materials else 'plaster_cream',
                 style='close' if key.uniform() < 0.4 else 'panel', post=0.2)
    for o in items:
        _casement(frame, wall, o)


def _casement(frame: Frame, wall: WallFrame, o: Opening) -> None:
    """A leaded casement: a clear pane with lead cames in a grid, a timber frame and a sill, set at the face of the plaster."""
    n = wall.normal
    d = -0.02
    frame.quad('glass_clear', wall.at(o.s0, o.t0, d), wall.at(o.s1, o.t0, d), wall.at(o.s1, o.t1, d), wall.at(o.s0, o.t1, d), cell=9.0)
    width, height = o.s1 - o.s0, o.t1 - o.t0
    for k in range(1, 4 if frame.detail == 0 else 1):
        s = o.s0 + width * k / 4
        beam(frame, 'lead', wall.at(s, o.t0, d + 0.01), wall.at(s, o.t1, d + 0.01), 0.018, 0.02, n)
    for k in range(1, 6 if frame.detail == 0 else 1):
        t = o.t0 + height * k / 6
        beam(frame, 'lead', wall.at(o.s0, t, d + 0.01), wall.at(o.s1, t, d + 0.01), 0.018, 0.02, n)
    for t in (o.t0 + 0.04, o.t1 - 0.04):
        beam(frame, 'oak_dark', wall.at(o.s0 - 0.04, t, 0.02), wall.at(o.s1 + 0.04, t, 0.02), 0.09, 0.1, n)
    for s in (o.s0 + 0.04, o.s1 - 0.04, (o.s0 + o.s1) / 2):
        beam(frame, 'oak_dark', wall.at(s, o.t0, 0.02), wall.at(s, o.t1, 0.02), 0.09 if s != (o.s0 + o.s1) / 2 else 0.12, 0.1, n)
    frame.box('stone_warm', wall.at(o.s0 - 0.12, o.t0 - 0.09, -0.02), np.stack([wall.right, wall.up, wall.normal]), (width + 0.24, 0.09, 0.3))


def upper_stage(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The stage above the stone: arcs of the old wall with broken tops, timber bays between them, and a timber band under the eaves."""
    r = plan.outer_radius(plan.stone_top)
    survivors = plan.survivors
    step = STEP if frame.detail == 0 else math.radians(5.0 if frame.detail == 1 else 12.0)
    material = _wall_material(plan)
    for a0, a1 in survivors:
        ring_face(frame, material, r, r, plan.stone_top, 9.7, a0=a0, a1=a1, step=step,
                  top=lambda a: broken_top(plan, a))
        # repair: plaster patched into the gaps between the broken teeth and the timber band
        ring_face(frame, 'plaster_damaged', r - 0.06, r - 0.06, 8.3, 9.7, a0=a0, a1=a1, step=math.radians(6.0 if frame.detail < 2 else 20.0))
        if frame.detail < 2:
            _rubble_cap(frame, plan, a0, a1)
        for angle, facing in ((a0, -1.0), (a1, 1.0)):
            wedge(frame, 'fieldstone', plan.r_in, r, angle, plan.stone_top, broken_top(plan, angle), facing=facing)
    if frame.detail >= 2:
        for b0, b1 in _arcs_between(survivors):
            ring_face(frame, 'plaster_cream', r - 0.3, r - 0.3, plan.stone_top, plan.eaves, a0=b0, a1=b1, step=math.radians(15.0))
        ring_face(frame, 'plaster_cream', r - 0.3, r - 0.3, 9.7, plan.eaves, step=math.radians(15.0))
        return
    ledge_radius = r - 0.3
    for b0, b1 in _arcs_between(survivors):
        count = max(1, round((b1 - b0) * ledge_radius / 2.0))
        for k in range(count):
            _bay(frame, plan, stream, ledge_radius, b0 + (b1 - b0) * k / count, b0 + (b1 - b0) * (k + 1) / count,
                 plan.stone_top, plan.eaves, openings=True)
    # the band of timber and plaster above the broken stone, all the way round
    band = math.radians(10.0)
    for k in range(int(TAU / band)):
        _bay(frame, plan, stream, ledge_radius, k * band, (k + 1) * band, 9.7, plan.eaves, openings=True)
    # the wall plate
    ring_band(frame, 'oak_dark', ledge_radius - 0.1, ledge_radius + 0.3, plan.eaves - 0.2, plan.eaves + 0.05, step=math.radians(5.0))


def _rubble_cap(frame: Frame, plan: TavernPlan, a0: float, a1: float) -> None:
    """The top of a broken wall: a rough sloped surface of stone between the teeth, drawn column by column."""
    r_out = plan.outer_radius(plan.stone_top)
    count = max(1, math.ceil((a1 - a0) / STEP))
    for k in range(count):
        left = a0 + (a1 - a0) * k / count
        right = a0 + (a1 - a0) * (k + 1) / count
        yl, yr = broken_top(plan, left), broken_top(plan, right)
        frame.quad('stone_rubble', polar(plan.r_in, left, yl), polar(plan.r_in, right, yr), polar(r_out, right, yr), polar(r_out, left, yl))


def roof(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The conical slate roof with its bell-cast eaves, the soffit beneath, and the stone stack that rises through the apex."""
    revolve(frame, 'slate_heavy', ROOF, step=math.radians(7.5 if frame.detail == 0 else 15.0))
    if frame.detail < 2:
        # the soffit and the fascia
        revolve(frame, 'oak_weathered', [(11.5, plan.eaves - 0.2), (12.9, plan.eaves - 0.2)], step=math.radians(10.0), outward=False)
        revolve(frame, 'roof_edge', [(12.9, plan.eaves - 0.2), (12.9, 10.5)], step=math.radians(10.0))
    if frame.detail == 0:
        for k in range(7):
            _dormer(frame, math.radians(18.0) + k * TAU / 7.0)
    prism(frame, 'fieldstone', (0.0, 14.5, 0.0), 1.55, 6.3, sides=8, radius_top=1.4, cap=False)
    prism(frame, 'stone_blocks', (0.0, 20.7, 0.0), 1.7, 0.35, sides=8, cap=True)
    for k in range(4):
        angle = k * math.pi / 2
        frame.box('iron', np.array([1.1 * math.sin(angle) - 0.12, 21.05, 1.1 * math.cos(angle) - 0.12]), EYE, (0.24, 0.5, 0.24))


def portal(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The stone porch before the door: two piers, a round arch of voussoirs, the carved lintel under it, a slate pent roof, and the passage through the wall."""
    mean = plan.outer_radius(1.0)
    r_face = plan.outer_radius(2.0)
    if frame.detail >= 2:
        for sign in (-1, 1):
            frame.box('stone_blocks', np.array([sign * 1.5 - (0.95 if sign < 0 else 0.0), -0.05, r_face - 0.4]), EYE, (0.95, 4.4, 1.9))
        frame.box('stone_blocks', np.array([-2.45, 2.5, r_face - 0.4]), EYE, (4.9, 1.9, 1.9))
        return
    reveal(frame, 'stone_warm', arc_gap(0.0, plan.door_width, mean, 0.0, plan.door_height), mean,
           arc_gap(0.0, plan.door_width, plan.r_in, 0.0, plan.door_height), plan.r_in)
    # the oak lintel over the door and the stone threshold
    frame.box('oak_dark', np.array([-plan.door_width / 2 - 0.15, plan.door_height, r_face - 1.0]), EYE, (plan.door_width + 0.3, 0.35, 1.2), long_axis=0)
    frame.box('stone_step', np.array([-plan.door_width / 2 - 0.05, -0.02, r_face - 2.4]), EYE, (plan.door_width + 0.1, 0.14, 2.4))
    projection = 1.5
    pier = 0.95
    clear = 1.5
    for sign in (-1, 1):
        x0 = sign * clear - (pier if sign < 0 else 0.0)
        frame.box('stone_blocks', np.array([x0, -0.05, r_face - 0.4]), EYE, (pier, 4.4, projection + 0.4))
        frame.box('stone_blocks', np.array([x0 - 0.06, 4.35, r_face - 0.4]), EYE, (pier + 0.12, 0.14, projection + 0.5))
    # the arch: voussoir blocks round a semicircle, springing from the piers
    count = 13 if frame.detail == 0 else 7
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
        origin = np.array([centre[0], centre[1], r_face - 0.4]) - axes[0] * length / 2 - axes[1] * width / 2
        frame.box('stone_blocks' if k % 3 else 'stone_warm', origin, axes, (length, width, projection + 0.4))
    # the pent roof over the porch, sloping back to the wall
    frame.quad('slate_heavy', np.array([-clear - pier - 0.3, 4.9, r_face + projection + 0.3]), np.array([clear + pier + 0.3, 4.9, r_face + projection + 0.3]),
               np.array([clear + pier + 0.3, 5.5, r_face - 0.3]), np.array([-clear - pier - 0.3, 5.5, r_face - 0.3]), cell=1.0)
    frame.box('oak_dark', np.array([-clear - pier - 0.3, 4.75, r_face + projection + 0.25]), EYE, (2 * (clear + pier) + 0.6, 0.18, 0.12), long_axis=0)
    _sign(frame, plan, r_face + projection - 0.15, clear + pier)
    if frame.detail == 0:
        for sign in (-1, 1):
            bracket_lantern(frame, (sign * (clear + pier * 0.5), 3.0, r_face + projection + 0.02), (0.0, 0.0, 1.0), 0.35)


def _sign(frame: Frame, plan: TavernPlan, z: float, x0: float) -> None:
    """The tavern's hanging sign: an iron bracket from the right pier, two chains and a painted board of the wyrm asleep round a cask."""
    arm_y = 3.85
    frame.box('iron', np.array([x0 - 0.1, arm_y, z - 0.03]), EYE, (1.65, 0.06, 0.06))
    frame.box('iron', np.array([x0 - 0.1, arm_y - 0.9, z - 0.03]), EYE, (0.06, 0.9, 0.06))
    if frame.detail >= 1:
        brace = np.array([[1.0, -0.62, 0.0], [0.62, 1.0, 0.0], [0.0, 0.0, 1.0]])
        frame.box('iron', np.array([x0 - 0.04, arm_y - 0.05, z - 0.02]), brace, (0.85, 0.04, 0.04))
    centre = x0 + 0.95
    top, bottom = arm_y - 0.4, arm_y - 1.3
    for dx in (-0.4, 0.4):
        frame.box('iron', np.array([centre + dx - 0.01, top, z - 0.01]), EYE, (0.02, 0.4, 0.02))
    frame.box('oak_dark', np.array([centre - 0.52, bottom, z - 0.03]), EYE, (1.04, top - bottom, 0.06), long_axis=0)
    for facing, dz in ((1, 0.032), (-1, -0.032)):
        left, right = (centre - 0.46, centre + 0.46) if facing > 0 else (centre + 0.46, centre - 0.46)
        frame.quad('sign_wyrm', np.array([left, bottom + 0.05, z + dz]), np.array([right, bottom + 0.05, z + dz]),
                   np.array([right, top - 0.05, z + dz]), np.array([left, top - 0.05, z + dz]), uv=[(0, 1), (1, 1), (1, 0), (0, 0)])


def _yard_door(frame: Frame, plan: TavernPlan) -> None:
    """The plank door in the rear wall that opens on the yard, with iron straps, set into the thickness of the wall."""
    angle = plan.stable_door
    radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
    across = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    axes = np.array([across, [0.0, 1.0, 0.0], radial])
    rho = plan.outer_radius(1.0) - 0.45
    base = radial * rho - across * 0.6
    frame.box('door_oak', base, axes, (1.2, 2.2, 0.1), long_axis=1)
    for y in (0.35, 1.1, 1.85):
        frame.box('iron', base + radial * 0.1 + np.array([0.0, y, 0.0]), axes, (1.2, 0.12, 0.025))
    frame.box('stone_step', radial * (rho - 0.9) - across * 0.7 + np.array([0.0, -0.02, 0.0]), axes, (1.4, 0.14, 1.5))


def _roof_height(radius: float) -> float:
    """The height of the roof's surface at ``radius``, read from :data:`ROOF`."""
    for (r_a, y_a), (r_b, y_b) in zip(ROOF, ROOF[1:]):
        if r_b <= radius <= r_a:
            return y_a + (y_b - y_a) * (r_a - radius) / (r_a - r_b)
    return ROOF[-1][1]


def _dormer(frame: Frame, angle: float) -> None:
    """A small gabled dormer on the roof, facing out, with a leaded casement: a front wall, two cheeks, a slate gable and a ridge."""
    radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
    tangent = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    r_front, r_back, half, wall_top, eave = 9.75, 8.5, 0.65, 14.35, 14.35
    ridge = wall_top + 0.55
    base = _roof_height(r_front) - 0.45

    def at(radius: float, across: float, y: float) -> np.ndarray:
        return radial * radius + tangent * across + np.array([0.0, y, 0.0])

    wall = WallFrame(at(r_front, -half, base), tangent)
    width, height = 2 * half, wall_top - base
    window = Opening(0.28, height - 1.05, width - 0.28, height - 0.2, 'window')
    wall_panel(frame, 'plaster_cream', wall, width, height, [window], reveal=0.1)
    _casement(frame, wall, window)
    for sign in (-1, 1):
        x = sign * half
        frame.quad('plaster_cream', at(r_back, x, base - 0.5) if sign > 0 else at(r_front, x, base),
                   at(r_front, x, base) if sign > 0 else at(r_back, x, base - 0.5),
                   at(r_front, x, wall_top) if sign > 0 else at(r_back, x, wall_top),
                   at(r_back, x, wall_top) if sign > 0 else at(r_front, x, wall_top))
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
