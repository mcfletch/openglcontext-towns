"""The inside of the common room and the gallery: the floor and the wall with its alcoves, the column ring, the radial timbers and the ceiling, the stairs.

Drawn when the camera is inside the building or looking in through the open door. The hearth and the bar are in
:mod:`openglcontext_towns.heroes.tavern.hearth`.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import (
    TAU,
    Gap,
    arc_gap,
    niche,
    polar,
    reveal,
    ring_band,
    ring_face,
    ring_floor,
    stair_arc,
)
from openglcontext_towns.heroes.stonework import stone_relief
from openglcontext_towns.heroes.tavern.inside_trim import WAINSCOT, trim_shell
from openglcontext_towns.heroes.tavern.plan import COLUMN_BASE, RISE, TavernPlan, wrap
from openglcontext_towns.heroes.tavern.tower import ARROW_BACK, ARROW_SPLAY
from openglcontext_towns.parts import EYE, prism
from openglcontext_towns.rng import Stream

__all__ = ['build_shell', 'build_common_room', 'build_annex_passage', 'build_mural_stair', 'wall_gaps', 'RISE']

def wall_gaps(plan: TavernPlan) -> list[Gap]:
    """Every opening in the inside face of the lower wall: the door, the passage, the yard door, the alcoves, the windows and the door of the stair in the wall."""
    r = plan.r_in
    gaps = [arc_gap(0.0, plan.door_width, r, 0.0, plan.door_height),
            arc_gap(plan.passage, 1.5, r, 0.0, 2.3),
            arc_gap(plan.stable_door, 1.3, r, 0.0, 2.25),
            arc_gap(plan.mural_stair[0], 1.15, r, plan.gallery, plan.gallery + MURAL_DOOR)]
    for alcove in plan.alcoves():
        gaps.append(arc_gap(alcove.angle, alcove.width, r, 0.0, 2.25))
    for window in plan.windows():
        gaps.append(arc_gap(window.angle, window.width, r, window.sill - 0.25, window.head + 0.1))
    return gaps


#: How high over the gallery's floor the wall is built in relief.
GALLERY_REACH = 2.4
#: The height above which the wall is browned by smoke: inside the thickness of the gallery's floor, which hides where it begins.
SOOT_LINE = 2.77


#: How high the two doorways of the stair in the wall stand, and the headroom over its pitch line.
MURAL_DOOR = 2.1
MURAL_HEADROOM = 2.15


def _wall_material(angle: float, y: float) -> str:
    return 'fieldstone_sooted' if y > SOOT_LINE else 'fieldstone'


def build_shell(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The common room, the passage through its wall to the annex, and the stair in its wall."""
    build_common_room(frame, plan, stream)
    build_annex_passage(frame, plan)
    build_mural_stair(frame, plan)


def build_common_room(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The room: floor, wall, alcoves, columns, timbers, ceiling, gallery and the stair up to it."""
    r = plan.r_in
    step = math.radians(3.0 if frame.detail == 0 else 6.0)
    ring_floor(frame, 'floor_worn', 0.0, r, 0.0, step=math.radians(6.0), boards=(1.0, 0.0))
    # the floor and the wall are chords of different lengths: a strip just under their joint closes the slivers between them
    ring_floor(frame, 'floor_worn', r - 0.06, r + 0.1, -0.007, step=math.radians(3.0), boards=(1.0, 0.0))
    # the wall is plain behind the wainscot and high over the gallery, and in relief between, where someone can come close to it
    ring_face(frame, _wall_material, r, r, 0.0, plan.upper_floor, wall_gaps(plan), outward=False, step=step, rows=[SOOT_LINE],
              relief=stone_relief() if frame.detail == 0 else None, relief_between=(WAINSCOT, plan.gallery + GALLERY_REACH))
    _alcoves(frame, plan)
    _door_passage(frame, plan)
    trim_shell(frame, plan, wall_gaps(plan))
    _ceiling(frame, plan, stream)
    _columns(frame, plan, stream)
    _gallery(frame, plan, stream)
    _stairs(frame, plan)


def _alcoves(frame: Frame, plan: TavernPlan) -> None:
    for alcove in plan.alcoves():
        rho0 = math.sqrt(plan.r_in ** 2 - (alcove.width / 2) ** 2)
        niche(frame, alcove.angle, rho0, alcove.width, alcove.depth, 0.0, 2.25, side='fieldstone_sooted', back='fieldstone_sooted',
              floor='floor_worn', ceiling='oak_dark', slit=(ARROW_SPLAY, *ARROW_BACK),
              relief=stone_relief() if frame.detail == 0 else None)
        # a timber lintel across the mouth and a sill of worn stone
        radial = np.array([math.sin(alcove.angle), 0.0, math.cos(alcove.angle)])
        across = np.array([math.cos(alcove.angle), 0.0, -math.sin(alcove.angle)])
        axes = np.array([across, [0.0, 1.0, 0.0], radial])
        origin = radial * plan.alcove_face(alcove) - across * (alcove.width / 2 + 0.15) + np.array([0.0, 2.25, 0.0])
        frame.box('oak_dark', origin, axes, (alcove.width + 0.3, 0.3, 0.45), long_axis=0)


def _door_passage(frame: Frame, plan: TavernPlan) -> None:
    """The inside of the passages through the wall to the front door and the yard door."""
    _reveal_through(frame, plan, plan.stable_door, 1.3, 2.25)
    for angle, width in ((0.0, plan.door_width), (plan.stable_door, 1.3)):
        _passage_floor(frame, plan, angle, width)


def build_annex_passage(frame: Frame, plan: TavernPlan) -> None:
    """The sides, head and floor of the passage through the wall to the annex's corridor."""
    _reveal_through(frame, plan, plan.passage, 1.5, 2.3)
    _passage_floor(frame, plan, plan.passage, 1.5)


def _reveal_through(frame: Frame, plan: TavernPlan, angle: float, width: float, height: float) -> None:
    mean_in, mean_out = plan.r_in, plan.outer_radius(1.0)
    reveal(frame, 'fieldstone', arc_gap(angle, width, mean_out, 0.0, height), mean_out, arc_gap(angle, width, mean_in, 0.0, height), mean_in,
           relief=stone_relief() if frame.detail == 0 else None)


def _passage_floor(frame: Frame, plan: TavernPlan, angle: float, width: float) -> None:
    """The floor of a passage, laid just over the sill of its reveal."""
    lift = np.array([0.0, 0.008, 0.0])
    radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
    across = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    a, b = plan.r_in - 0.05, plan.outer_radius(0.0) + 0.05
    inner, outer = radial * a + lift, radial * b + lift
    side = across * width / 2
    frame.quad('stone_step', inner - side, outer - side, outer + side, inner + side, u_axis=across, v_up=radial)


def _ceiling(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The boards of the ceiling between the radial timbers, the timbers, and the ring beam they rest on."""
    r = plan.r_in
    ring_floor(frame, 'oak_weathered', 1.2, r, plan.ceiling, up=False, step=math.radians(6.0), boards=(1.0, 0.0))
    # the ceiling and the walls are chords of different lengths: a strip just over their joint closes the slivers between them
    ring_floor(frame, 'oak_dark', r - 0.05, r + 0.05, plan.ceiling + 0.006, up=False, step=math.radians(6.0))
    count = 16
    for k in range(count):
        angle = TAU * k / count + math.radians(11.25)
        radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
        a, b = polar(1.5, angle, plan.beams + 0.2), polar(r + 0.5, angle, plan.beams + 0.2)
        _carved_beam(frame, a, b, 0.42, 0.42, frame.detail == 0)
        del radial
    # the ring beam on the columns that the radial timbers lie across
    ring_band(frame, 'oak_dark', plan.column_ring - 0.22, plan.column_ring + 0.22, plan.beams - 0.4, plan.beams + 0.02, step=math.radians(5.0))


def _carved_beam(frame: Frame, a: np.ndarray, b: np.ndarray, width: float, depth: float, carved: bool) -> None:
    """A timber whose underside is cut with a runic band, set with its top at ``a[1]`` plus nothing: ``a`` and ``b`` are the points of its centre line."""
    along = (b - a) / float(np.linalg.norm(b - a))
    across = np.cross(along, np.array([0.0, 1.0, 0.0]))
    across /= np.linalg.norm(across)
    axes = np.stack([along, np.array([0.0, 1.0, 0.0]), across])
    origin = a - across * width / 2 - np.array([0.0, depth, 0.0])
    length = float(np.linalg.norm(b - a))
    frame.box('oak_dark', origin, axes, (length, depth, width), long_axis=0, faces='xXYzZ')
    frame.box('relief_band' if carved else 'oak_dark', origin, axes, (length, depth, width), long_axis=0, faces='y')


def _columns(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The ring of timber columns, each on a stone base, with a collar of carving and a bracket under the gallery."""
    sides = 10 if frame.detail == 0 else 6
    for angle in plan.column_angles:
        p = polar(plan.column_ring, angle, 0.0)
        prism(frame, 'stone_blocks', (p[0], 0.0, p[2]), COLUMN_BASE, 0.35, sides=sides, radius_top=0.34)
        prism(frame, 'oak_dark', (p[0], 0.35, p[2]), 0.27, plan.beams - 0.35, sides=sides, radius_top=0.24, cap=False)
        if frame.detail == 0:
            prism(frame, 'relief_band', (p[0], 1.1, p[2]), 0.285, 0.5, sides=sides, cap=False)
            prism(frame, 'oak_dark', (p[0], plan.gallery - 0.35, p[2]), 0.34, 0.12, sides=sides, cap=True)


def _gallery(frame: Frame, plan: TavernPlan, stream: Stream) -> None:
    """The gallery: boards on radial joists that cross the column ring's beam, a rail with posts and balusters, and the underside."""
    y = plan.gallery
    a0, a1 = plan.stair
    # the floor stops short of the foot of the stair and takes up again at its top step
    gaps = [(a0 - 0.02, a1)]
    ring_floor(frame, 'floor_worn', plan.gallery_in, plan.r_in, y, gaps=gaps, step=math.radians(4.0), boards=(1.0, 0.0))
    ring_floor(frame, 'oak_weathered', plan.gallery_in, plan.r_in, y - 0.26, up=False, gaps=gaps, step=math.radians(4.0), boards=(1.0, 0.0))
    ring_band(frame, 'oak_dark', plan.column_ring - 0.22, plan.column_ring + 0.22, plan.gallery - 0.6, plan.gallery - 0.26, step=math.radians(5.0))
    ring_band(frame, 'oak_dark', plan.gallery_in - 0.06, plan.gallery_in + 0.08, plan.gallery - 0.45, plan.gallery - 0.0, step=math.radians(5.0))
    # edge of the boards on the open side
    ring_face(frame, 'oak_weathered', plan.gallery_in, plan.gallery_in, y - 0.26, y, outward=True, step=math.radians(4.0))
    # the rail, round the open side and across each end of the floor at the stairwell
    top = plan.gallery + plan.rail
    floored = (a1, a0 - 0.02 + TAU)
    ring_band(frame, 'oak_mid', plan.gallery_in - 0.07, plan.gallery_in + 0.07, top - 0.08, top + 0.04, a0=floored[0], a1=floored[1], step=math.radians(4.0))
    _end_rail(frame, plan, a0 - 0.02, -1.0, plan.r_in)
    _end_rail(frame, plan, a1, 1.0, plan.column_ring - 0.2)
    count = 48 if frame.detail == 0 else 24
    for k in range(count):
        angle = TAU * k / count
        if a0 - 0.04 < wrap(angle) < a1 + 0.04:
            continue
        post = polar(plan.gallery_in, angle, y)
        prism(frame, 'oak_dark', (post[0], y, post[2]), 0.07, plan.rail, sides=4)
        if frame.detail == 0:
            for j in range(1, 5):
                mid = polar(plan.gallery_in, angle + TAU * j / count / 5, y)
                prism(frame, 'oak_dark', (mid[0], y, mid[2]), 0.022, plan.rail - 0.08, sides=4)
    ring_band(frame, 'oak_dark', plan.gallery_in - 0.03, plan.gallery_in + 0.03, y + 0.18, y + 0.26, a0=floored[0], a1=floored[1], step=math.radians(5.0))


def _end_rail(frame: Frame, plan: TavernPlan, angle: float, side: float, r_end: float) -> None:
    """The rail across an end of the gallery's floor, from the open side out to ``r_end``.

    The floor ends at ``angle`` and lies on the ``side`` of it that is -1 for smaller angles and 1 for larger.
    """
    y, top = plan.gallery, plan.gallery + plan.rail
    radial = np.array([math.sin(angle), 0.0, math.cos(angle)])
    onto_floor = side * np.array([math.cos(angle), 0.0, -math.sin(angle)])
    up = np.array([0.0, 1.0, 0.0])
    axes = np.stack([radial, up, np.cross(radial, up)])
    middle = onto_floor * 0.07
    length = r_end - plan.gallery_in
    for material, y0, height, width in (('oak_mid', top - 0.08, 0.12, 0.14), ('oak_dark', y + 0.18, 0.08, 0.06)):
        origin = radial * plan.gallery_in + middle - axes[2] * width / 2 + up * y0
        frame.box(material, origin, axes, (length, height, width), long_axis=0)
    for radius in (plan.gallery_in, r_end - 0.07):
        post = radial * radius + middle
        prism(frame, 'oak_dark', (post[0], y, post[2]), 0.07, plan.rail, sides=4)
    count = math.ceil(length / 0.18)
    for k in range(1, count):
        post = radial * (plan.gallery_in + length * k / count) + middle
        prism(frame, 'oak_dark', (post[0], y, post[2]), 0.025 if frame.detail == 0 else 0.03, plan.rail - 0.08, sides=4)


def _stairs(frame: Frame, plan: TavernPlan) -> None:
    """The wide stair along the wall from the door to the gallery, with its rail on the open side."""
    a0, a1 = plan.stair
    count = int(round(plan.gallery / RISE))
    stair_arc(frame, 'floor_worn', 'oak_mid', 'oak_dark', plan.column_ring - 0.2, plan.r_in, a0, a1, 0.0, plan.gallery, count, solid_from=0.0)
    # the outer edge of the top step meets the gallery floor; a handrail rises with the stair along its open side
    steps = 6
    for k in range(steps + 1):
        angle = a0 + (a1 - a0) * k / steps
        height = plan.gallery * k / steps
        p = polar(plan.column_ring - 0.2, angle, height)
        frame.box('oak_dark', p + np.array([-0.04, 0.0, -0.04]), EYE, (0.08, 0.95 + 0.17, 0.08))


def build_mural_stair(frame: Frame, plan: TavernPlan) -> None:
    """The stair in the thickness of the wall: a closed passage of stone with a level landing inside each doorway and a flight of steps between them."""
    start, end = plan.mural_stair
    r_a, r_b = plan.r_in + 0.3, plan.r_in + 1.5
    low = arc_gap(start, 1.15, plan.r_in, plan.gallery, plan.gallery + MURAL_DOOR)
    high = arc_gap(end, 1.15, plan.r_in, plan.upper_floor, plan.upper_floor + MURAL_DOOR)
    count = plan.mural_steps
    rise = (plan.upper_floor - plan.gallery) / count
    turn = (high.a0 - low.a1) / count
    stair_arc(frame, 'stone_step', 'stone_step', 'stone_step', r_a, r_b, low.a1, high.a0, plan.gallery, plan.upper_floor, count)
    for door in (low, high):
        frame.quad('stone_step', polar(r_a, door.a0, door.y0), polar(r_b, door.a0, door.y0), polar(r_b, door.a1, door.y0), polar(r_a, door.a1, door.y0))
        # the way through the wall from the room to the landing
        reveal(frame, 'fieldstone_sooted', door, r_a, door, plan.r_in)
        _stair_length(frame, r_a, r_b, (door.a0, door.a1), door.y0, (door.y0, door.y0), door.y1)
    for k in range(count):
        pitch = plan.gallery + k * rise
        _stair_length(frame, r_a, r_b, (low.a1 + k * turn, low.a1 + (k + 1) * turn), pitch + rise, (pitch, pitch + rise))
    # the wall that closes each end, facing back along the passage
    for angle, floor, forward in ((low.a0, low.y0, True), (high.a1, high.y0, False)):
        inner, outer = (r_b, r_a) if forward else (r_a, r_b)
        frame.quad('fieldstone_sooted', polar(inner, angle, floor), polar(outer, angle, floor),
                   polar(outer, angle, floor + MURAL_HEADROOM), polar(inner, angle, floor + MURAL_HEADROOM))


def _stair_length(frame: Frame, r_a: float, r_b: float, angles: tuple[float, float], floor: float, pitch: tuple[float, float],
                  door_head: float | None = None) -> None:
    """The two walls and the ceiling of one length of the stair in the wall.

    ``pitch`` is the height of the stair's line at each end of the length, which the ceiling follows. With
    ``door_head`` the inner wall is open below that height.
    """
    left, right = angles
    ceil_left, ceil_right = pitch[0] + MURAL_HEADROOM, pitch[1] + MURAL_HEADROOM

    def ceiling(angle: float) -> float:
        return ceil_left + (ceil_right - ceil_left) * (angle - left) / (right - left)

    for radius, outward, foot in ((r_a, True, floor if door_head is None else door_head), (r_b, False, floor)):
        ring_face(frame, 'fieldstone_sooted', radius, radius, foot, max(ceil_left, ceil_right), outward=outward, a0=left, a1=right,
                  step=1.0, top=ceiling)
    frame.quad('fieldstone_sooted', polar(r_a, right, ceil_right), polar(r_b, right, ceil_right),
               polar(r_b, left, ceil_left), polar(r_a, left, ceil_left))
