"""The magic shop from outside: an ashlar ground floor, two timber-and-plaster storeys that overhang it, a red clay roof and a stone stack.

Everything is in the building's frame (:mod:`opengl_towns.heroes.shop.plan`): the front wall's stone stands on ``z = 0``, the
first storey overhangs it by ``plan.jetty`` and the gable by a further ``plan.gable_jetty``. A shop front of stone with a heavy
door and a barred window, a jettied workshop storey with blackened casements, a jettied gable, a roof with a scorched chimney pot,
crows on the eaves.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar
from opengl_towns.heroes.shop.plan import ShopPlan
from opengl_towns.heroes.tavern.exterior_trim import (
    CASING,
    GUTTER,
    LINTEL,
    PLINTH_BASE,
    SILL,
    carved_quad,
    case,
    pipe,
    quoins,
    run,
)
from opengl_towns.heroes.trim import NOSING, corbel
from opengl_towns.parts import (
    EYE,
    Opening,
    WallFrame,
    beam,
    chimney,
    gable_roof,
    jetty_underside,
    timber_frame,
    wall_panel,
)
from opengl_towns.rng import Stream

__all__ = ['build_exterior', 'build_ground', 'front_wall', 'WORKSHOP_GLASS']

#: The glass of the workshop's windows: blackened from inside.
WORKSHOP_GLASS = 'glass_black'
STONE = 'ashlar'
UP = np.array([0.0, 1.0, 0.0])
ZP = np.array([0.0, 0.0, 1.0])


def front_wall(plan: ShopPlan, level: int) -> WallFrame:
    """The front wall of ``level`` seen from the street: origin at the left end on the level's floor, the wall's outer face the plane."""
    floors = (0.0, plan.workshop_floor, plan.plate)
    return WallFrame((plan.x_left, floors[level], plan.front_plane(level)), (1.0, 0.0, 0.0))


def _opening(plan: ShopPlan, name: str, base: float = 0.0) -> Opening:
    o = plan.opening(name)
    return Opening(o.x0 - plan.x_left, o.sill - base, o.x1 - plan.x_left, o.head - base, o.kind)


def _box(frame: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, **keywords: object) -> None:
    frame.box(material, np.array([x0, y0, z0]), EYE, (x1 - x0, y1 - y0, z1 - z0), **keywords)


# ------------------------------------------------------------------------------------------------- the ground floor


def _ground_front(frame: Frame, plan: ShopPlan) -> None:
    """The stone front: the wall with its door and window, the plinth, the quoins, the surround of the door and the barred window."""
    wall = front_wall(plan, 0)
    door, window = _opening(plan, 'front-door'), _opening(plan, 'shop-window')
    wall_panel(frame, STONE, wall, plan.width, plan.workshop_floor, [door, window], reveal=0.3, reveal_material='ashlar_pale', door_reveal=0.45)
    if frame.detail >= 2:
        return
    # plinth along the foot, broken at the door
    for s0, s1 in ((0.0, door.s0 - 0.25), (door.s1 + 0.25, plan.width)):
        run(frame, 'ashlar_pale', wall.at(s0, 0.0, 0.0), wall.at(s1, 0.0, 0.0), PLINTH_BASE, wall.normal)
    # quoins at the two front corners
    quoins(frame, 'ashlar_pale', [((plan.x_left, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)), ((plan.x_right, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0))],
           0.46, plan.workshop_floor - 0.35, course=0.36, long=0.55, short=0.28)
    _door_surround(frame, plan, wall, door)
    _window_surround(frame, plan, wall, window)
    if frame.detail == 0:
        _hand_marks(frame, plan, wall, window)
        _door_lanterns(frame, plan)


def _door_surround(frame: Frame, plan: ShopPlan, wall: WallFrame, o: Opening) -> None:
    """Dressed jambs, a heavy lintel carrying a band of carved foliage, a hood mould above it, the stone step and the doorway's dark depth."""
    n = wall.normal
    axes = np.stack([wall.right, wall.up, wall.normal])
    # jamb stones: alternate long and short blocks up each side
    for sign, s in ((-1.0, o.s0), (1.0, o.s1)):
        course = 0.34
        for k in range(int(o.t1 / course)):
            long = k % 2 == 0
            reach = 0.3 if long else 0.18
            x0 = s - reach if sign < 0 else s
            frame.box('ashlar_pale', wall.at(x0, k * course, 0.0), axes, (reach, course - 0.012, 0.04), faces='xXyYZ')
    lintel_h = 0.34
    frame.box('ashlar_pale', wall.at(o.s0 - 0.3, o.t1, 0.0), axes, (o.s1 - o.s0 + 0.6, lintel_h, 0.09), faces='xXyYZ')
    if frame.detail == 0:
        carved_quad(frame, wall.at(o.s0 - 0.3, o.t1 + 0.02, 0.092), wall.at(o.s1 + 0.3, o.t1 + 0.02, 0.092), wall.up, lintel_h - 0.04, normal=n, lift=0.0, tile=3.0)
    if frame.detail == 0:
        # the sigil among the leaves: the door's own ward, cut small in the middle of the band
        mid = (o.s0 + o.s1) / 2.0
        frame.quad('door_runes', wall.at(mid - 0.14, o.t1 + 0.05, 0.095), wall.at(mid + 0.14, o.t1 + 0.05, 0.095), wall.at(mid + 0.14, o.t1 + 0.29, 0.095), wall.at(mid - 0.14, o.t1 + 0.29, 0.095),
                   uv=[(0.1, 0.47), (0.9, 0.47), (0.9, 0.07), (0.1, 0.07)])
    top = o.t1 + lintel_h
    run(frame, 'ashlar_pale', wall.at(o.s0 - 0.42, top, 0.0), wall.at(o.s1 + 0.42, top, 0.0), LINTEL, n, wall.up)
    for sign, s in ((-1.0, o.s0 - 0.42), (1.0, o.s1 + 0.42)):
        # label stops: a little block at each end of the hood
        frame.box('ashlar_pale', wall.at(s - 0.06 if sign < 0 else s - 0.06, top - 0.02, 0.0), axes, (0.12, 0.26, 0.17), faces='xXyYZ')
    # the stone step, one riser high, with a nosing and the dip worn in it
    x0, x1, z0, z1, h = plan.step
    _box(frame, 'stone_step', x0, x1, 0.0, h, 0.0, z1, faces='xXyYzZ')
    run(frame, 'ashlar_pale', (x0, h, z1), (x1, h, z1), NOSING, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
    if frame.detail == 0:
        # the wear: a paler, smoother strip down the middle of the step, running straight for the storeroom door
        mid = (x0 + x1) / 2.0
        frame.quad('stone_granite', (mid - 0.35, h + 0.002, z1 - 0.04), (mid + 0.35, h + 0.002, z1 - 0.04), (mid + 0.32, h + 0.002, 0.04), (mid - 0.32, h + 0.002, 0.04))
    # sill of the doorway: a worn oak threshold at the foot of the reveal
    _box(frame, 'oak_weathered', o.s0 + plan.x_left, o.s1 + plan.x_left, 0.0, 0.03, -0.46, 0.0, faces='yYzZ')


def _door_lanterns(frame: Frame, plan: ShopPlan) -> None:
    """The two iron arms either side of the door that carry its lanterns."""
    for lamp in (lamp for lamp in plan.lanterns() if lamp.name.startswith('door-')):
        top = lamp.y - 0.11 + 0.62
        bar(frame, 'iron', (lamp.x, top, 0.02), (lamp.x, top, lamp.z + 0.02), 0.035, 0.035)
        bar(frame, 'iron', (lamp.x, top - 0.3, 0.02), (lamp.x, top, lamp.z - 0.05), 0.025, 0.025)
        frame.box('iron', np.array([lamp.x - 0.04, top - 0.4, -0.01]), EYE, (0.08, 0.5, 0.025))


def _window_surround(frame: Frame, plan: ShopPlan, wall: WallFrame, o: Opening) -> None:
    """The shop window: a stone sill, a hood mould, a mullion and transom, iron bars across bottle-glass roundels, and the shelf of curiosities behind."""
    n = wall.normal
    axes = np.stack([wall.right, wall.up, wall.normal])
    reach = 0.12
    run(frame, 'ashlar_pale', wall.at(o.s0 - reach, o.t0 - 0.115, 0.0), wall.at(o.s1 + reach, o.t0 - 0.115, 0.0), SILL, n, wall.up)
    case(frame, 'ashlar_pale', wall, o.s0 - 0.04, o.t0, o.s1 + 0.04, o.t1 + 0.0, [(0.0, 0.0), (0.03, 0.0), (0.06, 0.04), (0.06, 0.14), (0.0, 0.16)], sill=False)
    run(frame, 'ashlar_pale', wall.at(o.s0 - 0.3, o.t1 + 0.18, 0.0), wall.at(o.s1 + 0.3, o.t1 + 0.18, 0.0), LINTEL, n, wall.up)
    d = -0.3
    width, height = o.s1 - o.s0, o.t1 - o.t0
    # the glass: two panes of bottle-glass roundels either side of a stone mullion, one transom across
    mid = (o.s0 + o.s1) / 2.0
    for a, b in ((o.s0, mid - 0.05), (mid + 0.05, o.s1)):
        frame.quad('shop_glass', wall.at(a, o.t0, d), wall.at(b, o.t0, d), wall.at(b, o.t1, d), wall.at(a, o.t1, d), cell=5.0)
        frame.quad('shop_glass', wall.at(b, o.t0, d), wall.at(a, o.t0, d), wall.at(a, o.t1, d), wall.at(b, o.t1, d), cell=5.0)
    frame.box('ashlar_pale', wall.at(mid - 0.05, o.t0, d - 0.02), axes, (0.1, height, 0.28), long_axis=1)
    frame.box('ashlar_pale', wall.at(o.s0, o.t0 + height * 0.62, d - 0.02), axes, (width, 0.07, 0.2))
    if frame.detail == 0:
        # vertical iron bars before the glass, six to a pane, with a twist at the middle
        for k in range(11):
            s = o.s0 + 0.1 + k * (width - 0.2) / 10.0
            if abs(s - mid) < 0.09:
                continue
            frame.box('iron', wall.at(s - 0.013, o.t0 - 0.01, -0.12), axes, (0.026, height + 0.02, 0.026), long_axis=1)
            frame.box('iron', wall.at(s - 0.02, o.t0 + height * 0.5 - 0.02, -0.12), axes, (0.04, 0.04, 0.04))
        for t in (o.t0 + 0.1, o.t1 - 0.1):
            frame.box('iron', wall.at(o.s0, t, -0.125), axes, (width, 0.025, 0.025), long_axis=0)
    _display_behind_window(frame, plan, wall, o)


def _display_behind_window(frame: Frame, plan: ShopPlan, wall: WallFrame, o: Opening) -> None:
    """What the street sees through the roundels: two shelves of jars and bottles that glint, standing in the window."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    back = -0.58
    frame.box('oak_dark', wall.at(o.s0, o.t0 + 0.0, back), axes, (o.s1 - o.s0, 0.05, 0.3), faces='yYzZ')
    frame.box('oak_dark', wall.at(o.s0, o.t0 + 0.55, back), axes, (o.s1 - o.s0, 0.04, 0.3), faces='yYzZ')
    glints = ('glint_teal', 'glint_violet', 'glint_amber', 'glint_green')
    stream = Stream(5, 'window-glints')
    for row, t in enumerate((o.t0 + 0.05, o.t0 + 0.59)):
        for k in range(7):
            s = o.s0 + 0.15 + k * (o.s1 - o.s0 - 0.3) / 6.0 + stream.uniform(-0.03, 0.03)
            h = stream.uniform(0.12, 0.28)
            r = stream.uniform(0.035, 0.06)
            material = glints[(k + row * 2) % 4] if stream.uniform() < 0.7 else 'glass_clear'
            frame.box(material, wall.at(s - r, t, back + 0.1), axes, (2 * r, h, 2 * r))
    # a skull and a hanging bunch of herbs behind the glass
    frame.box('bone', wall.at((o.s0 + o.s1) / 2.0 - 0.06, o.t0 + 0.59, back + 0.14), axes, (0.12, 0.1, 0.1))
    frame.box('leaf_dark', wall.at(o.s0 + 0.2, o.t1 - 0.3, back + 0.1), axes, (0.1, 0.3, 0.1))


def _hand_marks(frame: Frame, plan: ShopPlan, wall: WallFrame, window: Opening) -> None:
    """A mason's mark on one stone left of the window, cut in another hand from the rest."""
    s = window.s0 - 0.75
    frame.quad('relief_band', wall.at(s, 1.35, 0.004), wall.at(s + 0.24, 1.35, 0.004), wall.at(s + 0.24, 1.59, 0.004), wall.at(s, 1.59, 0.004), uv=[(0.0, 1.0), (0.25, 1.0), (0.25, 0.0), (0.0, 0.0)])


# ------------------------------------------------------------------------------------------------- the storeys above


def _jetties(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The joist ends, bearers and corbels under the first storey's overhang and under the gable's."""
    if frame.detail >= 2:
        _box(frame, 'oak_weathered', plan.x_left, plan.x_right, plan.workshop_floor - 0.05, plan.workshop_floor, 0.0, plan.jetty)
        return
    xs = [plan.x_left + 0.2, plan.x_right - 0.2]
    jetty_underside(frame, 'oak_weathered', 'oak_dark', plan.x_left, plan.x_right, 0.0, plan.jetty, plan.workshop_floor, stream.child('jetty'),
                    bracket_xs=xs)
    jetty_underside(frame, 'oak_weathered', 'oak_dark', plan.x_left, plan.x_right, plan.jetty, plan.jetty + plan.gable_jetty, plan.plate, stream.child('gable-jetty'))
    if frame.detail == 0:
        for x in (-3.3, -1.5, 0.2, 2.2, 3.3):
            corbel(frame, 'oak_dark', (x, plan.workshop_floor - 0.34, 0.0), (0.0, 0.0, 1.0), 0.3, 0.55, plan.jetty - 0.02, steps=3, carved='relief_band')
        # the carved face of the bearer along the front of the first storey
        carved_quad(frame, np.array([plan.x_left + 0.3, plan.workshop_floor - 0.33, plan.jetty + 0.002]), np.array([plan.x_right - 0.3, plan.workshop_floor - 0.33, plan.jetty + 0.002]),
                    UP, 0.3, normal=ZP, tile=3.0)


def _workshop_window(frame: Frame, wall: WallFrame, o: Opening) -> None:
    """A casement of lead and blackened glass in a timber wall, a violet seep at its edges, a casing and a sill; the iron bars are inside."""
    n = wall.normal
    d = -0.02
    axes = np.stack([wall.right, wall.up, wall.normal])
    width, height = o.s1 - o.s0, o.t1 - o.t0
    frame.quad(WORKSHOP_GLASS, wall.at(o.s0, o.t0, d), wall.at(o.s1, o.t0, d), wall.at(o.s1, o.t1, d), wall.at(o.s0, o.t1, d), cell=9.0)
    frame.quad(WORKSHOP_GLASS, wall.at(o.s1, o.t0, d), wall.at(o.s0, o.t0, d), wall.at(o.s0, o.t1, d), wall.at(o.s1, o.t1, d), cell=9.0)
    for k in range(1, 4 if frame.detail == 0 else 1):
        beam(frame, 'lead', wall.at(o.s0 + width * k / 4, o.t0, d + 0.01), wall.at(o.s0 + width * k / 4, o.t1, d + 0.01), 0.018, 0.02, n, both_sides=True)
    for k in range(1, 5 if frame.detail == 0 else 1):
        beam(frame, 'lead', wall.at(o.s0, o.t0 + height * k / 5, d + 0.01), wall.at(o.s1, o.t0 + height * k / 5, d + 0.01), 0.018, 0.02, n, both_sides=True)
    for t in (o.t0 + 0.04, o.t1 - 0.04):
        beam(frame, 'oak_dark', wall.at(o.s0 - 0.04, t, 0.02), wall.at(o.s1 + 0.04, t, 0.02), 0.09, 0.1, n, both_sides=True)
    for s in (o.s0 + 0.04, o.s1 - 0.04, (o.s0 + o.s1) / 2.0):
        beam(frame, 'oak_dark', wall.at(s, o.t0, 0.02), wall.at(s, o.t1, 0.02), 0.09 if s != (o.s0 + o.s1) / 2.0 else 0.12, 0.1, n, both_sides=True)
    if frame.detail >= 2:
        return
    # the seep: violet light along the foot and the jambs where the black does not quite meet the frame
    for a, b in ((o.s0 + 0.09, o.s1 - 0.09),):
        frame.quad('violet_seep', wall.at(a, o.t0 + 0.085, d + 0.004), wall.at(b, o.t0 + 0.085, d + 0.004), wall.at(b, o.t0 + 0.14, d + 0.004), wall.at(a, o.t0 + 0.14, d + 0.004))
    for s in (o.s0 + 0.09, o.s1 - 0.14):
        frame.quad('violet_seep', wall.at(s, o.t0 + 0.14, d + 0.004), wall.at(s + 0.05, o.t0 + 0.14, d + 0.004), wall.at(s + 0.05, o.t1 - 0.12, d + 0.004), wall.at(s, o.t1 - 0.12, d + 0.004))
    case(frame, 'oak_mid', wall, o.s0, o.t0, o.s1, o.t1, CASING)
    reach = 0.1 + 0.18
    run(frame, 'ashlar_pale', wall.at(o.s0 - reach, o.t0 - 0.18, 0.0), wall.at(o.s1 + reach, o.t0 - 0.18, 0.0), SILL, n, wall.up)
    top = o.t1 + 0.18
    head_a, head_b = wall.at(o.s0 - reach, top, 0.0), wall.at(o.s1 + reach, top, 0.0)
    run(frame, 'oak_dark', head_a, head_b, LINTEL, n, wall.up)
    if frame.detail == 0:
        carved_quad(frame, head_a + n * 0.1, head_b + n * 0.1, wall.up, 0.1, lift=0.002, normal=n)
        # soot above the glass: a dark smear up the plaster from the head of the casing
        frame.quad('stain', wall.at(o.s0 - 0.05, top + 0.2, 0.004), wall.at(o.s1 + 0.05, top + 0.2, 0.004), wall.at(o.s1 - 0.1, top + 0.95, 0.004), wall.at(o.s0 + 0.1, top + 0.95, 0.004))
        frame.box('iron', wall.at(o.s1 - 0.05, o.t0 + height * 0.5 - 0.06, 0.08), axes, (0.05, 0.12, 0.02))


def _upper_front(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The workshop storey's timber wall, its blackened casements, and the gable storey over it."""
    wall = front_wall(plan, 1)
    base = plan.workshop_floor
    height = plan.plate - base
    openings = [_opening(plan, 'workshop-window-%d' % k, base) for k in (1, 2, 3)]
    timber_frame(frame, wall, plan.width, height, openings, stream.child('storey'), timber='oak_dark', plaster='plaster_cream', style='panel', post=0.2)
    if frame.detail < 2:
        for o in openings:
            _workshop_window(frame, wall, o)
        # corner posts carry carved heads and the string below the plate
        for x in (plan.x_left, plan.x_right - 0.3):
            frame.box('oak_dark', np.array([x, base, plan.jetty - 0.05]), EYE, (0.3, height, 0.32), long_axis=1, faces='xXzZ')
    _gable_front(frame, plan, stream)


def _gable_pieces(half: float, tan: float, window: tuple[float, float, float, float]) -> list[list[tuple[float, float]]]:
    """The polygons ``(x, y)`` of the triangular gable face, ``half`` the half width at its foot, with a rectangular window ``(x0, y0, x1, y1)`` left out."""
    x0, y0, x1, y1 = window
    top = half * tan

    def edge(y: float) -> float:
        return half - y / tan

    return [
        [(-half, 0.0), (half, 0.0), (edge(y0), y0), (-edge(y0), y0)],
        [(-edge(y0), y0), (x0, y0), (x0, y1), (-edge(y1), y1)],
        [(x1, y0), (edge(y0), y0), (edge(y1), y1), (x1, y1)],
        [(-edge(y1), y1), (edge(y1), y1), (0.0, top)],
    ]


def _gable_front(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The gable wall: plaster with an attic window, timber studs and braces, the hoist beam over it, barge boards on the rake."""
    z = plan.front_plane(2)
    half = plan.width / 2.0
    tan = math.tan(math.radians(plan.pitch))
    base = plan.plate
    window = plan.opening('attic-window')
    wx0, wx1 = window.x0, window.x1
    wy0, wy1 = window.sill - base, window.head - base
    for poly in _gable_pieces(half, tan, (wx0, wy0, wx1, wy1)):
        frame.polygon('plaster_cream', [(x, base + y, z - 0.03) for x, y in poly], u_axis=np.array([1.0, 0.0, 0.0]), v_up=UP)
    # reveal of the window, and the casement: a shuttered pair that stands ajar over black
    d = -0.14
    for a, b, p, q in ((wx0, wy0, wx0, wy1), (wx1, wy1, wx1, wy0)):
        frame.quad('plaster_cream', (a, base + b, z - 0.03), (a, base + b, z - 0.03 + d), (p, base + q, z - 0.03 + d), (p, base + q, z - 0.03))
    for pa, pb in (((wx0, wy0), (wx1, wy0)), ((wx1, wy1), (wx0, wy1))):
        frame.quad('plaster_cream', (pa[0], base + pa[1], z - 0.03), (pb[0], base + pb[1], z - 0.03), (pb[0], base + pb[1], z - 0.17), (pa[0], base + pa[1], z - 0.17))
    frame.quad('glass_black', (wx0, base + wy0, z - 0.17), (wx1, base + wy0, z - 0.17), (wx1, base + wy1, z - 0.17), (wx0, base + wy1, z - 0.17))
    if frame.detail >= 2:
        return
    off = 0.04
    # tie beam at the foot, king post, studs, braces; the studs stop clear of the window
    beam(frame, 'oak_dark', np.array([-half, base + 0.12, z + off]), np.array([half, base + 0.12, z + off]), 0.24, 0.14, ZP)
    beam(frame, 'oak_dark', np.array([0.0, base + 0.2, z + off]), np.array([0.0, base + wy0 - 0.05, z + off]), 0.14, 0.14, ZP)
    beam(frame, 'oak_dark', np.array([0.0, base + wy1 + 0.1, z + off]), np.array([0.0, base + half * tan - 0.14, z + off]), 0.14, 0.14, ZP)
    for sx in (-1.0, 1.0):
        s = sx * half * 0.58
        top = (half - abs(s)) * tan
        beam(frame, 'oak_dark', np.array([s, base + 0.2, z + off]), np.array([s, base + top - 0.12, z + off]), 0.11, 0.12, ZP)
        beam(frame, 'oak_dark', np.array([sx * (wx1 + 0.12), base + wy0 - 0.2, z + off]), np.array([sx * (wx1 + 0.12), base + wy1 + 0.2, z + off]), 0.1, 0.12, ZP)
        beam(frame, 'oak_dark', np.array([sx * half * 0.96, base + 0.2, z + off]), np.array([sx * half * 0.45, base + (half * 0.55) * tan - 0.15, z + off]), 0.1, 0.12, ZP)
    # casing and sill of the attic window, and the hoist beam with its pulley over it
    wall = WallFrame((0.0, base, z), (1.0, 0.0, 0.0))
    case(frame, 'oak_mid', wall, wx0, wy0, wx1, wy1, CASING)
    if frame.detail == 0:
        _hoist(frame, plan, z, base + wy1 + 0.5)
    # the barge boards along both rakes
    for sx in (-1.0, 1.0):
        run(frame, 'oak_dark', (sx * (half + 0.02), base - 0.08, z + plan.gable_over - 0.05), (0.0, base + half * tan - 0.04, z + plan.gable_over - 0.05), LINTEL, ZP, UP)


def _hoist(frame: Frame, plan: ShopPlan, z: float, y: float) -> None:
    """A short beam that carries a pulley and a rope with a hook over the attic window."""
    beam(frame, 'oak_dark', np.array([0.0, y, z + 0.04]), np.array([0.0, y, z + 0.8]), 0.12, 0.14, UP)
    frame.box('iron', np.array([-0.03, y - 0.2, z + 0.7]), EYE, (0.06, 0.2, 0.03))
    frame.box('iron', np.array([-0.008, y - 1.6, z + 0.74]), EYE, (0.016, 1.45, 0.016), long_axis=1)
    frame.box('iron', np.array([-0.04, y - 1.7, z + 0.72]), EYE, (0.08, 0.1, 0.04))


# ------------------------------------------------------------------------------------------------- sides and rear


def _sides(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The two party walls: ashlar to the first floor, plain plaster over it, as far back as the street sees."""
    for name, origin, right in (('left', (plan.x_left, 0.0, plan.z_rear), (0.0, 0.0, 1.0)), ('right', (plan.x_right, 0.0, 0.0), (0.0, 0.0, -1.0))):
        ground = WallFrame(origin, right)
        wall_panel(frame, STONE, ground, plan.depth, plan.workshop_floor)
        upper_origin = (origin[0], plan.workshop_floor, origin[2] if name == 'left' else plan.jetty)
        upper = WallFrame(upper_origin, right)
        length = plan.depth + plan.jetty
        wall_panel(frame, 'plaster_cream', upper, length, plan.plate - plan.workshop_floor)
        if frame.detail < 2:
            # the plate and the sill beam show along the top and foot of the plaster
            for t in (0.0, plan.plate - plan.workshop_floor - 0.25):
                beam(frame, 'oak_dark', upper.at(0.0, t + 0.12, 0.0), upper.at(length, t + 0.12, 0.0), 0.25, 0.1, upper.normal)
            _box(frame, 'oak_dark', plan.x_left - 0.02 if name == 'left' else plan.x_right - 0.04, plan.x_left + 0.04 if name == 'left' else plan.x_right + 0.02,
                 plan.workshop_floor - 0.3, plan.workshop_floor, 0.0, plan.jetty)
    # the soffit under the jetty's side ends is the joist-end infill of the jetty
    _box(frame, 'plaster_cream', plan.x_left, plan.x_left + 0.02, plan.workshop_floor, plan.plate, 0.0, plan.jetty, faces='xX')


def _rear(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The back wall: ashlar with the storeroom's light-slit, a timber storey with the workshop's one window."""
    ground = WallFrame((plan.x_right, 0.0, plan.z_rear), (-1.0, 0.0, 0.0))
    slit = plan.opening('storeroom-slit')
    s0, s1 = plan.x_right - slit.x1, plan.x_right - slit.x0
    openings = [Opening(s0, slit.sill, s1, slit.head, 'window')]
    wall_panel(frame, STONE, ground, plan.width, plan.workshop_floor, openings, reveal=0.4, reveal_material='ashlar_pale')
    if frame.detail < 2:
        for k in range(2):
            frame.box('iron', ground.at(s0 + 0.075 + k * 0.15, slit.sill - 0.02, -0.05), np.stack([ground.right, ground.up, ground.normal]), (0.03, slit.head - slit.sill + 0.04, 0.03), long_axis=1)
    upper = WallFrame((plan.x_right, plan.workshop_floor, plan.z_rear), (-1.0, 0.0, 0.0))
    window = plan.opening('rear-window')
    o = Opening(plan.x_right - window.x1, window.sill - plan.workshop_floor, plan.x_right - window.x0, window.head - plan.workshop_floor, 'window')
    timber_frame(frame, upper, plan.width, plan.plate - plan.workshop_floor, [o], stream.child('rear'), timber='oak_dark', plaster='plaster_cream', style='panel', post=0.2)
    if frame.detail < 2:
        _workshop_window(frame, upper, o)
    _rear_gable(frame, plan)


def _rear_gable(frame: Frame, plan: ShopPlan) -> None:
    """The triangle of plaster closing the roof's rear end, with a tie beam, king post and studs, and a small louvred vent."""
    z = plan.z_rear - 0.03
    half = plan.width / 2.0
    tan = math.tan(math.radians(plan.pitch))
    base = plan.plate
    frame.polygon('plaster_cream', [(-half, base, z), (0.0, base + half * tan, z), (half, base, z)], u_axis=np.array([-1.0, 0.0, 0.0]), v_up=UP)
    if frame.detail >= 2:
        return
    nz = -ZP
    off = -0.01
    beam(frame, 'oak_dark', np.array([-half, base + 0.12, z + off]), np.array([half, base + 0.12, z + off]), 0.24, 0.14, nz)
    beam(frame, 'oak_dark', np.array([0.0, base + 0.2, z + off]), np.array([0.0, base + half * tan - 0.14, z + off]), 0.14, 0.14, nz)
    for sx in (-1.0, 1.0):
        s = sx * half * 0.5
        beam(frame, 'oak_dark', np.array([s, base + 0.2, z + off]), np.array([s, base + (half - abs(s)) * tan - 0.12, z + off]), 0.11, 0.12, nz)
    for sx in (-1.0, 1.0):
        run(frame, 'oak_dark', (sx * (half + 0.02), base - 0.08, z - plan.gable_over + 0.05), (0.0, base + half * tan - 0.04, z - plan.gable_over + 0.05), LINTEL, -ZP, UP)


# ------------------------------------------------------------------------------------------------- the roof


def _roof(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The red tile roof with its ridge, fascia and soffit, the stack with its scorched pot, gutters, spouts and the crows."""
    z_front = plan.front_plane(2)
    roof = gable_roof(frame, tile='tile_red', edge='roof_edge', x0=plan.x_left, x1=plan.x_right, z_back=plan.z_rear, z_front=z_front, y_eave=plan.plate, ridge_axis='z',
                      pitch=plan.pitch, eave_over=plan.eave_over, gable_over=plan.gable_over, ridge_cap='tile_red_ridge', cell=1.0)
    if frame.detail >= 2:
        return
    sx, sz, size = plan.chimney
    tan = roof['tan']
    y_top = plan.plate + (plan.width / 2.0 - abs(sx + size / 2.0)) * tan + 1.35
    chimney(frame, material='ashlar', cap='ashlar_pale', x=sx, z=sz, y0=plan.plate - 0.6, y1=y_top, size=(size, size), pots=1, pot_mat='pot_scorched')
    if frame.detail == 0:
        # the pot's mouth glows: a small green disc just under its lip
        frame.quad('glow_green', (sx - 0.1, y_top + 0.44, sz - 0.1), (sx - 0.1, y_top + 0.44, sz + 0.1), (sx + 0.1, y_top + 0.44, sz + 0.1), (sx + 0.1, y_top + 0.44, sz - 0.1))
        _flashing(frame, plan, sx, sz, size, tan)
        _gutters(frame, plan, tan)
        _creatures(frame, plan, tan)
        _drain_pipe(frame, plan)


def _flashing(frame: Frame, plan: ShopPlan, x: float, z: float, size: float, tan: float) -> None:
    """Lead apron where the stack leaves the slope: a skirt round the foot on the up and down sides."""
    h = size / 2.0 + 0.1
    y = plan.plate + (plan.width / 2.0 - abs(x)) * tan
    frame.quad('lead', (x - h, y + 0.35, z + h), (x - h, y + 0.35, z - h), (x - h, y + 0.02, z - h - 0.2), (x - h, y + 0.02, z + h + 0.2))
    frame.quad('lead', (x + h, y + 0.35, z - h), (x + h, y + 0.35, z + h), (x + h, y + 0.02, z + h + 0.2), (x + h, y + 0.02, z - h - 0.2))


def _gutters(frame: Frame, plan: ShopPlan, tan: float) -> None:
    """A gutter along each eave, a spout at the front and a downpipe at the rear corners."""
    y = plan.plate - plan.eave_over * tan - 0.13
    for sign in (-1.0, 1.0):
        x = sign * (plan.width / 2.0 + plan.eave_over + 0.02)
        a, b = (x, y, plan.front_plane(2) + plan.gable_over - 0.1), (x, y, plan.z_rear - plan.gable_over + 0.1)
        run(frame, 'iron', a, b, GUTTER, (sign, 0.0, 0.0), UP)
        # a few bones lie in the left gutter
        if sign < 0:
            for k, z in enumerate((0.5, -0.6, -2.4)):
                frame.box('bone', np.array([x + 0.04, y + 0.15, z]), EYE, (0.03, 0.025, 0.14 - 0.02 * k))


def _drain_pipe(frame: Frame, plan: ShopPlan) -> None:
    """The downpipe that takes the gutter's water down the front's right corner, with ear bands, to the grate."""
    x = plan.x_right - 0.12
    top = plan.plate - plan.eave_over * math.tan(math.radians(plan.pitch)) - 0.3
    z = plan.front_plane(2) + 0.04
    pipe(frame, (x, top, z + plan.gable_over - 0.1), (x, plan.plate + 0.0, z + plan.gable_over - 0.1), 0.07, (1.0, 0.0, 0.0))
    # down the face of the first storey and the ground floor, standing off by the jetty's width
    for z0, y0, y1 in ((plan.jetty + 0.06, plan.workshop_floor, plan.plate - 0.2), (0.06, 0.1, plan.workshop_floor - 0.5)):
        pipe(frame, (x, y0, z0), (x, y1, z0), 0.07, (0.0, 0.0, 1.0))
        for t in np.linspace(y0 + 0.3, y1 - 0.2, 4):
            frame.box('iron', np.array([x - 0.05, t, z0 - 0.03]), EYE, (0.1, 0.03, 0.08))


def _creatures(frame: Frame, plan: ShopPlan, tan: float) -> None:
    """Crows on the ridge and the eave and rats on the gutter, small and black."""
    y_edge = plan.plate - plan.eave_over * tan
    for x, y, z, yaw in ((-1.2, plan.ridge + 0.14, -0.4, 0.4), (0.8, plan.ridge + 0.14, -2.6, -0.8), (-3.5 - plan.eave_over * 0.7, y_edge + 0.18, 0.2, 1.5)):
        _crow(frame, np.array([x, y, z]), yaw)


def _crow(frame: Frame, at: np.ndarray, yaw: float) -> None:
    """A crow: a black teardrop body, a head with a beak, a tail and a folded wing, perched on ``at``."""
    c, s = math.cos(yaw), math.sin(yaw)
    axes = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])

    def part(material: str, x: float, y: float, z: float, sx: float, sy: float, sz: float) -> None:
        frame.box(material, at + axes.T @ np.array([x - sx / 2, y, z - sz / 2]), axes, (sx, sy, sz))

    part('crow', 0.0, 0.05, 0.0, 0.1, 0.1, 0.24)
    part('crow', 0.0, 0.1, 0.12, 0.07, 0.08, 0.08)
    part('bone', 0.0, 0.13, 0.19, 0.02, 0.02, 0.05)
    part('crow', 0.0, 0.07, -0.18, 0.07, 0.02, 0.18)
    part('glow_green', 0.0, 0.14, 0.15, 0.085, 0.012, 0.012)


# ------------------------------------------------------------------------------------------------- assembly


def build_exterior(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The whole outside at ``frame.detail``: 0 with every moulding, bar and creature, 1 without the small ironwork, 2 as walls and a roof."""
    _ground_front(frame, plan)
    _jetties(frame, plan, stream)
    _upper_front(frame, plan, stream)
    _sides(frame, plan, stream)
    _rear(frame, plan, stream)
    _roof(frame, plan, stream)


def build_ground(frame: Frame) -> None:
    """The strip of street paving in front of the shop, with its drain grate and the cellar hatch."""
    plan = ShopPlan()
    x0, x1 = plan.x_left - 4.0, plan.x_right + 4.0
    frame.quad('cobble_wet', (x0, 0.0, plan.street), (x1, 0.0, plan.street), (x1, 0.0, 0.0), (x0, 0.0, 0.0), cell=2.0, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    hx0, hx1, hz0, hz1 = plan.cellar_door
    # the cellar's hatch: two iron-bound leaves lying in the paving, the iron new, the stone at the lip scraped
    for k in range(2):
        a = hx0 + k * (hx1 - hx0) / 2.0
        _box(frame, 'oak_dark', a + 0.01, a + (hx1 - hx0) / 2.0 - 0.01, 0.0, 0.05, hz0, hz1, faces='yYxXzZ')
        _box(frame, 'steel_bright', a + 0.03, a + (hx1 - hx0) / 2.0 - 0.03, 0.05, 0.056, hz0 + 0.06, hz0 + 0.12)
        _box(frame, 'steel_bright', a + 0.03, a + (hx1 - hx0) / 2.0 - 0.03, 0.05, 0.056, hz1 - 0.12, hz1 - 0.06)
    frame.quad('stain', (hx0 - 0.1, 0.004, hz1 + 0.02), (hx0 + 0.55, 0.004, hz1 + 0.02), (hx0 + 0.3, 0.004, hz1 + 0.6), (hx0 - 0.3, 0.004, hz1 + 0.5))
    # the drain grate before the step: iron bars over a dark slot, the paving round it stained
    gx = (plan.step[0] + plan.step[1]) / 2.0
    frame.quad('plain_dark', (gx - 0.4, 0.002, 1.05), (gx + 0.4, 0.002, 1.05), (gx + 0.4, 0.002, 0.85), (gx - 0.4, 0.002, 0.85))
    for k in range(7):
        _box(frame, 'iron', gx - 0.4 + k * 0.1325, gx - 0.4 + k * 0.1325 + 0.03, 0.0, 0.03, 0.85, 1.05)
    frame.quad('stain', (gx - 0.7, 0.003, 1.3), (gx + 0.7, 0.003, 1.3), (gx + 0.45, 0.003, 0.55), (gx - 0.45, 0.003, 0.55))
