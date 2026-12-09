"""The inside of the ground floor: the shop with its fireplace, wainscot and beamed ceiling, the storeroom with its stone and timber walls, and the stair to the workshop.

Each wall is drawn from the room's side as a :class:`~opengl_towns.parts.WallFrame` whose normal points into the room, so an
opening is described by the same figures as in :mod:`opengl_towns.heroes.shop.plan`, measured along the wall from its right-hand end as
seen from inside. An opening cut in the outer skin is cut in the inner skin with a lining between the two.
"""
from __future__ import annotations

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.shop.plan import ShopPlan
from opengl_towns.heroes.tavern.framing import timbered_face
from opengl_towns.heroes.trim import ARCHITRAVE, CORNICE, DADO_RAIL, SKIRTING, line, opening
from opengl_towns.parts import EYE, Opening, WallFrame, beam, wall_panel
from opengl_towns.rng import Stream

__all__ = ['build_ground_shell', 'shop_faces', 'store_faces', 'fireplace', 'ceiling', 'floor', 'WAINSCOT']

#: The height of the shop's wainscot.
WAINSCOT = 1.1
UP = np.array([0.0, 1.0, 0.0])


def shop_faces(plan: ShopPlan) -> dict[str, tuple[WallFrame, float]]:
    """The four walls of the shop seen from inside, each with its length: ``front``, ``left``, ``right`` and ``back``."""
    xl, xr = plan.inner_left, plan.inner_right
    z_front, z_back = -plan.front_stone, plan.shop_back
    depth = z_front - z_back
    return {
        'front': (WallFrame((xr, 0.0, z_front), (-1.0, 0.0, 0.0)), xr - xl),
        'back': (WallFrame((xl, 0.0, z_back), (1.0, 0.0, 0.0)), xr - xl),
        'left': (WallFrame((xl, 0.0, z_front), (0.0, 0.0, -1.0)), depth),
        'right': (WallFrame((xr, 0.0, z_back), (0.0, 0.0, 1.0)), depth),
    }


def store_faces(plan: ShopPlan) -> dict[str, tuple[WallFrame, float]]:
    """The four walls of the storeroom seen from inside."""
    xl, xr = plan.inner_left, plan.inner_right
    z_front, z_back = plan.partition_z[1], plan.inner_rear
    depth = z_front - z_back
    return {
        'front': (WallFrame((xr, 0.0, z_front), (-1.0, 0.0, 0.0)), xr - xl),
        'back': (WallFrame((xl, 0.0, z_back), (1.0, 0.0, 0.0)), xr - xl),
        'left': (WallFrame((xl, 0.0, z_front), (0.0, 0.0, -1.0)), depth),
        'right': (WallFrame((xr, 0.0, z_back), (0.0, 0.0, 1.0)), depth),
    }


def _runs(width: float, openings: list[Opening], height: float, margin: float = 0.0) -> list[tuple[float, float]]:
    """The stretches of a wall at ``height`` that no opening crosses."""
    out = []
    start = 0.0
    for o in sorted(openings, key=lambda o: o.s0):
        if o.t0 - 0.01 <= height <= o.t1 + 0.01:
            if o.s0 - margin > start:
                out.append((start, o.s0 - margin))
            start = max(start, o.s1 + margin)
    if width > start:
        out.append((start, width))
    return out


def _panelled(frame: Frame, wall: WallFrame, width: float, height: float, openings: list[Opening], *, upper: str, panel: str = 'oak_dark',
              wainscot: float = WAINSCOT, reveal: float = 0.15, reveal_material: str = 'plaster_smoked', from_s: float = 0.0, skirting: bool = True) -> None:
    """A plaster wall with a panelled wainscot, a dado rail, skirting and a cornice, and every opening lined and cased."""
    wall_panel(frame, upper, wall, width, height, openings, reveal=reveal, reveal_material=reveal_material, door_reveal=reveal)
    if frame.detail >= 2:
        return
    n = wall.normal
    for a, b in _runs(width, openings, wainscot / 2.0):
        if b - a < 0.05:
            continue
        frame.quad(panel, wall.at(a, 0.0, 0.015), wall.at(b, 0.0, 0.015), wall.at(b, wainscot, 0.015), wall.at(a, wainscot, 0.015), cell=1.2)
    if skirting:
        for a, b in _runs(width, openings, 0.0, 0.1):
            line(frame, 'oak_dark', wall.at(a, 0.0, 0.015), wall.at(b, 0.0, 0.015), SKIRTING, n)
    for a, b in _runs(width, openings, wainscot, 0.1):
        line(frame, 'oak_dark', wall.at(a, wainscot, 0.015), wall.at(b, wainscot, 0.015), DADO_RAIL, n)
    line(frame, 'oak_dark', wall.at(0.0, height, 0.0), wall.at(width, height, 0.0), CORNICE, n)
    for o in openings:
        opening(frame, 'oak_dark', wall, o.s0, o.t0, o.s1, o.t1, ARCHITRAVE, offset=0.0, sill=o.kind != 'door')


def ceiling(frame: Frame, plan: ShopPlan, x0: float, x1: float, z0: float, z1: float, y: float, stream: Stream, *, hole: tuple[float, float, float, float] | None = None,
             spacing: float = 1.1) -> None:
    """Oak boards seen from below with a row of heavy beams across the room (along x) and one summer beam down its middle (along z); a rectangular ``hole`` is left open."""
    pieces = [(x0, x1, z0, z1)]
    if hole is not None:
        hx0, hx1, hz0, hz1 = hole
        pieces = [(x0, hx0, z0, z1), (hx1, x1, z0, z1), (hx0, hx1, z0, hz0), (hx0, hx1, hz1, z1)]
    for a, b, c, d in pieces:
        if b - a < 0.01 or d - c < 0.01:
            continue
        frame.quad('oak_weathered', (a, y, c), (b, y, c), (b, y, d), (a, y, d), cell=2.0)
    if frame.detail >= 2:
        return
    count = max(2, int((z1 - z0) / spacing))
    for k in range(count + 1):
        z = z0 + (z1 - z0) * (k + 0.5) / (count + 1)
        if hole is not None and hole[2] - 0.15 < z < hole[3] + 0.15:
            beam(frame, 'oak_dark', np.array([x0, y - 0.1, z]), np.array([hole[0], y - 0.1, z]), 0.26, 0.22, -UP)
            continue
        beam(frame, 'oak_dark', np.array([x0, y - 0.1, z]), np.array([x1, y - 0.1, z]), 0.26, 0.22, -UP)
    if frame.detail == 0:
        beam(frame, 'oak_dark', np.array([(x0 + x1) / 2.0 - 0.9, y - 0.2, z1]), np.array([(x0 + x1) / 2.0 - 0.9, y - 0.2, z0]), 0.34, 0.32, -UP)


def floor(frame: Frame, x0: float, x1: float, z0: float, z1: float, y: float = 0.0) -> None:
    frame.quad('floor_worn', (x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0), cell=3.0, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))


def _opening_on(plan: ShopPlan, name: str, wall: WallFrame, *, base: float = 0.0, kind: str | None = None) -> Opening:
    """The plan's opening ``name`` as ``wall`` sees it, measured from the wall's origin along its right vector."""
    o = plan.opening(name)
    a, b = ((o.x0 - wall.origin[0]) * wall.right[0], (o.x1 - wall.origin[0]) * wall.right[0])
    lo, hi = sorted((a, b))
    return Opening(lo, o.sill - base, hi, o.head - base, kind or o.kind)


def _shop(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The shop room: floor, beamed ceiling, panelled walls with the street door and window cased, the doorway to the storeroom, and the breast and fireplace."""
    faces = shop_faces(plan)
    xl, xr = plan.inner_left, plan.inner_right
    z_front, z_back = -plan.front_stone, plan.shop_back
    floor(frame, xl, xr, z_back, z_front, 0.02)
    ceiling(frame, plan, xl, xr, z_back, z_front, plan.ground_clear, stream.child('ceiling'))
    height = plan.ground_clear
    wall, width = faces['front']
    door = _opening_on(plan, 'front-door', wall)
    window = _opening_on(plan, 'shop-window', wall)
    # the door's lining sits within the wall's thickness: the outer skin's reveal ends 0.15 short of the inner face
    _panelled(frame, wall, width, height, [door, window], upper='plaster_smoked', reveal=0.15)
    wall_l, width_l = faces['left']
    _panelled(frame, wall_l, width_l, height, [], upper='plaster_smoked')
    wall_r, width_r = faces['right']
    _panelled(frame, wall_r, width_r, height, [], upper='plaster_smoked')
    wall_b, width_b = faces['back']
    store = _opening_on(plan, 'storeroom-door', wall_b)
    _panelled(frame, wall_b, width_b, height, [store], upper='plaster_smoked', reveal=plan.partition / 2.0)
    if frame.detail == 0:
        # the same sigil as over the street door, cut small over the storeroom door
        mid = (store.s0 + store.s1) / 2.0
        frame.quad('door_runes', wall_b.at(mid - 0.14, store.t1 + 0.1, 0.02), wall_b.at(mid + 0.14, store.t1 + 0.1, 0.02), wall_b.at(mid + 0.14, store.t1 + 0.34, 0.02),
                   wall_b.at(mid - 0.14, store.t1 + 0.34, 0.02), uv=[(0.1, 0.47), (0.9, 0.47), (0.9, 0.07), (0.1, 0.07)])
    fireplace(frame, plan)
    # the window's lining is the glass's recess: a plain stone sill inside, a board across it
    frame.box('oak_dark', wall.at(window.s0 - 0.06, window.t0 - 0.0, -0.3 + 0.02), np.stack([wall.right, wall.up, wall.normal]), (window.s1 - window.s0 + 0.12, 0.05, 0.3 + 0.08), faces='xXyYZ')


def fireplace(frame: Frame, plan: ShopPlan, *, y0: float = 0.0, height: float | None = None) -> None:
    """The chimney breast on the left wall: a stone surround with a deep firebox cut into the party wall, a heavy oak mantel and a stepped hood, and the hearthstone."""
    x0, x1, z0, z1 = plan.breast
    xl = plan.inner_left
    zc = plan.fire_z
    top = y0 + (plan.ground_clear if height is None else height)
    half = 0.78
    box_h = y0 + 1.12
    base = y0
    # the breast in dressed stone, in pieces round the opening
    frame.box('ashlar_pale', np.array([x0, base, z0]), EYE, (x1 - x0, top - base, (zc - half) - z0), cell=1.0, faces='xXzZ')
    frame.box('ashlar_pale', np.array([x0, base, zc + half]), EYE, (x1 - x0, top - base, z1 - (zc + half)), cell=1.0, faces='xXzZ')
    frame.box('ashlar_pale', np.array([x0, box_h, zc - half]), EYE, (x1 - x0, top - box_h, 2 * half), cell=1.0, faces='xXyY')
    # the firebox: sooted inside, cut 0.45 into the party wall; a stone hearth slab runs out into the room
    depth = 0.45
    inner = xl - depth
    soot = 'fieldstone_sooted'
    frame.quad(soot, (inner, base, zc - half), (inner, base, zc + half), (inner, box_h, zc + half), (inner, box_h, zc - half))
    frame.quad(soot, (xl, base, zc - half), (inner, base, zc - half), (inner, box_h, zc - half), (xl, box_h, zc - half))
    frame.quad(soot, (inner, base, zc + half), (xl, base, zc + half), (xl, box_h, zc + half), (inner, box_h, zc + half))
    frame.quad(soot, (inner, box_h, zc - half), (inner, box_h, zc + half), (xl, box_h, zc + half), (xl, box_h, zc - half))
    frame.quad('flagstone', (inner, base + 0.12, zc - half), (inner, base + 0.12, zc + half), (xl, base + 0.12, zc + half), (xl, base + 0.12, zc - half))
    frame.box('flagstone', np.array([xl, base, zc - half - 0.25]), EYE, (0.75, 0.12, 2 * half + 0.5), faces='xyYzZ')
    if frame.detail >= 2:
        return
    # the mantel: an oak beam on two stone corbels
    frame.box('oak_dark', np.array([x0 - 0.1, box_h + 0.05, zc - half - 0.3]), EYE, (0.3, 0.15, 2 * half + 0.6), long_axis=2)
    for sign in (-1.0, 1.0):
        frame.box('ashlar_pale', np.array([x0 - 0.06, box_h - 0.2, zc + sign * (half + 0.05) - 0.1]), EYE, (0.18, 0.25, 0.2))
    # the hood: three steps narrowing from the breast to the stack's width, to the ceiling
    if frame.detail == 0:
        for k in range(6):
            t = 1.35 + k * 0.1
            frame.box('ashlar_pale', np.array([x0 - 0.0, t, zc - half - 0.1 + k * 0.0]), EYE, (x1 - x0 + 0.04, 0.012, 2 * half + 0.2), faces='yY')


# ---------------------------------------------------------------------------------------------- the storeroom


def _storeroom(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The storeroom: plank floor, a beamed ceiling with a hole for the stair, stone party walls and timbered partition and rear wall, the light-slit's lining and the doorway to the shop."""
    xl, xr = plan.inner_left, plan.inner_right
    z_front, z_back = plan.partition_z[1], plan.inner_rear
    height = plan.ground_clear
    floor(frame, xl, xr, z_back, z_front, 0.02)
    hole = plan.stairwell
    ceiling(frame, plan, xl, xr, z_back, z_front, height, stream.child('ceiling'), hole=hole, spacing=1.3)
    faces = store_faces(plan)
    # the hole in the ceiling is edged by the floor's thickness
    hx0, hx1, hz0, hz1 = hole
    top = plan.workshop_floor
    for p, q in (((hx0, hz1), (hx0, hz0)), ((hx0, hz0), (hx1, hz0)), ((hx1, hz1), (hx0, hz1))):
        frame.quad('oak_weathered', (p[0], height, p[1]), (q[0], height, q[1]), (q[0], top, q[1]), (p[0], top, p[1]))
    # the party wall's face between the ceiling and the workshop's floor, along the opening
    frame.quad('fieldstone', (plan.inner_right, height, hz0), (plan.inner_right, height, hz1), (plan.inner_right, top, hz1), (plan.inner_right, top, hz0))
    for name in ('left', 'right'):
        wall, width = faces[name]
        wall_panel(frame, 'fieldstone', wall, width, height, [], reveal=0.1)
    wall_f, width_f = faces['front']
    store_door = _opening_on(plan, 'storeroom-door', wall_f)
    timbered_face(frame, wall_f, width_f, height, [store_door], stream.child('front'), plaster='plaster_smoked', dado=None)
    wall_b, width_b = faces['back']
    slit = plan.opening('storeroom-slit')
    s0, s1 = slit.x0 - wall_b.origin[0], slit.x1 - wall_b.origin[0]
    o = Opening(s0, slit.sill, s1, slit.head, 'window')
    timbered_face(frame, wall_b, width_b, height, [o], stream.child('rear'), plaster='plaster_smoked', dado=None)
    if frame.detail < 2:
        # the slit's iron: two bars across it inside the reveal
        for k in range(2):
            frame.box('iron', wall_b.at(s0 + 0.075 + k * 0.15, slit.sill - 0.03, -0.05), np.stack([wall_b.right, wall_b.up, wall_b.normal]), (0.03, slit.head - slit.sill + 0.06, 0.03), long_axis=1)
        frame.quad('plain_dark', wall_b.at(s0, slit.sill, -0.45), wall_b.at(s1, slit.sill, -0.45), wall_b.at(s1, slit.head, -0.45), wall_b.at(s0, slit.head, -0.45))
        for name in ('left', 'right'):
            wall, width = faces[name]
            line(frame, 'oak_dark', wall.at(0.0, 0.0, 0.0), wall.at(width, 0.0, 0.0), SKIRTING, wall.normal)
            line(frame, 'oak_dark', wall.at(0.0, height, 0.0), wall.at(width, height, 0.0), CORNICE, wall.normal)


# ---------------------------------------------------------------------------------------------- the stair


def build_stair(frame: Frame, plan: ShopPlan) -> None:
    """The steep stair: solid treads of oak boards with a worn path down the middle and a dark stain at the foot, a closed string on the room side, a handrail on posts, and the soffit."""
    stair = plan.stair
    x0, x1 = stair.x0, stair.x1
    for n in range(1, stair.treads + 1):
        za, zb = stair.tread_z(n)
        top = stair.tread_top(n)
        frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (x1 - x0, top, za - zb), faces='xzZ' if n else 'xzZ', long_axis=2)
        # the tread's top, with its nosing a little proud of the riser below
        frame.box('oak_mid', np.array([x0, top - 0.035, zb]), EYE, (x1 - x0, 0.035, za - zb + 0.03), long_axis=0, faces='yYxXzZ')
    if frame.detail >= 2:
        return
    # the room-side string: a plank following the pitch, and the posts and handrail above it
    rise_total = stair.total_rise
    run_z0, run_z1 = stair.foot, stair.top
    a = np.array([x0 - 0.02, 0.0, run_z0])
    b = np.array([x0 - 0.02, rise_total - stair.rise, run_z1])
    beam(frame, 'oak_dark', a + np.array([0.0, 0.1, 0.0]), b + np.array([0.0, 0.1, 0.0]), 0.04, 0.3, np.array([0.0, 1.0, 0.0]), both_sides=True)
    if frame.detail == 0:
        rail_h = 0.95
        for k in range(0, stair.treads + 1, 3):
            za = stair.foot - k * stair.going
            top = stair.height_at(za - 0.01) if k else 0.0
            frame.box('oak_dark', np.array([x0 - 0.05, top, za - 0.04]), EYE, (0.07, rail_h + 0.1, 0.07), long_axis=1)
        beam(frame, 'oak_mid', a + np.array([0.0, rail_h + 0.1, 0.0]), b + np.array([0.0, rail_h + 0.1, 0.0]), 0.07, 0.07, np.array([0.0, 1.0, 0.0]))
        # the wear and the stain: a dark path down the middle of the treads from the foot
        for n in range(1, 8):
            za, zb = stair.tread_z(n)
            top = stair.tread_top(n)
            frame.quad('stain', (x0 + 0.2, top + 0.001, za), (x1 - 0.2, top + 0.001, za), (x1 - 0.2, top + 0.001, zb), (x0 + 0.2, top + 0.001, zb))
    # the soffit under the stair
    frame.quad('oak_weathered', (x0, 0.0, stair.foot), (x1, 0.0, stair.foot), (x1, 0.0, stair.top), (x0, 0.0, stair.top))


def build_ground_shell(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The shop, the storeroom and the stair at ``frame.detail``."""
    _shop(frame, plan, stream.child('shop'))
    _storeroom(frame, plan, stream.child('store'))
    build_stair(frame, plan)
