"""The shell of the workshop and the attic above it: floor with the stair's opening, beamed ceiling with the attic hatch, timbered walls with windows barred on the inside, the chimney breast.

The shell holds what is built into the building. Its furnishing (tables, bookcases, the bed corner, the summoning circle, the drapes,
the hanging lanterns) is placed from the data in :mod:`openglcontext_towns.heroes.shop.plan`.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.shop.fireplace import fireplace
from openglcontext_towns.heroes.shop.inside import ceiling
from openglcontext_towns.heroes.shop.plan import Ladder, ShopPlan
from openglcontext_towns.heroes.tavern.framing import timbered_face
from openglcontext_towns.parts import EYE, Opening, WallFrame, beam
from openglcontext_towns.rng import Stream

__all__ = ['build_workshop_shell', 'build_attic', 'workshop_faces']

UP = np.array([0.0, 1.0, 0.0])
#: The section of a ladder's stringer (thick, wide) and of its tread (thick, front to back).
STRINGER = (0.05, 0.09)
TREAD = (0.035, 0.13)
SETBACK = 0.065


def workshop_faces(plan: ShopPlan) -> dict[str, tuple[WallFrame, float]]:
    """The four walls of the workshop seen from inside, from the floor up, each with its length."""
    xl, xr = plan.inner_left, plan.inner_right
    fl = plan.workshop_floor
    zf, zb = plan.front_inner(1), plan.inner_rear
    return {
        'front': (WallFrame((xr, fl, zf), (-1.0, 0.0, 0.0)), xr - xl),
        'back': (WallFrame((xl, fl, zb), (1.0, 0.0, 0.0)), xr - xl),
        'left': (WallFrame((xl, fl, zf), (0.0, 0.0, -1.0)), zf - zb),
        'right': (WallFrame((xr, fl, zb), (0.0, 0.0, 1.0)), zf - zb),
    }


def _floor(frame: Frame, plan: ShopPlan) -> None:
    """Broad planks over the whole storey but the stair's opening, scorched in the circle."""
    xl, xr = plan.inner_left, plan.inner_right
    zf, zb = plan.front_inner(1), plan.inner_rear
    y = plan.workshop_floor
    hx0, hx1, hz0, hz1 = plan.stairwell
    # the boards are laid as a grid on the lines of the opening's sides, so that neighbours have the same vertices along their joint
    # and weathering moves them together
    xs, zs = (xl, hx0, hx1, xr), (zb, hz0, hz1, zf)
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        for k, (c, d) in enumerate(zip(zs, zs[1:])):
            if (i, k) != (1, 1) and b - a > 0.01 and d - c > 0.01:
                frame.quad('floor_worn', (a, y, d), (b, y, d), (b, y, c), (a, y, c), cell=3.0, u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    # the edge of the opening: a trimmer board all round
    for p, q in (((hx0, hz1), (hx0, hz0)), ((hx0, hz0), (hx1, hz0)), ((hx1, hz1), (hx0, hz1))):
        frame.quad('oak_weathered', (p[0], y - 0.3, p[1]), (q[0], y - 0.3, q[1]), (q[0], y, q[1]), (p[0], y, p[1]))
    if frame.detail >= 2:
        return
    x, z, radius = plan.circle
    n = 32 if frame.detail == 0 else 16
    inner = radius * 0.72
    for k in range(n):
        a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
        frame.quad('scorch', (x + inner * np.cos(a0), y + 0.004, z + inner * np.sin(a0)), (x + radius * np.cos(a0), y + 0.004, z + radius * np.sin(a0)),
                   (x + radius * np.cos(a1), y + 0.004, z + radius * np.sin(a1)), (x + inner * np.cos(a1), y + 0.004, z + inner * np.sin(a1)))


def _window_lining(frame: Frame, wall: WallFrame, o: Opening, plan: ShopPlan) -> None:
    """The lining between the plaster reveal and the glass in the thickness of the timber wall, and the iron bars across the inside of the opening."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    depth = plan.timber - 0.14 - 0.02
    w, h = o.s1 - o.s0, o.t1 - o.t0
    inner = -0.14
    # blackened glass at the foot of the lining: the window reads dark from inside whatever the sky does outside
    frame.quad('glass_black', wall.at(o.s0, o.t0, inner - 0.01), wall.at(o.s1, o.t0, inner - 0.01), wall.at(o.s1, o.t1, inner - 0.01), wall.at(o.s0, o.t1, inner - 0.01))
    for s in (o.s0, o.s1 - 0.04):
        frame.box('oak_dark', wall.at(s, o.t0, inner - depth), axes, (0.04, h, depth))
    frame.box('oak_dark', wall.at(o.s0, o.t0, inner - depth), axes, (w, 0.04, depth))
    frame.box('oak_dark', wall.at(o.s0, o.t1 - 0.04, inner - depth), axes, (w, 0.04, depth))
    if frame.detail >= 2:
        return
    for k in range(7 if frame.detail == 0 else 3):
        s = o.s0 + 0.06 + k * (w - 0.12) / (6 if frame.detail == 0 else 2)
        frame.box('iron', wall.at(s - 0.012, o.t0 - 0.02, -0.04), axes, (0.024, h + 0.04, 0.024), long_axis=1)
    for t in (o.t0 + h * 0.33, o.t0 + h * 0.67):
        frame.box('iron', wall.at(o.s0, t, -0.04), axes, (w, 0.022, 0.022), long_axis=0)
    frame.box('oak_dark', wall.at(o.s0 - 0.04, o.t0 - 0.05, -0.15), axes, (w + 0.08, 0.05, 0.16))


def _walls(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """Timbered faces on all four walls, each window cased, lined and barred."""
    faces = workshop_faces(plan)
    height = plan.workshop_clear
    for name, (wall, width) in faces.items():
        openings: list[Opening] = []
        for o in plan.windows(1):
            if o.wall != name:
                continue
            a, b = sorted(((o.x0 - wall.origin[0]) * wall.right[0], (o.x1 - wall.origin[0]) * wall.right[0]))
            openings.append(Opening(a, o.sill - plan.workshop_floor, b, o.head - plan.workshop_floor, 'window'))
        if name == 'left':
            # the left wall is framed in two lengths, one each side of the stack, so no wall crosses the firebox
            _, _, bz0, bz1 = plan.breast
            timbered_face(frame, wall, wall.origin[2] - bz1, height, [], stream.child('left-front'), plaster='plaster_smoked', dado=None)
            timbered_face(frame, WallFrame((wall.origin[0], wall.origin[1], bz0), (0.0, 0.0, -1.0)), bz0 - plan.inner_rear, height, [], stream.child('left-rear'),
                          plaster='plaster_smoked', dado=None)
            continue
        timbered_face(frame, wall, width, height, openings, stream.child(name), plaster='plaster_smoked', dado=None)
        if frame.detail < 2:
            for cut in openings:
                _window_lining(frame, wall, cut, plan)


def _stair_rail(frame: Frame, plan: ShopPlan) -> None:
    """A rail of turned posts and a handrail across the front of the stair's opening and down its room side from there to the top of the stair, leaving the top step open."""
    hx0, hx1, hz0, hz1 = plan.stairwell
    y = plan.workshop_floor
    posts = [(hx0 - 0.03, hz1)] + [(hx0 - 0.03, hz1 - k * 0.5) for k in range(1, 6) if hz1 - k * 0.5 > hz0 + 0.5] + [(hx1 - 0.04, hz1)]
    for x, z in posts:
        frame.box('oak_dark', np.array([x - 0.035, y, z - 0.035]), EYE, (0.07, 0.95, 0.07), long_axis=1)
    beam(frame, 'oak_mid', np.array([hx0 - 0.03, y + 0.95, hz1]), np.array([hx1 - 0.04, y + 0.95, hz1]), 0.07, 0.07, UP)
    z_last = posts[-2][1] if len(posts) > 2 else hz1
    beam(frame, 'oak_mid', np.array([hx0 - 0.03, y + 0.95, hz1]), np.array([hx0 - 0.03, y + 0.95, z_last]), 0.07, 0.07, UP)
    if frame.detail == 0:
        for z in np.linspace(hz1 - 0.1, z_last + 0.1, 5):
            frame.box('oak_dark', np.array([hx0 - 0.045, y, z - 0.012]), EYE, (0.03, 0.9, 0.024), long_axis=1)


def _hatch(frame: Frame, plan: ShopPlan) -> None:
    """The lining of the attic hatch and the ladder-stair in it: two stringers, a flat step at each rise and a handrail beside the top."""
    x0, x1, z0, z1 = plan.hatches['attic']
    y, top = plan.workshop_floor + plan.workshop_clear, plan.attic_floor
    for p, q in (((x0, z1), (x0, z0)), ((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1))):
        frame.quad('oak_weathered', (p[0], y, p[1]), (q[0], y, q[1]), (q[0], top, q[1]), (p[0], top, p[1]))
    if frame.detail >= 2:
        return
    _ladder(frame, plan.ladder)


def _ladder(frame: Frame, ladder: Ladder) -> None:
    """Stringers from floor to floor and a tread at every rise but the last, which is the attic floor.

    The stringers stand ``SETBACK`` behind the line of the treads' front edges, so a body on the ladder rests on the treads alone.
    """
    lean = np.array([0.0, ladder.y1 - ladder.y0, ladder.top - ladder.foot])
    lean /= np.linalg.norm(lean)
    side = np.array([1.0, 0.0, 0.0])
    for sx in (-1.0, 1.0):
        x = ladder.x + sx * (ladder.width / 2.0 - STRINGER[0] / 2.0)
        foot, top = np.array([x, ladder.y0, ladder.foot + SETBACK]), np.array([x, ladder.y1, ladder.top + SETBACK])
        beam(frame, 'oak_mid', foot, top - lean * 0.03, STRINGER[1], STRINGER[0], side, both_sides=True)
    clear = ladder.width - 2 * STRINGER[0]
    for k in range(1, ladder.steps):
        y = ladder.y0 + k * ladder.rise
        z = ladder.z_at(y)
        frame.box('oak_dark', np.array([ladder.x - clear / 2.0, y - TREAD[0], z - 0.02]), EYE, (clear, TREAD[0], TREAD[1]), long_axis=0)


def build_workshop_shell(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The workshop's floor, walls, ceiling and fittings built in."""
    _floor(frame, plan)
    _walls(frame, plan, stream.child('walls'))
    xl, xr = plan.inner_left, plan.inner_right
    zf, zb = plan.front_inner(1), plan.inner_rear
    beams_y = plan.workshop_floor + plan.workshop_clear
    ceiling(frame, plan, xl, xr, zb, zf, beams_y, stream.child('ceiling'), hole=plan.hatches['attic'], spacing=1.15, stack=plan.breast)
    fireplace(frame, plan, y0=plan.workshop_floor, height=plan.workshop_clear)
    if frame.detail < 2:
        _stair_rail(frame, plan)
        _hatch(frame, plan)


def build_attic(frame: Frame, plan: ShopPlan) -> None:
    """The attic: floor boards over the workshop's beams with the hatch cut in them, a knee wall under each eave, the stack standing through, the gable window's reveal and a few old crates."""
    xl, xr = plan.inner_left, plan.inner_right
    zf, zb = plan.front_inner(2), plan.inner_rear
    y = plan.attic_floor
    x0, x1, z0, z1 = plan.hatches['attic']
    pieces = [(xl, x0, zb, zf), (x1, xr, zb, zf), (x0, x1, zb, z0), (x0, x1, z1, zf)]
    for a, b, c, d in pieces:
        if b - a > 0.01 and d - c > 0.01:
            frame.quad('oak_weathered', (a, y, d), (b, y, d), (b, y, c), (a, y, c), cell=3.0)
    if frame.detail >= 2:
        return
    # the knee walls, from just under the floor boards up to the rafters; the boards and walls both waver, so each laps the other
    skirt = y - 0.12
    for x, a, b in ((xl, zf, zb), (xr, zb, zf)):
        top = plan.roof_height(x) + 0.08
        frame.quad('oak_weathered', (x, skirt, a), (x, skirt, b), (x, top, b), (x, top, a), cell=2.0)
    # the front gable's face and the rear's, seen from inside, in plaster; the window's reveal is the exterior's
    tan = float(np.tan(np.radians(plan.pitch)))
    for z, sign in ((zf, 1.0), (zb, -1.0)):
        half = plan.width / 2.0
        base = plan.plate
        pts = [(-half, skirt, z), (half, skirt, z), (half, base, z), (0.0, base + half * tan, z), (-half, base, z)]
        frame.polygon('plaster_smoked', pts if sign < 0 else pts[::-1], u_axis=np.array([1.0, 0.0, 0.0]), v_up=UP)
    for sx, z in ((-1.9, -3.0), (1.6, -6.0), (-0.8, -8.5)):
        frame.box('oak_weathered', np.array([sx - 0.3, y, z - 0.2]), EYE, (0.6, 0.4, 0.4), faces='xXyYzZ')
