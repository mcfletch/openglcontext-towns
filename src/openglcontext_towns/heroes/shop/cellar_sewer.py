"""The sewer under the street and its way into the cellar: a brick barrel vault along the front of the building with a dry ledge on the cellar's side and a channel of dark water
beside it, barred at both ends, the manhole shaft from the street's hatch with its rusted ladder, and the passage through the cellar's front wall to the heavy door.

The shapes follow :class:`~openglcontext_towns.heroes.shop.cellar_plan.CellarPlan`: ``ledge`` and ``channel`` are the ``z`` ranges of the two levels of the floor,
``sewer_height(z)`` the vault, ``manhole`` the shaft's footprint and ``sewer_door`` the opening in the front wall.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar
from openglcontext_towns.heroes.shop.cellar import DOWN, UP, face
from openglcontext_towns.heroes.shop.cellar_plan import CellarPlan
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.parts import EYE
from openglcontext_towns.rng import Stream

__all__ = ['build_sewer', 'LADDER_RUNGS']

#: The height from the ledge to the top of the ladder's rails, and the space between its rungs.
LADDER_RUNGS = 0.3
X_AXIS = np.array([1.0, 0.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])


def _breaks(low: float, high: float, step: float, extra: tuple[float, ...] = ()) -> list[float]:
    count = max(1, round((high - low) / step))
    values = {low + (high - low) * k / count for k in range(count + 1)}
    values.update(v for v in extra if low + 1e-6 < v < high - 1e-6)
    return sorted(values)


def _vault(frame: Frame, cellar: CellarPlan) -> None:
    """The barrel vault along x, with the manhole's shaft cut through it."""
    sewer = cellar.rooms()['sewer']
    hx0, hx1, hz0, hz1 = cellar.manhole
    zs = _breaks(sewer.z0, sewer.z1, 0.2 if frame.detail == 0 else 0.5, (hz0, hz1))
    xs = _breaks(sewer.x0, sewer.x1, 0.75 if frame.detail == 0 else 1.5, (hx0, hx1))
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(zs, zs[1:]):
            if hx0 - 1e-6 <= (a + b) / 2.0 <= hx1 + 1e-6 and hz0 - 1e-6 <= (c + d) / 2.0 <= hz1 + 1e-6:
                continue
            corners = [np.array([x, cellar.sewer_height(z), z]) for x, z in ((a, c), (b, c), (b, d), (a, d))]
            face(frame, 'cellar_brick', corners, DOWN, u_axis=X_AXIS, v_up=Z_AXIS)
    if frame.detail >= 1:
        return
    for x in (-3.0, 0.0, 3.0):
        if hx0 - 0.2 < x < hx1 + 0.2:
            continue
        for c, d in zip(zs, zs[1:]):
            lo, hi = x - 0.12, x + 0.12
            corners = [np.array([lo, cellar.sewer_height(c) - 0.05, c]), np.array([hi, cellar.sewer_height(c) - 0.05, c]),
                       np.array([hi, cellar.sewer_height(d) - 0.05, d]), np.array([lo, cellar.sewer_height(d) - 0.05, d])]
            face(frame, 'cellar_ashlar', corners, DOWN, cell=1.0)


def _floor_and_water(frame: Frame, cellar: CellarPlan) -> None:
    """The dry ledge, the kerb above the channel, the channel's floor and the surface of the water."""
    sewer = cellar.rooms()['sewer']
    ledge, channel = cellar.ledge, cellar.channel
    x0, x1 = sewer.x0, sewer.x1
    y, yc = cellar.floor, cellar.channel_floor
    frame.quad('cellar_flags', (x0, y, ledge[1]), (x1, y, ledge[1]), (x1, y, ledge[0] - 0.15), (x0, y, ledge[0] - 0.15), cell=2.0, u_axis=X_AXIS, v_up=-Z_AXIS)
    frame.quad('cellar_flags', (x0, yc, channel[1]), (x1, yc, channel[1]), (x1, yc, channel[0]), (x0, yc, channel[0]), cell=2.0, u_axis=X_AXIS, v_up=-Z_AXIS)
    face(frame, 'cellar_ashlar', [np.array([x0, yc, ledge[1]]), np.array([x1, yc, ledge[1]]), np.array([x1, y, ledge[1]]), np.array([x0, y, ledge[1]])], Z_AXIS, u_axis=X_AXIS, cell=2.0)
    frame.quad('sewer_water', (x0, cellar.water, channel[1]), (x1, cellar.water, channel[1]), (x1, cellar.water, channel[0]), (x0, cellar.water, channel[0]), cell=3.0,
               u_axis=X_AXIS, v_up=-Z_AXIS)
    if frame.detail >= 2:
        return
    # the kerb's coping, a stone on its edge along the ledge
    frame.box('cellar_ashlar', np.array([x0, y - 0.02, ledge[1] - 0.12]), EYE, (x1 - x0, 0.04, 0.12), faces='yYxXZ', long_axis=0)
    # two flat stones to step on, set in the channel
    for x in (-1.8, -1.15, 1.3):
        frame.box('cellar_ashlar', np.array([x - 0.2, yc, 1.05]), EYE, (0.4, cellar.water + 0.1 - yc, 0.36), faces='xXyYzZ')


def _walls(frame: Frame, cellar: CellarPlan) -> None:
    """The sewer's two side walls up to the vault's springing: the far one whole, the near one open at the door's passage."""
    sewer = cellar.rooms()['sewer']
    door = cellar.sewer_door
    spring = cellar.spring
    x0, x1 = sewer.x0, sewer.x1
    lap = 0.06
    far = [np.array([x0, cellar.channel_floor, sewer.z1]), np.array([x1, cellar.channel_floor, sewer.z1]), np.array([x1, spring + lap, sewer.z1]), np.array([x0, spring + lap, sewer.z1])]
    face(frame, 'cellar_brick_dark', far, -Z_AXIS, u_axis=X_AXIS, cell=2.0)
    near_y0 = cellar.floor
    for a, b in ((x0, door.x0), (door.x1, x1)):
        corners = [np.array([a, near_y0, sewer.z0]), np.array([b, near_y0, sewer.z0]), np.array([b, spring + lap, sewer.z0]), np.array([a, spring + lap, sewer.z0])]
        face(frame, 'cellar_brick_dark', corners, Z_AXIS, u_axis=X_AXIS, cell=2.0)
    above = [np.array([door.x0, door.head, sewer.z0]), np.array([door.x1, door.head, sewer.z0]), np.array([door.x1, spring + lap, sewer.z0]), np.array([door.x0, spring + lap, sewer.z0])]
    face(frame, 'cellar_brick_dark', above, Z_AXIS, u_axis=X_AXIS, cell=2.0)
    for end, toward in ((x0, X_AXIS), (x1, -X_AXIS)):
        _end(frame, cellar, end, toward)


def _end(frame: Frame, cellar: CellarPlan, x: float, toward: np.ndarray) -> None:
    """The sewer's end, a dark arch behind an iron grating of upright bars and two cross bars."""
    sewer = cellar.rooms()['sewer']
    zs = _breaks(sewer.z0, sewer.z1, 0.25)
    for c, d in zip(zs, zs[1:]):
        bottom = cellar.floor if c < cellar.ledge[1] - 1e-6 else cellar.channel_floor
        face(frame, 'cellar_dark', [np.array([x, bottom, c]), np.array([x, bottom, d]), np.array([x, cellar.sewer_height(d), d]), np.array([x, cellar.sewer_height(c), c])], toward)
    if frame.detail >= 2:
        return
    inset = 0.08 if x < 0 else -0.08
    spacing = 0.14 if frame.detail == 0 else 0.3
    count = round((sewer.z1 - sewer.z0) / spacing)
    for k in range(1, count):
        z = sewer.z0 + k * spacing
        bottom = cellar.floor if z < cellar.ledge[1] else cellar.channel_floor
        frame.box('cellar_rust' if k % 3 == 0 else 'cellar_iron_black', np.array([x + inset - 0.012, bottom, z - 0.012]), EYE, (0.024, cellar.sewer_height(z) - bottom, 0.024), long_axis=1)
    for y in (cellar.floor + 0.5, cellar.floor + 1.3):
        frame.box('cellar_iron_black', np.array([x + inset - 0.02, y, sewer.z0]), EYE, (0.04, 0.04, sewer.z1 - sewer.z0), long_axis=2)


def _manhole(frame: Frame, cellar: CellarPlan) -> None:
    """The shaft from the street's hatch down to the vault: four walls of brick, the underside of the iron cover, and the iron ladder that reaches the ledge."""
    hx0, hx1, hz0, hz1 = cellar.manhole
    top = -0.04
    low = min(cellar.sewer_height(hz0), cellar.sewer_height(hz1)) - 0.05
    centre = np.array([(hx0 + hx1) / 2.0, 0.0, (hz0 + hz1) / 2.0])
    walls = (((hx0, hz0), (hx1, hz0)), ((hx1, hz0), (hx1, hz1)), ((hx1, hz1), (hx0, hz1)), ((hx0, hz1), (hx0, hz0)))
    for (ax, az), (bx, bz) in walls:
        corners = [np.array([ax, low, az]), np.array([bx, low, bz]), np.array([bx, top, bz]), np.array([ax, top, az])]
        face(frame, 'cellar_brick_dark', corners, centre - np.array([(ax + bx) / 2.0, 0.0, (az + bz) / 2.0]), cell=1.0)
    face(frame, 'cellar_rust', [np.array([hx0, top, hz0]), np.array([hx1, top, hz0]), np.array([hx1, top, hz1]), np.array([hx0, top, hz1])], DOWN, cell=1.0)
    if frame.detail >= 2:
        return
    lx, lz = cellar.ladder
    bottom = cellar.floor + 0.05
    for side in (-0.16, 0.16):
        bar(frame, 'cellar_rust', (lx + side, bottom, lz), (lx + side, top - 0.1, lz), 0.035, 0.035)
    rungs = int((top - 0.1 - bottom) / LADDER_RUNGS)
    for k in range(rungs if frame.detail == 0 else rungs // 2):
        step = LADDER_RUNGS * (1 if frame.detail == 0 else 2)
        bar(frame, 'cellar_rust', (lx - 0.16, bottom + 0.25 + k * step, lz), (lx + 0.16, bottom + 0.25 + k * step, lz), 0.022, 0.022)


def _passage(frame: Frame, cellar: CellarPlan) -> None:
    """The way through the front wall: dressed jambs and lintel, flagged floor, bar brackets on the cellar's side and the stone's stain from the damp."""
    hall, sewer = cellar.rooms()['cellar'], cellar.rooms()['sewer']
    door = cellar.sewer_door
    z0, z1 = hall.z1, sewer.z0
    y0, head = cellar.floor, door.head
    for x, toward in ((door.x0, X_AXIS), (door.x1, -X_AXIS)):
        face(frame, 'cellar_ashlar', [np.array([x, y0, z0]), np.array([x, y0, z1]), np.array([x, head, z1]), np.array([x, head, z0])], toward, cell=1.0)
    face(frame, 'cellar_ashlar', [np.array([door.x0, head, z0]), np.array([door.x1, head, z0]), np.array([door.x1, head, z1]), np.array([door.x0, head, z1])], DOWN, cell=1.0)
    face(frame, 'cellar_flags', [np.array([door.x0, y0, z0]), np.array([door.x1, y0, z0]), np.array([door.x1, y0, z1]), np.array([door.x0, y0, z1])], UP, cell=1.0, u_axis=X_AXIS)
    if frame.detail >= 2:
        return
    # dressed jambs and a lintel on the cellar face, proud of the wall
    for sx in (-1.0, 1.0):
        edge = door.x0 - 0.2 if sx < 0 else door.x1
        frame.box('cellar_ashlar', np.array([edge, y0, z0 - 0.05]), EYE, (0.2, head - y0, 0.05), faces='xXyYZ', long_axis=1)
    frame.box('cellar_ashlar', np.array([door.x0 - 0.2, head, z0 - 0.05]), EYE, (door.width + 0.4, 0.14, 0.05), faces='xXyYZ', long_axis=0)
    if frame.detail >= 1:
        return
    # the bar brackets: a pair of iron cleats on each jamb, at the height a bar of oak is carried
    for sx in (-1.0, 1.0):
        x = door.x1 + 0.1 if sx > 0 else door.x0 - 0.1
        for dy in (0.0, 0.14):
            frame.box('cellar_iron_black', np.array([x - 0.05, y0 + 1.12 + dy - 0.02, z0 - 0.15]), EYE, (0.1, 0.04, 0.1))
        frame.box('cellar_iron_black', np.array([x - 0.05, y0 + 1.1, z0 - 0.15]), EYE, (0.1, 0.2, 0.025))
        frame.box('cellar_iron_black', np.array([x - 0.05, y0 + 1.1, z0 - 0.05]), EYE, (0.1, 0.2, 0.025))


def _marks(frame: Frame, cellar: CellarPlan, stream: Stream) -> None:
    """The outfall of a drain with its streak, moss along the water line and the droppings of rats on the ledge."""
    if frame.detail >= 1:
        return
    sewer = cellar.rooms()['sewer']
    ox, oy = -2.4, cellar.floor + 0.7
    face(frame, 'cellar_dark', [np.array([ox - 0.14, oy - 0.14, sewer.z1 - 0.005]), np.array([ox + 0.14, oy - 0.14, sewer.z1 - 0.005]), np.array([ox + 0.14, oy + 0.14, sewer.z1 - 0.005]),
                                np.array([ox - 0.14, oy + 0.14, sewer.z1 - 0.005])], -Z_AXIS)
    face(frame, 'stain', [np.array([ox - 0.12, cellar.water, sewer.z1 - 0.01]), np.array([ox + 0.12, cellar.water, sewer.z1 - 0.01]), np.array([ox + 0.16, oy, sewer.z1 - 0.01]),
                          np.array([ox - 0.16, oy, sewer.z1 - 0.01])], -Z_AXIS, fade=(0.9, 0.2))
    for k in range(7):
        s = stream.child('moss', k)
        x = s.uniform(sewer.x0 + 0.5, sewer.x1 - 0.5)
        w = s.uniform(0.3, 0.8)
        face(frame, 'stain', [np.array([x - w, cellar.channel_floor, sewer.z1 - 0.005]), np.array([x + w, cellar.channel_floor, sewer.z1 - 0.005]),
                              np.array([x + w * 0.6, cellar.water + 0.3, sewer.z1 - 0.005]), np.array([x - w * 0.6, cellar.water + 0.3, sewer.z1 - 0.005])], -Z_AXIS, fade=(0.9, 0.0))
    for k in range(14):
        s = stream.child('dropping', k)
        x = s.uniform(sewer.x0 + 0.3, sewer.x1 - 0.3)
        z = s.uniform(cellar.ledge[0] + 0.1, cellar.ledge[1] - 0.12)
        frame.box('cellar_stain', np.array([x - 0.008, cellar.floor, z - 0.004]), EYE, (0.016, 0.008, 0.008))
    # damp on the vault: dark streaks hanging from the brick
    for k in range(6):
        s = stream.child('drip', k)
        x = s.uniform(sewer.x0 + 0.5, sewer.x1 - 0.5)
        z = s.uniform(sewer.z0 + 0.3, sewer.z1 - 0.3)
        y = cellar.sewer_height(z) - 0.01
        face(frame, 'stain', [np.array([x - 0.2, y, z - 0.2]), np.array([x + 0.2, y, z - 0.2]), np.array([x + 0.2, y, z + 0.2]), np.array([x - 0.2, y, z + 0.2])], DOWN)


def build_sewer(frame: Frame, plan: ShopPlan, stream: Stream) -> None:
    """The sewer, its passage to the cellar and the manhole at ``frame.detail``."""
    cellar = plan.cellar
    _floor_and_water(frame, cellar)
    _walls(frame, cellar)
    _vault(frame, cellar)
    _manhole(frame, cellar)
    _passage(frame, cellar)
    _marks(frame, cellar, stream)
