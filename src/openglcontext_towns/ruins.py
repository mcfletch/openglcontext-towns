"""A building after the story has acted on it: burnt out, or fallen in.

``HouseSpec.state`` is ``''`` for a standing building, ``'burnt'`` for one whose walls stand blackened under a roof that is gone but for
a few charred rafters, and ``'ruin'`` for one fallen to a low storey of wall with its rubble heaped inside.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from openglcontext_towns.parts import beam
from openglcontext_towns.rng import Stream

if TYPE_CHECKING:
    from openglcontext_towns.frame import Frame
    from openglcontext_towns.house import HouseSpec

__all__ = ['STATES', 'SOOT', 'burnt_roof', 'rubble', 'ruin_spec', 'wall_tops']

#: The states a building has, besides standing.
STATES = ('burnt', 'ruin')
#: How black each state's walls are: the Weathering soot, 0 to 1.
SOOT = {'burnt': 0.97, 'ruin': 0.7}
#: A fallen building's wall as a fraction of its first storey, so that its door and windows still fit.
RUIN_HEIGHT = 0.9
#: The thickness of a wall seen from above, metres.
WALL = 0.3
#: The spacing of rafters along the ridge, metres, and the share of them left standing.
RAFTER_SPACING = 0.75
RAFTERS_LEFT = 0.55


def ruin_spec(spec: HouseSpec) -> HouseSpec:
    """``spec`` fallen in: its first storey cut to a low wall, with no dormers, trade, fittings or upper floors."""
    return replace(spec, storeys=(spec.storeys[0] * RUIN_HEIGHT,), jetty=(0.0,), style=spec.style[:1], dormers=0, shop=False, sign=False,
                   awning=None, lanterns=0, barrels=0, oriel=None, balcony=None, ext_stair=False, front_gable=0.0, turret=0, clock=False,
                   pots=0.0, flowers=False, trade='', porch=False, chimney='none', state='ruin')


def burnt_roof(frame: Frame, spec: HouseSpec, *, z_back: float, z_front: float, top: float, stream: Stream) -> dict[str, float]:
    """The rafters and ridge beam left of a roof that burned, over the walls at height ``top``. Returns the roof's ridge rise."""
    width = spec.width
    along_x = spec.ridge_axis == 'x'
    span = (z_front - z_back) if along_x else width
    rise = math.tan(math.radians(spec.pitch)) * span / 2.0
    length = width if along_x else (z_front - z_back)
    up = np.array([0.0, 1.0, 0.0])
    count = max(2, int(length / RAFTER_SPACING))
    for k in range(count + 1):
        if not stream.child('rafter', k).chance(RAFTERS_LEFT):
            continue
        t = length * k / count
        if along_x:
            eaves = (np.array([t, top, z_back]), np.array([t, top, z_front]))
            apex = np.array([t, top + rise, (z_back + z_front) / 2.0])
        else:
            eaves = (np.array([0.0, top, z_back + t]), np.array([width, top, z_back + t]))
            apex = np.array([width / 2.0, top + rise, z_back + t])
        for eave in eaves:
            beam(frame, 'oak_dark', eave, apex, 0.09, 0.14, up)
    if along_x:
        beam(frame, 'oak_dark', np.array([0.0, top + rise, (z_back + z_front) / 2.0]), np.array([width, top + rise, (z_back + z_front) / 2.0]), 0.14, 0.18, up)
    else:
        beam(frame, 'oak_dark', np.array([width / 2.0, top + rise, z_back]), np.array([width / 2.0, top + rise, z_front]), 0.14, 0.18, up)
    return {'ridge': rise}


def rubble(frame: Frame, width: float, z_back: float, z_front: float, stream: Stream, *, heaps: int | None = None) -> None:
    """Heaps of fallen stone inside the walls of a building ``width`` wide between ``z_back`` and ``z_front``."""
    count = heaps if heaps is not None else max(3, int(width * abs(z_front - z_back) / 6.0))
    for k in range(count):
        s = stream.child('heap', k)
        size = (s.uniform(0.5, 1.4), s.uniform(0.25, 0.7), s.uniform(0.5, 1.4))
        x = s.uniform(0.3 + size[0] / 2, max(0.4 + size[0] / 2, width - 0.3 - size[0] / 2))
        z = s.uniform(z_back + 0.3 + size[2] / 2, max(z_back + 0.4 + size[2] / 2, z_front - 0.3 - size[2] / 2))
        yaw = s.uniform(0.0, math.pi)
        axes = np.array([[math.cos(yaw), 0.0, -math.sin(yaw)], [0.0, 1.0, 0.0], [math.sin(yaw), 0.0, math.cos(yaw)]])
        origin = np.array([x, 0.0, z]) - axes[0] * size[0] / 2 - axes[2] * size[2] / 2
        frame.box('stone_rubble', origin, axes, size, cell=1.8)


def wall_tops(frame: Frame, spec: HouseSpec, *, z_back: float, z_front: float, top: float) -> None:
    """The thickness of the walls where a roof no longer covers them: a rim across the top of each wall, the inner face of each wall below it
    and a charred floor, so that the walls read as walls from above and from inside."""
    inside = spec.plaster if spec.state == 'ruin' else 'interior'
    x0, x1, z0, z1 = 0.0, spec.width, z_back, z_front
    outer = [(x0, z1), (x1, z1), (x1, z0), (x0, z0)]
    inner = [(x0 + WALL, z1 - WALL), (x1 - WALL, z1 - WALL), (x1 - WALL, z0 + WALL), (x0 + WALL, z0 + WALL)]
    centre = np.array([(x0 + x1) / 2.0, top / 2.0, (z0 + z1) / 2.0])
    for k in range(4):
        a, b, c, d = outer[k], outer[(k + 1) % 4], inner[(k + 1) % 4], inner[k]
        frame.quad('stone_blocks', (a[0], top, a[1]), (d[0], top, d[1]), (c[0], top, c[1]), (b[0], top, b[1]), cell=1.0)
        lower, upper = (d[0], 0.0, d[1]), (c[0], 0.0, c[1])
        p0, p1, p2, p3 = lower, upper, (c[0], top, c[1]), (d[0], top, d[1])
        normal = np.cross(np.subtract(p1, p0), np.subtract(p3, p0))
        if float(np.dot(normal, centre - np.asarray(p0))) < 0.0:
            p0, p1, p2, p3 = p1, p0, p3, p2
        frame.quad(inside, p0, p1, p2, p3, cell=3.0)
    frame.quad('stone_rubble', (x0 + WALL, 0.08, z1 - WALL), (x1 - WALL, 0.08, z1 - WALL), (x1 - WALL, 0.08, z0 + WALL), (x0 + WALL, 0.08, z0 + WALL), cell=2.0)
