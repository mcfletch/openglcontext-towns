"""A buttress of the aisle wall and the flying buttress that carries it to the clerestory.

The pier stands on a pier line of the church in the frame of the church's +x side, ``z = 0`` the pier line. It steps in as it rises, carries a
pinnacle above the aisle roof and sends an arched flyer across the roof to the clerestory wall at the height where the vault pushes outward.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import mouldings, tracery
from openglcontext_towns.heroes.cathedral.exterior_bay import PLINTH_HEIGHT
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import wall_frame
from openglcontext_towns.heroes.furnishings_base import face, revolve

__all__ = ['build_buttress', 'leaf_spike', 'flyer_points', 'PIER_TOP', 'PINNACLE_TOP']

MARBLE, PLINTH, CARVED = 'marble_white', 'marble_plinth', 'marble_carved'
EYE = np.eye(3)

#: The height of the top of the pier above the aisle roof and of the tip of its pinnacle.
PIER_TOP = 17.2
PINNACLE_TOP = 20.2

#: The cross-section of the flyer: ``out`` is across the church's length and ``along`` is the thickness of the arch.
FLYER = [(-0.28, -0.27), (0.28, -0.27), (0.28, 0.27), (-0.28, 0.27)]


def flyer_points(plan: CathedralPlan, count: int = 12) -> list[np.ndarray]:
    """The centre line of the flyer from the pier to the clerestory wall: ``(x, y, 0)`` points along a shallow arc that rises toward the wall."""
    x0, y0 = plan.buttress_x - 1.1, 15.8
    x1, y1 = plan.clerestory_x + 0.25, 19.3
    sag = 0.55 if plan.look.flyer_half > 0.2 else 1.1
    points = []
    for k in range(count + 1):
        t = k / count
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t - sag * math.sin(math.pi * t)
        points.append(np.array([x, y, 0.0]))
    return points


def _box(f: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, faces: str = 'xXyYzZ') -> None:
    f.box(material, np.array([x0, y0, z0]), EYE, (x1 - x0, y1 - y0, z1 - z0), faces=faces)


def _weathering(f: Frame, x0: float, x1: float, y: float, rise: float, z: float) -> None:
    """A sloped set-off on the outer face of a pier, from the lower stage's face ``x0`` in to the upper stage's ``x1``."""
    for sign in (-1.0, 1.0):
        pts = [np.array([x0, y, 0.0]), np.array([x0, y, sign * z]), np.array([x1, y + rise, sign * (z - 0.1)]), np.array([x1, y + rise, 0.0])]
        face(f, MARBLE, pts, np.array([1.0, 1.0, 0.0]))
    face(f, MARBLE, [np.array([x0, y, -z]), np.array([x0, y, z]), np.array([x1, y + rise, z - 0.1]), np.array([x1, y + rise, -z + 0.1])], np.array([1.0, 1.0, 0.0]))


def leaf_spike(f: Frame, base: np.ndarray, height: float) -> None:
    """The elvish pinnacle standing at ``base``: a thin needle ``height`` high, with leaves crossed about its upper half."""
    x, y, z = (float(v) for v in base)
    revolve(f, CARVED, (x, y, z), [(0.0, 0.0), (0.18, 0.0), (0.11, 0.25), (0.06, height * 0.85), (0.0, height)], 6)
    leaves = tracery.shifted(tracery.finial_lace(height), 0.0, y)
    for along in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)):
        wall = wall_frame((x, 0.0, z), along)
        tracery.dress(f, wall, leaves, 0.0, thickness=0.04, afar=True)


def _pinnacle(f: Frame, x: float, y: float, half: float) -> None:
    """A square shaft with a four-sided cap and a gilt finial, on the top of the pier."""
    top = y + 1.3
    _box(f, CARVED, x - half, x + half, y, top, -half, half)
    if f.detail >= 1:
        return
    _box(f, CARVED, x - half - 0.07, x + half + 0.07, top, top + 0.1, -half - 0.07, half + 0.07)
    reach = half + 0.04
    apex = np.array([x, PINNACLE_TOP, 0.0])
    corners = [np.array([x - reach, top + 0.1, -reach]), np.array([x + reach, top + 0.1, -reach]), np.array([x + reach, top + 0.1, reach]), np.array([x - reach, top + 0.1, reach])]
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        outward = (a + b) / 2.0 - np.array([x, top + 0.1, 0.0])
        face(f, CARVED, [a, b, apex], outward + np.array([0.0, 0.6, 0.0]))
    f.box('gilt', np.array([x - 0.05, PINNACLE_TOP, -0.05]), EYE, (0.1, 0.16, 0.1))


def build_buttress(f: Frame, plan: CathedralPlan) -> None:
    """The buttress, its pinnacle and its flyer, at the detail ``f.detail``."""
    ox, bx = plan.outer_x, plan.buttress_x
    balcony, eaves = plan.balcony, plan.eaves
    slim = 1.0 if not plan.look.lace else 0.55
    h1, h2 = 0.6 * slim, 0.5 * slim
    if f.detail >= 2:
        _box(f, MARBLE, ox, bx - 0.5, 0.0, eaves, -h1, h1, 'xXyYzZ')
        _box(f, MARBLE, bx - 1.0, bx - 0.5, eaves, PIER_TOP + 0.5, -0.4, 0.4)
        return
    _box(f, PLINTH, ox, bx + 0.06, 0.0, PLINTH_HEIGHT, -h1 - 0.06, h1 + 0.06)
    mouldings.curve(f, PLINTH, [np.array([bx + 0.06, PLINTH_HEIGHT, -h1 - 0.06]), np.array([bx + 0.06, PLINTH_HEIGHT, h1 + 0.06])], np.array([1.0, 0.0, 0.0]), mouldings.PLINTH_CAP, caps=True)
    _box(f, MARBLE, ox, bx, PLINTH_HEIGHT, balcony, -h1, h1, 'xXyYzZ')
    _weathering(f, bx, bx - 0.3, balcony, 0.3, h1)
    _box(f, MARBLE, ox, bx - 0.3, balcony + 0.3, 10.6, -h2, h2, 'xXyYzZ')
    _weathering(f, bx - 0.3, bx - 0.6, 10.6, 0.3, h2)
    _box(f, MARBLE, ox, bx - 0.6, 10.9, eaves, -h2 + 0.05, h2 - 0.05, 'xXyYzZ')
    # above the eave the pier stands clear of the wall, beside the roof's edge, and carries the flyer and the pinnacle
    xp0, xp1 = bx - 1.2, bx - 0.5
    _box(f, MARBLE, xp0, xp1, eaves - 0.05, PIER_TOP, -0.4 * slim, 0.4 * slim)
    mouldings.curve(f, CARVED, [np.array([xp1 + 0.04, PIER_TOP - 0.3, -0.47]), np.array([xp1 + 0.04, PIER_TOP - 0.3, 0.47])], np.array([1.0, 0.0, 0.0]), mouldings.STRING, caps=True)
    if plan.look.lace:
        leaf_spike(f, np.array([(xp0 + xp1) / 2.0, PIER_TOP, 0.0]), PINNACLE_TOP - PIER_TOP + 0.8)
    else:
        _pinnacle(f, (xp0 + xp1) / 2.0, PIER_TOP, 0.3 * slim)
    points = flyer_points(plan, 12 if f.detail == 0 else 5)
    half = plan.look.flyer_half
    mouldings.curve(f, MARBLE, points, np.array([0.0, 0.0, 1.0]), [(-half, -half * 0.9), (half, -half * 0.9), (half, half * 0.9), (-half, half * 0.9)], caps=True)
    # a half-round tracery of three small piers on the flyer is left to the coping: a roll along the top
    if f.detail == 0:
        top = [p + np.array([0.0, 0.34, 0.0]) for p in points]
        if not plan.look.lace:
            mouldings.curve(f, CARVED, top, np.array([0.0, 0.0, 1.0]), mouldings.COPING, caps=True)
