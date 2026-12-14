"""The stair that climbs the aisle's outer wall to the balcony, with its parapet and landing and the wall that closes the roof over it.

It is the +x stair; the -x stair is the same model mirrored. Each tread is a block of marble from the floor, so the stair is solid beneath, and the open side
toward the aisle has a parapet from the fourth step on and round the landing.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.inside_bay import roof_underside
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.furnishings_base import face

__all__ = ['build_stair', 'PARAPET', 'PARAPET_FROM']

MARBLE, CARVED = 'marble_white', 'marble_carved'
#: The height of the parapet above the treads and the first tread that has one.
PARAPET = 0.95
PARAPET_FROM = 4


def _roof_wall(f: Frame, plan: CathedralPlan) -> None:
    """The wall across the roof's space at the east end of the flat ceiling over the stair, facing the balcony beyond."""
    x0, x1, y, z = plan.arcade_x, plan.aisle_x, plan.stair_ceiling, plan.pier_z(plan.stair_bays)
    low, high = roof_underside(plan)
    corners = [np.array([x0, y, z]), np.array([x1, y, z]), np.array([x1, low, z]), np.array([x0, high, z])]
    face(f, plan.look.wall, corners, np.array([0.0, 0.0, -1.0]), u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 1.0, 0.0]))


def build_stair(f: Frame, plan: CathedralPlan) -> None:
    """The treads, the landing, the parapet and the wall over the stair's ceiling."""
    _roof_wall(f, plan)
    stair = plan.stair
    x0, x1 = stair.x0, stair.x1
    for n in range(1, stair.treads + 1):
        z_hi = stair.z0 - (n - 1) * stair.going
        z_lo = stair.z0 - n * stair.going
        top = stair.tread_top(n)
        f.box(MARBLE, np.array([x0, 0.0, z_lo]), np.eye(3), (x1 - x0, top, z_hi - z_lo), faces='xYZ')
        if f.detail == 0:
            f.box(CARVED, np.array([x0 - 0.02, top - 0.04, z_hi - 0.0]), np.eye(3), (x1 - x0 + 0.02, 0.04, 0.04), faces='xYZzXy')
    # the landing between the last tread and the balcony floor
    top = stair.total_rise
    f.box(MARBLE, np.array([x0, 0.0, plan.balcony_z0]), np.eye(3), (x1 - x0, top, stair.z_top - plan.balcony_z0), faces='xYZ')
    if f.detail >= 2:
        return
    # the parapet along the open side: a sloped panel, then a level one round the landing
    points = [(stair.z0 - (n - 1) * stair.going, stair.tread_top(n)) for n in range(PARAPET_FROM, stair.treads + 1)]
    points.append((stair.z_top, top))
    points.append((plan.balcony_z0, top))
    for (za, ya), (zb, yb) in zip(points, points[1:], strict=False):
        for xa, xb, outward in ((x0, x0, -1.0), (x0 + 0.22, x0 + 0.22, 1.0)):
            face(f, MARBLE, [np.array([xa, ya, za]), np.array([xb, yb, zb]), np.array([xb, yb + PARAPET, zb]), np.array([xa, ya + PARAPET, za])], np.array([outward, 0.0, 0.0]),
                 u_axis=(0.0, 0.0, -1.0), v_up=(0.0, 1.0, 0.0))
        face(f, CARVED, [np.array([x0 - 0.03, ya + PARAPET, za]), np.array([x0 - 0.03, yb + PARAPET, zb]), np.array([x0 + 0.25, yb + PARAPET, zb]), np.array([x0 + 0.25, ya + PARAPET, za])],
             np.array([0.0, 1.0, 0.0]))
    za, ya = points[0]
    f.box(CARVED, np.array([x0 - 0.05, ya - 0.1, za - 0.15]), np.eye(3), (0.34, PARAPET + 0.3, 0.3), long_axis=1)
    f.box(CARVED, np.array([x0 - 0.05, top, plan.balcony_z0 - 0.15]), np.eye(3), (0.34, PARAPET + 0.2, 0.3), long_axis=1)
