"""A room stand-in: the common room as a few hundred triangles, for a camera far outside with the door open.

A lit floor, the stone wall, a dark ceiling, the hearth with its glow, the bar, the column ring and the gallery slab, and the
tables as blocks. It is placed where the common room is, and the zones show it in place of the full interior beyond the
distance at which the interior's detail can be seen through a doorway.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import loop_wall, polar, ring_face, ring_floor
from openglcontext_towns.heroes.tavern.hearth import COUNTER, _flap, bar_loops
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.parts import EYE, prism

__all__ = ['build_standin']


def build_standin(frame: Frame, plan: TavernPlan) -> None:
    """The common room reduced to its masses."""
    r = plan.r_in
    ring_floor(frame, 'floor_worn', 0.0, r, 0.0, step=math.radians(15.0), boards=(1.0, 0.0))
    ring_face(frame, 'fieldstone_sooted', r, r, 0.0, plan.ceiling, outward=False, step=math.radians(10.0))
    ring_floor(frame, 'oak_weathered', 0.0, r, plan.ceiling, up=False, step=math.radians(15.0))
    ring_floor(frame, 'floor_worn', plan.gallery_in, r, plan.gallery, step=math.radians(15.0))
    ring_floor(frame, 'oak_weathered', plan.gallery_in, r, plan.gallery - 0.3, up=False, step=math.radians(15.0))
    ring_face(frame, 'oak_dark', plan.gallery_in, plan.gallery_in, plan.gallery - 0.3, plan.gallery + plan.rail, step=math.radians(15.0))
    hx, hz = plan.hearth_x, plan.hearth_z
    frame.box('fieldstone', np.array([-hx, 0.0, -hz]), EYE, (2 * hx, 2.4, 2 * hz), faces='xXzZ')
    prism(frame, 'fieldstone_sooted', (0.0, 2.4, 0.0), 1.5, plan.ceiling - 2.4, sides=8, cap=False)
    for sign in (-1, 1):
        # the glow of each fire, a card in the opening
        z = sign * (hz + 0.005)
        left, right = (-0.78, 0.78) if sign > 0 else (0.78, -0.78)
        frame.quad('tavern_ember', np.array([left, 0.15, z]), np.array([right, 0.15, z]), np.array([right, 1.2, z]), np.array([left, 1.2, z]))
    outer, _inner = bar_loops(plan)
    loop_wall(frame, 'oak_dark', outer, 0.0, COUNTER, skip=_flap)
    for angle in plan.column_angles:
        p = polar(plan.column_ring, angle, 0.0)
        prism(frame, 'oak_dark', (p[0], 0.0, p[2]), 0.26, plan.beams, sides=5, cap=False)
    for table in plan.tables():
        axes = np.array([[math.cos(table.yaw), 0.0, -math.sin(table.yaw)], [0.0, 1.0, 0.0], [math.sin(table.yaw), 0.0, math.cos(table.yaw)]])
        frame.box('oak_mid', np.array([table.x, 0.0, table.z]) - axes[0] * 1.2 - axes[2] * 0.7, axes, (2.4, 0.78, 1.4))
