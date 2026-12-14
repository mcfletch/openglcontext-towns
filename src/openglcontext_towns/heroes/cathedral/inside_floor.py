"""The floor of the church: marble over the nave and aisles, the steps up to the choir and the altar, the apse's half circle and the runner of the processional."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import skin, wall_frame
from openglcontext_towns.heroes.furnishings_base import face

__all__ = ['build_floor', 'RUNNER_HALF', 'runner_segments']

FLOOR, CARVED, CARPET = 'marble_floor', 'marble_carved', 'carpet_runner'
EYE = np.eye(3)
#: How far the sides of the raised floor stand out from the faces of the arcade, so the two are not drawn in one plane.
SIDE_PROUD = 0.003
#: Half the width of the runner down the processional.
RUNNER_HALF = 1.1
UP = np.array([0.0, 1.0, 0.0])


def _tread(f: Frame, material: str, x0: float, x1: float, z0: float, z1: float, y: float) -> None:
    """A flat quad at height ``y`` over ``x0..x1`` and ``z1..z0`` (``z0`` the west edge), facing up."""
    f.quad(material, (x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=6.0)


def runner_segments(plan: CathedralPlan) -> list[tuple[float, float, float]]:
    """The runner as ``(z_west, z_east, y)`` flats along the processional: the nave floor, then each tread of the steps, ending a metre short of the altar."""
    steps = plan.steps()
    segments = [(plan.portal.leaf_z, steps[0].z, 0.0)]
    for k, step in enumerate(steps):
        east = steps[k + 1].z if k + 1 < len(steps) else plan.altar_z + 1.2
        segments.append((step.z, east, step.top))
    return segments


def build_floor(f: Frame, plan: CathedralPlan) -> None:
    """The floor at the detail ``f.detail``."""
    steps = plan.steps()
    first = steps[0].z
    west = -plan.west_wall
    whole = plan.aisle_x
    detail = f.detail
    _tread(f, FLOOR, -whole, whole, west, first, 0.0)
    for sign in (-1.0, 1.0):
        x0, x1 = sorted((sign * plan.arcade_x, sign * whole))
        _tread(f, FLOOR, x0, x1, first, plan.aisle_end, 0.0)
    half = plan.arcade_x + SIDE_PROUD
    previous = 0.0
    for k, step in enumerate(steps):
        east = steps[k + 1].z if k + 1 < len(steps) else plan.apse_centre[1]
        f.quad(FLOOR, (-half, previous, step.z), (half, previous, step.z), (half, step.top, step.z), (-half, step.top, step.z), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
        _tread(f, FLOOR, -half, half, step.z, east, step.top)
        # the side of the raised floor, seen from the aisle below it
        for sign in (-1.0, 1.0):
            side = wall_frame((sign * half, 0.0, step.z if sign > 0 else east), (0.0, 0.0, -sign))
            skin(f, FLOOR, side, (0.0, step.z - east), (0.0, step.top), [], cell=6.0)
        if detail < 2:
            f.box(CARVED, np.array([-half, step.top - 0.05, step.z - 0.0]), EYE, (2.0 * half, 0.05, 0.05), faces='yYzZ')
        previous = step.top
    # the half circle of the apse at the height of the altar's floor
    cx, cz = plan.apse_centre
    top = plan.altar_floor
    ring = [np.array([plan.apse_radius * math.cos(a), top, cz - plan.apse_radius * math.sin(a)]) for a in np.linspace(0.0, math.pi, plan.apse_facets + 1)]
    for a, b in zip(ring, ring[1:], strict=False):
        face(f, FLOOR, [np.array([cx, top, cz]), a, b], UP, u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
    # the runner, a little above the marble
    if detail >= 2:
        return
    for z0, z1, y in runner_segments(plan):
        f.quad(CARPET, (-RUNNER_HALF, y + 0.012, z0), (RUNNER_HALF, y + 0.012, z0), (RUNNER_HALF, y + 0.012, z1), (-RUNNER_HALF, y + 0.012, z1), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
    for k, step in enumerate(steps):
        low = steps[k - 1].top if k else 0.0
        f.quad(CARPET, (-RUNNER_HALF, low + 0.012, step.z + 0.012), (RUNNER_HALF, low + 0.012, step.z + 0.012), (RUNNER_HALF, step.top + 0.012, step.z + 0.012), (-RUNNER_HALF, step.top + 0.012, step.z + 0.012),
               u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
