"""A pier of the arcade seen from the nave: the cluster of three shafts that carries the vault, with its base, its capital and the corbel and canopy under which a statue stands.

One pier line is a model, ``z = 0`` the line, in the frame of the church's +x side; the -x side is the same model turned half a circle. The shafts stand against
the nave face of the pier and rise from the corbel at 3.4 m to the capital at the springing of the vault, where the ribs begin.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.furnishings_base import face, revolve

__all__ = ['build_pier_in', 'SHAFT_FOOT', 'statue_stand']

CARVED, MARBLE, GILT = 'marble_carved', 'marble_white', 'gilt'
EYE = np.eye(3)
#: The height where the shafts begin, over the statue's canopy.
SHAFT_FOOT = 3.7


def statue_stand(plan: CathedralPlan) -> tuple[float, float]:
    """The ``(x, y)`` of the foot of a statue against the nave face of a pier: out from the face by half the statue's depth, on a pedestal a metre high."""
    return (plan.nave_half - 0.3, 1.0)


def build_pier_in(f: Frame, plan: CathedralPlan) -> None:
    """The shafts, the pedestal and canopy for the statue and the capitals at the springing of the vault."""
    x = plan.nave_half
    top = plan.vault_spring
    sides = 10 if f.detail == 0 else 6
    # the pedestal and the canopy of a statue
    f.box(CARVED, np.array([x - 0.55, 0.0, -0.42]), EYE, (0.55, 1.0, 0.84), long_axis=1)
    f.box(CARVED, np.array([x - 0.62, 1.0, -0.47]), EYE, (0.62, 0.08, 0.94), long_axis=0)
    if f.detail < 2:
        f.box(CARVED, np.array([x - 0.6, 3.0, -0.5]), EYE, (0.6, 0.2, 1.0), long_axis=0)
        apex = np.array([x - 0.3, 3.62, 0.0])
        base = [np.array([x - 0.6, 3.2, -0.5]), np.array([x - 0.6, 3.2, 0.5]), np.array([x, 3.2, 0.5]), np.array([x, 3.2, -0.5])]
        for k in range(4):
            a, b = base[k], base[(k + 1) % 4]
            face(f, CARVED, [a, b, apex], (a + b) / 2.0 - np.array([x - 0.3, 3.2, 0.0]) + np.array([0.0, 0.4, 0.0]))
    # the corbel from which the shafts rise
    f.box(CARVED, np.array([x - 0.42, SHAFT_FOOT - 0.34, -0.5]), EYE, (0.42, 0.34, 1.0), long_axis=1)
    look = plan.look
    count = look.shafts
    shafts = [(0.0, 0.17), (-0.4, 0.1), (0.4, 0.1)] if count == 3 else [((k - (count - 1) / 2.0) * 1.0 / (count - 1) * 1.1, look.shaft_radius * (1.5 if k == count // 2 else 1.0)) for k in range(count)]
    for z, r in shafts:
        profile = [(0.0, 0.0), (r * 1.5, 0.0), (r * 1.5, 0.05), (r * 1.15, 0.1), (r, 0.16), (r, top - SHAFT_FOOT - 0.5), (r * 1.2, top - SHAFT_FOOT - 0.35), (r * 1.7, top - SHAFT_FOOT - 0.18),
                   (r * 1.8, top - SHAFT_FOOT - 0.02), (0.0, top - SHAFT_FOOT - 0.02)]
        revolve(f, CARVED, (x - 0.08, SHAFT_FOOT, z), profile, sides)
    # the abacus: a slab from which the diagonal, transverse and wall ribs spring
    f.box(CARVED, np.array([x - 0.5, top - 0.02, -0.64]), EYE, (0.5, 0.16, 1.28), long_axis=0)
    if f.detail == 0:
        for z in (-0.4, 0.0, 0.4):
            f.box(GILT, np.array([x - 0.3, top - 0.45, z - 0.02]), EYE, (0.04, 0.12, 0.04))
