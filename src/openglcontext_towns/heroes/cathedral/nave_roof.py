"""The roof over the nave: pale slates on two slopes, a lead ridge and a lead drip along each eave.

One bay of it is a model, ``z = 0`` the middle of the bay, symmetric across the church's centre line. The roof's ends are the west gable
(:mod:`~openglcontext_towns.heroes.cathedral.west_front`) and the apse's roof (:mod:`~openglcontext_towns.heroes.cathedral.apse_exterior`).
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan

__all__ = ['build_roof_bay', 'eave_height', 'EAVE_OVER']

#: How far the roof's eave stands out beyond the clerestory wall's face.
EAVE_OVER = 0.5


def eave_height(plan: CathedralPlan) -> float:
    """The height of the lower edge of the roof."""
    return plan.cornice + 0.12


def build_roof_bay(f: Frame, plan: CathedralPlan) -> None:
    """One bay of the nave roof."""
    half = plan.bay / 2.0
    x_e = plan.clerestory_x + EAVE_OVER
    y_e = eave_height(plan)
    ridge = plan.ridge
    for sign in (-1.0, 1.0):
        slope = np.array([-sign * x_e, ridge - y_e, 0.0])
        slope /= np.linalg.norm(slope)
        corners = [(sign * x_e, y_e, half), (sign * x_e, y_e, -half), (0.0, ridge, -half), (0.0, ridge, half)]
        if sign < 0:
            corners = [corners[1], corners[0], corners[3], corners[2]]
        f.quad(plan.look.roof, *corners, u_axis=(0.0, 0.0, 1.0), v_up=tuple(slope), cell=4.0)
    if f.detail >= 2:
        return
    f.box('lead', np.array([-0.16, ridge - 0.08, -half]), np.eye(3), (0.32, 0.22, plan.bay))
    for sign in (-1.0, 1.0):
        f.box('lead', np.array([sign * x_e - 0.05, y_e - 0.04, -half]), np.eye(3), (0.1, 0.08, plan.bay))
