"""Pools of filtered light on the floor: the light that passes through the clerestory's lace, laid as soft patches across the nave from each window to the opposite side.

The viewer's static lights cast no shadows, so the dapples are drawn: one blended quad of ``lace_dapple`` for each side of a bay, in the shape the sun's slant gives a window's light on the floor.
"""
from __future__ import annotations

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan

__all__ = ['build_dapple_bay', 'dapple_bays']

MATERIAL = 'lace_dapple'


def dapple_bays(plan: CathedralPlan) -> list[int]:
    """The bays whose floor is level with the nave's: the ones before the choir's steps."""
    return [k for k in range(plan.bays) if plan.floor_at(plan.bay_z(k)) == 0.0 and plan.floor_at(plan.pier_z(k + 1)) == 0.0]


def build_dapple_bay(f: Frame, plan: CathedralPlan) -> None:
    """The light of the bay's two clerestory windows on the floor, ``z = 0`` the middle of the bay."""
    y = 0.02
    half = plan.bay / 2.0
    for side in (-1.0, 1.0):
        near, far = -side * 0.5, -side * (plan.nave_half - 0.5)
        corners = [(near, y, half * 0.9), (far, y, half * 0.1 - 0.9), (far, y, -half * 0.9 - 0.9), (near, y, -half * 0.9)]
        if side < 0:
            corners = [corners[1], corners[0], corners[3], corners[2]]
        f.quad(MATERIAL, *corners, u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
