"""The church's nave as a few dozen quads, for a camera far from the open great doors: a lit floor and runner, the walls, the vault and the blue glow of the apse's glass."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan

__all__ = ['build_standin', 'build_plaza']


def build_standin(f: Frame, plan: CathedralPlan) -> None:
    """The nave reduced to its masses."""
    n = plan.nave_half
    z0, z1 = -plan.west_wall - 0.05, plan.arcade_end
    spring, crown = plan.vault_spring, plan.crown
    f.quad('marble_floor', (-n, 0.02, z0), (n, 0.02, z0), (n, 0.02, z1), (-n, 0.02, z1), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=20.0)
    f.quad('carpet_runner', (-1.1, 0.03, z0), (1.1, 0.03, z0), (1.1, 0.03, plan.altar_z), (-1.1, 0.03, plan.altar_z), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=20.0)
    f.quad('marble_white', (-n, 0.0, z1), (-n, 0.0, z0), (-n, spring, z0), (-n, spring, z1))
    f.quad('marble_white', (n, 0.0, z0), (n, 0.0, z1), (n, spring, z1), (n, spring, z0))
    f.quad('vault_plaster', (-n, spring, z0), (0.0, crown, z0), (0.0, crown, z1), (-n, spring, z1), cell=20.0)
    f.quad('vault_plaster', (0.0, crown, z0), (n, spring, z0), (n, spring, z1), (0.0, crown, z1), cell=20.0)
    f.quad('glass_stars', (-plan.apse_radius, plan.apse_sill, z1 - 4.5), (plan.apse_radius, plan.apse_sill, z1 - 4.5), (plan.apse_radius, plan.apse_window(4).head, z1 - 4.5),
           (-plan.apse_radius, plan.apse_window(4).head, z1 - 4.5), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    f.quad('marble_white', (-n, 0.0, z0), (n, 0.0, z0), (n, 12.0, z0), (-n, 12.0, z0), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))


def build_plaza(f: Frame, plan: CathedralPlan) -> None:
    """The ground round the church: a paved plaza before the west front and lawn along the north side and behind the apse; the close's own ground is drawn by the yard."""
    x_far = 58.0
    f.quad('grass', (-60.0, -0.06, -90.0), (x_far, -0.06, -90.0), (x_far, -0.06, 60.0), (-60.0, -0.06, 60.0), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=30.0)
    f.quad('stone_warm', (-24.0, -0.02, 36.0), (x_far, -0.02, 36.0), (x_far, -0.02, -4.0), (-24.0, -0.02, -4.0), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=30.0)
    f.quad('gravel', (-24.0, -0.015, -4.0), (-11.8, -0.015, -4.0), (-11.8, -0.015, -50.0), (-24.0, -0.015, -50.0), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0), cell=30.0)
    # the broad step before the doors
    f.box('marble_plinth', np.array([-5.4, -0.06, 0.0]), np.eye(3), (10.8, 0.06, 1.6), faces='yYzZxX')
