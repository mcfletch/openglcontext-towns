"""The shop room as a few dozen boxes, for a camera far outside with the door open: a lit floor, the walls, the counter, the shelves and the glow of the fire."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.parts import EYE

__all__ = ['build_standin']


def build_standin(frame: Frame, plan: ShopPlan) -> None:
    """The shop's room reduced to its masses."""
    xl, xr = plan.inner_left, plan.inner_right
    zf, zb = -plan.front_stone, plan.shop_back
    h = plan.ground_clear
    frame.quad('floor_worn', (xl, 0.02, zf), (xr, 0.02, zf), (xr, 0.02, zb), (xl, 0.02, zb), cell=3.0)
    frame.quad('oak_weathered', (xl, h, zf), (xr, h, zf), (xr, h, zb), (xl, h, zb), cell=3.0)
    frame.quad('plaster_smoked', (xl, 0.0, zf), (xl, 0.0, zb), (xl, h, zb), (xl, h, zf))
    frame.quad('plaster_smoked', (xr, 0.0, zb), (xr, 0.0, zf), (xr, h, zf), (xr, h, zb))
    frame.quad('plaster_smoked', (xl, 0.0, zb), (xr, 0.0, zb), (xr, h, zb), (xl, h, zb))
    counter = plan.counter
    frame.box('oak_dark', np.array([counter.x0, 0.0, counter.z0]), EYE, (counter.x1 - counter.x0, 1.05, counter.z1 - counter.z0))
    x0, x1 = plan.shop_shelf_run
    frame.box('oak_mid', np.array([x0, 0.0, zb]), EYE, (x1 - x0, 2.6, plan.shelf_depth), faces='xXyYzZ')
    bx0, bx1, bz0, bz1 = plan.breast
    frame.box('ashlar_pale', np.array([bx0, 0.0, bz0]), EYE, (bx1 - bx0, h, bz1 - bz0))
    frame.quad('tavern_ember', (xl + 0.005, 0.15, plan.fire_z - 0.6), (xl + 0.005, 0.15, plan.fire_z + 0.6), (xl + 0.005, 0.9, plan.fire_z + 0.6), (xl + 0.005, 0.9, plan.fire_z - 0.6))
