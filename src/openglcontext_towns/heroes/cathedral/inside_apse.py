"""The inside of the east end: the apse's wall from inside, the stub of pier beside it and the wall that closes each aisle."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import lace, mouldings
from openglcontext_towns.heroes.cathedral.apse_geometry import facet_frame, facet_holes, facet_length
from openglcontext_towns.heroes.cathedral.exterior_bay import shifted
from openglcontext_towns.heroes.cathedral.inside_bay import roof_underside
from openglcontext_towns.heroes.cathedral.inside_west import BEHIND_PIER
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import mirrored, skin, wall_frame
from openglcontext_towns.heroes.furnishings_base import face

__all__ = ['build_apse_in', 'build_east_in']

MARBLE, CARVED, FLOOR, WEB = 'marble_white', 'marble_carved', 'marble_floor', 'vault_plaster'
EYE = np.eye(3)


def build_apse_in(f: Frame, plan: CathedralPlan) -> None:
    """The apse's inner skin, facet by facet, with the windows cut at the same angles as on the outer skin, and a string course below the glass."""
    length = facet_length(plan, plan.apse_radius)
    for k in range(plan.apse_facets):
        wall = facet_frame(plan, k, plan.apse_radius, inward=True)
        holes = [mirrored(h, length) for h in facet_holes(plan, k, plan.apse_radius)] if f.detail < 2 else []
        skin(f, plan.look.wall, wall, (0.0, length), (0.0, plan.apse_drum), holes, cell=3.0)
        if f.detail < 2:
            mouldings.along_wall(f, CARVED, wall, 0.0, length, plan.apse_sill - 0.2, mouldings.STRING, caps=False)
    if plan.look.lace:
        lace.apse(f, plan, (plan.apse_radius + plan.apse_outer) / 2.0 - 0.12, inward=True)


def build_east_in(f: Frame, plan: CathedralPlan) -> None:
    """The south aisle's east end from inside, with the last 0.6 m of the arcade's floors and ceilings, and the strip of pier beside the apse; the north end is the mirror."""
    x0, x1 = plan.arcade_x, plan.aisle_x
    z_end = plan.aisle_end
    z_pier = plan.pier_z(plan.bays)
    # the wall that closes the aisle, its two windows cut as on the outside
    low, high = roof_underside(plan)
    wall = wall_frame((x0, 0.0, z_end), (1.0, 0.0, 0.0))
    width = x1 - x0
    lower, upper = plan.aisle_window(), plan.gallery_window()
    centre = (plan.outer_x - (plan.outer_x - (plan.apse_outer - 0.1)) / 2.0) - x0
    holes = [shifted(o.outline(14), centre) for o in (lower, upper)]
    skin(f, plan.look.wall, wall, (0.0, width), (0.0, low), holes, cell=3.0)
    gable = [np.array([x0, low, z_end]), np.array([x1, low, z_end]), np.array([x0, high, z_end])]
    face(f, plan.look.wall, gable, np.array([0.0, 0.0, 1.0]), u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 1.0, 0.0]))
    # on to the apse's wall, behind the end of the arcade
    beside = plan.nave_half + 0.45
    skin(f, plan.look.wall, wall_frame((beside, 0.0, z_end), (1.0, 0.0, 0.0)), (0.0, x0 - beside), (0.0, high), [], cell=6.0)
    # the arcade wall's face toward the aisle, from the last pier to the end, set just behind the pier's own
    toward = wall_frame((x0 - BEHIND_PIER, 0.0, z_pier), (0.0, 0.0, -1.0))
    skin(f, plan.look.wall, toward, (0.0, z_pier - z_end), (0.0, high), [], cell=6.0)
    # the floors and ceilings of the strip between the last pier line and the wall
    for y, material in ((plan.balcony, FLOOR), (plan.balcony - 0.3, MARBLE)):
        if y == plan.balcony:
            f.quad(material, (plan.nave_half, y, z_pier), (x1, y, z_pier), (x1, y, z_end), (plan.nave_half, y, z_end), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
        else:
            f.quad(material, (x0, y, z_end), (x1, y, z_end), (x1, y, z_pier), (x0, y, z_pier), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
    f.quad(WEB, (x1, low, z_pier), (x0, plan.aisle_ridge, z_pier), (x0, plan.aisle_ridge, z_end), (x1, low, z_end), u_axis=(0.0, 0.0, -1.0), v_up=(-1.0, 0.0, 0.0))
    # the outer wall between the last pier line and the end wall
    outer = wall_frame((x1, 0.0, z_end), (0.0, 0.0, 1.0))
    skin(f, plan.look.wall, outer, (0.0, z_pier - z_end), (0.0, low), [], cell=3.0)
    # the pier's nave face and end face beside the apse
    strip = wall_frame((plan.nave_half, 0.0, z_end), (0.0, 0.0, 1.0))
    skin(f, plan.look.wall, strip, (0.0, z_pier - z_end), (0.0, plan.vault_spring), [], cell=6.0)
    end = wall_frame((beside, 0.0, z_end), (-1.0, 0.0, 0.0))
    skin(f, plan.look.wall, end, (0.0, 0.45), (0.0, plan.vault_spring), [], cell=6.0)
