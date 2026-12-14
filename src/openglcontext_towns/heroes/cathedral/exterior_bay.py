"""One bay of the church's south side seen from outside: the aisle wall with its two windows, the clerestory above the aisle roof, the string courses and cornices, and the aisle's lean-to roof.

The bay is drawn for the +x side in its own frame: the origin on the centre line of the church at ground level, ``z = 0`` the middle of the bay. The -x
side is the same model turned half a circle about the vertical axis, which the bay's symmetry along z allows. Buttresses stand on the lines between bays and are
a model of their own (:mod:`openglcontext_towns.heroes.cathedral.buttress`). :func:`build_bay_openings` draws the part of the bay that is seen from inside the church.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import glazing, lace, mouldings, tracery
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan, Opening
from openglcontext_towns.heroes.cathedral.walls import Outline, lining, skin, wall_frame
from openglcontext_towns.heroes.tavern.exterior_trim import carved_quad
from openglcontext_towns.parts import WallFrame

__all__ = ['build_bay_side', 'build_bay_openings', 'outer_wall', 'clerestory_wall', 'shifted', 'eave_edge', 'PLINTH_HEIGHT']

#: The height of the darker marble course at the foot of every wall.
PLINTH_HEIGHT = 0.9
MARBLE, PLINTH, CARVED = 'marble_white', 'marble_plinth', 'marble_carved'


def outer_wall(plan: CathedralPlan) -> WallFrame:
    """The outer face of the aisle wall of a bay: ``s`` runs toward -z from the bay's west edge, the normal faces +x."""
    return wall_frame((plan.outer_x, 0.0, plan.bay / 2.0), (0.0, 0.0, -1.0))


def clerestory_wall(plan: CathedralPlan) -> WallFrame:
    """The outer face of the clerestory wall of a bay, above the aisle roof."""
    return wall_frame((plan.clerestory_x, 0.0, plan.bay / 2.0), (0.0, 0.0, -1.0))


def shifted(outline: Outline, ds: float) -> list[tuple[float, float]]:
    """``outline`` moved ``ds`` along the wall."""
    return [(s + ds, t) for s, t in outline]


def eave_edge(plan: CathedralPlan) -> tuple[float, float]:
    """The ``(x, y)`` of the lower edge of the aisle roof."""
    return (plan.outer_x + 0.35, plan.eaves)


def build_bay_side(frame: Frame, plan: CathedralPlan, *, door: bool = False, tower: bool = False) -> None:
    """The bay: its outer walls, windows, mouldings and roof, at the detail ``frame.detail`` (2 is the masses and flat glass).

    With ``tower`` the bay is the first, over which the tower stands: it ends at the eaves, with neither roof nor clerestory wall, and
    glazes the clerestory window the nave sees, which gives into the tower.
    """
    half = plan.bay / 2.0
    lower, upper, clerestory = _openings(plan, door=door)
    aisle_holes = [shifted(o.outline(14), half) for o in (lower, upper)]
    wall, high = outer_wall(plan), clerestory_wall(plan)
    clear_holes = [shifted(clerestory.outline(14), half)]
    fine = frame.detail < 2
    if fine:
        skin(frame, PLINTH, wall, (0.0, plan.bay), (0.0, PLINTH_HEIGHT), [h for h, o in zip(aisle_holes, (lower, upper), strict=True) if o.sill < PLINTH_HEIGHT])
        skin(frame, plan.look.wall, wall, (0.0, plan.bay), (PLINTH_HEIGHT, plan.eaves), aisle_holes, cell=2.5)
        if not tower:
            skin(frame, plan.look.wall, high, (0.0, plan.bay), (plan.eaves - 0.2, plan.cornice), clear_holes, cell=2.5)
        for o, hole in zip((lower, upper), aisle_holes, strict=True):
            _opening(frame, plan, wall, o, hole, plan.wall, door=door and o is lower, detail=frame.detail)
        if tower:
            _reveal(frame, plan, high, clerestory, clear_holes[0], plan.pier, mullions=False)
        else:
            _opening(frame, plan, high, clerestory, clear_holes[0], plan.pier, detail=frame.detail)
        _courses(frame, plan, wall, high, tower=tower)
        if plan.look.lace and not tower:
            # a crest of lace along the foot of the nave's roof
            tracery.dress(frame, high, tracery.parapet_lace(0.0, plan.bay, plan.cornice + 0.08, plan.cornice + 1.0), 0.14, thickness=0.1)
    else:
        skin(frame, plan.look.wall, wall, (0.0, plan.bay), (0.0, plan.eaves), [], cell=5.0)
        if not tower:
            skin(frame, plan.look.wall, high, (0.0, plan.bay), (plan.eaves - 0.2, plan.cornice), [], cell=5.0)
        for o, plane in ((lower, wall), (upper, wall), (clerestory, high)):
            if tower and plane is high:
                continue
            glazing.glaze(frame, plane, shifted(o.outline(6), half), 'glass_leaded', 0.02, outside='glass_leaded')
    if not tower:
        _roof(frame, plan)


def build_bay_openings(frame: Frame, plan: CathedralPlan, *, door: bool = False, tower: bool = False) -> None:
    """What the church sees of the bay from inside: the lining of each of its three openings, the glass and mullions of the windows and the threshold of the door.

    The triangles are those :func:`build_bay_side` draws at detail 0 for the same ``door`` and ``tower``.
    """
    half = plan.bay / 2.0
    lower, upper, clerestory = _openings(plan, door=door)
    for o in (lower, upper):
        _reveal(frame, plan, outer_wall(plan), o, shifted(o.outline(14), half), plan.wall, door=door and o is lower)
    _reveal(frame, plan, clerestory_wall(plan), clerestory, shifted(clerestory.outline(14), half), plan.pier, mullions=not tower)


def _openings(plan: CathedralPlan, *, door: bool) -> tuple[Opening, Opening, Opening]:
    """The bay's openings: the aisle window or the cloister door, the gallery window above it and the clerestory window."""
    return (plan.cloister_door() if door else plan.aisle_window(), plan.gallery_window(), plan.clerestory_window())


def _along(plan: CathedralPlan, o: Opening) -> Opening:
    """``o`` measured from the bay's west edge, as its walls measure ``s``."""
    return Opening(o.name, o.centre + plan.bay / 2.0, o.width, o.sill, o.spring, o.rise, o.glass)


def _reveal(frame: Frame, plan: CathedralPlan, wall: WallFrame, o: Opening, hole: Outline, thickness: float, *, door: bool = False, mullions: bool = True) -> None:
    """The part of an opening seen from both sides of the wall: its lining, and the door's threshold or the glass with its mullions (left out beyond detail 0)."""
    lining(frame, MARBLE, wall, hole, 0.0, -thickness, skip_sill=door)
    if door:
        axes = np.stack([wall.right, wall.up, wall.normal])
        left, right = o.left + plan.bay / 2.0, o.right + plan.bay / 2.0
        frame.box(PLINTH, wall.at(left, 0.0, -thickness), axes, (right - left, 0.04, thickness + 0.2), faces='yYzZxX')
        return
    glazing.glaze(frame, wall, hole, o.glass, -thickness / 2.0)
    if mullions and frame.detail < 1:
        glazing.bars(frame, CARVED, wall, _along(plan, o), -thickness / 2.0, lights=2 if o.width > 1.8 else 1)


def _opening(frame: Frame, plan: CathedralPlan, wall: WallFrame, o: Opening, hole: Outline, thickness: float, *, door: bool = False, detail: int = 0) -> None:
    """The lining, the glass, the tracery and the hood of one opening of the outer face."""
    _reveal(frame, plan, wall, o, hole, thickness, door=door)
    if door:
        mouldings.around(frame, CARVED, wall, hole, mouldings.HOOD, grow=0.0)
        return
    if plan.look.lace:
        lace.window(frame, wall, o, plan.bay / 2.0 + o.centre, -thickness / 2.0 + 0.08, afar=True)
    if detail >= 1:
        return
    mouldings.around(frame, CARVED, wall, hole, mouldings.HOOD)
    mouldings.around(frame, CARVED, wall, hole, mouldings.ARCHIVOLT, grow=0.16)
    axes = np.stack([wall.right, wall.up, wall.normal])
    window = _along(plan, o)
    frame.box(CARVED, wall.at(window.left - 0.18, window.sill - 0.1, 0.0), axes, (o.width + 0.36, 0.1, 0.18), faces='xXyYZ')


def _courses(frame: Frame, plan: CathedralPlan, wall: WallFrame, high: WallFrame, *, tower: bool = False) -> None:
    """The plinth cap, the string course at the balcony floor, the cornice of the aisle and the cornice of the clerestory, with their carved bands."""
    bay = plan.bay
    mouldings.along_wall(frame, 'marble_plinth', wall, 0.0, bay, PLINTH_HEIGHT, mouldings.PLINTH_CAP, caps=False)
    mouldings.along_wall(frame, CARVED, wall, 0.0, bay, plan.balcony, mouldings.STRING, caps=False)
    if tower:
        return
    mouldings.along_wall(frame, CARVED, wall, 0.0, bay, plan.eaves, mouldings.CORNICE, caps=False)
    _leaf_band(frame, wall, plan.eaves - 0.55, 0.0, bay)
    mouldings.along_wall(frame, CARVED, high, 0.0, bay, plan.cornice, mouldings.CORNICE, caps=False)
    _leaf_band(frame, high, plan.cornice - 0.55, 0.0, bay)


def _leaf_band(frame: Frame, wall: WallFrame, t: float, s0: float, s1: float, *, depth: float = 0.125) -> None:
    """A band of carved leaves 0.2 m high under a cornice."""
    carved_quad(frame, wall.at(s0, t, depth), wall.at(s1, t, depth), wall.up, 0.2, material='relief_leaves', tile=1.0, normal=wall.normal)


def _roof(frame: Frame, plan: CathedralPlan) -> None:
    """The aisle's lean-to roof: slates from the eave up to the foot of the clerestory, a lead drip at the eave and the dark soffit seen from the cornice."""
    x_e, y_e = eave_edge(plan)
    x_c, y_c = plan.clerestory_x, plan.aisle_ridge
    z0, z1 = plan.bay / 2.0, -plan.bay / 2.0
    up = np.array([x_c - x_e, y_c - y_e, 0.0])
    up = up / np.linalg.norm(up)
    frame.quad(plan.look.roof, (x_e, y_e, z0), (x_e, y_e, z1), (x_c, y_c, z1), (x_c, y_c, z0), u_axis=(0.0, 0.0, -1.0), v_up=tuple(-up), cell=3.0)
    if frame.detail >= 2:
        return
    frame.box('lead', np.array([x_e - 0.04, y_e - 0.03, z1]), np.eye(3), (0.1, 0.06, plan.bay), faces='xXyYzZ')
    frame.box('lead', np.array([x_c - 0.02, y_c - 0.02, z1]), np.eye(3), (0.22, 0.12, plan.bay), faces='xXyYzZ')
