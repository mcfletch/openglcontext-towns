"""One bay of the church's south side seen from inside: the arcade wall from the nave and from the aisle, the balcony and its balustrade, the aisle's outer wall and its ceilings.

Drawn for the +x side in the bay's own frame (the origin on the centre line of the church at ground level, ``z = 0`` the middle of the bay); the -x
side is the same model turned half a circle. The openings are the plan's: each is cut in every skin of the wall at the same place, so a window is the
same inside and out. In the first bays, where the balcony's stair climbs the aisle, the upper arcade is a blind arch and the aisle has a flat ceiling.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.cathedral import lace, mouldings, tracery
from opengl_towns.heroes.cathedral.exterior_bay import shifted
from opengl_towns.heroes.cathedral.glazing import hole_quads
from opengl_towns.heroes.cathedral.plan import CathedralPlan, Opening
from opengl_towns.heroes.cathedral.walls import (
    Outline,
    lining,
    mirrored,
    region_quads,
    skin,
    skin_region,
    wall_frame,
)
from opengl_towns.heroes.furnishings_base import face
from opengl_towns.parts import WallFrame

__all__ = ['build_bay_in', 'nave_face', 'aisle_face', 'outer_face', 'blind_lancets', 'balustrade_circles', 'roof_underside', 'BALUSTRADE_PANEL']

MARBLE, CARVED, FLOOR = 'marble_white', 'marble_carved', 'marble_floor'
EYE = np.eye(3)
#: The depth into the wall of the blind panels and the thickness of the balustrade.
BLIND_DEPTH = 0.12
BALUSTRADE_PANEL = 0.16


#: The height over the balcony's floor below which nothing hangs across an open arch of the gallery.
BALCONY_VIEW = 1.75


def nave_face(plan: CathedralPlan) -> WallFrame:
    """The face of the arcade wall toward the nave, normal -x; ``s`` runs from the bay's north edge (z = -bay / 2) toward +z."""
    return wall_frame((plan.nave_half, 0.0, -plan.bay / 2.0), (0.0, 0.0, 1.0))


def aisle_face(plan: CathedralPlan) -> WallFrame:
    """The face of the arcade wall toward the aisle and balcony, normal +x; ``s`` runs toward -z."""
    return wall_frame((plan.arcade_x, 0.0, plan.bay / 2.0), (0.0, 0.0, -1.0))


def outer_face(plan: CathedralPlan) -> WallFrame:
    """The inside of the aisle's outer wall, normal -x; ``s`` runs toward +z."""
    return wall_frame((plan.aisle_x, 0.0, -plan.bay / 2.0), (0.0, 0.0, 1.0))


def roof_underside(plan: CathedralPlan) -> tuple[float, float]:
    """The heights of the ceiling over the balcony at the outer wall and at the arcade wall: it rises with the roof."""
    low = plan.eaves + 0.63
    return (low, plan.aisle_ridge)


def blind_lancets(plan: CathedralPlan) -> list[Opening]:
    """The three blind lancets in the band of wall between the upper arcade and the clerestory window, centres in bay coordinates."""
    return [Opening('blind', c, 0.9, 11.0, 13.6, 1.6) for c in (-1.5, 0.0, 1.5)]


def balustrade_circles(plan: CathedralPlan) -> list[tuple[float, float, float]]:
    """The round openings of a balustrade panel as ``(s, t, radius)`` in bay coordinates: a quatrefoil's worth, three to a bay."""
    mid = plan.balcony + plan.balustrade / 2.0 - 0.02
    return [(c, mid, 0.3) for c in (-1.2, 0.0, 1.2)]


def _circle(s: float, t: float, r: float, count: int = 16) -> list[tuple[float, float]]:
    return [(s + r * math.cos(2.0 * math.pi * k / count), t + r * math.sin(2.0 * math.pi * k / count)) for k in range(count)]


def _region(plan: CathedralPlan) -> list[tuple[float, float]]:
    """The wall of one bay from the floor up to the wall rib of the vault: a rectangle with the rib's arch for its top."""
    half = plan.bay / 2.0
    rib = plan.vault.wall
    return [(0.0, 0.0), (plan.bay, 0.0), *[(half + s, t) for s, t in reversed(rib.points(14))]]


def build_bay_in(f: Frame, plan: CathedralPlan, *, stair: bool = False, door: bool = False) -> None:
    """The bay's inner skins at the detail ``f.detail`` (the first level draws the mouldings and the balustrade's pierced panels)."""
    half = plan.bay / 2.0
    fine = f.detail < 1
    nave, aisle, outer = nave_face(plan), aisle_face(plan), outer_face(plan)
    lower = shifted(plan.lower_arch.points(14), half)
    lower_hole = [(half - plan.lower_arch.span / 2.0, 0.0), (half + plan.lower_arch.span / 2.0, 0.0), *reversed(lower)]
    upper = Opening('upper', 0.0, plan.upper_arch.span, plan.balcony, plan.upper_arch.spring, plan.upper_arch.rise)
    upper_hole = shifted(upper.outline(14), half)
    clerestory = shifted(plan.clerestory_window().outline(14), half)
    blind = [shifted(o.outline(10), half) for o in blind_lancets(plan)]
    openings = [lower_hole] if stair else [lower_hole, upper_hole]
    skin_region(f, plan.look.wall, nave, _region(plan), [*openings, clerestory, *blind], cell=3.0)
    top_aisle = plan.aisle_ridge
    skin(f, plan.look.wall, aisle, (0.0, plan.bay), (0.0, top_aisle), openings, cell=3.0)
    for hole in openings:
        # the soffits are plain: a carved pattern would break at every step of the curve
        lining(f, MARBLE, nave, hole, 0.0, -plan.pier, skip_sill=True)
    if stair:
        _blind_arch(f, plan, nave, upper_hole)
    if plan.look.lace:
        _bay_lace(f, plan, nave, stair)
    if f.detail < 2:
        for hole in blind:
            lining(f, MARBLE, nave, hole, 0.0, -BLIND_DEPTH)
            _back(f, MARBLE, nave, hole, -BLIND_DEPTH)
        mouldings.along_wall(f, CARVED, nave, 0.0, plan.bay, 10.45, mouldings.STRING, caps=False)
        mouldings.along_wall(f, CARVED, nave, 0.0, plan.bay, plan.upper_arch.crown + 0.4, mouldings.STRING, caps=False)
        for hole in openings:
            if fine:
                mouldings.around(f, CARVED, nave, hole, mouldings.HOOD)
    _outer_wall(f, plan, outer, door)
    _ceilings(f, plan, stair)
    if not stair:
        _balcony(f, plan, nave, fine)


def _bay_lace(f: Frame, plan: CathedralPlan, nave: WallFrame, stair: bool) -> None:
    """The screens in the heads of the two arcades, and tracery across the clerestory window and the blind lancets."""
    half = plan.bay / 2.0
    lace.screen(f, nave, plan.lower_arch, half + plan.lower_arch.centre, -plan.pier / 2.0)
    if stair:
        # the first bays' upper arch is closed, and its screen lies against the panel that fills it
        lace.screen(f, nave, plan.upper_arch, half + plan.upper_arch.centre, -BLIND_DEPTH + 0.06)
    else:
        # an open arch's screen starts high enough that someone standing on the balcony looks under it
        lace.screen(f, nave, plan.upper_arch, half + plan.upper_arch.centre, -plan.pier / 2.0, bottom=plan.balcony + BALCONY_VIEW + tracery.PENDANT)
    window = plan.clerestory_window()
    lace.window(f, nave, window, half + window.centre, -plan.pier / 2.0 + 0.12)
    for lancet in blind_lancets(plan):
        lace.window(f, nave, lancet, half + lancet.centre, -BLIND_DEPTH + 0.05)


def _back(f: Frame, material: str, wall: WallFrame, outline: Outline, depth: float) -> None:
    """A back for a recessed panel: the outline's strips at ``depth``."""
    for (a, b, c, d) in hole_quads(outline):
        f.quad(material, wall.at(*a, depth), wall.at(*b, depth), wall.at(*c, depth), wall.at(*d, depth), u_axis=wall.right, v_up=wall.up)


def _blind_arch(f: Frame, plan: CathedralPlan, wall: WallFrame, hole: Outline) -> None:
    """In the first bays the upper arcade is closed: the arch is a sunk panel, with a moulding round it, that shows where it would open."""
    for (a, b, c, d) in region_quads(hole, []):
        f.quad(MARBLE, wall.at(*a, -BLIND_DEPTH), wall.at(*b, -BLIND_DEPTH), wall.at(*c, -BLIND_DEPTH), wall.at(*d, -BLIND_DEPTH), u_axis=wall.right, v_up=wall.up)
    lining(f, MARBLE, wall, hole, 0.0, -BLIND_DEPTH)
    if f.detail < 1:
        mouldings.around(f, CARVED, wall, hole, mouldings.ARCHIVOLT, closed=True)


def _outer_wall(f: Frame, plan: CathedralPlan, outer: WallFrame, door: bool) -> None:
    half = plan.bay / 2.0
    low, _high = roof_underside(plan)
    lower = plan.cloister_door() if door else plan.aisle_window()
    holes = [shifted(lower.outline(14), half), shifted(plan.gallery_window().outline(14), half)]
    skin(f, plan.look.wall, outer, (0.0, plan.bay), (0.0, low), holes, cell=3.0)
    if plan.look.lace:
        for o in (None if door else lower, plan.gallery_window()):
            if o is not None:
                lace.window(f, outer, o, half + o.centre, -plan.wall / 2.0 + 0.1)
    if f.detail < 2:
        mouldings.along_wall(f, CARVED, outer, 0.0, plan.bay, plan.balcony, mouldings.STRING, caps=False)
        if f.detail < 1:
            for hole in holes:
                mouldings.around(f, CARVED, outer, hole, mouldings.HOOD, grow=0.0)


def _ceilings(f: Frame, plan: CathedralPlan, stair: bool) -> None:
    """The aisle's ceiling and the ceiling over the balcony: the soffit of the balcony floor, or the flat ceiling over the stair, and the roof's underside."""
    half = plan.bay / 2.0
    x0, x1 = plan.arcade_x, plan.aisle_x
    low, high = roof_underside(plan)
    if stair:
        y = plan.stair_ceiling
        f.quad('vault_plaster', (x0, y, -half), (x1, y, -half), (x1, y, half), (x0, y, half), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, 1.0))
        f.quad(MARBLE, (x1, y, half), (x1, low, half), (x1, low, -half), (x1, y, -half))
        # the roof's space over the flat ceiling is walled off from the balcony to the east of it
        over = [np.array([x0, y, -half]), np.array([x1, y, -half]), np.array([x1, low, -half]), np.array([x0, high, -half])]
        face(f, plan.look.wall, over, np.array([0.0, 0.0, -1.0]), u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 1.0, 0.0]))
        for k in (-1, 1):
            f.box(CARVED, np.array([x0, y - 0.28, k * half - 0.18]), EYE, (x1 - x0, 0.28, 0.36), long_axis=0)
        return
    soffit = plan.balcony - 0.3
    f.quad(MARBLE, (x0, soffit, -half), (x1, soffit, -half), (x1, soffit, half), (x0, soffit, half), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, 1.0))
    f.quad('vault_plaster', (x1, low, half), (x0, high, half), (x0, high, -half), (x1, low, -half), u_axis=(0.0, 0.0, -1.0), v_up=(-1.0, 0.0, 0.0))
    if f.detail < 2:
        for k in (-1, 1):
            f.box(CARVED, np.array([x0, soffit - 0.28, k * half - 0.18]), EYE, (x1 - x0, 0.28, 0.36), long_axis=0)


def _balcony(f: Frame, plan: CathedralPlan, nave: WallFrame, fine: bool) -> None:
    """The balcony floor and the pierced balustrade across the upper arch."""
    half = plan.bay / 2.0
    x0, x1 = plan.nave_half, plan.aisle_x
    y = plan.balcony
    f.quad(FLOOR, (x0, y, half), (x1, y, half), (x1, y, -half), (x0, y, -half), u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
    top, bottom = y + plan.balustrade, y
    span = plan.upper_arch.span
    depth = -0.1
    if plan.look.lace:
        parapet = tracery.parapet_lace(half - span / 2.0, half + span / 2.0, bottom + 0.1, top - 0.08)
        tracery.dress(f, nave, parapet, depth - BALUSTRADE_PANEL / 2.0, thickness=BALUSTRADE_PANEL * 0.6)
    else:
        circles = [_circle(half + c, t, r) for c, t, r in balustrade_circles(plan)] if f.detail < 2 else []
        region = [(half - span / 2.0, bottom), (half + span / 2.0, bottom), (half + span / 2.0, top - 0.1), (half - span / 2.0, top - 0.1)]
        skin_region(f, plan.look.wall, nave, region, circles, depth=depth)
        for hole in circles:
            lining(f, MARBLE, nave, hole, depth, depth - BALUSTRADE_PANEL)
        # the face of the panel toward the balcony: the same panel seen from behind
        behind = wall_frame((plan.nave_half + 0.1 + BALUSTRADE_PANEL, 0.0, half), (0.0, 0.0, -1.0))
        skin_region(f, plan.look.wall, behind, mirrored(region, plan.bay), [mirrored(c, plan.bay) for c in circles])
    axes = np.stack([nave.right, nave.up, nave.normal])
    size = plan.look.balcony_rail
    f.box(CARVED, nave.at(half - span / 2.0 - 0.05, top - 0.1 * size, 0.12 * size), axes, (span + 0.1, 0.1 * size, 0.34 * size), long_axis=0)
    f.box(CARVED, nave.at(half - span / 2.0 - 0.05, bottom, 0.1 * size), axes, (span + 0.1, 0.12 * size, 0.3 * size), long_axis=0)
    if fine:
        for c in (-span / 2.0 + 0.05, span / 2.0 - 0.05):
            f.box(CARVED, nave.at(half + c - 0.1 * size, bottom, 0.1 * size), axes, (0.2 * size, plan.balustrade, 0.3 * size), long_axis=1)
