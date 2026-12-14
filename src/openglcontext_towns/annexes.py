"""A lean-to annex against a house's back wall: one storey under a single-slope roof that meets the wall below the eaves."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.parts import Opening, WallFrame, beam, door, wall_panel, window
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['annex_span_x', 'lean_to_annex']

#: How far the annex roof's lower edge hangs past its outer wall, and its side edges past the side walls, metres.
EAVE = 0.3
SIDE = 0.2
#: The annex roof's rise against its run, and the least gap left between the roof's high edge and the main eaves, metres.
RISE = 0.55
BELOW_EAVES = 0.6


def annex_span_x(spec: HouseSpec) -> tuple[float, float]:
    """The stretch of the back wall, along x, the annex stands against: the whole wall, the left or the right part of it, by ``annex_side``."""
    wide = spec.width * spec.annex_span
    if spec.annex_side < 0:
        return 0.0, wide
    if spec.annex_side > 0:
        return spec.width - wide, spec.width
    return (spec.width - wide) / 2.0, (spec.width + wide) / 2.0


def _heights(spec: HouseSpec) -> tuple[float, float]:
    """The annex's wall height at its outer wall and at the main wall."""
    top = float(sum(spec.storeys))
    outer = min(2.5, spec.storeys[0] - 0.2)
    return outer, min(outer + spec.annex_depth * RISE, top - BELOW_EAVES)


def _facing(frame: Frame, material: str, points: list[tuple[float, float, float]], outward: tuple[float, float, float]) -> None:
    """A polygon wound so that its front is toward ``outward``."""
    p = np.asarray(points, dtype='f8')
    if float(np.dot(cross(p[1] - p[0], p[2] - p[0]), outward)) < 0.0:
        points = points[::-1]
    frame.polygon(material, points)


def lean_to_annex(frame: Frame, spec: HouseSpec, stream: Stream, *, massing: bool = False) -> None:
    """The annex, built in the house's frame (origin at the front-left foot, the back wall at ``z = -depth``).

    The outer and side walls are plaster over a stone foot, or stone where the house's ground floor is; the outer wall has a window,
    and a door where the annex is wide enough. Far away (``massing``) it is walls and a roof only.
    """
    x0, x1 = annex_span_x(spec)
    zi, zo = -spec.depth, -spec.depth - spec.annex_depth
    low, high = _heights(spec)
    stone = spec.facade == 'stone' or spec.stone_storeys > 0 or spec.ground == 'stone'
    wall = spec.stone if stone else spec.plaster
    # the walls: the outer one, and the two sides with a wedge above them where the roof slopes up to the house
    outer = WallFrame((x1, 0.0, zo), (-1.0, 0.0, 0.0))
    sides = ((WallFrame((x1, 0.0, zi), (0.0, 0.0, -1.0)), x1), (WallFrame((x0, 0.0, zo), (0.0, 0.0, 1.0)), x0))
    if massing:
        frame.quad(wall, (x1, 0.0, zo), (x0, 0.0, zo), (x0, low, zo), (x1, low, zo), cell=30.0)
        for _wall, x in sides:
            _facing(frame, wall, [(x, 0.0, zi), (x, 0.0, zo), (x, low, zo), (x, high, zi)], (1.0 if x == x1 else -1.0, 0.0, 0.0))
    else:
        width = x1 - x0
        openings = [Opening(width / 2.0 - 0.4, 0.95, width / 2.0 + 0.4, min(low - 0.4, 1.95))]
        if width >= 3.0:
            door_x = 0.35 if stream.child('door').chance(0.5) else width - 1.35
            openings = [o for o in openings if not o.overlaps(door_x, 0.0, door_x + 1.0, 9.0, 0.3)]
            openings.append(Opening(door_x, 0.0, door_x + 1.0, 2.0, 'door'))
        wall_panel(frame, wall, outer, width, low, openings, reveal=0.2)
        for o in openings:
            if o.kind == 'door':
                door(frame, outer, o, door_mat='door_oak', iron='iron', frame_mat=spec.timber, stone='stone_step', canopy=None)
            else:
                window(frame, outer, o, stream.child('win'), frame_mat=spec.timber, glass='glass', shutter_mat=spec.shutters,
                       shutters='open' if spec.shutters else 'none')
        for side, x in sides:
            wall_panel(frame, wall, side, spec.annex_depth, low, [], reveal=0.2)
            _facing(frame, wall, [(x, low, zo), (x, low, zi), (x, high, zi)], (1.0 if x == x1 else -1.0, 0.0, 0.0))
        for post_x in (x0, x1):
            for z in (zo, zi):
                beam(frame, spec.timber, np.array([post_x, 0.0, z]), np.array([post_x, low if z == zo else high, z]), 0.16, 0.16,
                     np.array([0.0, 0.0, 1.0]))
    # the roof: a single slope from the outer wall's top up to the main wall, over the walls a little
    slope = (high - low) / spec.annex_depth
    yo, yi = low - EAVE * slope, high + 0.1
    pts = [(x0 - SIDE, yo, zo - EAVE), (x1 + SIDE, yo, zo - EAVE), (x1 + SIDE, yi, zi), (x0 - SIDE, yi, zi)]
    frame.quad(spec.roof, *pts, cell=0.5 if not massing else 30.0)
    if not massing:
        frame.quad(spec.roof_edge, (x0 - SIDE, yo - 0.12, zo - EAVE), (x1 + SIDE, yo - 0.12, zo - EAVE), (x1 + SIDE, yo, zo - EAVE),
                   (x0 - SIDE, yo, zo - EAVE), cell=0.5)
