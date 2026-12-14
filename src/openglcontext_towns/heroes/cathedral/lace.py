"""Where the elvish church has its lace: the tracery across a window or a round window, the screen hanging in the head of an arch, and the tracery bent round the apse.

Close to, the lace is bars of stone (:mod:`~openglcontext_towns.heroes.cathedral.tracery`). At the furthest level of detail a window's is a cut-out picture
(``lace_net``) on quads over its outline.
"""
from __future__ import annotations

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import tracery
from openglcontext_towns.heroes.cathedral.apse_geometry import (
    facet_angles,
    facet_frame,
    facet_length,
    ray_to_chord,
)
from openglcontext_towns.heroes.cathedral.arches import Arch
from openglcontext_towns.heroes.cathedral.glazing import hole_quads
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan, Opening
from openglcontext_towns.heroes.cathedral.walls import Outline
from openglcontext_towns.parts import WallFrame

__all__ = ['overlay', 'window', 'screen', 'wheel', 'apse', 'apse_strokes', 'NET']

NET = 'lace_net'


def overlay(frame: Frame, wall: WallFrame, outline: Outline, depth: float, *, material: str = NET) -> None:
    """Fill ``outline`` on ``wall`` with a net of lace ``depth`` metres along the wall's normal: one double-sided sheet, the net's picture laid by position."""
    for (a, b, c, d) in hole_quads(outline):
        frame.quad(material, wall.at(*a, depth), wall.at(*b, depth), wall.at(*c, depth), wall.at(*d, depth), u_axis=wall.right, v_up=wall.up)


def window(frame: Frame, wall: WallFrame, opening: Opening, at: float, depth: float, *, afar: bool = False) -> None:
    """The tracery of ``opening``, its middle at ``at`` along ``wall`` and its bars ``depth`` along the wall's normal, before the glass.
    ``afar`` is for the outside of a window (see :func:`~openglcontext_towns.heroes.cathedral.tracery.dress`)."""
    move = at - opening.centre
    if frame.detail < 2:
        tracery.dress(frame, wall, tracery.shifted(tracery.window_lace(opening.arch, opening.sill), move), depth, back=False, afar=afar)
    else:
        overlay(frame, wall, [(s + move, t) for s, t in opening.outline(10)], depth)


def screen(frame: Frame, wall: WallFrame, arch: Arch, at: float, depth: float, *, bottom: float | None = None) -> None:
    """A screen of lace hanging in the head of ``arch``, from the height ``bottom`` (its springing by default) up, its middle at ``at`` along
    ``wall``; it is seen from both sides."""
    lacing = tracery.head_lace(arch, arch.spring if bottom is None else bottom)
    tracery.dress(frame, wall, tracery.shifted(lacing, at - arch.centre), depth, thickness=0.09)


def wheel(frame: Frame, wall: WallFrame, centre: tuple[float, float], radius: float, depth: float) -> None:
    """The tracery of a round window."""
    if frame.detail < 2:
        tracery.dress(frame, wall, tracery.wheel_lace(centre, radius), depth)
    else:
        from openglcontext_towns.heroes.cathedral.glazing import oculus

        oculus(frame, tracery.BAR, wall, centre, radius * 0.72, depth, sides=24, bar=0.09)


def apse_strokes(plan: CathedralPlan, index: int, radius: float) -> list[tracery.Stroke]:
    """The tracery of the apse window ``index`` on the wall of radius ``radius``, as strokes whose ``s`` is the angle round the apse."""
    opening = plan.apse_window(index)
    wide = Opening(opening.name, 0.0, opening.width * radius, opening.sill, opening.spring, opening.rise, sharp=opening.sharp)
    return [tracery.Stroke(s.points * [1.0 / radius, 1.0] + [opening.centre, 0.0], s.width, s.rank) for s in tracery.window_lace(wide.arch, wide.sill)]


def apse(frame: Frame, plan: CathedralPlan, radius: float, *, inward: bool) -> None:
    """Tracery across every apse window at ``radius``, each bar bent round the facets, seen from inside with ``inward`` and otherwise from the ground outside."""
    if frame.detail >= 2:
        return
    strokes = [s for index in range(plan.apse_windows) for s in apse_strokes(plan, index, radius)]
    length = facet_length(plan, radius)
    for k, facet in enumerate(facet_angles(plan)):
        flat = []
        for stroke in tracery.between(strokes, facet[0], facet[1]):
            points = stroke.points.copy()
            points[:, 0] = [ray_to_chord(theta, facet, radius)[0] for theta in stroke.points[:, 0]]
            if inward:
                points[:, 0] = length - points[:, 0]
            flat.append(tracery.Stroke(points, stroke.width, stroke.rank))
        tracery.dress(frame, facet_frame(plan, k, radius, inward=inward), flat, 0.0, back=False, afar=not inward)
