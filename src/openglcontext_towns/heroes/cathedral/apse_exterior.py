"""The apse from outside: a half circle of eighteen facets wall, nine tall windows, buttress piers between them, a cornice and a conical roof.

The windows are angular: each opens over the same angles on the inner and the outer skin, so its lining runs along radial lines and the glass stands in
the middle of the wall. Where a window spans two facets its pieces on each are cut to the facet and the picture runs on across them.
:func:`build_aisle_ends` draws the walls that close the two aisles on each side of the apse's start. :func:`build_apse_openings` and
:func:`build_aisle_end_openings` draw the part of each that is seen from inside the church.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral import glazing, lace, mouldings
from openglcontext_towns.heroes.cathedral.apse_geometry import (
    angle_of_s,
    clip_outline,
    facet_angles,
    facet_frame,
    facet_holes,
    facet_length,
    polar_point,
    ray_to_chord,
    split_edge,
)
from openglcontext_towns.heroes.cathedral.buttress import leaf_spike
from openglcontext_towns.heroes.cathedral.exterior_bay import PLINTH_HEIGHT, eave_edge
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan, Opening
from openglcontext_towns.heroes.cathedral.vault import apse_dome_arch
from openglcontext_towns.heroes.cathedral.walls import Outline, lining, shifted_outline, skin, wall_frame
from openglcontext_towns.heroes.furnishings_base import face
from openglcontext_towns.heroes.tavern.exterior_trim import moulding
from openglcontext_towns.parts import WallFrame

__all__ = ['build_apse_exterior', 'build_aisle_ends', 'build_apse_openings', 'build_aisle_end_openings', 'APSE_ROOF_APEX', 'PIER_PROJECTION', 'window_edge_points']

MARBLE, PLINTH, CARVED = 'marble_white', 'marble_plinth', 'marble_carved'
EYE = np.eye(3)
#: How far the buttress piers between the windows stand out of the wall, and the height of the apex of the cone.
PIER_PROJECTION = 0.9
APSE_ROOF_APEX = 27.6
#: The room left between the apse's dome and the foot of the gable over it.
GABLE_CLEAR = 0.2


def _radial(theta: float) -> np.ndarray:
    return np.array([math.cos(theta), 0.0, -math.sin(theta)])


def window_edge_points(plan: CathedralPlan, index: int, radius: float, count: int = 14) -> list[tuple[float, float, np.ndarray]]:
    """The points of window ``index``'s outline on the faceted wall at ``radius``: ``(theta, t, point)`` with a point wherever the outline crosses a facet line."""
    outline = plan.apse_window(index).outline(count)
    edges = [a for a, _ in facet_angles(plan)][1:]
    out: list[tuple[float, float, np.ndarray]] = []
    for k, p in enumerate(outline):
        q = outline[(k + 1) % len(outline)]
        for theta, t in split_edge(p, q, edges)[:-1]:
            facet = next(f for f in facet_angles(plan) if f[0] - 1e-12 <= theta <= f[1] + 1e-12)
            reach = ray_to_chord(theta, facet, radius)[1]
            out.append((theta, t, polar_point(plan, reach, theta, t)))
    return out


def build_apse_exterior(f: Frame, plan: CathedralPlan) -> None:
    """The apse's outer wall, windows, piers, cornice and roof at the detail ``f.detail``."""
    r_out, r_in = plan.apse_outer, plan.apse_radius
    r_mid = (r_in + r_out) / 2.0
    length = facet_length(plan, r_out)
    top = plan.apse_drum
    fine = f.detail < 2
    for k in range(plan.apse_facets):
        wall = facet_frame(plan, k, r_out)
        holes = facet_holes(plan, k, r_out) if fine else []
        if fine:
            skin(f, PLINTH, wall, (0.0, length), (0.0, PLINTH_HEIGHT), [])
            skin(f, plan.look.wall, wall, (0.0, length), (PLINTH_HEIGHT, top), holes, cell=3.0)
        else:
            skin(f, plan.look.wall, wall, (0.0, length), (0.0, top), [], cell=6.0)
    if fine:
        build_apse_openings(f, plan)
        if f.detail == 0:
            for w in range(plan.apse_windows):
                _hood(f, plan, w, r_out)
        if plan.look.lace:
            lace.apse(f, plan, r_mid + 0.1, inward=False)
        _courses(f, plan)
    else:
        _flat_glass(f, plan, r_out)
    _piers(f, plan)
    _roof(f, plan)
    _east_gable(f, plan)


def _u_of(facet: tuple[float, float], radius: float, low: float, span: float) -> Callable[[float], float]:
    """The picture's ``u`` at a distance ``s`` along ``facet``'s chord, for a window that starts at the angle ``low`` and spans ``span`` radians."""
    def u(s: float) -> float:
        return (angle_of_s(s, facet, radius) - low) / span
    return u


def build_apse_openings(f: Frame, plan: CathedralPlan) -> None:
    """The apse's windows as both sides of the wall see them: the glass in the middle of the wall and the lining from the inner skin to the outer."""
    r_out, r_in = plan.apse_outer, plan.apse_radius
    r_mid = (r_in + r_out) / 2.0
    facets = facet_angles(plan)
    for w in range(plan.apse_windows):
        window = plan.apse_window(w)
        outline = window.outline(14)
        lo, hi = min(t for t, _ in outline), max(t for t, _ in outline)
        span = hi - lo
        centre_theta = window.centre
        for k, facet in enumerate(facets):
            piece = clip_outline(outline, facet[0], facet[1])
            if not piece:
                continue
            mid_frame = facet_frame(plan, k, r_mid)
            mapped = [(ray_to_chord(theta, facet, r_mid)[0], t) for theta, t in piece]
            glazing.glaze(f, mid_frame, mapped, window.glass, 0.0, u_of=_u_of(facet, r_mid, lo, span),
                          t_range=(window.sill, window.head))
        # the lining: radial faces from the inner skin to the outer one along every edge of the outline, the sill among them
        middle = (window.sill + window.head) / 2.0
        edges = [a for a, _ in facets][1:]
        for i, p in enumerate(outline):
            q = outline[(i + 1) % len(outline)]
            points = split_edge(p, q, edges)
            for (ta, ya), (tb, yb) in zip(points, points[1:], strict=False):
                facet = next(fa for fa in facets if fa[0] - 1e-9 <= (ta + tb) / 2.0 <= fa[1] + 1e-9)
                quad = [polar_point(plan, ray_to_chord(theta, facet, r)[1], theta, y) for r in (r_out, r_in) for theta, y in ((ta, ya), (tb, yb))]
                corners = [quad[0], quad[1], quad[3], quad[2]]
                centre = polar_point(plan, r_mid, centre_theta, middle)
                face(f, MARBLE, corners, centre - (corners[0] + corners[2]) / 2.0)


def _hood(f: Frame, plan: CathedralPlan, index: int, radius: float) -> None:
    """The hood mould round the head of a window: swept along its outline on the outer skin, up the jambs and over the arch."""
    pts = window_edge_points(plan, index, radius)
    path = pts[1:] + pts[:1]
    positions = [p + _radial(theta) * 0.01 for theta, _t, p in path]
    normals = [_radial(theta) for theta, _t, _p in path]
    aways = []
    for k in range(len(positions)):
        tangent = positions[min(k + 1, len(positions) - 1)] - positions[max(k - 1, 0)]
        tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-9)
        aways.append(np.cross(tangent, normals[k]))
    moulding(f, CARVED, positions, normals, aways, mouldings.HOOD)


def _flat_glass(f: Frame, plan: CathedralPlan, radius: float) -> None:
    for w in range(plan.apse_windows):
        window = plan.apse_window(w)
        lo, hi = window.left, window.right
        for k, facet in enumerate(facet_angles(plan)):
            piece = clip_outline(window.outline(6), facet[0], facet[1])
            if piece:
                mapped = [(ray_to_chord(theta, facet, radius)[0], t) for theta, t in piece]
                glazing.glaze(f, facet_frame(plan, k, radius), mapped, 'glass_leaded', 0.02, outside='glass_leaded',
                              u_of=_u_of(facet, radius, lo, hi - lo), t_range=(window.sill, window.head))


def _arc_points(plan: CathedralPlan, radius: float, y: float, grow: float = 0.0) -> list[np.ndarray]:
    return [polar_point(plan, radius + grow, a, y) for a, _ in facet_angles(plan)] + [polar_point(plan, radius + grow, math.pi, y)]


def _courses(f: Frame, plan: CathedralPlan) -> None:
    """The plinth cap and the cornice under the roof, run round the facets with their leaf band."""
    radius = plan.apse_outer
    angles = [a for a, _ in facet_angles(plan)] + [math.pi]
    # mitre each vertex: the vertices of the facets are at ``radius``, and the offset of a profile there is along the bisector
    scale = 1.0 / math.cos(math.pi / plan.apse_facets / 2.0)
    for y, profile in ((PLINTH_HEIGHT, mouldings.PLINTH_CAP), (plan.apse_drum, mouldings.CORNICE)):
        pts = [polar_point(plan, radius, a, y) for a in angles]
        normals = [_radial(a) * scale for a in angles]
        moulding(f, 'marble_plinth' if y < 1.0 else CARVED, pts, normals, [np.array([0.0, 1.0, 0.0])] * len(pts), profile)
    band = [polar_point(plan, radius + 0.125 * scale, a, plan.apse_drum - 0.55) for a in angles]
    for p0, p1 in zip(band, band[1:], strict=False):
        length = float(np.linalg.norm(p1 - p0))
        repeat = max(1.0, round(length / 0.2))
        f.quad('relief_leaves', tuple(p0), tuple(p1), tuple(p1 + np.array([0.0, 0.2, 0.0])), tuple(p0 + np.array([0.0, 0.2, 0.0])), uv=[(0.0, 1.0), (repeat, 1.0), (repeat, 0.0), (0.0, 0.0)])


def _piers(f: Frame, plan: CathedralPlan) -> None:
    """A buttress pier on every facet line, a step in height each, with a small pinnacle."""
    angles = [a for a, _ in facet_angles(plan)] + [math.pi]
    r = plan.apse_outer
    for index, a in enumerate(angles):
        if index % 2 == 1 and index not in (0, len(angles) - 1):
            continue
        radial = _radial(a)
        tangent = np.array([-math.sin(a), 0.0, -math.cos(a)])
        base = polar_point(plan, r, a, 0.0)
        axes = np.stack([tangent, np.array([0.0, 1.0, 0.0]), radial])
        for width, depth, y0, y1 in ((0.7, PIER_PROJECTION, 0.0, 9.5), (0.6, PIER_PROJECTION - 0.2, 9.5, plan.apse_drum + 0.2)):
            origin = base - tangent * width / 2.0 - radial * 0.1 + np.array([0.0, y0, 0.0])
            f.box(MARBLE, origin, axes, (width, y1 - y0, depth + 0.1), long_axis=1)
        if f.detail < 2:
            cap = base + radial * (PIER_PROJECTION - 0.45) + np.array([0.0, plan.apse_drum + 0.2, 0.0])
            if plan.look.lace:
                leaf_spike(f, cap, 3.0)
                continue
            f.box(CARVED, cap - tangent * 0.28 - radial * 0.28, axes, (0.56, 1.0, 0.56), long_axis=1)
            apex = cap + np.array([0.0, 2.1, 0.0])
            corners = [cap + tangent * sx * 0.32 + radial * sz * 0.32 + np.array([0.0, 1.0, 0.0]) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for k in range(4):
                a_, b_ = corners[k], corners[(k + 1) % 4]
                face(f, CARVED, [a_, b_, apex], (a_ + b_) / 2.0 - (cap + np.array([0.0, 1.0, 0.0])) + np.array([0.0, 0.5, 0.0]))


def _roof(f: Frame, plan: CathedralPlan) -> None:
    """The cone over the apse: slate facets from the eave at the cornice up to the apex over the centre, with a lead roll on each hip."""
    centre = np.array([plan.apse_centre[0], APSE_ROOF_APEX, plan.apse_centre[1]])
    r = plan.apse_outer + 0.55
    y = plan.apse_drum + 0.22
    angles = [a for a, _ in facet_angles(plan)] + [math.pi]
    ring = [polar_point(plan, r / math.cos(math.pi / plan.apse_facets / 2.0), a, y) for a in angles]
    for a, b in zip(ring, ring[1:], strict=False):
        outward = (a + b) / 2.0 - np.array([centre[0], y, centre[2]])
        face(f, plan.look.roof, [a, b, centre], outward + np.array([0.0, 4.0, 0.0]))
    # the roof's open back is closed by the east gable of the nave; its underside shows nothing
    if f.detail >= 2:
        return
    for a in ring:
        ridge = [a + (centre - a) * s for s in np.linspace(0.0, 0.99, 5)]
        moulding(f, 'lead', ridge, [np.cross(centre - a, np.array([0.0, 1.0, 0.0])) / max(float(np.linalg.norm(np.cross(centre - a, np.array([0.0, 1.0, 0.0])))), 1e-9)] * 5,
                 [np.array([0.0, 1.0, 0.0])] * 5, [(-0.06, 0.0), (0.06, 0.0), (0.06, 0.1), (-0.06, 0.1)], caps=False)
    for a in ring:
        f.box('lead', a - np.array([0.1, 0.05, 0.1]), EYE, (0.2, 0.12, 0.2))


def _east_gable(f: Frame, plan: CathedralPlan) -> None:
    """The nave's east gable above the apse roof, with its coping and a gilt star. Its foot arches over the apse's dome, hidden under the apse roof."""
    z = plan.arcade_end
    x = plan.clerestory_x + 0.5
    y0, y1 = plan.apse_drum + 0.2, plan.cornice + 0.12
    ridge = plan.ridge
    dome = apse_dome_arch(plan)

    def foot(s: float) -> float:
        return max(y0, dome.height(max(abs(s) - GABLE_CLEAR, 0.0)) + GABLE_CLEAR) if abs(s) < plan.nave_half else y0

    def head(s: float) -> float:
        return float(ridge - (ridge - y1) * abs(s) / x)

    # closer together toward the dome's springing, where its profile is steepest
    over = plan.nave_half * np.sin(np.linspace(-math.pi / 2.0, math.pi / 2.0, 33))
    cuts = [-x, *(float(s) for s in over), x]
    for left, right in zip(cuts, cuts[1:], strict=False):
        strip = [np.array([left, foot(left), z]), np.array([right, foot(right), z]), np.array([right, head(right), z]), np.array([left, head(left), z])]
        face(f, MARBLE, strip, np.array([0.0, 0.0, -1.0]), u_axis=(-1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
    pts = [np.array([-x, y0, z]), np.array([x, y0, z]), np.array([x, y1, z]), np.array([0.0, ridge, z]), np.array([-x, y1, z])]
    if f.detail >= 2:
        return
    for a, b in ((pts[2], pts[3]), (pts[3], pts[4])):
        moulding(f, CARVED, [a + np.array([0.0, 0.0, -0.01]), b + np.array([0.0, 0.0, -0.01])], [np.array([0.0, 0.0, -1.0])] * 2, [np.array([0.0, 1.0, 0.0])] * 2, mouldings.COPING)
    f.box('gilt', np.array([-0.07, ridge, z - 0.14]), EYE, (0.14, 0.5, 0.14))


def _end_wall(plan: CathedralPlan) -> tuple[WallFrame, float, list[tuple[Opening, Outline]]]:
    """The outer face of the south aisle's east wall, its width, and its two windows with the holes they cut."""
    x0, x1 = plan.apse_outer - 0.1, plan.outer_x
    width = x1 - x0
    wall = wall_frame((x1, 0.0, plan.aisle_end - plan.wall), (-1.0, 0.0, 0.0))
    return wall, width, [(o, shifted_outline(o.outline(14), width / 2.0)) for o in (plan.aisle_window(), plan.gallery_window())]


def build_aisle_end_openings(f: Frame, plan: CathedralPlan) -> None:
    """The south aisle end's windows as both sides of the wall see them: their linings and glass."""
    wall, _width, windows = _end_wall(plan)
    for o, hole in windows:
        lining(f, MARBLE, wall, hole, 0.0, -plan.wall)
        glazing.glaze(f, wall, hole, o.glass, -plan.wall / 2.0)


def build_aisle_ends(f: Frame, plan: CathedralPlan) -> None:
    """The wall that closes the south aisle's east end, with its two windows, its roof extension and its corner buttress; the north end is the mirror."""
    z_out = plan.aisle_end - plan.wall
    x1 = plan.outer_x
    wall, width, windows = _end_wall(plan)
    skin(f, PLINTH, wall, (0.0, width), (0.0, PLINTH_HEIGHT), [])
    skin(f, plan.look.wall, wall, (0.0, width), (PLINTH_HEIGHT, plan.eaves), [hole for _, hole in windows], cell=3.0)
    build_aisle_end_openings(f, plan)
    for o, hole in windows:
        if plan.look.lace:
            lace.window(f, wall, o, width / 2.0 + o.centre, -plan.wall / 2.0 + 0.08, afar=True)
        if f.detail == 0:
            mouldings.around(f, CARVED, wall, hole, mouldings.HOOD)
    x_e, y_e = eave_edge(plan)
    x_c, y_c = plan.clerestory_x, plan.aisle_ridge
    z_end = plan.arcade_end
    f.quad(plan.look.roof, (x_e, y_e, z_end), (x_e, y_e, z_out - 0.3), (x_c, y_c, z_out - 0.3), (x_c, y_c, z_end), u_axis=(0.0, 0.0, -1.0), v_up=(-0.8, 0.5, 0.0))
    # the triangle of wall above the eaves where the roof's slope ends against the wall
    top = np.array([x_c, y_c, z_out]), np.array([x1, plan.eaves, z_out]), np.array([x_c, plan.eaves, z_out])
    face(f, MARBLE, list(top), np.array([0.0, 0.0, -1.0]), u_axis=(-1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
    if f.detail < 2:
        mouldings.along_wall(f, CARVED, wall, 0.0, width, plan.eaves, mouldings.CORNICE, caps=False)
        mouldings.along_wall(f, 'marble_plinth', wall, 0.0, width, PLINTH_HEIGHT, mouldings.PLINTH_CAP, caps=False)
