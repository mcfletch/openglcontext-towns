"""Road surfaces as triangles: ribbons along the ways, fans over the junctions, and kerb stones along the borders.

:func:`mesh_roads` lays what :func:`~openglcontext_towns.roadnet.build_surface` made, in plan, at the height of the ground each point stands
on. A way is cut into rows two metres apart, each a quad strip across the way with the crown in its middle; a junction is a fan of
triangles from its middle; a kerb is a stone along each border, a step above the road, with its outer face carried down to hide the
ground beside it, and none where the ground outside the border is paved by another way. Nothing is laid over water, and a way whose
corners have crossed (a stub shorter than the junctions at its ends take of it) is left to those junctions. The ground, the water and the materials are the caller's.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.roadnet import Kerb, Paving, RoadSurface, Way
from openglcontext_towns.vecmath import cross

__all__ = ['mesh_roads', 'LIFT', 'KERB_HEIGHT', 'KERB_WIDTH', 'ROW', 'CROWN', 'STEP_GRADE', 'RISE', 'TREAD']

#: How far a road's surface lies above the graded ground, metres.
LIFT = 0.012
#: How far a kerb stands above the road, how wide its top is, and how far its outer face is carried down, metres.
KERB_HEIGHT = 0.09
KERB_WIDTH = 0.3
KERB_SKIRT = 0.4
#: The distance between the rows of a way's surface, and between the stones of a kerb, metres.
ROW = 2.0
STONE = 1.5
#: How much higher the middle of a way is than its edges, by kind, metres.
CROWN = {'main': 0.10, 'street': 0.08, 'lane': 0.04}
#: How much farther past the bounds than the bounds themselves a row is still laid, so a tile's edge has no seam.
PAD = 12.0
#: The fall of a way, rise over run, past which a row of it is laid as steps, and the rise and the tread of each step, metres.
STEP_GRADE = 0.2
RISE = 0.19
#: How high a handrail stands over the treads beside it, metres.
RAIL = 0.95
UP3 = np.array([0.0, 1.0, 0.0])
#: The texture axes of every road surface, ways and junctions alike: the paving is mapped in world space, so its scale and direction
#: do not change from one piece to the next.
WORLD_U = np.array([1.0, 0.0, 0.0])
WORLD_V = np.array([0.0, 0.0, -1.0])
TREAD = 0.34
#: A junction lies this much above the ways that meet in it, so that where they overlap one of them is on top.
JUNCTION_LIFT = 0.004

Heights = Callable[[np.ndarray, np.ndarray], np.ndarray]
Wet = Callable[[np.ndarray, np.ndarray], np.ndarray]


def mesh_roads(mesh: MeshBuilder, surface: RoadSurface, *, height: Heights, wet: Wet, bounds: tuple[float, float, float, float],
               materials: Mapping[str, str], crown: Mapping[str, float] = CROWN, kerb_material: str = 'stone_dark',
               wall: Callable[[np.ndarray, np.ndarray, np.ndarray, float, float], None] | None = None) -> None:
    """Lay ``surface`` into ``mesh``: ``height`` is the ground's height, ``wet`` says where there is water, ``bounds`` the region
    (x0, z0, x1, z1) whose rows this call lays, and ``materials`` the material of each kind of way.

    ``wall``, where given, is told of each stretch of kerb with the point at each end, the direction away from the road and the road's
    height at each end, and may build a retaining wall there.
    """
    for way in surface.ways.values():
        if not way.inverted:
            _ribbon(mesh, way, height, wet, bounds, materials[way.kind], crown.get(way.kind, 0.07))
    for node, polygon in surface.junctions.items():
        _fan(mesh, polygon, height, wet, bounds, materials[surface.junction_kinds[node]])
    for kerb in surface.kerbs:
        _kerb(mesh, kerb, surface.paving, height, wet, bounds, kerb_material, wall)


def _inside(point: np.ndarray, bounds: tuple[float, float, float, float]) -> bool:
    return bounds[0] - PAD <= point[0] <= bounds[2] + PAD and bounds[1] - PAD <= point[1] <= bounds[3] + PAD


def _up(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The four corners of a quad, in the order that faces it up."""
    if float(cross(p1 - p0, p3 - p0)[1]) < 0.0:
        return p0, p3, p2, p1
    return p0, p1, p2, p3


def _rows(way: Way) -> tuple[np.ndarray, np.ndarray]:
    """The right and left edges of a way cut into rows no more than :data:`ROW` apart."""
    right, left = [way.right[0]], [way.left[0]]
    for k in range(len(way.left) - 1):
        count = max(1, math.ceil(max(float(np.linalg.norm(way.left[k + 1] - way.left[k])), float(np.linalg.norm(way.right[k + 1] - way.right[k]))) / ROW))
        for j in range(1, count + 1):
            t = j / count
            right.append(way.right[k] + (way.right[k + 1] - way.right[k]) * t)
            left.append(way.left[k] + (way.left[k + 1] - way.left[k]) * t)
    return np.array(right), np.array(left)


def _ribbon(mesh: MeshBuilder, way: Way, height: Heights, wet: Wet, bounds: tuple[float, float, float, float], material: str, crown: float) -> None:
    right, left = _rows(way)
    middle = (right + left) / 2.0
    dry = ~(wet(right[:, 0], right[:, 1]) | wet(left[:, 0], left[:, 1]) | wet(middle[:, 0], middle[:, 1]))
    levels = [height(p[:, 0], p[:, 1]) + LIFT for p in (right, middle, left)]
    columns = [np.column_stack([p[:, 0], lv, p[:, 1]]) for p, lv in zip((right, middle, left), levels)]
    # the crown dies away over the first and last row, so a way ends level with the junction fan it meets and no wedge of open air shows
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    columns[1][:, 1] += crown * np.clip(np.minimum(arc, arc[-1] - arc) / ROW, 0.0, 1.0)
    for r in range(len(right) - 1):
        if not (dry[r] and dry[r + 1]) or not _inside(middle[r], bounds):
            continue
        run = float(np.linalg.norm(middle[r + 1] - middle[r]))
        fall = float(levels[1][r + 1] - levels[1][r])
        if run > 1e-6 and abs(fall) / run > STEP_GRADE:
            _steps(mesh, columns[0][r], columns[0][r + 1], columns[2][r], columns[2][r + 1], levels[0][r], levels[2][r],
                   levels[0][r + 1], levels[2][r + 1], 'stone_step')
            continue
        for c in (0, 1):
            mesh.quad(material, *_up(columns[c][r], columns[c + 1][r], columns[c + 1][r + 1], columns[c][r + 1]), cell=40.0, u_axis=WORLD_U, v_up=WORLD_V)


def _steps(mesh: MeshBuilder, right_0: np.ndarray, right_1: np.ndarray, left_0: np.ndarray, left_1: np.ndarray, hr_0: float, hl_0: float,
           hr_1: float, hl_1: float, material: str) -> None:
    """A flight of steps across one row of a way: from the edge points ``right_0`` and ``left_0`` (levels ``hr_0`` and ``hl_0``) to
    ``right_1`` and ``left_1`` (levels ``hr_1`` and ``hl_1``), each tread flat across the way and each riser at most :data:`RISE` high."""
    mean_0, mean_1 = (hr_0 + hl_0) / 2.0, (hr_1 + hl_1) / 2.0
    fall = mean_1 - mean_0
    count = max(1, math.ceil(abs(fall) / RISE))
    along = np.array([(right_1[0] + left_1[0] - right_0[0] - left_0[0]) / 2.0, 0.0, (right_1[2] + left_1[2] - right_0[2] - left_0[2]) / 2.0])
    along /= max(float(np.linalg.norm(along)), 1e-9)
    rising = fall > 0.0
    for k in range(count):
        t0, t1 = k / count, (k + 1) / count
        level = mean_0 + fall * ((k + 1) / count if rising else k / count)
        before = mean_0 + fall * (k / count if rising else (k + 1) / count)

        def at(t: float, edge: str, y: float) -> np.ndarray:
            a, b = (right_0, right_1) if edge == 'right' else (left_0, left_1)
            p = a + (b - a) * t
            return np.array([p[0], y, p[2]])
        mesh.quad(material, *_up(at(t0, 'right', level), at(t1, 'right', level), at(t1, 'left', level), at(t0, 'left', level)), cell=40.0)
        t_riser = t0 if rising else t1
        top, bottom = (level, before) if rising else (before, level)
        mesh.quad(material, *_facing(at(t_riser, 'right', bottom), at(t_riser, 'left', bottom), at(t_riser, 'left', top), at(t_riser, 'right', top),
                                     -along if rising else along), cell=40.0)
    for edge, a, b, ha, hb in (('right', right_0, right_1, hr_0, hr_1), ('left', left_0, left_1, hl_0, hl_1)):
        inward = np.array([(left_0[0] + left_1[0] - right_0[0] - right_1[0]) / 2.0, 0.0, (left_0[2] + left_1[2] - right_0[2] - right_1[2]) / 2.0])
        inward = inward / max(float(np.linalg.norm(inward)), 1e-9) * (0.12 if edge == 'right' else -0.12)
        _rail(mesh, np.array([a[0], ha + RAIL, a[2]]) + inward, np.array([b[0], hb + RAIL, b[2]]) + inward)


def _rail(mesh: MeshBuilder, a: np.ndarray, b: np.ndarray, material: str = 'oak_dark') -> None:
    """A handrail from ``a`` to ``b``: a timber 6 cm square, and a post 8 cm square under each end down to the tread."""
    along = b - a
    length = float(np.linalg.norm(along))
    if length < 1e-6:
        return
    along = along / length
    side = cross(UP3, along)
    side = side / max(float(np.linalg.norm(side)), 1e-9)
    up = cross(side, along)
    axes = np.stack([along, up, side])
    mesh.box(material, a - side * 0.03 - up * 0.03, axes, (length, 0.06, 0.06))
    for end in (a, b):
        mesh.box(material, np.array([end[0] - 0.04, end[1] - RAIL, end[2] - 0.04]), np.eye(3), (0.08, RAIL, 0.08))


def _fan(mesh: MeshBuilder, polygon: np.ndarray, height: Heights, wet: Wet, bounds: tuple[float, float, float, float], material: str) -> None:
    centre = polygon.mean(axis=0)
    if not _inside(centre, bounds) or bool(np.any(wet(np.append(polygon[:, 0], centre[0]), np.append(polygon[:, 1], centre[1])))):
        return
    points = np.vstack([centre, polygon])
    lifted = np.column_stack([points[:, 0], height(points[:, 0], points[:, 1]) + LIFT + JUNCTION_LIFT, points[:, 1]])
    for a, b in zip(range(1, len(lifted)), list(range(2, len(lifted))) + [1]):
        corners = [lifted[0], lifted[a], lifted[b]]
        if float(cross(corners[1] - corners[0], corners[2] - corners[0])[1]) < 0.0:
            corners = [corners[0], corners[2], corners[1]]
        mesh.polygon(material, corners, u_axis=WORLD_U, v_up=WORLD_V)


def _kerb(mesh: MeshBuilder, kerb: Kerb, paving: Paving, height: Heights, wet: Wet, bounds: tuple[float, float, float, float], material: str,
          wall: Callable[[np.ndarray, np.ndarray, np.ndarray, float, float], None] | None) -> None:
    pts = kerb.points
    for a, b in zip(pts[:-1], pts[1:]):
        length = float(np.linalg.norm(b - a))
        if length < 1e-6 or not _inside((a + b) / 2.0, bounds):
            continue
        direction = (b - a) / length
        outward = np.array([-direction[1], direction[0]]) * kerb.side
        count = max(1, math.ceil(length / STONE))
        for j in range(count):
            p, q = a + (b - a) * j / count, a + (b - a) * (j + 1) / count
            back_p, back_q = p + outward * KERB_WIDTH, q + outward * KERB_WIDTH
            if any(paving.covers(p + (q - p) * t + outward * KERB_WIDTH / 2.0) for t in (0.25, 0.5, 0.75)):
                continue
            if bool(np.any(wet(np.array([p[0], q[0], back_p[0], back_q[0]]), np.array([p[1], q[1], back_p[1], back_q[1]])))):
                continue
            yp, yq = (float(height(np.array([s[0]]), np.array([s[1]]))[0]) + LIFT for s in (p, q))
            _stone(mesh, material, p, q, outward, yp, yq)
            if wall is not None:
                wall(p + outward * KERB_WIDTH, q + outward * KERB_WIDTH, outward, yp, yq)


def _stone(mesh: MeshBuilder, material: str, p: np.ndarray, q: np.ndarray, outward: np.ndarray, yp: float, yq: float) -> None:
    """One stretch of kerb from ``p`` to ``q``: its inner face, its top and its outer face."""
    top_p, top_q = yp + KERB_HEIGHT, yq + KERB_HEIGHT
    inner_p, inner_q = np.array([p[0], yp, p[1]]), np.array([q[0], yq, q[1]])
    lip_p, lip_q = np.array([p[0], top_p, p[1]]), np.array([q[0], top_q, q[1]])
    back_p, back_q = p + outward * KERB_WIDTH, q + outward * KERB_WIDTH
    rear_p, rear_q = np.array([back_p[0], top_p, back_p[1]]), np.array([back_q[0], top_q, back_q[1]])
    foot_p, foot_q = np.array([back_p[0], top_p - KERB_SKIRT, back_p[1]]), np.array([back_q[0], top_q - KERB_SKIRT, back_q[1]])
    toward = np.array([outward[0], 0.0, outward[1]])
    mesh.quad(material, *_up(lip_p, lip_q, rear_q, rear_p), cell=40.0)
    mesh.quad(material, *_facing(inner_p, inner_q, lip_q, lip_p, -toward), cell=40.0)
    mesh.quad(material, *_facing(rear_p, rear_q, foot_q, foot_p, toward), cell=40.0)


def _facing(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, toward: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The corners of a quad in the order whose front faces along ``toward``."""
    if float(np.dot(cross(b - a, d - a), toward)) < 0.0:
        return a, d, c, b
    return a, b, c, d
