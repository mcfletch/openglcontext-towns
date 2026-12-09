"""The south-west tower: a lower stage that is the end of the aisle, a stage of slit lancets, an inset belfry with louvred openings and an octagonal spire.

Only the south tower is built. The north tower is its mirror (:func:`~opengl_towns.heroes.cathedral.modelops.mirror_model`). In the church's frame the
tower stands on ``x`` from the nave's inner pier face to the aisle's outer face and on ``z`` from the west face to the pier line of the second bay. Its lower
stage's flank beyond the west wall is the aisle wall of the first bay, which :func:`~opengl_towns.heroes.cathedral.exterior_bay.build_bay_side` draws.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.cathedral import glazing, mouldings
from opengl_towns.heroes.cathedral.exterior_bay import PLINTH_HEIGHT
from opengl_towns.heroes.cathedral.plan import CathedralPlan, Opening
from opengl_towns.heroes.cathedral.walls import lining, skin, wall_frame
from opengl_towns.heroes.furnishings_base import face, revolve
from opengl_towns.parts import WallFrame

__all__ = ['build_tower', 'tower_faces', 'BELFRY_INSET', 'SPIRE_BASE']

MARBLE, PLINTH, CARVED = 'marble_white', 'marble_plinth', 'marble_carved'
EYE = np.eye(3)
#: How far the belfry is set in from the stage below it, on every side.
BELFRY_INSET = 0.35
#: The height where the spire begins, over the belfry's cornice.
SPIRE_BASE = 35.3
STAGE = 27.0


def tower_faces(plan: CathedralPlan) -> dict[str, WallFrame]:
    """The four faces of the south tower, each looking out: west (``W``), outer (``O``), south (``S``) and the one toward the nave (``I``)."""
    t = plan.towers[1]
    depth = -t.z1
    return {
        'W': wall_frame((t.x0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        'O': wall_frame((t.x1, 0.0, 0.0), (0.0, 0.0, -1.0)),
        'S': wall_frame((t.x1, 0.0, -depth), (-1.0, 0.0, 0.0)),
        'I': wall_frame((t.x0, 0.0, -depth), (0.0, 0.0, 1.0)),
    }


def _slit(centre: float) -> Opening:
    return Opening('tower-slit', centre, 0.9, 17.5, 22.0, 2.4, glass='glass_boughs')


def build_tower(f: Frame, plan: CathedralPlan) -> None:
    """The south tower at the detail ``f.detail``."""
    t = plan.towers[1]
    width = t.x1 - t.x0
    depth = -t.z1
    faces = tower_faces(plan)
    eaves = plan.eaves
    window = plan.tower_window
    fine = f.detail < 2
    # the lower stage: the west face up to the eaves with its lancet, and the first two metres of the aisle's outer face
    west_holes = [[(s + 0.0, tt) for s, tt in window.outline(14)]]
    if fine:
        skin(f, PLINTH, faces['W'], (0.0, width), (0.0, PLINTH_HEIGHT), [])
        skin(f, MARBLE, faces['W'], (0.0, width), (PLINTH_HEIGHT, STAGE), west_holes, cell=3.0)
        lining(f, MARBLE, faces['W'], west_holes[0], 0.0, -plan.west_wall)
        glazing.glaze(f, faces['W'], west_holes[0], window.glass, -plan.west_wall / 2.0)
        skin(f, PLINTH, faces['O'], (0.0, 2.2), (0.0, PLINTH_HEIGHT), [])
        skin(f, MARBLE, faces['O'], (0.0, 2.2), (PLINTH_HEIGHT, eaves), [], cell=3.0)
        skin(f, MARBLE, faces['O'], (0.0, depth), (eaves, STAGE), [], cell=3.0)
        skin(f, MARBLE, faces['S'], (0.0, width), (eaves + 2.2, STAGE), [], cell=3.0)
        skin(f, MARBLE, faces['I'], (0.0, depth), (plan.cornice, STAGE), [], cell=3.0)
        for name in ('W', 'O', 'S'):
            _blind(f, faces[name], _slit(width / 2.0 if name != 'O' else depth / 2.0).outline(10))
    else:
        for name, w, t0 in (('W', width, 0.0), ('O', depth, 0.0), ('S', width, eaves + 2.2), ('I', depth, plan.cornice)):
            skin(f, MARBLE, faces[name], (0.0, w), (t0, STAGE), [], cell=8.0)
    # the string courses, the parapet of the stage and the belfry
    if f.detail < 2:
        _courses(f, plan, faces, width, depth)
    _belfry(f, plan)
    _spire(f, plan)
    if f.detail < 2:
        _corner_shafts(f, plan)


def _blind(f: Frame, wall: WallFrame, outline: list[tuple[float, float]]) -> None:
    """A recessed dark panel with a hood on the face: a slit light too small to need a lining."""
    inset = [wall.at(s, t, 0.012) for s, t in outline]
    face(f, 'stair_dark', inset, wall.normal, u_axis=wall.right, v_up=wall.up)
    mouldings.around(f, CARVED, wall, outline, mouldings.HOOD, depth=0.0)


def _courses(f: Frame, plan: CathedralPlan, faces: dict[str, WallFrame], width: float, depth: float) -> None:
    for name, w in (('W', width), ('O', depth), ('S', width)):
        wall = faces[name]
        mouldings.along_wall(f, CARVED, wall, 0.0, w, plan.eaves + 2.2 if name == 'S' else plan.eaves, mouldings.STRING, caps=False)
        mouldings.along_wall(f, CARVED, wall, 0.0, w, STAGE, mouldings.CORNICE, caps=False)
    mouldings.along_wall(f, CARVED, faces['I'], 0.0, depth, STAGE, mouldings.CORNICE, caps=False)


def _corner_shafts(f: Frame, plan: CathedralPlan) -> None:
    """Slim shafts up the corners of the tower with a ring at each stage."""
    t = plan.towers[1]
    for x, z in ((t.x0, 0.0), (t.x1, 0.0), (t.x1, t.z1), (t.x0, t.z1)):
        profile = [(0.0, 0.0), (0.16, 0.0), (0.16, 0.3), (0.12, 0.34), (0.12, STAGE - 0.4), (0.16, STAGE - 0.34), (0.16, STAGE), (0.0, STAGE)]
        revolve(f, CARVED, (x, 0.0, z), profile, 8)


def _belfry(f: Frame, plan: CathedralPlan) -> None:
    """The inset belfry: four faces with a louvred pointed opening each, a ledge with a parapet, pinnacles at its corners and a cornice."""
    t = plan.towers[1]
    x0, x1 = t.x0 + BELFRY_INSET, t.x1 - BELFRY_INSET
    z0, z1 = -BELFRY_INSET, t.upper_z1 + BELFRY_INSET
    belfry = plan.belfry_opening
    top = plan.towers[1].cornice
    faces = {
        'W': wall_frame((x0, 0.0, z0), (1.0, 0.0, 0.0)),
        'O': wall_frame((x1, 0.0, z0), (0.0, 0.0, -1.0)),
        'S': wall_frame((x1, 0.0, z1), (-1.0, 0.0, 0.0)),
        'I': wall_frame((x0, 0.0, z1), (0.0, 0.0, 1.0)),
    }
    side = x1 - x0
    outline = [(s + side / 2.0 - belfry.centre, t_) for s, t_ in belfry.outline(12)]
    for _name, wall in faces.items():
        skin(f, MARBLE, wall, (0.0, side), (STAGE, top), [outline], cell=4.0)
        lining(f, MARBLE, wall, outline, 0.0, -0.5)
        # the dark inside of the belfry, closing the opening behind the louvres
        back = [wall.at(s, t_, -0.5) for s, t_ in outline]
        face(f, 'stair_dark', back, wall.normal, u_axis=wall.right, v_up=wall.up)
        if f.detail >= 1:
            continue
        axes = np.stack([wall.right, wall.up, wall.normal])
        for k in range(9):
            y = belfry.sill + 0.25 + k * 0.28
            half = belfry.arch.half_width(y) if y > belfry.spring else belfry.width / 2.0
            if half < 0.2:
                break
            f.box(CARVED, wall.at(side / 2.0 - half + 0.05, y, -0.25), axes, (2 * half - 0.1, 0.05, 0.18), long_axis=0)
        mouldings.around(f, CARVED, wall, outline, mouldings.ARCHIVOLT, grow=0.04)
    mouldings.along_wall(f, CARVED, faces['W'], 0.0, side, top, mouldings.CORNICE, caps=False, depth=0.0)
    for wall in list(faces.values())[1:]:
        mouldings.along_wall(f, CARVED, wall, 0.0, side, top, mouldings.CORNICE, caps=False)
    # the ledge and its parapet round the foot of the belfry
    ledge = [(t.x0 - 0.02, t.z0 + 0.02), (t.x1 + 0.02, t.z0 + 0.02), (t.x1 + 0.02, t.z1 - 0.02), (t.x0 - 0.02, t.z1 - 0.02)]
    f.polygon(MARBLE, [(x, STAGE, z) for x, z in reversed(ledge)], u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))
    if f.detail >= 1:
        return
    thick, high = 0.3, 0.85
    xa, xb, za, zb = t.x0, t.x1, t.z0, t.z1
    for lo, hi in (((xa, STAGE, za - thick), (xb, STAGE + high, za)), ((xa, STAGE, zb), (xb, STAGE + high, zb + thick)),
                   ((xa, STAGE, zb + thick), (xa + thick, STAGE + high, za - thick)), ((xb - thick, STAGE, zb + thick), (xb, STAGE + high, za - thick))):
        f.box(CARVED, np.array(lo), EYE, tuple(np.array(hi) - np.array(lo)))
    for x, z in ((xa, za), (xb, za), (xb, zb), (xa, zb)):
        sx, sz = (-1.0 if x == xb else 1.0), (1.0 if z == za else -1.0)
        revolve(f, CARVED, (x + sx * 0.15, STAGE, z - sz * 0.15), [(0.0, 0.0), (0.17, 0.0), (0.17, high + 0.4), (0.12, high + 0.45), (0.0, high + 1.3)], 8)


def _spire(f: Frame, plan: CathedralPlan) -> None:
    """An eight-sided spire of verdigris slates from the belfry's cornice to a gilt finial."""
    t = plan.towers[1]
    cx, cz = (t.x0 + t.x1) / 2.0, (t.z0 + t.upper_z1) / 2.0
    apothem = (t.x1 - t.x0) / 2.0 - BELFRY_INSET + 0.1
    r = apothem / math.cos(math.pi / 8.0)
    base_y, apex_y = SPIRE_BASE, t.spire
    apex = np.array([cx, apex_y, cz])
    corners = [np.array([cx + r * math.cos(math.pi / 8.0 + k * math.pi / 4.0), base_y, cz + r * math.sin(math.pi / 8.0 + k * math.pi / 4.0)]) for k in range(8)]
    for k in range(8):
        a, b = corners[k], corners[(k + 1) % 8]
        outward = (a + b) / 2.0 - np.array([cx, base_y, cz])
        face(f, 'roof_verdigris', [a, b, apex], outward + np.array([0.0, 2.0, 0.0]))
    f.polygon('marble_carved', [tuple(c - np.array([0.0, 0.05, 0.0])) for c in reversed(corners)], u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, 1.0))
    if f.detail >= 1:
        return
    for k in range(8):
        a, b = corners[k], corners[k + 1 - 8]
        ridge = [a + (apex - a) * s for s in np.linspace(0.0, 0.98, 6)]
        mouldings.curve(f, 'roof_verdigris_ridge', ridge, np.cross(apex - a, np.array([0.0, 1.0, 0.0])), [(-0.07, -0.05), (0.07, -0.05), (0.07, 0.05), (-0.07, 0.05)], caps=False)
    f.box('gilt', apex - np.array([0.06, 0.1, 0.06]), EYE, (0.12, 0.7, 0.12))
