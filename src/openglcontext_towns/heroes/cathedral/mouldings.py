"""Marble mouldings: the profiles the church is trimmed in and the sweeps that run them along a wall, round an arched opening or along a curve.

A profile is a list of ``(out, along)`` offsets from a surface: ``out`` is the distance from the wall's face and ``along`` the distance across it, up a
course or away from an opening. The sweep itself is :func:`~openglcontext_towns.heroes.tavern.exterior_trim.moulding`.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.walls import Outline
from openglcontext_towns.heroes.tavern.exterior_trim import moulding
from openglcontext_towns.parts import WallFrame

__all__ = ['STRING', 'CORNICE', 'PLINTH_CAP', 'HOOD', 'ARCHIVOLT', 'BASE', 'ABACUS', 'RIB', 'RIB_FINE', 'COPING', 'SILL', 'around', 'along_wall', 'curve']

Profile = Sequence[tuple[float, float]]

#: A string course: a band with a chamfered drip, projecting 0.14 m.
STRING: Profile = [(0.0, -0.14), (0.08, -0.14), (0.14, -0.08), (0.14, 0.02), (0.1, 0.06), (0.0, 0.06)]
#: A cornice on corbels: a deep cove under a roll and a fillet, projecting 0.46 m; the band between is carved with leaves.
CORNICE: Profile = [(0.0, -0.62), (0.12, -0.62), (0.12, -0.3), (0.24, -0.28), (0.34, -0.2), (0.4, -0.1), (0.46, -0.04), (0.46, 0.04), (0.38, 0.08), (0.2, 0.1), (0.0, 0.1)]
#: The cap of the plinth course: a splay.
PLINTH_CAP: Profile = [(0.0, -0.06), (0.1, -0.06), (0.1, 0.0), (0.04, 0.1), (0.0, 0.1)]
#: A hood moulding round the head of a window: a roll between two fillets.
HOOD: Profile = [(0.0, 0.0), (0.05, 0.0), (0.09, 0.03), (0.1, 0.08), (0.08, 0.12), (0.04, 0.14), (0.0, 0.14)]
#: One order of an archivolt: a bold roll with a hollow beside it.
ARCHIVOLT: Profile = [(0.0, 0.0), (0.07, 0.0), (0.12, 0.04), (0.14, 0.1), (0.12, 0.16), (0.07, 0.19), (0.04, 0.21), (0.04, 0.24), (0.0, 0.24)]
#: The base of a shaft: a torus on a plinth.
BASE: Profile = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.04), (0.14, 0.06), (0.15, 0.1), (0.12, 0.14), (0.08, 0.15), (0.0, 0.15)]
#: The abacus of a capital: a flat slab with a bevel.
ABACUS: Profile = [(0.0, 0.0), (0.12, 0.0), (0.12, 0.05), (0.16, 0.09), (0.16, 0.13), (0.0, 0.13)]
#: The roll of a vault rib: a pointed roll with a fillet either side.
RIB: Profile = [(0.0, -0.13), (0.03, -0.13), (0.03, -0.09), (0.07, -0.07), (0.12, -0.04), (0.14, 0.0), (0.12, 0.04), (0.07, 0.07), (0.03, 0.09), (0.03, 0.13), (0.0, 0.13)]
#: A finer rib for the apse and the aisles.
RIB_FINE: Profile = [(0.0, -0.08), (0.02, -0.08), (0.04, -0.05), (0.08, -0.02), (0.09, 0.0), (0.08, 0.02), (0.04, 0.05), (0.02, 0.08), (0.0, 0.08)]
#: A coping on a parapet or a gable: a sloped top with a drip.
COPING: Profile = [(-0.12, 0.0), (0.12, 0.0), (0.12, 0.05), (0.08, 0.08), (0.0, 0.14), (-0.08, 0.08), (-0.12, 0.05)]
#: A window sill: a sloped top over a hollow.
SILL: Profile = [(0.0, -0.1), (0.14, -0.1), (0.16, -0.05), (0.16, 0.0), (0.0, 0.04)]


def _unit(v: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(v))
    return v / length if length > 1e-12 else v


def along_wall(frame: Frame, material: str, wall: WallFrame, s0: float, s1: float, t: float, profile: Profile, *, depth: float = 0.0, caps: bool = True) -> None:
    """Run ``profile`` along the wall from ``s0`` to ``s1`` at height ``t``, ``out`` along the wall's normal."""
    a, b = wall.at(s0, t, depth), wall.at(s1, t, depth)
    moulding(frame, material, [a, b], [wall.normal, wall.normal], [wall.up, wall.up], profile, caps=caps)


def around(frame: Frame, material: str, wall: WallFrame, outline: Outline, profile: Profile, *, depth: float = 0.0, grow: float = 0.0, closed: bool = False) -> None:
    """Run ``profile`` round an opening on ``wall``: up its right jamb, over its head and down its left jamb, the sill left bare.

    ``outline`` is the opening's closed outline from its lower left; ``along`` goes away from the opening and ``grow`` moves the path out by that much.
    """
    points = list(outline) if closed else [*outline[1:], outline[0]]
    if len(points) < 3:
        return
    positions, normals, aways = [], [], []
    count = len(points)
    for k, (s, t) in enumerate(points):
        ps, pt = (points[(k - 1) % count], points[(k + 1) % count]) if closed else (points[max(k - 1, 0)], points[min(k + 1, count - 1)])
        tangent = _unit(np.array([pt[0] - ps[0], pt[1] - ps[1]]))
        away = np.array([tangent[1], -tangent[0]])
        positions.append(wall.at(s + away[0] * grow, t + away[1] * grow, depth))
        normals.append(wall.normal)
        aways.append(wall.right * away[0] + wall.up * away[1])
    moulding(frame, material, positions, normals, aways, profile, closed=closed)


def curve(frame: Frame, material: str, points: Sequence[np.ndarray], toward: np.ndarray, profile: Profile, *, caps: bool = True) -> None:
    """Run ``profile`` along a curve in a plane: ``toward`` is the direction ``out`` goes (the plane's normal) and ``along`` is the curve's normal in the plane."""
    pts = [np.asarray(p, dtype='f8') for p in points]
    n = _unit(np.asarray(toward, dtype='f8'))
    aways = []
    for k in range(len(pts)):
        tangent = _unit(pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)])
        aways.append(_unit(np.cross(n, tangent)))
    moulding(frame, material, pts, [n] * len(pts), aways, profile, caps=caps)


def circle_points(centre: tuple[float, float], radius: float, count: int = 24) -> list[tuple[float, float]]:
    """``count`` points round a circle."""
    return [(centre[0] + radius * math.cos(2.0 * math.pi * k / count), centre[1] + radius * math.sin(2.0 * math.pi * k / count)) for k in range(count)]
