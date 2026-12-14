"""The faces of the nunnery's walls as :class:`~openglcontext_towns.parts.WallFrame` coordinates: the outside of each outer wall, its inside, and both faces of a partition.

A face has its origin at the foot of its left end as seen from the side it faces, and ``s`` runs to the right. The plan's openings are described
along their wall's axis (``x`` for a wall that runs along x, ``z`` for one that runs along z); :meth:`Face.opening` turns one into the
``(s0, t0, s1, t1)`` of that face, so an opening cut in the outer face and the same opening cut in the inner face are the same hole.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.nunnery_plan import NunneryPlan, Wall
from openglcontext_towns.heroes.cathedral.nunnery_plan import Opening as PlanOpening
from openglcontext_towns.parts import Opening, WallFrame

__all__ = ['Face', 'outer_face', 'partition_faces', 'plane', 'lining', 'door_kind']


@dataclass(frozen=True)
class Face:
    """One face of a wall: its frame, its length and the axis (0 for x, 2 for z) the plan's coordinate along the wall is measured on."""

    wall: WallFrame
    length: float
    axis: int

    def s(self, coordinate: float) -> float:
        """The ``s`` of the point at ``coordinate`` along the wall's axis."""
        return float((coordinate - self.wall.origin[self.axis]) * self.wall.right[self.axis])

    def opening(self, o: PlanOpening, base: float = 0.0) -> Opening:
        """The opening ``o`` on this face, its heights measured from ``base``; ``slit`` and ``hatch`` are windows and a ``hearth`` is an ``arch`` that is cut but given no reveal."""
        a, b = sorted((self.s(o.lo), self.s(o.hi)))
        return Opening(a, o.sill - base, b, o.head - base, door_kind(o))

    def openings(self, plan_openings: Sequence[PlanOpening], base: float = 0.0) -> list[Opening]:
        """Each of ``plan_openings`` on this face."""
        return [self.opening(o, base) for o in plan_openings]


def door_kind(o: PlanOpening) -> str:
    """The kind :mod:`openglcontext_towns.parts` knows for the plan's opening kind."""
    return {'door': 'door', 'hearth': 'arch'}.get(o.kind, 'window')


def outer_face(plan: NunneryPlan, name: str, *, inside: bool, base: float = 0.0) -> Face:
    """The outside (or the inside) of the outer wall ``name``, its origin at height ``base``."""
    xo, zo, xi, zi = plan.x_out, plan.z_out, plan.x_in, plan.z_in
    if inside:
        table = {'north': ((xi, base, zi), (-1.0, 0.0, 0.0), 2.0 * xi, 0), 'south': ((-xi, base, -zi), (1.0, 0.0, 0.0), 2.0 * xi, 0),
                 'west': ((-xi, base, zi), (0.0, 0.0, -1.0), 2.0 * zi, 2), 'east': ((xi, base, -zi), (0.0, 0.0, 1.0), 2.0 * zi, 2)}
    else:
        table = {'north': ((-xo, base, zo), (1.0, 0.0, 0.0), 2.0 * xo, 0), 'south': ((xo, base, -zo), (-1.0, 0.0, 0.0), 2.0 * xo, 0),
                 'west': ((-xo, base, -zo), (0.0, 0.0, 1.0), 2.0 * zo, 2), 'east': ((xo, base, zo), (0.0, 0.0, -1.0), 2.0 * zo, 2)}
    origin, right, length, axis = table[name]
    return Face(WallFrame(origin, right), length, axis)


def partition_faces(wall: Wall, base: float = 0.0) -> tuple[Face, Face]:
    """The two faces of a partition: the one that looks toward +z (or +x) and the one that looks toward -z (or -x)."""
    h = wall.thickness / 2.0
    if wall.axis == 'x':
        return (Face(WallFrame((wall.a, base, wall.pos + h), (1.0, 0.0, 0.0)), wall.length, 0), Face(WallFrame((wall.b, base, wall.pos - h), (-1.0, 0.0, 0.0)), wall.length, 0))
    return (Face(WallFrame((wall.pos + h, base, wall.b), (0.0, 0.0, -1.0)), wall.length, 2), Face(WallFrame((wall.pos - h, base, wall.a), (0.0, 0.0, 1.0)), wall.length, 2))


def plane(frame: Frame, material: str, face: Face, t0: float, t1: float, openings: Sequence[Opening] = (), *, s0: float = 0.0, s1: float | None = None, inset: float = 0.0,
          cell: float | None = None) -> None:
    """The face from height ``t0`` to ``t1`` and from ``s0`` to ``s1`` (the whole length by default), a quad for each rectangle of the grid that no opening covers."""
    end = face.length if s1 is None else s1
    wall = face.wall
    ss = sorted({s0, end, *(min(max(o.s0, s0), end) for o in openings), *(min(max(o.s1, s0), end) for o in openings)})
    tt = sorted({t0, t1, *(min(max(o.t0, t0), t1) for o in openings), *(min(max(o.t1, t0), t1) for o in openings)})
    for a, b in zip(ss, ss[1:]):
        for c, d in zip(tt, tt[1:]):
            if b - a < 1e-4 or d - c < 1e-4:
                continue
            ms, mt = (a + b) / 2.0, (c + d) / 2.0
            if any(o.s0 < ms < o.s1 and o.t0 < mt < o.t1 for o in openings):
                continue
            frame.quad(material, wall.at(a, c, -inset), wall.at(b, c, -inset), wall.at(b, d, -inset), wall.at(a, d, -inset), cell=cell)


def lining(frame: Frame, material: str, face: Face, o: Opening, depth: float, *, sill: bool = True, top: bool = True) -> None:
    """The reveal of ``o`` from the face plane ``depth`` metres into the wall: the two jambs, the soffit and, unless it is a doorway, the sill."""
    w = face.wall
    d = -depth
    frame.quad(material, w.at(o.s0, o.t0, 0.0), w.at(o.s0, o.t0, d), w.at(o.s0, o.t1, d), w.at(o.s0, o.t1, 0.0))
    frame.quad(material, w.at(o.s1, o.t0, d), w.at(o.s1, o.t0, 0.0), w.at(o.s1, o.t1, 0.0), w.at(o.s1, o.t1, d))
    if top:
        frame.quad(material, w.at(o.s0, o.t1, d), w.at(o.s1, o.t1, d), w.at(o.s1, o.t1, 0.0), w.at(o.s0, o.t1, 0.0))
    if sill:
        frame.quad(material, w.at(o.s0, o.t0, 0.0), w.at(o.s1, o.t0, 0.0), w.at(o.s1, o.t0, d), w.at(o.s0, o.t0, d))


def axes_of(face: Face) -> np.ndarray:
    """The rows ``right``, ``up`` and ``normal`` of ``face``, for :meth:`~openglcontext_towns.frame.Frame.box`."""
    return np.stack([face.wall.right, face.wall.up, face.wall.normal])
