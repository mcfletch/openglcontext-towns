"""A finished interior wall: timber framing with plaster in the panels, a skirting at the foot, a cornice at the head and a casing round every opening.

The framing is :func:`openglcontext_towns.parts.timber_frame` (posts, plates, studs, braces over plaster panels) and what is added is
what makes the wall meet the floor, the ceiling and its doors: a skirting, a cornice under a carved frieze, a dado rail, and
a casing with a carved head on each opening.
"""
from __future__ import annotations

from collections.abc import Sequence

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.trim import ARCHITRAVE, CORNICE, DADO_RAIL, SKIRTING, line, opening
from openglcontext_towns.parts import DOOR_REVEAL, Opening, WallFrame, timber_frame
from openglcontext_towns.rng import Stream

__all__ = ['timbered_face', 'RELIEF']

#: How far the framing's timbers stand proud of the wall's plane, and so where the trim goes.
RELIEF = 0.1


def timbered_face(frame: Frame, wall: WallFrame, width: float, height: float, openings: Sequence[Opening], stream: Stream, *,
                  plaster: str = 'plaster_cream', style: str = 'panel', dado: float | None = 1.0, skirting: bool = True, cornice: bool = True,
                  damage: bool = True, door_reveal: float = DOOR_REVEAL) -> None:
    """Draw ``wall`` as a timber-framed face ``width`` by ``height`` with ``openings`` cased, a skirting, a dado rail and a cornice.

    ``door_reveal`` is the depth of a door's lining behind the plaster.
    """
    timber_frame(frame, wall, width, height, list(openings), stream, timber='oak_dark', plaster=plaster, style=style, post=0.2,
                 damage=damage, door_reveal=door_reveal)
    if frame.detail >= 2:
        return
    n = wall.normal
    if skirting:
        for a, b in _runs(width, openings, 0.0):
            line(frame, 'oak_dark', wall.at(a, 0.0, RELIEF), wall.at(b, 0.0, RELIEF), SKIRTING, n)
    if cornice:
        line(frame, 'oak_dark', wall.at(0.0, height, RELIEF), wall.at(width, height, RELIEF), CORNICE, n)
    if dado is not None and frame.detail == 0:
        for a, b in _runs(width, openings, dado):
            line(frame, 'oak_dark', wall.at(a, dado, RELIEF), wall.at(b, dado, RELIEF), DADO_RAIL, n)
    for o in openings:
        door = o.kind == 'door'
        opening(frame, 'oak_dark', wall, o.s0, o.t0, o.s1, o.t1, ARCHITRAVE, offset=RELIEF, sill=not door)


def _runs(width: float, openings: Sequence[Opening], height: float) -> list[tuple[float, float]]:
    """The stretches of a wall's run at ``height`` that no opening crosses, with a hand's breadth left clear beside each opening."""
    runs = []
    start = 0.0
    for o in sorted(openings, key=lambda o: o.s0):
        if o.t0 - 0.01 <= height <= o.t1 + 0.01:
            if o.s0 - 0.16 > start:
                runs.append((start, o.s0 - 0.16))
            start = max(start, o.s1 + 0.16)
    if width > start:
        runs.append((start, width))
    return runs
