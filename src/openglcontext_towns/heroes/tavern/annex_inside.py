"""The inside of the annex: the corridor, the two private rooms, their floors, ceilings, partitions, doors and panelling."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.tavern.annex import Annex, lower_window_spans
from openglcontext_towns.heroes.tavern.framing import timbered_face
from openglcontext_towns.parts import Opening, WallFrame, beam
from openglcontext_towns.rng import Stream

__all__ = ['build_annex_interior', 'inner_windows']

#: How far west the posts at the ends of the corridor's walls start, within the thickness of the tower's wall, and how far each
#: stands out of its wall into the corridor and into the room.
POST_FROM = 11.82
POST_INSIDE, POST_OUTSIDE = 0.04, 0.07


def inner_windows(face: str, x0: float, x1: float) -> list[Opening]:
    """The outer windows of the ``'north'`` or ``'south'`` face as the room's face of that wall has them: it runs from ``x1`` back to ``x0`` on the north and from ``x0`` to ``x1`` on the south."""
    return [Opening((x1 - hi) if face == 'north' else (lo - x0), 0.9, (x1 - lo) if face == 'north' else (hi - x0), 2.0, 'window')
            for lo, hi in lower_window_spans(face)]


def build_annex_interior(frame: Frame, stream: Stream) -> None:
    """Floors, ceilings, the corridor walls with doors and service hatches, and the panelling of the two private rooms."""
    a = Annex
    top = a.lower
    x0, x1 = 12.0, a.x1 - 0.45
    frame.quad('floor_worn', (x0, 0.02, a.z1 - 0.45), (x1, 0.02, a.z1 - 0.45), (x1, 0.02, a.z0 + 0.45), (x0, 0.02, a.z0 + 0.45), cell=3.0,
               u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))
    frame.quad('oak_weathered', (x0, top - 0.05, a.z0 + 0.45), (x1, top - 0.05, a.z0 + 0.45), (x1, top - 0.05, a.z1 - 0.45), (x0, top - 0.05, a.z1 - 0.45), cell=3.0)
    for k in range(7):
        x = x0 + (x1 - x0) * (k + 0.5) / 7
        beam(frame, 'oak_dark', np.array([x, top - 0.12, a.z0 + 0.45]), np.array([x, top - 0.12, a.z1 - 0.45]), 0.2, 0.22, np.array([0.0, 1.0, 0.0]))
    # the outer walls seen from inside
    inner = [('north', WallFrame((x1, 0.0, a.z1 - 0.45), (-1, 0, 0)), x1 - x0),
             ('south', WallFrame((x0, 0.0, a.z0 + 0.45), (1, 0, 0)), x1 - x0),
             ('east', WallFrame((x1, 0.0, a.z0 + 0.45), (0, 0, 1)), a.z1 - a.z0 - 0.9)]
    for name, wall, width in inner:
        if name == 'east':
            openings = [Opening(width / 2 - 0.6, 0.0, width / 2 + 0.6, 2.2, 'door')]
        else:
            openings = inner_windows(name, x0, x1)
        timbered_face(frame, wall, width, top, openings, stream.child('wall', name), style='close' if name == 'east' else 'panel')
    # the two partitions along the corridor, each with a door and a service hatch
    for sign in (-1, 1):
        z = sign * a.corridor
        wall = WallFrame((x0, 0.0, z), (1, 0, 0)) if sign > 0 else WallFrame((x1, 0.0, z), (-1, 0, 0))
        side = WallFrame((x1, 0.0, z), (-1, 0, 0)) if sign > 0 else WallFrame((x0, 0.0, z), (1, 0, 0))
        length = x1 - x0
        door_at = 2.0
        for w in (wall, side):
            ops = [Opening(door_at, 0.0, door_at + 0.95, 2.05, 'door'), Opening(5.2, 1.0, 6.2, 1.7, 'window')]
            if w is side:
                ops = [Opening(length - o.s1, o.t0, length - o.s0, o.t1, o.kind) for o in ops]
            timbered_face(frame, w, length, top, ops, stream.child('part', sign, 'a' if w is wall else 'b'))
    # a post at the end of each partition, from inside the tower's wall: the tower's face leans back from where the partition
    # starts. It stands just clear of the passage through the wall, which is narrower than the corridor.
    for sign in (-1, 1):
        z = a.corridor - POST_INSIDE if sign > 0 else -a.corridor - POST_OUTSIDE
        frame.box('oak_dark', (POST_FROM, 0.0, z), np.eye(3), (x0 - POST_FROM + 0.06, top, POST_INSIDE + POST_OUTSIDE), long_axis=1)
    # each private room's door, standing a little open: oak planks on iron straps, hinged at the door's near edge
    for sign in (-1, 1):
        hinge = np.array([x0 + 2.0, 0.0, sign * (a.corridor + 0.03)])
        angle = math.radians(68.0)
        along = np.array([math.cos(angle), 0.0, sign * math.sin(angle)])
        axes = np.stack([along, np.array([0.0, 1.0, 0.0]), np.cross(along, np.array([0.0, 1.0, 0.0])) * -sign])
        frame.box('door_oak', hinge, axes, (0.95, 2.02, 0.05), long_axis=1)
        for y in (0.3, 1.7):
            frame.box('iron', hinge + np.array([0.0, y, 0.0]), axes, (0.95, 0.1, 0.055))
