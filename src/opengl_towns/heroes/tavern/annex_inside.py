"""The inside of the annex: the corridor, the two private rooms, their floors, ceilings, partitions, doors and panelling."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.tavern.annex import Annex
from opengl_towns.parts import EYE, Opening, WallFrame, beam, wall_panel
from opengl_towns.rng import Stream

__all__ = ['build_annex_interior']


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
            # the windows' places seen from the other side of the wall: mirrored along the wall
            openings = []
            for s0 in (3.0, 7.2):
                # the outer face runs from x0 to x1 and its windows sit at s0 along it; this face runs the other way from x1 - 0.45
                s_here = (x1 - (a.x0 + s0 + 1.1)) if name == 'north' else (a.x0 + s0 - x0)
                openings.append(Opening(s_here, 0.9, s_here + 1.1, 2.0, 'window'))
        wall_panel(frame, 'plaster_smoked', wall, width, top, openings, reveal=0.3)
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
            wall_panel(frame, 'plaster_smoked', w, length, top, ops, reveal=0.2)
    # panelling: oak to waist height on the walls of both rooms
    for (rx0, rx1, rz0, rz1) in a.rooms():
        for (ox, oz, sx, sz) in ((rx0, rz0, rx1 - rx0, 0.04), (rx0, rz1 - 0.04, rx1 - rx0, 0.04), (rx1 - 0.04, rz0, 0.04, rz1 - rz0)):
            frame.box('oak_mid', np.array([ox, 0.0, oz]), EYE, (sx, 1.15, sz))
    # each private room's door, standing a little open: oak planks on iron straps, hinged at the door's near edge
    for sign in (-1, 1):
        hinge = np.array([x0 + 2.0, 0.0, sign * (a.corridor + 0.03)])
        angle = math.radians(68.0)
        along = np.array([math.cos(angle), 0.0, sign * math.sin(angle)])
        axes = np.stack([along, np.array([0.0, 1.0, 0.0]), np.cross(along, np.array([0.0, 1.0, 0.0])) * -sign])
        frame.box('door_oak', hinge, axes, (0.95, 2.02, 0.05), long_axis=1)
        for y in (0.3, 1.7):
            frame.box('iron', hinge + np.array([0.0, y, 0.0]), axes, (0.95, 0.1, 0.055))
