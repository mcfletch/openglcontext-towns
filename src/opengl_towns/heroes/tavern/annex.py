"""The annex on the east flank: a corridor and two private rooms on fieldstone, a store above in timber and plaster, under a slate gable.

The corridor runs from the passage in the tower wall to a back door. Each private room has a settle, a small table and a
hatch to the corridor for service. The store above has a hoist door in the gable end.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.tavern.tower import _casement
from opengl_towns.parts import (
    EYE,
    Opening,
    WallFrame,
    beam,
    chimney,
    gable_infill,
    gable_roof,
    timber_frame,
    wall_panel,
)
from opengl_towns.rng import Stream

__all__ = ['Annex', 'build_annex_exterior', 'build_annex_interior']


class Annex:
    """The annex's dimensions, in the tavern's frame (x east, z toward the street)."""

    x0 = 10.0
    x1 = 22.0
    z0 = -5.0
    z1 = 5.0
    lower = 2.9
    upper = 2.6
    corridor = 0.8
    pitch = 40.0

    @classmethod
    def top(cls) -> float:
        return cls.lower + cls.upper

    @classmethod
    def rooms(cls) -> list[tuple[float, float, float, float]]:
        """The two private rooms as (x0, x1, z0, z1) inside the walls: north of the corridor and south of it."""
        t = 0.45
        x0, x1 = 12.1, cls.x1 - t
        return [(x0, x1, cls.corridor + 0.1, cls.z1 - t), (x0, x1, cls.z0 + t, -cls.corridor - 0.1)]


def _faces() -> list[tuple[str, WallFrame, float]]:
    a = Annex
    return [('north', WallFrame((a.x0, 0.0, a.z1), (1, 0, 0)), a.x1 - a.x0),
            ('south', WallFrame((a.x1, 0.0, a.z0), (-1, 0, 0)), a.x1 - a.x0),
            ('east', WallFrame((a.x1, 0.0, a.z1), (0, 0, -1)), a.z1 - a.z0)]


def build_annex_exterior(frame: Frame, stream: Stream) -> None:
    """Both storeys' outer walls, the roof, the chimney and the back door."""
    a = Annex
    for name, wall, width in _faces():
        lower: list[Opening] = []
        upper: list[Opening] = []
        if name == 'east':
            lower.append(Opening(width / 2 - 0.6, 0.0, width / 2 + 0.6, 2.2, 'door'))
            upper.append(Opening(width / 2 - 0.5, 0.2, width / 2 + 0.5, 1.9, 'door'))
        else:
            lower += [Opening(3.0, 0.9, 4.1, 2.0, 'window'), Opening(7.2, 0.9, 8.3, 2.0, 'window')]
            upper += [Opening(2.0, 0.8, 3.1, 2.0, 'window'), Opening(6.0, 0.8, 7.1, 2.0, 'window')]
        wall_panel(frame, 'fieldstone', wall, width, a.lower, lower, reveal=0.3, reveal_material='stone_warm')
        upper_wall = WallFrame(wall.at(0, a.lower), wall.right)
        timber_frame(frame, upper_wall, width, a.upper, upper, stream.child('upper', name), timber='oak_dark', plaster='plaster_cream',
                     style='close' if name == 'east' else 'panel', post=0.18)
        for o in lower:
            if o.kind == 'window':
                _casement(frame, wall, o)
        for o in upper:
            if o.kind == 'window':
                _casement(frame, upper_wall, o)
        if name == 'east':
            frame.box('door_oak', wall.at(width / 2 - 0.55, 0.0, -0.2), np.stack([wall.right, wall.up, wall.normal]), (1.1, 2.15, 0.07), long_axis=1)
            frame.box('door_oak', upper_wall.at(width / 2 - 0.45, 0.2, -0.05), np.stack([upper_wall.right, upper_wall.up, upper_wall.normal]),
                      (0.9, 1.7, 0.05), long_axis=1)
            frame.box('oak_dark', upper_wall.at(width / 2 - 0.1, 2.35, 0.0), np.stack([upper_wall.right, upper_wall.up, upper_wall.normal]), (0.2, 0.2, 1.0), long_axis=2)
    roof = gable_roof(frame, tile='slate_heavy', edge='roof_edge', x0=a.x0, x1=a.x1, z_back=a.z0, z_front=a.z1, y_eave=a.top(), ridge_axis='x',
                      pitch=a.pitch, eave_over=0.5, gable_over=0.35, ridge_cap='slate_heavy_ridge', cell=1.0)
    if frame.detail < 2:
        for front in (True, False):
            gable_infill(frame, plaster='plaster_cream', timber='oak_dark', x0=a.x0, x1=a.x1, z_back=a.z0, z_front=a.z1, y_eave=a.top(),
                         ridge_axis='x', pitch=a.pitch, front=front, stream=stream.child('gable', int(front)), framed=True)
        chimney(frame, material='fieldstone', cap='stone_blocks', x=a.x0 + 2.6, z=0.0, y0=a.lower, y1=a.top() + roof['ridge'] + 0.9, size=(0.9, 0.9), pots=2,
                pot_mat='clay_pot')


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
