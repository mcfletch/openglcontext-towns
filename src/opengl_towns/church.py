"""A parish church: nave, chancel and a west tower with a spire, as a street-end landmark."""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.parts import EYE, Opening, WallFrame, beam, gable_roof, prism, wall_panel
from opengl_towns.rng import Stream

__all__ = ['build_church']


def _lancets(count: int, width: float, wall_w: float, y0: float, h: float) -> list[Opening]:
    return [Opening(wall_w * (k + 0.5) / count - width / 2, y0, wall_w * (k + 0.5) / count + width / 2, y0 + h)
            for k in range(count)]


def build_church(frame: Frame, stream: Stream, *, stone: str = 'stone_blocks', roof: str = 'roof_slate',
                 nave_w: float = 9.0, nave_l: float = 20.0, tower: float = 5.2, tower_h: float = 19.0) -> None:
    """The church's west tower stands at the origin and the nave runs to -z.

    Walls are stone panels with tall lancet windows between buttresses; the tower rises in
    two stages to a belfry with a parapet and a slender slate spire.
    """
    glass = 'glass'
    wall_h = 7.0
    # nave side walls with lancets between buttresses
    for tag, o_pt, right, length in (('R', (nave_w / 2, 0, 0), (0, 0, -1), nave_l), ('L', (-nave_w / 2, 0, -nave_l), (0, 0, 1), nave_l)):
        wall = WallFrame(o_pt, right)
        openings = _lancets(5, 0.95, length, 2.4, 3.8)
        wall_panel(frame, stone, wall, length, wall_h, openings, reveal=0.35)
        for o in openings:
            frame.quad(glass, wall.at(o.s0, o.t0, -0.3), wall.at(o.s1, o.t0, -0.3), wall.at(o.s1, o.t1, -0.3),
                       wall.at(o.s0, o.t1, -0.3), cell=3.0)
            # a pointed head over each lancet
            apex = wall.at((o.s0 + o.s1) / 2, o.t1 + 0.7, -0.3)
            frame.polygon('glass', [wall.at(o.s0, o.t1, -0.3), wall.at(o.s1, o.t1, -0.3), tuple(apex)])
        for k in range(6):
            s = length * k / 5
            frame.box(stone, wall.at(s - 0.3, 0, -0.05), np.stack([wall.right, wall.up, wall.normal]),
                      (0.6, wall_h - 0.8, 0.7))
            frame.quad(stone, wall.at(s - 0.3, wall_h - 0.8, 0.65), wall.at(s + 0.3, wall_h - 0.8, 0.65),
                       wall.at(s + 0.3, wall_h - 0.1, -0.05), wall.at(s - 0.3, wall_h - 0.1, -0.05), cell=1.0)
    # east end and west wall (the tower sits against it)
    east = WallFrame((nave_w / 2, 0, -nave_l), (-1, 0, 0))
    wall_panel(frame, stone, east, nave_w, wall_h, _lancets(1, 1.6, nave_w, 1.8, 4.6), reveal=0.35)
    # nave roof
    gable_roof(frame, tile=roof, edge='oak_dark', x0=-nave_w / 2, x1=nave_w / 2, z_back=-nave_l, z_front=0,
               y_eave=wall_h, ridge_axis='z', pitch=48, eave_over=0.5, gable_over=0.3, thick=0.15,
               ridge_cap='roof_slate_ridge', cell=0.7)
    # tower
    t = tower
    levels = [(0.0, 8.0, 0), (8.0, 13.0, 3), (13.0, tower_h, 0)]
    for y0, y1, belfry in levels:
        for tag, o_pt, right in (('F', (-t / 2, y0, t / 2), (1, 0, 0)), ('R', (t / 2, y0, t / 2), (0, 0, -1)),
                                 ('B', (t / 2, y0, -t / 2), (-1, 0, 0)), ('L', (-t / 2, y0, -t / 2), (0, 0, 1))):
            wall = WallFrame(o_pt, right)
            if y0 == 0.0:
                ops = [Opening(t / 2 - 0.55, 0.0, t / 2 + 0.55, 2.6, 'door')] if tag == 'F' else \
                    [Opening(t / 2 - 0.25, 3.5, t / 2 + 0.25, 5.4)]
            elif belfry == 3:
                ops = [Opening(t / 2 - 0.45, 1.0, t / 2 + 0.45, 3.3)]
            else:
                ops = [Opening(t / 2 - 0.3, 1.2, t / 2 + 0.3, 2.9)]
            wall_panel(frame, stone, wall, t, y1 - y0, ops, reveal=0.4)
            for o in ops:
                if o.kind != 'door':
                    frame.quad('plain_dark', wall.at(o.s0, o.t0, -0.38), wall.at(o.s1, o.t0, -0.38),
                               wall.at(o.s1, o.t1, -0.38), wall.at(o.s0, o.t1, -0.38), cell=5.0)
        # string course
        frame.box(stone, np.array([-t / 2 - 0.12, y1 - 0.3, -t / 2 - 0.12]), EYE, (t + 0.24, 0.3, t + 0.24))
    # corner buttresses
    for sx in (-1, 1):
        for sz in (-1, 1):
            frame.box(stone, np.array([sx * t / 2 - 0.35 + sx * 0.25, 0.0, sz * t / 2 - 0.35 + sz * 0.25]), EYE,
                      (0.7, 12.0, 0.7))
    # parapet and spire
    top = tower_h
    half = t / 2 + 0.3
    frame.box(stone, np.array([-half, top, -half]), EYE, (2 * half, 0.25, 2 * half))
    for k in range(4):
        # four low walls around the top
        along = k % 2
        sign = -1 if k < 2 else 1
        if along == 0:
            frame.box(stone, np.array([-half, top + 0.25, sign * half - (0.35 if sign > 0 else 0.0)]), EYE,
                      (2 * half, 0.8, 0.35))
        else:
            frame.box(stone, np.array([sign * half - (0.35 if sign > 0 else 0.0), top + 0.25, -half]), EYE,
                      (0.35, 0.8, 2 * half))
    prism(frame, roof, (0.0, top + 0.25, 0.0), t * 0.62, 11.0, sides=8, radius_top=0.05)
    frame.box('iron', np.array([-0.04, top + 11.2, -0.04]), EYE, (0.08, 1.2, 0.08))
    frame.box('iron', np.array([-0.3, top + 11.9, -0.03]), EYE, (0.6, 0.07, 0.06))
