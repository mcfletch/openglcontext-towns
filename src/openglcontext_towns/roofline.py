"""What a house has along its roof and at its corners: eaves gutters and downpipes, a cornice, quoins, a water butt."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import beam
from openglcontext_towns.props import barrel
from openglcontext_towns.rng import Stream

__all__ = ['roofline', 'quoins']

UP = np.array([0.0, 1.0, 0.0])
EYE = np.eye(3)


def roofline(frame: Frame, *, width: float, z_back: float, z_front: float, top: float, over: float, gable_over: float,
             pitch: float, ridge_axis: str, flat: bool, trim: str, stream: Stream,
             butt: bool = True) -> None:
    """Gutters along the eaves, a downpipe at one back corner ending in a water butt, and on a flat facade a cornice.

    ``over`` is how far the eaves project beyond the walls and ``top`` the height of the wall plate; the roof
    comes down ``over * tan(pitch)`` below the plate at its edge, where the gutter hangs. ``butt`` False leaves the water butt out,
    for a house whose walls are walked close by.
    """
    gutter_y = top - over * math.tan(math.radians(pitch)) + 0.05
    if ridge_axis == 'x':
        x0, x1 = -gable_over, width + gable_over
        for z in (z_front + over - 0.03, z_back - over + 0.03):
            beam(frame, 'iron', np.array([x0, gutter_y, z]), np.array([x1, gutter_y, z]), 0.1, 0.09, UP)
        pipe_x = width * (0.08 if stream.chance(0.5) else 0.92)
        outer, wall_z = z_back - over + 0.03, z_back - 0.07
        _downpipe(frame, (pipe_x, gutter_y, outer), (pipe_x, wall_z), stream, butt)
    else:
        z0, z1 = z_back - gable_over, z_front + gable_over
        for x in (-over + 0.03, width + over - 0.03):
            beam(frame, 'iron', np.array([x, gutter_y, z0]), np.array([x, gutter_y, z1]), 0.1, 0.09, UP)
        sgn = 1 if stream.chance(0.5) else -1
        outer, wall_x = (width + over - 0.03, width + 0.07) if sgn > 0 else (-over + 0.03, -0.07)
        _downpipe(frame, (outer, gutter_y, z_back + 0.35), (wall_x, z_back + 0.35), stream, butt)
    if flat and ridge_axis == 'x' and frame.detail <= 1:
        # a stepped cornice under the eaves on the front and back walls
        for reach, rise in ((0.07, 0.0), (0.15, 0.1), (0.24, 0.2)):
            y = top - 0.34 + rise
            frame.box(trim, np.array([-reach, y, z_front - 0.02]), EYE, (width + 2 * reach, 0.1, reach + 0.02), cell=2.0)
            frame.box(trim, np.array([-reach, y, z_back - reach]), EYE, (width + 2 * reach, 0.1, reach + 0.02), cell=2.0)


def _downpipe(frame: Frame, top_at: tuple[float, float, float], wall_at: tuple[float, float], stream: Stream, butt: bool) -> None:
    """A pipe from the gutter's end, bent in to the wall and down to a water butt."""
    x, y, z = top_at
    wx, wz = wall_at
    beam(frame, 'iron', np.array([x, y + 0.02, z]), np.array([wx, y - 0.45, wz]), 0.1, 0.1, UP)
    if frame.detail > 0:
        return
    beam(frame, 'iron', np.array([wx, y - 0.45, wz]), np.array([wx, 0.55, wz]), 0.1, 0.1, np.array([1.0, 0.0, 0.0]))
    frame.box('iron', np.array([x - 0.14, y - 0.06, z - 0.14]), EYE, (0.28, 0.16, 0.28))
    if stream.chance(0.65) and butt:
        barrel(frame, (wx + (0.0 if abs(wx) < 1e-6 else math.copysign(0.0, wx)), 0.0, wz + (-0.5 if wz < 0 else 0.5)), 0.32, 0.85)


def quoins(frame: Frame, *, width: float, z_fronts: list[float], ys: list[float], stone: str = 'stone_blocks') -> None:
    """Alternating long and short dressed blocks up both front corners of a plastered or stone front."""
    if frame.detail > 0:
        return
    for storey, z in enumerate(z_fronts):
        y = ys[storey]
        course = 0
        while y < ys[storey + 1] - 0.2:
            h = 0.42
            long_side = course % 2 == 0
            reach_front, reach_side = (0.55, 0.3) if long_side else (0.3, 0.55)
            for x0, sgn in ((0.0, 1), (width, -1)):
                x = x0 - 0.02 if sgn > 0 else x0 + 0.02 - reach_front
                frame.box(stone, np.array([x, y, z - 0.02]), EYE, (reach_front, h - 0.03, 0.085), cell=1.0)
            y += h
            course += 1
