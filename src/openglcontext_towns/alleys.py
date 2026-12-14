"""Covered alleys and the rooms built across them: the close, dark lanes of the poorer and rougher quarters.

Where houses on both sides of a lane lean in, a lane gets a timber ceiling over a stretch, or a room built
across it at the second floor that joins the two houses. They arise where the ground is poor (wealth under
about a quarter) or in a ``thieves`` zone, where they are many.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import EYE, Opening, WallFrame, beam, timber_frame, window
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['lane_bridge', 'covered_lane']

UP = np.array([0.0, 1.0, 0.0])


def lane_bridge(frame: Frame, centre: np.ndarray, direction: np.ndarray, y: float, stream: Stream, *, span: float = 5.2,
                length: float = 2.8, height: float = 2.4) -> None:
    """A room built across a lane at height ``y``: floor joists on corbels, framed walls, a small window and a roof.

    ``centre`` is the point on the lane's centreline (x, z) and ``direction`` the lane's direction (x, z); the room
    spans across it between the two houses.
    """
    d = np.array([direction[0], 0.0, direction[1]])
    d /= np.linalg.norm(d)
    across = cross(UP, d)
    base = np.array([centre[0], y, centre[1]])
    axes = np.stack([d, UP, across])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    origin = base - d * length / 2 - axes[2] * span / 2
    # the floor, joists end-on to the houses, corbels under each end
    frame.box('oak_dark', origin - UP * 0.25, axes, (length, 0.25, span), long_axis=2)
    for k in range(int(length / 0.4) + 1):
        frame.box('oak_mid', origin + d * (0.05 + 0.4 * k) - UP * 0.4, axes, (0.12, 0.15, span), long_axis=2, faces='YzZxX')
    for sgn in (-1, 1):
        for frac in (0.2, 0.8):
            p = base + d * (length * (frac - 0.5)) + axes[2] * sgn * span / 2
            beam(frame, 'oak_dark', p - axes[2] * sgn * 0.0 - UP * 1.1, p - axes[2] * sgn * 0.5 - UP * 0.25, 0.14, 0.14, d)
    # the two long walls of the room (facing along the lane): framed and plastered, one with a window
    for side in (-1, 1):
        right = axes[2]
        face_dir = d * side
        # a wall frame whose outward normal is ``face_dir``: right = up x face_dir
        right = cross(UP, face_dir)
        origin_w = base + d * (length / 2) * side - right * span / 2
        wf = WallFrame(origin_w, right)
        ops = [Opening(span * 0.35, 0.8, span * 0.65, 1.7)] if stream.child('win', side).chance(0.7) else []
        timber_frame(frame, wf, span, height, ops, stream.child('wall', side), timber='oak_dark', plaster='plaster_worn', style='panel')
        for o_ in ops:
            window(frame, wf, o_, stream.child('w', side), frame_mat='oak_dark', glass='glass', shutter_mat='shutter_brown', shutters='open')
    # the roof: a plank slab with a ridge of tile along the lane, overhanging the houses a little
    roof_axes = np.stack([d, UP, axes[2]])
    frame.box('roof_edge', base - d * (length / 2 + 0.2) - axes[2] * (span / 2 + 0.3) + UP * (height - 0.02), roof_axes,
              (length + 0.4, 0.14, span + 0.6), cell=3.0)
    frame.box('roof_tile_brown', base - d * (length / 2 + 0.2) - axes[2] * (span / 2 + 0.3) + UP * (height + 0.12), roof_axes,
              (length + 0.4, 0.1, span + 0.6), cell=3.0)


def covered_lane(frame: Frame, start: np.ndarray, end: np.ndarray, y: float, stream: Stream, *, width: float = 3.6, clear: float = 2.6) -> None:
    """A plank ceiling over a stretch of lane from ``start`` to ``end`` (x, z), on crossbeams carried by the houses."""
    d = np.array([end[0] - start[0], 0.0, end[1] - start[1]])
    length = float(np.linalg.norm(d))
    if length < 2.0:
        return
    d /= length
    across = cross(UP, d)
    axes = np.stack([d, UP, across])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    base = np.array([start[0], y + clear, start[1]])
    frame.box('oak_weathered', base - axes[2] * width / 2 + UP * 0.12, axes, (length, 0.12, width), cell=3.0)
    for k in range(int(length / 0.9) + 1):
        p = base + d * min(k * 0.9, length)
        beam(frame, 'oak_dark', p - axes[2] * width / 2, p + axes[2] * width / 2, 0.2, 0.2, UP)
    for sgn in (-1, 1):
        beam(frame, 'oak_dark', base + axes[2] * sgn * width / 2, base + d * length + axes[2] * sgn * width / 2, 0.22, 0.26, UP)
    # a lantern hung low in the dark
    mid = base + d * length / 2 + UP * 0.0
    beam(frame, 'iron', mid, mid - UP * 0.5, 0.02, 0.02, d)
    frame.box('lamp', mid - UP * 0.75 - d * 0.1 - axes[2] * 0.1, EYE, (0.2, 0.25, 0.2))
