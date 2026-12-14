"""Civic buildings: an all-stone hall with an arched entrance up steps, and a cupola with a clock on some.

The hall itself is a :class:`~openglcontext_towns.house.HouseSpec` with a stone facade and a hipped slate roof, a gable bay
for a pediment and ground and upper floors of regular windows; this module adds what the house routines do not draw: the flight
of steps before the door and the cupola on the ridge.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import prism

__all__ = ['entrance_steps', 'cupola']

UP = np.array([0.0, 1.0, 0.0])


def entrance_steps(frame: Frame, x0: float, x1: float, z: float, treads: int = 4) -> None:
    """A flight of stone steps up to a door between ``x0`` and ``x1`` on the front wall at ``z``, each tread wider than the last."""
    for k in range(treads):
        reach = 0.34 * (treads - k)
        frame.box('stone_blocks', np.array([x0 - 0.25 * (treads - k), 0.0, z]), np.eye(3), (x1 - x0 + 0.5 * (treads - k), 0.17 * (k + 1), reach))
    # a plinth either side for the lamps and the balustrade
    for x in (x0 - 0.25 * treads - 0.2, x1 + 0.25 * treads):
        frame.box('stone_blocks', np.array([x, 0.0, z]), np.eye(3), (0.2, 0.17 * treads + 0.5, 0.34 * treads))


def cupola(frame: Frame, x: float, y: float, z: float, size: float = 1.7, *, roof: str = 'roof_slate') -> None:
    """A square cupola on the ridge with a clock face on four sides, an open lantern above it and a spire."""
    h = size * 0.9
    frame.box('stone_blocks', np.array([x - size / 2, y, z - size / 2]), np.eye(3), (size, h, size))
    for dx, dz, w, d in ((0.0, size / 2 + 0.02, 0.9, 0.04), (0.0, -size / 2 - 0.06, 0.9, 0.04)):
        frame.box('clock_face', np.array([x - w / 2 + dx, y + h * 0.35, z + dz - d / 2]), np.eye(3), (w, 0.9, d))
    for dx, dz, w, d in ((size / 2 + 0.02, 0.0, 0.04, 0.9), (-size / 2 - 0.06, 0.0, 0.04, 0.9)):
        frame.box('clock_face', np.array([x + dx - w / 2, y + h * 0.35, z - d / 2 + dz]), np.eye(3), (w, 0.9, d))
    prism(frame, roof, (x, y + h, z), size * 0.78, size * 1.1, sides=4, radius_top=0.05)
    prism(frame, 'gold', (x, y + h + size * 1.1, z), 0.06, 0.5, sides=6, radius_top=0.02)
