"""A ground-floor arcade: round arches on columns across the front of a building, the upper floors carried over a covered walk.

The arcade stands on the front line of the upper floors, ``depth`` metres in front of the ground floor's wall. Its arches
spring from capitals, have a ring of dressed stones in the face and a barrel-vaulted soffit, and a stone entablature runs above them
under the first floor.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import prism

__all__ = ['arcade_front', 'arcade_bays', 'bay_arch', 'ARCADE_DEPTH', 'PIER']

#: How far the ground floor's wall stands behind the arcade, metres.
ARCADE_DEPTH = 2.4
RING = 0.32
#: The width of the pier at each end of the arcade, metres: it stands inside the building's width and closes the walk at that end.
PIER = 0.6
BAY = 2.9
UP = np.array([0.0, 1.0, 0.0])


def _bays(width: float, bay: float = BAY) -> tuple[int, float]:
    """The number of bays across ``width`` and the pitch between column centres, the end piers taking ``PIER`` each."""
    bays = max(2, round((width - PIER) / bay))
    return bays, (width - PIER) / bays


def arcade_bays(width: float, bay: float = BAY) -> list[float]:
    """The x of the middle of each bay of an arcade ``width`` metres across: where the wall behind it has its door and windows."""
    bays, pitch = _bays(width, bay)
    return [PIER / 2 + (k + 0.5) * pitch for k in range(bays)]


def bay_arch(width: float, height: float, bay: float = BAY) -> tuple[float, float]:
    """The radius of the arches of an arcade ``width`` metres across and ``height`` to the floor above, and the height they spring from."""
    _bays_, pitch = _bays(width, bay)
    radius = (pitch - 0.6) / 2.0
    return radius, height - 0.4 - radius


def _end_pier(frame: Frame, material: str, x: float, top: float, z: float, depth: float) -> None:
    """A pier from the front line back to the ground floor's wall, up to the entablature."""
    frame.box(material, np.array([x - PIER / 2, 0.0, z - depth]), np.eye(3), (PIER, top, depth))


def _pier(frame: Frame, material: str, x: float, spring: float, z: float) -> None:
    prism(frame, material, (x, 0.0, z), 0.34, 0.28, sides=10)
    prism(frame, material, (x, 0.28, z), 0.26, spring - 0.28 - 0.25, sides=10)
    prism(frame, material, (x, spring - 0.25, z), 0.26, 0.25, sides=10, radius_top=0.38)


def arcade_front(frame: Frame, width: float, height: float, *, depth: float = ARCADE_DEPTH, material: str = 'stone_blocks',
                 z: float = 0.0, bay: float = BAY) -> None:
    """The arcade along the front line ``z`` from x = 0 to ``width``, up to ``height`` (the underside of the floor above)."""
    bays, pitch = _bays(width, bay)
    radius, spring = bay_arch(width, height, bay)
    steps = 9
    # the covered walk: a flagged floor and a boarded ceiling on joists
    frame.quad('flagstone', (0.0, 0.03, z - depth), (width, 0.03, z - depth), (width, 0.03, z), (0.0, 0.03, z), cell=2.0)
    frame.quad('oak_weathered', (0.0, height - 0.04, z), (width, height - 0.04, z), (width, height - 0.04, z - depth), (0.0, height - 0.04, z - depth), cell=2.0)
    for k in range(int(width / 0.6) + 1):
        frame.box('oak_dark', np.array([min(k * 0.6, width - 0.14), height - 0.2, z - depth]), np.eye(3), (0.14, 0.16, depth))
    for k in range(1, bays):
        _pier(frame, material, PIER / 2 + k * pitch, spring, z - 0.3)
    for x in (PIER / 2, width - PIER / 2):
        _end_pier(frame, material, x, height - 0.35, z, depth)
    for k in range(bays):
        cx = PIER / 2 + (k + 0.5) * pitch
        previous = None
        for j in range(steps + 1):
            a = math.pi - math.pi * j / steps
            inner = (cx + radius * math.cos(a), spring + radius * math.sin(a))
            outer = (cx + (radius + RING) * math.cos(a), spring + (radius + RING) * math.sin(a))
            if previous is not None:
                (i0, o0) = previous
                frame.quad(material, (i0[0], i0[1], z), (inner[0], inner[1], z), (outer[0], outer[1], z), (o0[0], o0[1], z), cell=2.0)
                # the soffit, drawn from below and from above so it shows from inside the walk whichever way it is wound
                frame.quad(material, (i0[0], i0[1], z), (i0[0], i0[1], z - depth), (inner[0], inner[1], z - depth), (inner[0], inner[1], z), cell=2.0)
                frame.quad(material, (inner[0], inner[1], z), (inner[0], inner[1], z - depth), (i0[0], i0[1], z - depth), (i0[0], i0[1], z), cell=2.0)
                # the spandrel between the arch and the entablature
                top = height - 0.35
                frame.quad(material, (o0[0], o0[1], z), (outer[0], outer[1], z), (outer[0], top, z), (o0[0], top, z), cell=2.0)
            previous = (inner, outer)
    # the entablature: a stone band the full width, with a cornice that stands out a little
    frame.box(material, np.array([-0.05, height - 0.35, z - 0.3]), np.eye(3), (width + 0.1, 0.35, 0.36))
    frame.box(material, np.array([-0.12, height - 0.08, z - 0.34]), np.eye(3), (width + 0.24, 0.08, 0.44))
