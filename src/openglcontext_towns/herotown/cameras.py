"""The named viewpoints of the hero town, as plain data: the eye and the point looked at, in metres."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from openglcontext_towns.herotown.layout import HeroLayout
from openglcontext_towns.herotown.site import GATE, PLATFORM_CENTRE, PLATFORM_HALF, WELL

__all__ = ['named_cameras', 'EYE_HEIGHT']

#: How far above the ground a walker's eyes are, metres.
EYE_HEIGHT = 1.7
Point = tuple[float, float, float]


def named_cameras(layout: HeroLayout, height: Callable[[float, float], float]) -> dict[str, tuple[Point, Point]]:
    """Each camera's ``(eye, target)``: a walker's view at each place the plan names, and the aerial view.

    ``height(x, z)`` is the ground's height.
    """
    site = layout.site
    top = site.top

    def at(x: float, z: float, up: float = EYE_HEIGHT) -> Point:
        return (x, float(height(x, z)) + up, z)

    road = layout.road
    road_x = -75.0
    road_z = float(np.interp(road_x, road[:, 0], road[:, 1]))
    front = PLATFORM_CENTRE[1] + PLATFORM_HALF[1]
    # a cropped field south of the road, seen from its village side
    cropped = [p for p in layout.parcels if p.crop in ('wheat', 'barley', 'flax', 'oats', 'beans', 'ploughed')] or list(layout.parcels)
    parcel = min((p.polygon.mean(axis=0) for p in cropped), key=lambda c: float(np.hypot(c[0], c[1] - 267.0)))
    toward = np.array([0.0, 28.0]) - parcel
    toward /= np.linalg.norm(toward)
    clump = min(layout.clumps, key=lambda c: np.hypot(c.x - 160.0, c.z - 260.0))
    clump_eye = np.array([clump.x, clump.z]) + np.array([0.0, 1.0]) * (clump.radius + 5.0)
    cameras: dict[str, tuple[Point, Point]] = {
        'gate-approach': (at(road_x, road_z), at(GATE[0], GATE[1], 4.0)),
        'lane': (at(0.0, GATE[1] - 6.0), at(WELL[0], WELL[1], 1.5)),
        'well': (at(WELL[0] + 3.5, WELL[1] + 5.0), at(WELL[0], WELL[1], 1.2)),
        'path-up': (at(-2.0, front + 62.0), (0.0, top + 3.0, float(front) - 4.0)),
        'tavern-forecourt': ((0.0, top + EYE_HEIGHT, float(front) - 6.0), (0.0, top + 7.0, 4.0)),
        'cliff-base': (at(0.0, PLATFORM_CENTRE[1] - PLATFORM_HALF[1] - 24.0), (0.0, top - 2.0, PLATFORM_CENTRE[1] - PLATFORM_HALF[1])),
        'cliff-west': (at(-PLATFORM_HALF[0] - 22.0, PLATFORM_CENTRE[1]), (-PLATFORM_HALF[0], top - 2.0, PLATFORM_CENTRE[1])),
        'cliff-east': (at(PLATFORM_HALF[0] + 22.0, PLATFORM_CENTRE[1]), (PLATFORM_HALF[0], top - 2.0, PLATFORM_CENTRE[1])),
        'hill-from-field': (at(160.0, 60.0), (0.0, top, 0.0)),
        'tavern-door': ((0.0, top + EYE_HEIGHT, 16.0), at(0.0, WELL[1], 1.0)),
        'aerial': ((0.0, 190.0, GATE[1] + 150.0), (0.0, 0.0, 40.0)),
        'field': (at(float(parcel[0] + toward[0] * 45.0), float(parcel[1] + toward[1] * 45.0), 2.5), at(float(parcel[0]), float(parcel[1]), 0.5)),
        'tree-clump': (at(float(clump_eye[0]), float(clump_eye[1])), at(clump.x, clump.z, 3.5)),
    }
    return cameras
