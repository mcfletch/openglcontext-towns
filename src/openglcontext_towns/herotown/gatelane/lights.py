"""Point lights standing where the lit materials were drawn: windows, lanterns and flames.

A window, a lantern or a flame is drawn with an emissive material, which lights itself and nothing round it.
:func:`glow_lights` reads the triangles of one such material and returns a light for each cluster of them, so that the
street, the walls and the people near a lit thing are lit by it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ['Glow', 'Light', 'glow_lights']


@dataclass(frozen=True)
class Glow:
    """What one material throws: its colour, its intensity in candela at :data:`REFERENCE_AREA` of lit face, how far it reaches,
    how far the light stands off the face and the size of the cell whose triangles make one light."""

    color: tuple[float, float, float]
    intensity: float
    range: float
    stand: float = 0.3
    cell: float = 1.3


@dataclass(frozen=True)
class Light:
    position: tuple[float, float, float]
    color: tuple[float, float, float]
    intensity: float
    range: float


#: The lit area, square metres, a :class:`Glow`'s intensity is given for.
REFERENCE_AREA = 0.3
#: The most a large lit face multiplies the intensity by, and the least a small one.
_SCALE = (0.5, 2.0)


def glow_lights(positions: np.ndarray, normals: np.ndarray, indices: np.ndarray, glow: Glow) -> list[Light]:
    """One light for each cluster of the triangles: at their area's centre, ``glow.stand`` along their mean normal."""
    triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if not len(triangles):
        return []
    corners = np.asarray(positions, dtype='f8')[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2.0
    middle = corners.mean(axis=1)
    normal = np.asarray(normals, dtype='f8')[triangles].mean(axis=1)
    cells = np.floor(middle / glow.cell).astype(np.int64)
    _, group = np.unique(cells, axis=0, return_inverse=True)
    group = group.reshape(-1)
    count = int(group.max()) + 1
    total = np.bincount(group, weights=area, minlength=count)
    safe = np.maximum(total, 1e-12)
    centre = np.stack([np.bincount(group, weights=area * middle[:, k], minlength=count) / safe for k in range(3)], axis=1)
    facing = np.stack([np.bincount(group, weights=area * normal[:, k], minlength=count) for k in range(3)], axis=1)
    length = np.linalg.norm(facing, axis=1, keepdims=True)
    # a thing lit on every side has no one way to face: its light stays at its middle
    facing = np.where(length > 0.25 * total[:, None], facing / np.maximum(length, 1e-12), 0.0)
    out = []
    for k in range(count):
        if total[k] <= 1e-6:
            continue
        scale = min(max(math.sqrt(total[k] / REFERENCE_AREA), _SCALE[0]), _SCALE[1])
        at = centre[k] + facing[k] * glow.stand
        out.append(Light((float(at[0]), float(at[1]), float(at[2])), glow.color, glow.intensity * scale, glow.range))
    return out
