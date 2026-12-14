"""Shading that makes the lie of the land readable: normals from the height function and a tint that darkens hollows and lightens crests.

Directional light shows a slope of 3 degrees as a few per cent of brightness, which is lost on ground seen from far. The tint is a
property of the shape of the land alone, so it reads the same under any light: a point lower than the ground round it (a hollow) is darker,
one higher (a crest) is lighter, and a steep slope is a little darker than a level one.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ['terrain_normals', 'relief_tint', 'RELIEF_RADII']

Array = np.ndarray
Height = Callable[[Array, Array], Array]
#: The radii in metres of the rings whose mean height a point is compared with, and the height difference in metres at which that ring
#: gives its full tint. The wide ring picks out hills, the narrow one folds in the ground.
RELIEF_RADII: tuple[tuple[float, float], ...] = ((36.0, 1.3), (12.0, 0.2))


def terrain_normals(height: Height, x: Array, z: Array, step: float = 1.0) -> Array:
    """Unit normals (..., 3) of the surface ``height`` at each (x, z), by central differences ``step`` metres apart."""
    x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
    dx = (np.asarray(height(x + step, z)) - np.asarray(height(x - step, z))) / (2.0 * step)
    dz = (np.asarray(height(x, z + step)) - np.asarray(height(x, z - step))) / (2.0 * step)
    normals = np.stack([-dx, np.ones_like(dx), -dz], axis=-1)
    return normals / np.linalg.norm(normals, axis=-1, keepdims=True)


def relief_tint(height: Height, *, hollow: float = 0.34, crest: float = 0.2, steep: float = 0.3, warm: float = 0.06
                ) -> Callable[[Array, object], Array]:
    """A vertex colour function (points (n, 3), material) -> factors (n, 3) that multiply the ground's own colour.

    A point ``d`` metres below the mean of the ground on a ring round it is darkened by up to ``hollow`` (as a fraction of its brightness), one
    above by up to ``crest`` lighter; ``d`` is taken at each of :data:`RELIEF_RADII` and each ring has an equal say. ``steep`` darkens by that
    fraction at a slope of 0.23, and not at all below 0.03. ``warm`` shifts the colour a little toward yellow on ground above the mean of its
    surroundings and toward green below it.
    """
    def tint(points: Array, material: object) -> Array:
        x, z = points[:, 0], points[:, 2]
        h = np.asarray(height(x, z), dtype='f8')
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        lift = np.zeros(len(x))
        warmth = np.zeros(len(x))
        for radius, full in RELIEF_RADII:
            ring = np.mean([np.asarray(height(x + radius * np.cos(a), z + radius * np.sin(a))) for a in angles], axis=0)
            relative = np.clip((h - ring) / full, -1.0, 1.0)
            lift += relative / len(RELIEF_RADII)
            warmth += relative / len(RELIEF_RADII)
        slope = np.hypot(np.asarray(height(x + 1.5, z)) - np.asarray(height(x - 1.5, z)), np.asarray(height(x, z + 1.5)) - np.asarray(height(x, z - 1.5))) / 3.0
        shade = 1.0 + np.where(lift < 0.0, hollow * lift, crest * lift) - steep * np.clip((slope - 0.03) / 0.2, 0.0, 1.0)
        return np.stack([shade * (1.0 + warm * warmth), shade, shade * (1.0 - warm * warmth)], axis=1)
    return tint
