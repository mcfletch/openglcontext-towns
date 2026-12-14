"""Walking the town: building footprints as cylinders for the engine's terrain walker to be stopped by."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.biography import footprints
from openglcontext_towns.town import Town

__all__ = ['building_colliders']


def building_colliders(town: Town, *, margin: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Cylinders that fill each building's footprint: positions (n, 3) with y 0, and radii (n,).

    A building is covered by circles along its length, each as wide as the building is deep and spaced by half its radius, so
    the union has no gap a walker fits through and sticks out of the walls by at most ``margin`` and the corners.
    """
    positions: list[tuple[float, float, float]] = []
    radii: list[float] = []
    for spec in town.buildings:
        for shape in footprints(spec):
            c0, c1, _, c3 = shape
            across, into = c1 - c0, c3 - c0
            width, depth = float(np.linalg.norm(across)), float(np.linalg.norm(into))
            if width < 0.5 or depth < 0.5:
                continue
            if width >= depth:
                along, length, short, base = across / width, width, depth, c0 + into / 2.0
            else:
                along, length, short, base = into / depth, depth, width, c0 + across / 2.0
            radius = short / 2.0 + margin
            count = max(1, math.ceil((length - short) / (radius * 0.9)) + 1) if length > short else 1
            for k in range(count):
                t = 0.0 if count == 1 else k / (count - 1)
                centre = base + along * (short / 2.0 + (length - short) * t)
                positions.append((float(centre[0]), 0.0, float(centre[1])))
                radii.append(radius)
    if not positions:
        return np.zeros((0, 3)), np.zeros(0)
    return np.array(positions), np.array(radii)
