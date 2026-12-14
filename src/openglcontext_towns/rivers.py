"""Where a river runs, for water the engine draws: a course of world points and the width the water covers at each."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.geometry import resample_polyline

__all__ = ['river_course']


def river_course(terrain: object, bounds: tuple[float, float, float, float], *, step: float = 8.0,
                 reach: float = 24.0) -> tuple[np.ndarray, np.ndarray] | None:
    """The river's course across ``bounds`` as ``(points, widths)``, or None where it does not cross them.

    ``points`` are (x, y, z) at the water level every ``step`` metres, with the stretch just past each edge so
    neighbouring regions' ribbons meet. ``widths`` are the metres of water across the flow at each point, found by
    looking at where the ground is wet. ``terrain`` is a terrain with a ``river`` polyline and a ``water_level``.
    """
    river = getattr(terrain, 'river', None)
    level = getattr(terrain, 'water_level', None)
    if river is None or level is None:
        return None
    line = resample_polyline(np.asarray(river, dtype='f8'), step)
    x0, z0, x1, z1 = bounds
    inside = (line[:, 0] > x0 - reach) & (line[:, 0] < x1 + reach) & (line[:, 1] > z0 - reach) & (line[:, 1] < z1 + reach)
    if inside.sum() < 2:
        return None
    first, last = int(np.argmax(inside)), len(inside) - 1 - int(np.argmax(inside[::-1]))
    line = line[max(first - 1, 0):last + 2]
    direction = np.gradient(line, axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    across = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    reach_across = float(getattr(terrain, 'river_width', 20.0)) * 1.3
    offsets = np.arange(-reach_across, reach_across + 0.5, 1.0)
    widths = np.empty(len(line))
    for i, (p, n) in enumerate(zip(line, across)):
        pts = p[None, :] + offsets[:, None] * n[None, :]
        wet = terrain.water(pts[:, 0], pts[:, 1])  # type: ignore[attr-defined]  # the terrain protocol's own method
        widths[i] = (float(offsets[wet].max() - offsets[wet].min()) + 2.0) if wet.any() else 0.0
    points = np.column_stack([line[:, 0], np.full(len(line), float(level)), line[:, 1]])
    return points, widths
