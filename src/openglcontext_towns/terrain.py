"""The ground a town stands on: heights and water, as functions of position."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.noise import fractal_noise

__all__ = ['Ground', 'Terrain', 'FlatTerrain', 'RollingTerrain', 'GridTerrain', 'Calmed']

Array = np.ndarray

#: The height of the ground at (x, z): a terrain's own height function, which also takes arrays.
Ground = Callable[[float | Array, float | Array], float | Array]


class Terrain(Protocol):
    """What the generator asks of the ground."""

    def height(self, x: Array, z: Array) -> Array: ...

    def water(self, x: Array, z: Array) -> Array: ...


def slope(terrain: Terrain, x: Array, z: Array, step: float = 2.0) -> Array:
    """Rise over run at each point, by central differences."""
    dx = terrain.height(x + step, z) - terrain.height(x - step, z)
    dz = terrain.height(x, z + step) - terrain.height(x, z - step)
    return np.hypot(dx, dz) / (2 * step)


class FlatTerrain:
    """A plane at a fixed height with no water."""

    def __init__(self, level: float = 0.0) -> None:
        self.level = level

    def height(self, x: Array, z: Array) -> Array:
        return np.full(np.broadcast(x, z).shape, self.level)

    def water(self, x: Array, z: Array) -> Array:
        return np.zeros(np.broadcast(x, z).shape, dtype=bool)


#: The bed of a gorge below its water, as a fraction of the gorge's depth: a gorge's river is a fifth as deep as the gorge is.
GORGE_BED = 0.86


class RollingTerrain:
    """Hills from noise, a hill rising to one side, and an optional river along a polyline.

    The river bed is cut ``river_depth`` metres below the banks over ``river_width`` metres, and the surface of the river is
    :attr:`water_level`. The banks beside the channel are level and stand ``bank_height`` metres above the water (1.7 m, between five
    and six feet, so that a bridge deck at bank level has headroom over the water and a quay needs a flight of steps down to it); they
    blend into the hills over three times the channel's half width.

    ``gorge`` (metres, 0 for none) makes the channel a gorge: the lips stand that far above the water, the walls between them fall steeply
    from the rim and the river runs in the bottom. It replaces ``bank_height`` and ``river_depth``.
    """

    def __init__(self, seed: int = 1, *, relief: float = 14.0, scale: float = 160.0,
                 river: Array | None = None, river_width: float = 18.0, river_depth: float = 3.0, bank_height: float = 1.7,
                 tilt: tuple[float, float] = (0.0, 0.0), hill: tuple[float, float, float, float] | None = None, gorge: float = 0.0) -> None:
        if gorge > 0.0:
            bank_height, river_depth = gorge, gorge * GORGE_BED
        self.gorge = gorge
        self.seed = seed
        self.relief = relief
        self.scale = scale
        self.river = None if river is None else np.asarray(river, dtype='f8')
        self.river_width = river_width
        self.river_depth = river_depth
        self.bank_height = bank_height
        self.tilt = tilt
        self.hill = hill
        #: The height below which the ground is under water; with no river there is no standing water.
        self.water_level: float | None = -0.4 if river is not None else None

    def _banks(self, x: Array, z: Array) -> Array:
        h = (fractal_noise(self.seed, x, z, self.scale, 3) - 0.5) * 2.0 * self.relief
        h = h + self.tilt[0] * np.asarray(x) + self.tilt[1] * np.asarray(z)
        if self.gorge > 0.0:
            h = h + (self.gorge - 0.4)               # the land is a plateau at the lips, the gorge cut into it
        if self.hill is not None:
            hx, hz, radius, rise = self.hill
            h = h + rise * np.exp(-((x - hx) ** 2 + (z - hz) ** 2) / (2 * radius ** 2))
        return h

    def height(self, x: Array, z: Array) -> Array:
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        h = self._banks(x, z)
        if self.river is not None:
            shape = np.broadcast(x, z).shape
            pts = np.stack([np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()], axis=1)
            d = distance_to_polyline(pts, self.river).reshape(shape)
            half = self.river_width / 2
            # banks flatten toward the river, then the bed drops
            near = np.clip(1.0 - np.maximum(d - half, 0.0) / (half * 3.0), 0.0, 1.0)
            h = h * (1 - near) + near * (float(self.water_level or 0.0) + self.bank_height)
            bed = np.clip(1.0 - d / half, 0.0, 1.0)
            h = h - bed ** 0.6 * self.river_depth * 1.4
        return h

    def water(self, x: Array, z: Array) -> Array:
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        if self.water_level is None or self.river is None:
            return np.zeros(np.broadcast(x, z).shape, dtype=bool)
        shape = np.broadcast(x, z).shape
        pts = np.stack([np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()], axis=1)
        # standing water is the river's own channel; a hollow elsewhere stays dry
        in_channel = (distance_to_polyline(pts, self.river) < self.river_width).reshape(shape)
        return in_channel & (self.height(x, z) < self.water_level)


class Calmed:
    """``base`` with its hills flattened toward the level at ``centre``: ground that carries a village.

    Within ``inner`` metres of ``centre`` the height is ``keep`` of the way from that level to the base terrain's, and it rises to the
    base terrain's own height by ``outer`` metres. ``keep`` 0 is a level plain and 1 changes nothing.
    """

    def __init__(self, base: Terrain, centre: tuple[float, float], inner: float, outer: float, keep: float = 0.3) -> None:
        self.base = base
        self.centre = centre
        self.inner = inner
        self.outer = outer
        self.keep = keep
        self.level = float(base.height(np.array([centre[0]]), np.array([centre[1]]))[0])

    def weight(self, x: Array, z: Array) -> Array:
        """How much of the base terrain's rise over :attr:`level` is kept at each point: ``keep`` inside, 1 outside, a smooth blend between."""
        d = np.hypot(np.asarray(x, dtype='f8') - self.centre[0], np.asarray(z, dtype='f8') - self.centre[1])
        t = np.clip((d - self.inner) / max(self.outer - self.inner, 1e-6), 0.0, 1.0)
        return self.keep + (1.0 - self.keep) * t * t * (3.0 - 2.0 * t)

    def height(self, x: Array, z: Array) -> Array:
        base = np.asarray(self.base.height(x, z), dtype='f8')
        return self.level + (base - self.level) * self.weight(x, z)

    def water(self, x: Array, z: Array) -> Array:
        return self.base.water(x, z)


class GridTerrain:
    """A regular grid of heights with bilinear lookup, and water below a level."""

    def __init__(self, heights: Array, origin: tuple[float, float], cell: float, water_level: float | None = None) -> None:
        self.heights = np.asarray(heights, dtype='f8')
        self.origin = origin
        self.cell = cell
        self.water_level = water_level

    def height(self, x: Array, z: Array) -> Array:
        gx = (np.asarray(x, dtype='f8') - self.origin[0]) / self.cell
        gz = (np.asarray(z, dtype='f8') - self.origin[1]) / self.cell
        rows, cols = self.heights.shape
        gx = np.clip(gx, 0, cols - 1.001)
        gz = np.clip(gz, 0, rows - 1.001)
        ix, iz = gx.astype(int), gz.astype(int)
        fx, fz = gx - ix, gz - iz
        h = self.heights
        return ((h[iz, ix] * (1 - fx) + h[iz, ix + 1] * fx) * (1 - fz)
                + (h[iz + 1, ix] * (1 - fx) + h[iz + 1, ix + 1] * fx) * fz)

    def water(self, x: Array, z: Array) -> Array:
        if self.water_level is None:
            return np.zeros(np.broadcast(x, z).shape, dtype=bool)
        return self.height(x, z) < self.water_level


def sample_grid(func: Callable[[Array, Array], Array], bounds: tuple[float, float, float, float], cell: float) -> tuple[Array, Array, Array]:
    """Evaluate a function over a grid covering ``bounds``; returns x, z and values, each 2-D."""
    x0, z0, x1, z1 = bounds
    xs = np.arange(x0, x1 + cell, cell)
    zs = np.arange(z0, z1 + cell, cell)
    gx, gz = np.meshgrid(xs, zs)
    return gx, gz, func(gx, gz)


__all__ += ['slope', 'sample_grid', 'points_in_polygon']
