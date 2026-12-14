"""Grass and small flowers over the town's open ground, drawn by the engine's :class:`~OpenGLContext.scenegraph.vegetation.cover.GroundCover`.

The cover follows the camera: real clumps near it, cards beyond, scattered on a grid anchored to the world so nothing moves as the
camera does. :class:`GrassMask` says where it grows: on the grass and dry grass of the painted ground, and nowhere on a road, a
square, a building or the ground under one.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openglcontext_towns.trees import trees_directory

if TYPE_CHECKING:
    from openglcontext_towns.tiles import TownGeometry

__all__ = ['GrassMask', 'TownGround', 'grass_cover', 'cover_directory']

#: The species taken from the manifest: those with no tree canopy to grow under.
KINDS = ('grass', 'periwinkle')


class TownGround:
    """The town's graded ground as the engine's cover wants it: a height at ``(x, z)``."""

    def __init__(self, geometry: TownGeometry) -> None:
        self.geometry = geometry

    def sample(self, x: Any, z: Any) -> np.ndarray:
        return np.asarray(self.geometry.height(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')), dtype='f8')

    def height_at(self, x: float, z: float) -> float:
        """The height under one point, as the terrain walker asks for it."""
        return float(self.sample(np.array(x), np.array(z)))


class GrassMask:
    """How much grass grows at a point, 0 to 1, from the painted ground, kept by 48 m block at one metre a cell."""

    BLOCK = 48.0
    CELL = 1.0

    def __init__(self, geometry: TownGeometry) -> None:
        self.geometry = geometry
        self._blocks: dict[tuple[int, int], np.ndarray] = {}
        self._lock = threading.Lock()

    def __call__(self, x: Any, z: Any) -> np.ndarray:
        xs, zs = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        shape = np.broadcast(xs, zs).shape
        flat_x, flat_z = np.broadcast_to(xs, shape).ravel(), np.broadcast_to(zs, shape).ravel()
        out = np.zeros(len(flat_x))
        bx = np.floor(flat_x / self.BLOCK).astype(int)
        bz = np.floor(flat_z / self.BLOCK).astype(int)
        for key in {(int(a), int(b)) for a, b in zip(bx, bz)}:
            pick = (bx == key[0]) & (bz == key[1])
            raster = self._raster(*key)
            n = raster.shape[0]
            fx = np.clip((flat_x[pick] - key[0] * self.BLOCK) / self.CELL, 0.0, n - 1.001)
            fz = np.clip((flat_z[pick] - key[1] * self.BLOCK) / self.CELL, 0.0, n - 1.001)
            i, j = fx.astype(int), fz.astype(int)
            tx, tz = fx - i, fz - j
            out[pick] = (raster[j, i] * (1 - tx) * (1 - tz) + raster[j, i + 1] * tx * (1 - tz)
                         + raster[j + 1, i] * (1 - tx) * tz + raster[j + 1, i + 1] * tx * tz)
        return out.reshape(shape)

    def _raster(self, bx: int, bz: int) -> np.ndarray:
        with self._lock:
            found = self._blocks.get((bx, bz))
        if found is not None:
            return found
        n = int(self.BLOCK / self.CELL) + 2
        gx = bx * self.BLOCK + np.arange(n) * self.CELL
        gz = bz * self.BLOCK + np.arange(n) * self.CELL
        px, pz = np.meshgrid(gx, gz)
        flat_x, flat_z = px.ravel(), pz.ravel()
        weights = self.geometry.painter.weights(flat_x, flat_z)
        grass = np.clip(weights['grass'] + 0.6 * weights['dry'], 0.0, 1.0)
        road = np.clip(self.geometry.grading.sink(flat_x, flat_z) * 4.0, 0.0, 1.0)
        built = self.geometry._built_mask(flat_x, flat_z)
        result = (grass * (1.0 - road) * np.where(built, 0.0, 1.0)).reshape(n, n)
        with self._lock:
            self._blocks[(bx, bz)] = result
        return result


def cover_directory() -> Path | None:
    """The folder with the baked cover (``cover.json`` and its pictures and clumps): the forest demo's assets."""
    folder = trees_directory()
    return folder if folder is not None and (folder / 'cover.json').is_file() else None


def grass_cover(geometry: TownGeometry, directory: Path | None = None, *, density: float = 1.0) -> Any | None:
    """The engine's ground cover node for the town's open ground, or None where no baked cover is found."""
    folder = directory if directory is not None else cover_directory()
    if folder is None:
        return None
    from OpenGLContext.scenegraph.vegetation.cover import GroundCover, read_cover_manifest
    species = [s for s in read_cover_manifest(str(folder)) if s.name.startswith(KINDS) and np.size(getattr(s, 'canopy', None)) == 0]
    if not species:
        return None
    cover = GroundCover(TownGround(geometry), species, mask=GrassMask(geometry), background=True)
    cover.density_scale = density
    return cover
