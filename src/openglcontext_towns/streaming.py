"""A town streamed to the engine as tiles: ``GeneratedTiles`` asks for a tile when the camera nears it.

A tile is a square of the plan, built at one of three levels of detail by its distance from the
camera: in full, as a walker sees it, or as walls and roofs. A tile whose distance crosses
a band's edge is made again at the new level and the old one dropped; a margin on the edge stops
a camera standing there from making and dropping the same tile.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any

import numpy as np
from OpenGLContext.loaders.tiles3d.boundingvolume import SphereBV

from openglcontext_towns.atlas import atlas_pictures
from openglcontext_towns.engine import (
    MaterialCache,
    cloth_shapes,
    river_meshes,
    scene_shapes,
    with_still_cloth,
)
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plan import TownPlan
from openglcontext_towns.reflectionzones import reflection_zone_nodes, town_water_view
from openglcontext_towns.tiles import Levels, TownGeometry

__all__ = ['TownTiles']

#: How far past a band's edge a tile must be carried before it changes band, metres.
MARGIN = 8.0
#: Distance of a tile from the camera, below which it is built in full and below which as a walker sees it.
FULL, WALKING = 0, 1


class TownTiles:
    """The generator ``GeneratedTiles`` takes: tiles of ``cell`` metres square over the town.

    ``near`` and ``mid`` are the distances from the camera within which a tile is built in full and
    at walking detail; the rest is walls and roofs. The grass beyond the town is one more tile.
    """

    APRON = ('apron',)

    def __init__(self, geometry: TownGeometry, library: MaterialLibrary, *, cell: float = 48.0,
                 near: float = 70.0, mid: float = 140.0, simulate_cloth: bool = False) -> None:
        self.geometry = geometry
        self.cell = cell
        self.near, self.mid = near, mid
        #: Whether awnings are soft bodies the physics service steps, or the draped sheets as authored.
        self.simulate_cloth = simulate_cloth
        self._cache = MaterialCache(library)
        self._lock = threading.Lock()
        self._band: dict[tuple[int, int], int] = {}
        radius = geometry.town.plan.world.radius
        self.extent = radius * 1.15

    # -- the generator the engine asks of us -------------------------------------------

    def keys_near(self, point: np.ndarray, radius: float) -> Iterable[Any]:
        yield self.APRON
        x, z = float(point[0]), float(point[2])
        reach = radius + self.cell
        c = self.cell
        for ix in range(math.floor((x - reach) / c), math.floor((x + reach) / c) + 1):
            for iz in range(math.floor((z - reach) / c), math.floor((z + reach) / c) + 1):
                cx, cz = (ix + 0.5) * c, (iz + 0.5) * c
                if abs(cx) > self.extent or abs(cz) > self.extent:
                    continue
                distance = math.hypot(cx - x, cz - z)
                if distance > radius + c * 0.7:
                    continue
                yield (ix, iz, self._band_of(ix, iz, distance))

    def bounds(self, key: Any) -> SphereBV:
        if key == self.APRON:
            return SphereBV((0.0, 0.0, 0.0), 1500.0)
        ix, iz, _ = key
        return SphereBV(((ix + 0.5) * self.cell, 0.0, (iz + 0.5) * self.cell), self.cell * 0.72 + 30.0)

    def build(self, key: Any) -> tuple[Any, list[Any]]:
        """The tile's mesh and its cloth sheets: the tile ``(ix, iz, band)``, or the apron's."""
        cloths: list[Any] = []
        if key == self.APRON:
            return self._apron(), cloths
        ix, iz, band = key
        c = self.cell
        bounds = (ix * c, iz * c, (ix + 1) * c, (iz + 1) * c)
        centre = ((ix + 0.5) * c, (iz + 0.5) * c)
        levels = (Levels(1.0e9, 1.0e9), Levels(-1.0, 1.0e9), Levels(-1.0, -1.0))[band]
        mesh = self.geometry.region(bounds, centre, levels, ground=True, props=band == FULL, apron=False, cloths=cloths)
        if band == WALKING:
            mesh = atlas_pictures(mesh, self.geometry.library)
        return mesh, cloths

    def generate(self, key: Any) -> tuple[Any, int]:
        """The tile's nodes, built on a worker thread."""
        mesh, cloths = self.build(key)
        with self._lock:
            if self.simulate_cloth:
                nodes = scene_shapes(mesh, self._cache)
                nodes.extend(cloth_shapes(cloths, self._cache, simulate=True))
            else:
                nodes = scene_shapes(with_still_cloth(mesh, cloths), self._cache)
            # one ribbon for the whole river rides with the apron tile, so no two tiles draw the same water
            rivers = (river_meshes(self.geometry.terrain, self._water_bounds(key), reflect=self.geometry.town.plan.world.reflections)
                      if key == self.APRON else [])
            from OpenGLContext.scenegraph.shape import Shape
            stretches = [Shape(geometry=river, appearance=river.appearance) for river in rivers]
            nodes.extend(stretches)
            found = town_water_view(self.geometry.town, self.geometry.terrain, self.extent) if stretches else None
            if found is not None:
                nodes.extend(reflection_zone_nodes(found[0], stretches, found[1], found[2]))
        from OpenGLContext.scenegraph.group import Group
        positions = [p.positions for p in mesh.primitives if len(p.positions)]
        nbytes = sum(a.nbytes * 3 for a in positions)
        low, high = (np.min([a.min(axis=0) for a in positions], axis=0), np.max([a.max(axis=0) for a in positions], axis=0)) \
            if positions else (np.zeros(3), np.zeros(3))
        scene = SimpleNamespace(group=Group(children=nodes), center=(low + high) / 2,
                                radius=float(np.linalg.norm(high - low)) / 2, materials={})
        return scene, nbytes

    def retell(self, plan: TownPlan, cells: set[tuple[int, int]] | None = None) -> Callable[[Any], bool]:
        """Build from ``plan`` from now on; returns the function that says which tile keys are out of date, to hand ``GeneratedTiles.invalidate``.

        ``cells`` are the ``(ix, iz)`` of the tiles the change touches (:meth:`openglcontext_towns.story.TownState.cells`), every band of each; None
        is the whole world, the grass beyond the town included. A tile being made on a worker thread when this is called finishes from the
        plan it started with, and is made again with the rest.
        """
        geometry = self.geometry.retold(plan)
        self.geometry = geometry

        def stale(key: Any) -> bool:
            if key == self.APRON:
                return cells is None
            return cells is None or (key[0], key[1]) in cells

        return stale

    # -- helpers -------------------------------------------------------------------------

    def _band_of(self, ix: int, iz: int, distance: float) -> int:
        """The band a tile is in, staying where it was until it is ``MARGIN`` metres past the edge."""
        previous = self._band.get((ix, iz))
        edges = (self.near, self.mid)
        band = sum(distance > edge for edge in edges)
        if previous is not None and previous != band:
            edge = edges[min(previous, band)]
            if abs(distance - edge) < MARGIN:
                band = previous
        self._band[(ix, iz)] = band
        return band

    def _water_bounds(self, key: Any) -> tuple[float, float, float, float]:
        """The stretch of ground a tile's river surface has to cover."""
        if key == self.APRON:
            e = self.extent + 700.0
            return (-e, -e, e, e)
        ix, iz, _ = key
        c = self.cell
        return (ix * c, iz * c, (ix + 1) * c, (iz + 1) * c)

    def _apron(self):
        builder = MeshBuilder(self.geometry._materials, cell=40.0)
        e = self.extent
        self.geometry.apron(builder, (-e, -e, e, e))
        return builder.mesh('apron')
