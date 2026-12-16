"""The land beyond the palisade as it is walked: the ground to the horizon, the forest's floor, the earthworks of the imperial
road and what has grown over it.

The ground is one grid whose lines run the whole way out, fine over the fields and coarser with distance, so that the tiles
drawn from it meet corner for corner. The road's corridor is cut from that grid and drawn across its own stations
(:data:`~openglcontext_towns.herotown.gatelane.imperial.COLUMNS`), meeting it along its edges. In the forest, earth and leaves
close over the paving from both sides, leaving a strip in the middle that narrows the further it goes. Metres, x east and z
south; no GL.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from openglcontext_towns.herotown.gatelane import imperial as road_plan
from openglcontext_towns.herotown.gatelane.imperial import ImperialRoad
from openglcontext_towns.herotown.gatelane.wood import CENTRE, DEPTH, Wild, wood_edge
from openglcontext_towns.herotown.trees import FAR, WALKING, HeroTrees
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.reliefshade import terrain_normals
from openglcontext_towns.rng import Stream

__all__ = ['Outland', 'outland_materials', 'forest_starts', 'grid_lines', 'NEAR_EXTENT']

Array = np.ndarray
Height = Callable[[Array, Array], Array]

#: The ground within this is drawn with the forest; beyond it is the horizon's: west, north, east, south.
NEAR_EXTENT = (-440.0, -420.0, 440.0, 476.0)
#: How far under the land its mesh is laid.
UNDER = 0.03
#: How far before its edge the forest's floor begins, and how far behind its last trees it runs on.
_FLOOR_BEFORE = 4.0
_FLOOR_BEHIND = 170.0
#: How far either side of the road, and how deep into the forest, its floor is furnished.
_FURNISHED = 22.0
_FURNISHED_DEEP = 150.0
#: Trees this near the road are drawn as trees rather than as pictures of them.
_WALKED_TREES = 17.0


def forest_starts(seed: int) -> float:
    """The z at which the road goes into the forest."""
    return CENTRE[1] + float(wood_edge(math.pi / 2.0, seed))


def outland_materials(library: MaterialLibrary) -> None:
    """Add the forest's floor, and the earth that has built up over the road."""
    library.add(library['yard_mud'].tinted('road_litter', (0.62, 0.62, 0.5)))
    library.add(library['yard_mud'].tinted('forest_floor', (0.72, 0.68, 0.52), texture='forrest_ground_01', diffuse=None, scale=2.6))


def grid_lines() -> tuple[Array, Array]:
    """The x and the z of the ground's grid lines: every 4 m over the fields, then 8, 16, 32 and 64 m apart to the horizon."""
    def outward(start: float, reaches: tuple[tuple[float, float], ...]) -> list[float]:
        at, out = start, []
        for step, far in reaches:
            while at < far:
                at += step
                out.append(at)
        return out

    east = outward(188.0, ((8.0, 420.0), (16.0, 500.0), (32.0, 640.0), (64.0, 940.0)))
    west = [-v for v in outward(192.0, ((8.0, 420.0), (16.0, 500.0), (32.0, 640.0), (64.0, 940.0)))]
    south = outward(260.0, ((8.0, 476.0), (16.0, 540.0), (32.0, 660.0), (64.0, 980.0)))
    north = [-v for v in outward(192.0, ((8.0, 420.0), (16.0, 500.0), (32.0, 640.0), (64.0, 940.0)))]
    xs = np.array(west[::-1] + list(np.arange(-192.0, 188.5, 4.0)) + east)
    zs = np.array(north[::-1] + list(np.arange(-192.0, 260.5, 4.0)) + south)
    return xs, zs


class Outland:
    """The ground outside the village over the hill ``hill``, for the town of ``seed``."""

    def __init__(self, hill: Any, seed: int) -> None:
        self.hill = hill
        self.seed = seed
        self.forest = forest_starts(seed)
        self.road = ImperialRoad(hill.bed_height, seed, self.forest)

    def height(self, x: Array, z: Array) -> Array:
        """The height of the land at (x, z), with the road's earthworks."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8'))
        return np.where(self.road.within(x, z), self.road.ground(x, z), self.hill.height(x, z))  # type: ignore[no-any-return]

    def depth(self, x: Array, z: Array) -> Array:
        """How far into the forest each (x, z) lies; negative before its edge."""
        dx, dz = np.asarray(x, dtype='f8') - CENTRE[0], np.asarray(z, dtype='f8') - CENTRE[1]
        return np.hypot(dx, dz) - wood_edge(np.arctan2(dz, dx), self.seed)  # type: ignore[no-any-return]

    def open_ground(self, x: Array, z: Array) -> Array:
        """Whether each (x, z) is painted field and meadow: before the forest and off the road."""
        return ~self.road.within(x, z) & (self.depth(x, z) <= -_FLOOR_BEFORE)  # type: ignore[no-any-return]

    # -- the ground ----------------------------------------------------------------------------------------------------

    def ground(self, mesh: MeshBuilder, land: tuple[float, float, float, float], shade: Any, *, horizon: bool) -> None:
        """The ground that the painted land of ``land`` leaves: the forest's floor and the land beyond, the part within
        :data:`NEAR_EXTENT`, or with ``horizon`` the part outside it."""
        xs, zs = grid_lines()
        cx, cz = np.meshgrid((xs[:-1] + xs[1:]) / 2.0, (zs[:-1] + zs[1:]) / 2.0)
        x0, z0, x1, z1 = NEAR_EXTENT
        near = (cx >= x0) & (cx < x1) & (cz >= z0) & (cz < z1)
        cells = ~near if horizon else near
        # what the painted land draws: the cells of its rectangle before the forest
        painted = (cx >= land[0]) & (cx < land[2]) & (cz >= land[1]) & (cz < land[3])
        cells &= ~(painted & self.open_ground(cx, cz)) & ~self.road.within(cx, cz)
        cells &= ~np.asarray(self.hill.in_band(cx, cz))
        if not cells.any():
            return
        gx, gz = np.meshgrid(xs, zs)
        points = np.stack([gx, self.hill.bed_height(gx, gz) - UNDER, gz], axis=2)
        normals = terrain_normals(self.hill.height, gx, gz)
        depth = self.depth(cx, cz)
        wooded = (depth > -_FLOOR_BEFORE) & (depth < DEPTH + _FLOOR_BEHIND)
        patches = np.sin(cx * 0.11 + 1.7) * np.sin(cz * 0.083 - 0.4) + 0.5 * np.sin(cx * 0.031 - cz * 0.047) > 0.35
        self._surfaces(mesh, shade, points, normals, (('forest_floor', cells & wooded & ~patches),
                                                      ('yard_mud', cells & wooded & patches), ('grass', cells & ~wooded)))

    def road_ground(self, mesh: MeshBuilder, shade: Any) -> None:
        """The earth of the road's corridor: the bed, shoulders, ditches and banks."""
        xs, zs = grid_lines()
        columns = road_plan.ROAD_X + np.array(road_plan.COLUMNS)
        rows = np.arange(road_plan.START, road_plan.END + 0.5, 2.0)
        gx, gz = np.meshgrid(columns, rows)
        heights = self.road.ground(gx, gz) - UNDER
        # along its edges the corridor lies on the grid's own lines, so that the two meet
        for i in (0, -1):
            x = np.full(zs.shape, columns[i])
            heights[:, i] = np.interp(rows, zs, self.hill.bed_height(x, zs) - UNDER)
            z = np.full(xs.shape, rows[i])
            heights[i, :] = np.interp(columns, xs, self.hill.bed_height(xs, z) - UNDER)
        dz = np.gradient(heights, axis=0) / np.gradient(gz, axis=0)
        dx = np.gradient(heights, axis=1) / np.gradient(gx, axis=1)
        normals = np.stack([-dx, np.ones_like(dx), -dz], axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        points = np.stack([gx, heights, gz], axis=2)
        cx, cz = np.meshgrid((columns[:-1] + columns[1:]) / 2.0, (rows[:-1] + rows[1:]) / 2.0)
        out = np.abs(cx - road_plan.ROAD_X)
        wooded = cz > self.forest - _FLOOR_BEFORE
        bed = out < road_plan.KERB
        shoulder = ~bed & (out < road_plan.SHOULDER)
        ditch = (out > road_plan.SHOULDER) & (out < road_plan.BANK)
        self._surfaces(mesh, shade, points, normals, (
            ('road_gravel', bed), ('road_earth', shoulder), ('forest_floor', wooded & (out > road_plan.SHOULDER)),
            ('dirt_dark', ~wooded & ditch), ('grass', ~wooded & (out > road_plan.BANK))))

    def _surfaces(self, mesh: MeshBuilder, shade: Any, points: Array, normals: Array,
                  choices: tuple[tuple[str, Array], ...]) -> None:
        saved = mesh.color
        mesh.color = shade
        for name, cells in choices:
            if cells.any():
                scale = mesh.materials[name].scale
                mesh.surface(name, points, normals, points[:, :, [0, 2]] / scale, cells=cells)
        mesh.color = saved

    # -- what has grown over the road ----------------------------------------------------------------------------------

    def _visible(self, z: Array) -> Array:
        """The width of paving the forest has left bare at ``z``."""
        deep = self.forest
        return np.interp(z, [deep - 10.0, deep, deep + 30.0, deep + 90.0, road_plan.END], [6.6, 5.0, 2.8, 1.5, 0.8])  # type: ignore[no-any-return]

    def overgrowth(self, mesh: MeshBuilder, z0: float, z1: float) -> None:
        """Earth and leaf litter lying over the paving from each side, their ragged edge leaving the middle bare."""
        start = max(z0, self.forest - 10.0)
        end = min(z1, road_plan.END - 4.0)
        if end <= start:
            return
        rows = np.arange(start, end + 0.01, 0.8)
        phase = Stream(self.seed, 'outland', 'litter')
        for side in (-1.0, 1.0):
            a, b, c = (phase.child(int(side), k).uniform(0.0, math.tau) for k in range(3))
            ragged = 0.3 * np.sin(rows * 0.83 + a) + 0.24 * np.sin(rows * 2.3 + b) + 0.34 * np.sin(rows * 0.21 + c)
            inner = np.maximum(self._visible(rows) / 2.0 + ragged * np.clip((rows - self.forest + 6.0) / 20.0, 0.2, 1.0), 0.0)
            columns = [inner, inner + 0.22, inner + 0.6]
            for fixed in (road_plan.KERB + 0.2, road_plan.SHOULDER + 0.1, 4.4):
                columns.append(np.maximum(columns[-1] + 0.02, fixed))
            out = np.stack(columns, axis=1)
            gx = road_plan.ROAD_X + side * out
            gz = np.broadcast_to(rows[:, None], out.shape)
            heights = self.road.surface(gx, gz) + np.where((out > road_plan.HALF - 0.15) & (out < road_plan.KERB + 0.25), 0.11, 0.05)
            heights[:, 0] = self.road.surface(gx[:, 0], rows) + 0.012
            heights[:, -1] = self.road.surface(gx[:, -1], rows) - 0.02
            points = np.stack([gx, heights, gz], axis=2)
            if side < 0:
                points = points[:, ::-1]
            dz = np.gradient(points[:, :, 1], 0.8, axis=0)
            normals = np.stack([np.zeros_like(dz), np.ones_like(dz), -dz], axis=2)
            normals /= np.linalg.norm(normals, axis=2, keepdims=True)
            inside = np.zeros((len(rows) - 1, out.shape[1] - 1), dtype=bool)
            inside[:, :2] = True
            if side < 0:
                inside = inside[:, ::-1]
            for name, cells in (('road_litter', inside), ('forest_floor', ~inside)):
                scale = mesh.materials[name].scale
                mesh.surface(name, points, normals, points[:, :, [0, 2]] / scale, cells=cells)

    def verges(self, mesh: MeshBuilder, trees: HeroTrees | None, z0: float, z1: float) -> None:
        """Grass in the joints of the paving and rank in the ditches beside it."""
        if not trees:
            return
        rng = np.random.default_rng(Stream(self.seed, 'outland', 'verges', int(z0)).integer(0, 2 ** 31 - 1))

        def tufts(count: int, near: float, far: float, low: float, high: float, scale: tuple[float, float]) -> None:
            z = rng.uniform(max(low, road_plan.PAVED), min(high, road_plan.END - 10.0), count)
            x = road_plan.ROAD_X + rng.choice((-1.0, 1.0), count) * rng.uniform(near, far, count)
            if count:
                trees.tufts(mesh, x, np.asarray(self.road.surface(x, z)) - 0.02, z, rng.uniform(*scale, count),
                            rng.uniform(0.0, math.pi, count), rng.uniform(0.0, 1.0, count))

        span = z1 - max(z0, road_plan.PAVED)
        if span <= 0:
            return
        # in the joints, low enough to walk through
        tufts(int(span * 2.2), 0.0, road_plan.HALF, z0, z1, (0.12, 0.3))
        tufts(int(span * 9.0), road_plan.KERB, road_plan.BANK, z0, z1, (0.5, 1.15))
        if z1 > self.forest:
            deep = max(z0, self.forest)
            tufts(int((z1 - deep) * 2.0), 1.9, road_plan.HALF, deep, z1, (0.35, 0.7))
            # along the ragged edge of the built-up earth
            count = int((z1 - deep) * 5.0)
            z = rng.uniform(deep, min(z1, road_plan.END - 10.0), count)
            out = np.clip(self._visible(z) / 2.0 + rng.uniform(-0.15, 0.6, count), 0.55, road_plan.HALF + 0.3)
            x = road_plan.ROAD_X + rng.choice((-1.0, 1.0), count) * out
            trees.tufts(mesh, x, np.asarray(self.road.surface(x, z)) + 0.01, z, rng.uniform(0.22, 0.6, count),
                        rng.uniform(0.0, math.pi, count), rng.uniform(0.0, 1.0, count))

    # -- the forest's floor --------------------------------------------------------------------------------------------

    def walked(self, tree: Wild) -> bool:
        """Whether a tree stands near enough the road to be drawn as a tree."""
        return (abs(tree.x - road_plan.ROAD_X) < _WALKED_TREES and road_plan.PAVED < tree.z < self.forest + _FURNISHED_DEEP)

    def plant(self, mesh: MeshBuilder, trees: HeroTrees, wild: list[Wild], *, walked: bool) -> None:
        """The forest's trees: those beside the road as trees, or all the others as pictures of them."""
        for tree in wild:
            if self.walked(tree) == walked:
                trees.plant(mesh, self.height, tree.species, tree.x, tree.z, tree.yaw, tree.height, tree.variant,
                            WALKING if walked else FAR)

    def floor(self, mesh: MeshBuilder, trees: HeroTrees | None) -> None:
        """Undergrowth, stones, roots and fallen boughs on the forest's floor either side of the road."""
        stream = Stream(self.seed, 'outland', 'floor')
        rng = np.random.default_rng(stream.integer(0, 2 ** 31 - 1))
        low, high = self.forest - 8.0, self.forest + _FURNISHED_DEEP

        def places(count: int, near: float, far: float) -> tuple[Array, Array]:
            z = rng.uniform(low, min(high, road_plan.END - 6.0), count)
            x = road_plan.ROAD_X + rng.choice((-1.0, 1.0), count) * (near + (far - near) * rng.uniform(0.0, 1.0, count) ** 1.4)
            return x, z

        if trees:
            x, z = places(3600, road_plan.KERB + 0.4, _FURNISHED)
            trees.tufts(mesh, x, np.asarray(self.height(x, z)) - 0.05, z, rng.uniform(0.6, 1.7, len(x)),
                        rng.uniform(0.0, math.pi, len(x)), rng.uniform(0.0, 1.0, len(x)))
            x, z = places(70, road_plan.BANK, _FURNISHED)
            for k, (px, pz) in enumerate(zip(x, z)):
                trees.plant(mesh, self.height, 'maple', float(px), float(pz), float(rng.uniform(0.0, math.tau)),
                            float(rng.uniform(1.2, 2.6)), k, WALKING)
        x, z = places(520, 1.9, _FURNISHED * 0.7)
        size = rng.uniform(0.07, 0.24, len(x)) + np.where(np.abs(x - road_plan.ROAD_X) > road_plan.BANK, rng.uniform(0.0, 0.3, len(x)), 0.0)
        for k, (px, pz, r) in enumerate(zip(x, z, size)):
            _rock(mesh, np.array([px, float(self.road.surface(px, pz)) + r * 0.15, pz]), float(r), rng,
                  'road_stone_moss' if k % 3 else 'road_stone_dark')
        self._roots(mesh, rng)
        self._boughs(mesh, rng)

    def _roots(self, mesh: MeshBuilder, rng: np.random.Generator) -> None:
        """Roots run out from under the trees, across the shoulder and between the stones."""
        z = self.forest - 2.0
        while z < min(self.forest + _FURNISHED_DEEP, road_plan.END - 10.0):
            side = float(rng.choice((-1.0, 1.0)))
            reach = float(np.clip(self._visible(np.array(z)) / 2.0 - rng.uniform(-0.2, 0.5), 0.7, road_plan.HALF + 0.3))
            out = np.linspace(rng.uniform(4.8, 6.5), reach, 9)
            along = z + np.cumsum(rng.uniform(-0.28, 0.3, len(out)))
            x = road_plan.ROAD_X + side * out
            thick = np.linspace(rng.uniform(0.09, 0.15), 0.015, len(out))
            y = self.road.surface(x, along) + thick * 0.25
            _limb(mesh, np.stack([x, y, along], axis=1), thick, 'oak_dark')
            z += float(rng.uniform(1.6, 5.0))

    def _boughs(self, mesh: MeshBuilder, rng: np.random.Generator) -> None:
        """Fallen trunks and boughs lying off the road."""
        for _ in range(34):
            z = float(rng.uniform(self.forest - 4.0, min(self.forest + _FURNISHED_DEEP, road_plan.END - 10.0)))
            side = float(rng.choice((-1.0, 1.0)))
            x = road_plan.ROAD_X + side * float(rng.uniform(6.5, 18.0))
            yaw, length = float(rng.uniform(0.0, math.pi)), float(rng.uniform(2.0, 5.0))
            t = np.linspace(-0.5, 0.5, 5) * length
            px, pz = x + math.cos(yaw) * t, z + math.sin(yaw) * t
            keep = np.abs(px - road_plan.ROAD_X) > road_plan.SHOULDER + 0.4
            if keep.sum() < 3:
                continue
            px, pz = px[keep], pz[keep]
            thick = np.linspace(rng.uniform(0.16, 0.32), 0.1, len(px))
            y = np.asarray(self.height(px, pz)) + thick * 0.7
            _limb(mesh, np.stack([px, y, pz], axis=1), thick, 'oak_weathered')


def _rock(mesh: MeshBuilder, centre: Array, size: float, rng: np.random.Generator, material: str) -> None:
    """A rough stone: an octahedron pushed about."""
    points = np.array([(1, 0, 0), (-1, 0, 0), (0, 0.6, 0), (0, -0.5, 0), (0, 0, 1), (0, 0, -1)], dtype='f8')
    points = centre + (points * rng.uniform(0.7, 1.35, (6, 1)) + rng.uniform(-0.25, 0.25, (6, 3))) * size
    faces = points[np.array([(2, 4, 0), (2, 0, 5), (2, 5, 1), (2, 1, 4), (3, 0, 4), (3, 5, 0), (3, 1, 5), (3, 4, 1)])]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    uvs = np.stack([faces[:, :, 0] + faces[:, :, 2], faces[:, :, 1]], axis=2) / mesh.materials[material].scale
    mesh.triangles(material, faces.reshape(-1, 3), np.repeat(normals, 3, axis=0), uvs.reshape(-1, 2), np.arange(24).reshape(8, 3))


def _limb(mesh: MeshBuilder, path: Array, radius: Array, material: str, sides: int = 6) -> None:
    """A tapering round limb along ``path`` (n, 3)."""
    along = np.gradient(path, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
    across = np.cross(along, (0.0, 1.0, 0.0))
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
    up = np.cross(across, along)
    angle = np.arange(sides) * math.tau / sides
    spoke = np.cos(angle)[None, :, None] * across[:, None] + np.sin(angle)[None, :, None] * up[:, None]
    rings = path[:, None] + spoke * radius[:, None, None]
    k = (np.arange(sides) + 1) % sides
    faces = np.concatenate([np.stack(tri, axis=2).reshape(-1, 3, 3) for tri in
                            ((rings[:-1], rings[1:], rings[1:, k]), (rings[:-1], rings[1:, k], rings[:-1][:, k]))])
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    uvs = np.stack([faces[:, :, 0] + faces[:, :, 2], faces[:, :, 1]], axis=2) / mesh.materials[material].scale
    mesh.triangles(material, faces.reshape(-1, 3), np.repeat(normals, 3, axis=0), uvs.reshape(-1, 2),
                   np.arange(len(faces) * 3).reshape(-1, 3))
