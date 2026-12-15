"""A town as geometry: buildings, ways, ground and landmarks, built in regions at a chosen level of detail.

:class:`TownGeometry` builds the part of a :class:`~openglcontext_towns.town.Town` inside a rectangle. Each
building is built at the detail its distance from the viewer asks for: all of it near, the parts a
person can see from fifty metres at mid distance, and walls and a roof beyond that.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
from opengl_extrusions import Mesh

from openglcontext_towns.alleys import covered_lane, lane_bridge
from openglcontext_towns.biography import BuildingSpec, footprints
from openglcontext_towns.church import build_church, church_origin, church_proportions
from openglcontext_towns.cloth import ClothSheet
from openglcontext_towns.components import Component, ComponentCache, fingerprint
from openglcontext_towns.compose import build_building
from openglcontext_towns.dressing import ground_color, meadow_color
from openglcontext_towns.elevation import VIEWS, write_view
from openglcontext_towns.fortifications import (
    CLOCK_GATE_HALF,
    GATEHOUSE_HALF,
    WALL_HEIGHT,
    clock_gate,
    gatehouse,
    keep,
    town_hall,
    wall_run,
    wall_stair,
    wall_tower,
)
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.geometry import centroid, distance_to_polyline, point_in_polygon, points_in_polygon
from openglcontext_towns.grime import grime_mesh
from openglcontext_towns.groundtex import BLOCK, GroundPainter
from openglcontext_towns.interior import build_interior
from openglcontext_towns.landmarks import bunting, market_square
from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder, rotation_y
from openglcontext_towns.nightlight import LAMP, WINDOW, Emitter, light_mesh
from openglcontext_towns.plan import TownPlan
from openglcontext_towns.plants import PlantCatalogue, place_plant
from openglcontext_towns.props import barrel, crate
from openglcontext_towns.rng import Stream
from openglcontext_towns.roadmesh import mesh_roads
from openglcontext_towns.roads import SINK, RoadGrading, way_widths
from openglcontext_towns.scenery import embankment, lamp_post, plank_walk, planter, rock_cluster, ruin
from openglcontext_towns.storyprops import barricade, gibbet
from openglcontext_towns.town import Town
from openglcontext_towns.trees import TreeCatalogue
from openglcontext_towns.vecmath import cross
from openglcontext_towns.waterworks import barge, boat, bridge, wharf
from openglcontext_towns.yards import (
    FOOTPATH_RISE,
    block_square,
    dress_lot,
    dress_yard,
    footpath,
    plant_tree,
    pocket_square,
    steps,
)

__all__ = ['TownGeometry', 'Levels']

#: How far a road's middle stands above its edges, metres, by kind of way.
CROWN = {'main': 0.10, 'street': 0.08, 'lane': 0.04, 'wall': 0.06}
UP = np.array([0.0, 1.0, 0.0])
WAY_MATERIAL = {'main': 'cobble_warm', 'street': 'cobble_warm', 'lane': 'dirt_dark', 'wall': 'dirt_dark'}


#: The country round the town is one painted image this many metres each way of the origin.
FAR_EXTENT = 1200

#: How crooked a style's buildings stand: the lean and wobble that old timber settles into.
IRREGULARITY = {'fantasy': 2.2, 'german': 1.7, 'english': 1.5, 'breton': 1.3, 'italian': 1.2}

#: The share of plots without a building that are put to use as a garden, an orchard or a work yard; the rest are left to ruin or scrub.
LOT_USED = 0.9

#: The ways that have trees in their verge, and the share of the places along each that has one.
LANE_TREES = {'main': 0.35, 'street': 0.35, 'lane': 0.15}

#: The height of a roofed-over lane's ceiling above the lane, metres.
COVERED_CLEARANCE = 2.6

#: How far a bridge's roadway stands above the road's centre where they meet, metres: over the crown of a main street.
BRIDGE_LIFT = 0.14
#: How far behind a quay's shore point the ground is searched for the top of its bank, and how low that bank may stand over the water, metres,
#: before a walled town leaves the quay out.
QUAY_BANK_REACH = 6.0
LOW_BANK = 1.0

#: The width of a bridge with houses on it: a 5 m roadway and houses up to 4.7 m deep on each side, with a little to spare.
BRIDGE_HOUSE_WIDTH = 15.0

#: Ground within this many metres of a street or lane is trodden earth; the rest is grass.
BARE_BESIDE_WAYS = 3.5

#: Where the viewer is: one (x, z), or several for a path or a set of cameras.
Focus = tuple[float, float] | Sequence[tuple[float, float]]


@dataclass(frozen=True)
class Levels:
    """How far from the viewer each level of detail is used, in metres."""

    near: float = 70.0
    mid: float = 190.0


#: The detail from which a house is one painted massing model, its framing, shutters and doors a picture on the wall: past the near level.
MASSING_DETAIL = 1

#: How long a piece of the town wall is built at a time, metres at most: a run that meets open water stops at the piece before it.
WALL_PIECE = 8.0
#: How far a wall tower stands from the side of a gatehouse at the least, metres: a tower is 3.6 m in radius with a battlemented ring beyond it.
GATE_CLEARANCE = 7.0
#: How far above the street a string of bunting is tied to the walls either side of it, metres.
FESTOON_HEIGHT = 4.8

#: The cell a building's quads are cut to at each detail, so a placed building bends as one built in place does.
CELLS = (1.0, 4.0, 40.0)


class TownGeometry:
    """Builds the geometry of a town, by region."""

    #: A vertex colour function for the apron's grass (points, material) -> factors (n, 3), or None for the picture as it is.
    apron_tint: Callable[[np.ndarray, object], np.ndarray] | None = None

    def __init__(self, town: Town, library: MaterialLibrary, plants: PlantCatalogue | None = None,
                 trees: TreeCatalogue | None = None, component_directory: Path | None = None) -> None:
        self.town = town
        self.library = library
        self._component_directory = component_directory
        #: The engine's baked shrubs and flowers; their materials join the library before it is copied below.
        self.plants = plants if plants is not None else PlantCatalogue(library)
        self.trees = trees if trees is not None else TreeCatalogue(library)
        #: Water drawn as flat cells in the mesh. A river is left to the engine's water ribbon (see ``engine.river_mesh``).
        self._reserved: list[np.ndarray] | None = None
        self._footprint_index: dict[tuple[int, int], list[tuple[BuildingSpec, np.ndarray]]] | None = None
        self._flat_water = getattr(town.terrain, 'river', None) is None
        #: The paved width of each kind of way in this town.
        self.way_width = way_widths(town.plan.world.crowding)
        halves = [self.way_width.get(kind, 5.0) / 2 for _i, kind, pts in town.streets.lines if kind != 'edge' for _ in _resample(pts, 3.0)]
        halves += [self.way_width['lane'] / 2 for block in town.blocks for lane in block.lanes for _ in _resample(np.array(lane), 3.0)]
        #: How wide each of ``_ways``' points' road is, from its middle to its edge.
        self._way_halves = np.array(halves)
        self._ways = np.concatenate([_resample(pts, 3.0) for _i, kind, pts in town.streets.lines if kind != 'edge']
                                    + [_resample(np.array(lane), 3.0) for block in town.blocks for lane in block.lanes])
        lines = [(kind, pts) for _i, kind, pts in town.streets.lines if kind != 'edge']
        lines += [('lane', np.array([a, b])) for block in town.blocks for a, b in block.lanes]
        #: Each road's level, and the ground made to follow it.
        self.grading = RoadGrading(town.terrain.height, town.terrain.water, lines, self.way_width, pads=self._pads())
        self.painter = GroundPainter(library.textures, town.seed, self._ways, self._built_mask, crowding=self._crowding_at)
        self.terrain = town.terrain
        self.seed = town.seed
        squalor, darkness = town.plan.world.grime
        #: How jumbled the market's stalls are: they stand crooked and strewn with crates in a squalid town and in a dark one.
        self._jumble = max(squalor, 0.6 * darkness)
        self._materials = {name: library[name] for name in library._materials}
        #: Parts built once and placed wherever they stand: buildings, stalls, barrels, leaf clumps, lamp posts, planters. With a
        #: ``component_directory`` they are kept on disk, so a second run reads them instead of building them.
        self.components = ComponentCache(self._materials, component_directory)
        self._pictures = threading.RLock()
        self._pictured: set[str] = set()
        # make the stages once, before any worker thread asks
        _ = town.buildings, town.streets, town.blocks

    def retold(self, plan: TownPlan) -> TownGeometry:
        """The geometry of ``plan`` on this town's terrain, sharing this one's library, plants, trees and built parts: what a story's edits to the
        plan ask for, with the buildings and props that did not change taken from the cache instead of made again."""
        geometry = TownGeometry(Town(plan, self.town.terrain), self.library, self.plants, self.trees, self._component_directory)
        geometry.components = self.components
        return geometry

    def height(self, x: float | np.ndarray, z: float | np.ndarray) -> np.ndarray:
        """The ground's height, with every road cut or filled to its level (:class:`~openglcontext_towns.roads.RoadGrading`)."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        return self.terrain.height(x, z) + self.grading.delta(x, z)

    def _builder(self, cell: float) -> MeshBuilder:
        return MeshBuilder(self._materials, cell=cell, components=self.components)

    # -- one building ---------------------------------------------------------

    def floor_level(self, spec: BuildingSpec) -> tuple[float, float]:
        """The height of the building's ground floor, and how far its footing goes down to the ground."""
        h = spec.house
        o = np.array(spec.origin)
        c, s = math.cos(spec.yaw), math.sin(spec.yaw)
        x_axis = np.array([c, -s])
        z_axis = np.array([s, c])
        corners = np.array([o, o + x_axis * h.width, o - z_axis * h.depth, o + x_axis * h.width - z_axis * h.depth])
        heights = self.height(corners[:, 0], corners[:, 1])
        base = float(np.mean(heights[:2]))
        if spec.plot is not None and spec.plot.kind in ('main', 'street'):
            base += FOOTPATH_RISE
        return base, max(0.0, base - float(heights.min())) + 0.12

    def interior(self, mesh: MeshBuilder, spec: BuildingSpec) -> None:
        """The rooms of ``spec`` placed where its exterior stands."""
        base, _ = self.floor_level(spec)
        c, s = math.cos(spec.yaw), math.sin(spec.yaw)
        # local x runs along (c, -s) and local z along (s, c) in world (x, z)
        matrix = np.array([[c, 0.0, s, spec.origin[0]], [0.0, 1.0, 0.0, base], [-s, 0.0, c, spec.origin[1]], [0.0, 0.0, 0.0, 1.0]])
        for primitive in build_interior(spec, self.library, self.seed).primitives:
            mesh.add_primitive(primitive.extras['material'], primitive, matrix)

    def house_component(self, spec: BuildingSpec, detail: int, drop: float) -> Component:
        """The building's own build at ``detail``, in its own frame: its walls, roof and volumes with their weathering, without the footpath
        or the yard. ``drop`` is how far its footing goes down to the ground. Built once for each distinct description."""
        h = spec.house
        house = replace(h, foundation=math.ceil(drop / 0.25) * 0.25)
        irregularity = IRREGULARITY.get(self.town.plan.world.style, 1.4)
        wear = round(spec.wear, 3)
        squalor, soot = self.town.plan.world.grime
        identity = fingerprint(house, wear, irregularity, squalor, soot)
        if detail >= MASSING_DETAIL:
            # the medium and far builds wear pictures of the full build's walls, named for the full build they are made from
            pictures = self._wall_pictures(spec, identity, drop)
            house = replace(house, pictures=pictures)
            identity = fingerprint(house, wear, irregularity, squalor, soot)
        size = (house.width, house.depth)

        def make(frame: Frame) -> None:
            stream = Stream(self.seed, 'build', identity)
            weathering = Weathering(stream.child('age'), age=wear, height=sum(house.storeys), size=size, irregularity=irregularity,
                                    squalor=squalor, soot=soot)
            local = Frame(frame.mesh, (0.0, 0.0, 0.0), 0.0, weathering, detail=detail)
            frame.mesh.uv_offset = (stream.uniform(0, 9), stream.uniform(0, 9))
            # every level of detail is built under the weathering: the dirt darkens the colours and the lean bends the walls, so a
            # tile that refines does not change a house's tone or its outline
            with local.active():
                build_building(local, house, stream, massing=detail >= MASSING_DETAIL)
            frame.mesh.uv_offset = (0.0, 0.0)

        return self.components.get(('house', detail, identity), make, detail=detail, cell=CELLS[detail])

    def _wall_pictures(self, spec: BuildingSpec, name: str, drop: float) -> str:
        """``name``, with the pictures of the walls of the full build of ``spec`` made and registered as the materials ``front_<name>`` and the like
        (:mod:`openglcontext_towns.elevation`). The front always has one; the back and the sides do where the building is one block, since a wing or a
        gable bay would be in the picture of a wall it does not stand on. A picture is made the first time a process asks for it and kept beside
        the library's textures, where a medium build read from the component cache finds it, and made again by the next process, so a change to the
        full build or to the renderer shows in the pictures without any being left stale."""
        if name in self._pictured:
            return name
        with self._pictures:
            if name in self._pictured:
                return name
            h = spec.house
            house = replace(h, foundation=math.ceil(drop / 0.25) * 0.25)
            arrays = self.house_component(spec, 0, drop).arrays
            height = sum(house.storeys)
            composed = h.wing > 0.0 or h.cross_wing > 0.0 or h.annex_depth > 0.8 or h.front_gable > 0.0 or bool(h.turret)
            spans = {'front': (0.0, house.width), 'back': (0.0, house.width), 'left': (-house.depth, sum(house.jetty)), 'right': (-house.depth, sum(house.jetty))}
            for view in ('front',) if composed else VIEWS:
                material = '%s_%s' % (view, name)
                write_view(self.library.textures / ('%s_diff.png' % material), arrays, self.library, view, spans[view], height)
                if material not in self.library:
                    picture = Material(material, texture=material, scale=1.0, metallic=0.0, roughness=0.9)
                    self.library.add(picture)
                    self._materials[material] = picture
            self._pictured.add(name)
        return name

    def building(self, mesh: MeshBuilder, spec: BuildingSpec, detail: int) -> None:
        """Build one building into ``mesh`` at ``detail``.

        The building is made in its own frame, once for each distinct description (its house, its age, its style, the detail), and
        placed where it stands; the footpath and the yard, which follow the ground, are made in place.
        """
        o = np.array(spec.origin)
        base, drop = self.floor_level(spec)
        component = self.house_component(spec, detail, drop)
        matrix = np.eye(4)
        matrix[:3, :3] = rotation_y(spec.yaw)
        matrix[:3, 3] = (float(o[0]), base, float(o[1]))
        mesh.place(component, matrix)
        if detail < 2:
            footpath(mesh, spec, self.height)
            dress_yard(mesh, spec, self.height, detail, self.seed, self.plants, self.trees, base)

    # -- ground and ways ---------------------------------------------------------

    def _pads(self) -> list[np.ndarray]:
        """The outlines of the squares the ground is made flat under: the market, with a margin for its kerb."""
        pads = []
        for f in self.town.plan.features:
            if f.kind != 'market':
                continue
            half = np.array(f.size) / 2 + 0.5
            c, s = math.cos(f.angle), math.sin(f.angle)
            corners = np.array([[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]])
            pads.append(corners @ np.array([[c, s], [-s, c]]) + np.array(f.position))
        return pads

    def _reserved_at(self, x: float, z: float) -> bool:
        """Whether the point is on ground the plan keeps for a landmark, the market or an open reserve, where nothing is planted."""
        if self._reserved is None:
            self._reserved = self.town.reserved_polygons()
        point = np.array([[x, z]])
        return any(bool(points_in_polygon(point, polygon)[0]) for polygon in self._reserved)

    def _on_road(self, x: float, z: float) -> bool:
        """Whether the point is on a road's surface or within a metre of its edge."""
        return bool(self.grading.sink(np.array(x), np.array(z)) > 0.02)

    def _crowding_at(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """How crowded the ground is at each point, 0 open to 1 packed, and 0 outside the wall: the country is never paved."""
        points = np.stack([np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')], axis=1)
        if self.town.plan.world.crowding <= 0.0 and not any(zone.kind == 'thieves' for zone in self.town.plan.zones):
            return np.zeros(len(points))
        return self.town.fields.crowding_at(points) * points_in_polygon(points, self.town.streets.boundary)

    def _built_mask(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Whether each of the points stands on a building's footprint (and its rear wing)."""
        inside = np.zeros(len(x), dtype=bool)
        if not len(x):
            return inside
        lo, hi = np.array([x.min() - 12.0, z.min() - 12.0]), np.array([x.max() + 12.0, z.max() + 12.0])
        for spec in self.town.buildings:
            o = np.array(spec.origin)
            if not (lo[0] <= o[0] <= hi[0] and lo[1] <= o[1] <= hi[1]):
                continue
            h = spec.house
            c, s = math.cos(spec.yaw), math.sin(spec.yaw)
            dx, dz = x - o[0], z - o[1]
            local_x = dx * c - dz * s
            local_z = dx * s + dz * c
            depth = h.depth + (h.wing_depth if h.wing > 0 else 0.0)
            inside |= (local_x >= -0.3) & (local_x <= h.width + 0.3) & (local_z <= 0.3) & (local_z >= -depth - 0.3)
        return inside

    def ground(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], cell: float = 2.0) -> None:
        """The ground over ``bounds`` draped on the terrain, each block of it painted as a patchwork of earth, grass, gravel and leaves."""
        x0, z0, x1, z1 = bounds
        block = BLOCK
        for bx in range(math.floor(x0 / block), math.ceil(x1 / block)):
            for bz in range(math.floor(z0 / block), math.ceil(z1 / block)):
                name = self.painter.paint(bx, bz)
                if name not in self._materials:
                    material = Material(name, texture=name, scale=block, metallic=0.0, roughness=0.95)
                    self.library.add(material)
                    self._materials[name] = material
                mesh.materials[name] = self._materials[name]
                n = int(round(block / cell))
                xs = bx * block + np.arange(n + 1) * (block / n)
                zs = bz * block + np.arange(n + 1) * (block / n)
                gx, gz = np.meshgrid(xs, zs)
                heights = self.height(gx, gz) - 0.03 - SINK * self.grading.sink(gx, gz)
                saved = mesh.color
                mesh.color = None
                for j in range(n):
                    for i in range(n):
                        cx, cz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
                        if not (x0 <= cx < x1 and z0 <= cz < z1):
                            continue
                        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                        pts = [np.array([xs[a], heights[b, a], zs[b]]) for a, b in corners]
                        uv = [((xs[a] - bx * block) / block, (zs[b] - bz * block) / block) for a, b in corners]
                        mesh.quad(name, pts[0], pts[3], pts[2], pts[1], cell=40.0, uv=[uv[0], uv[3], uv[2], uv[1]])
                mesh.color = saved

    def ground_cover(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels,
                     cell: float = 4.0) -> None:
        """Flowers and shrubs scattered on the town's open grass near the viewer, away from the ways and the buildings."""
        flowers, shrubs = self.plants.species('flower'), self.plants.species('shrub')
        if not flowers:
            return
        x0, z0, x1, z1 = bounds
        ways = self._ways
        for iz in range(math.floor(z0 / cell), math.ceil(z1 / cell)):
            for ix in range(math.floor(x0 / cell), math.ceil(x1 / cell)):
                cx, cz = (ix + 0.5) * cell, (iz + 0.5) * cell
                if _distance(focus, cx, cz) > levels.near + 25.0:
                    continue
                s = Stream(self.seed, 'cover', ix, iz)
                if s.uniform() < 0.35:
                    continue
                for k in range(3):
                    p = s.child('p', k)
                    x, z = cx + p.uniform(-cell / 2, cell / 2), cz + p.uniform(-cell / 2, cell / 2)
                    if not (x0 <= x < x1 and z0 <= z < z1):
                        continue
                    if float(np.min(np.hypot(ways[:, 0] - x, ways[:, 1] - z) - self._way_halves)) < BARE_BESIDE_WAYS:
                        continue
                    if self.town.building_at(x, z) is not None or bool(self.terrain.water(np.array([x]), np.array([z]))[0]) or self._reserved_at(x, z) or self._on_road(x, z):
                        continue
                    if not points_in_polygon(np.array([[x, z]]), self.town.streets.boundary)[0]:
                        continue
                    if p.child('crowd').uniform() < float(self._crowding_at(np.array([x]), np.array([z]))[0]) ** 0.5:
                        continue
                    big = shrubs and p.uniform() < 0.08
                    species = p.choice(shrubs) if big else p.choice(flowers)
                    scale = p.uniform(0.7, 1.0) * 0.9 / species.height if big else p.uniform(1.8, 3.2)
                    place_plant(mesh, species, x, float(self.height(x, z)), z, p, scale=scale, cards=2)

    def apron(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], reach: float = 700.0, cell: float = 20.0) -> None:
        """Coarse grass from ``bounds`` out to ``reach`` metres beyond it, so the ground meets the horizon."""
        x0, z0, x1, z1 = bounds
        def axis(lo: float, hi: float) -> np.ndarray:
            n = int(reach // cell) + 1
            return np.concatenate([np.linspace(lo - reach, lo, n, endpoint=False), np.linspace(lo, hi, int((hi - lo) // cell) + 2), np.linspace(hi, hi + reach, n + 1)[1:]])

        xs, zs = axis(x0, x1), axis(z0, z1)
        gx, gz = np.meshgrid(xs, zs)
        heights = self.height(gx, gz)
        saved, saved_defer = mesh.color, mesh.defer_colors
        # the tint is a function of a vertex's position, made once for every cell's vertices at the end
        mesh.defer_colors = self.apron_tint is not None
        mesh.color = meadow_color(self.seed + 13)
        far = self.painter.paint_far(FAR_EXTENT)
        if far not in self._materials:
            material = Material(far, texture=far, scale=FAR_EXTENT, metallic=0.0, roughness=0.95)
            self.library.add(material)
            self._materials[far] = material
        mesh.materials[far] = self._materials[far]
        for iz in range(len(zs) - 1):
            for ix in range(len(xs) - 1):
                cx, cz = (xs[ix] + xs[ix + 1]) / 2, (zs[iz] + zs[iz + 1]) / 2
                if x0 < cx < x1 and z0 < cz < z1:
                    continue
                corner = [(ix, iz), (ix + 1, iz), (ix + 1, iz + 1), (ix, iz + 1)]
                if self._flat_water and self.terrain.water(np.array([cx]), np.array([cz]))[0]:
                    x, z, w, d = xs[ix], zs[iz], xs[ix + 1] - xs[ix], zs[iz + 1] - zs[iz]
                    y = self.water_level
                    mesh.color = None
                    mesh.quad('water', (x, y, z + d), (x + w, y, z + d), (x + w, y, z), (x, y, z), cell=40.0)
                    mesh.color = meadow_color(self.seed + 13)
                # sunk below the fine terrain beside it, which a ridge can lift above a coarse cell
                a, b, c, d = [np.array([xs[i], heights[j, i] - 0.8, zs[j]]) for i, j in corner]
                uv = [(float(np.clip((p[0] + FAR_EXTENT) / (2 * FAR_EXTENT), 0, 1)), float(np.clip((p[2] + FAR_EXTENT) / (2 * FAR_EXTENT), 0, 1)))
                      for p in (a, d, c, b)]
                mesh.color = self.apron_tint
                mesh.quad(far, a, d, c, b, cell=40.0, uv=uv)
        mesh.flush_colors()
        mesh.color, mesh.defer_colors = saved, saved_defer

    def ways(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float]) -> None:
        """The surface of every street and lane that passes through ``bounds``: crowned, with kerb stones along the borders, trimmed
        where ways meet (:func:`~openglcontext_towns.roadmesh.mesh_roads`).

        Where the ground falls away across a road the surface lies at the lower side and a retaining wall holds the ground on the
        upper side, unless a building stands at the edge.
        """
        saved = mesh.color
        mesh.color = ground_color(self.seed + 17, 0.6)
        wet = self.town.plan.world.mood != 'day'
        materials = {kind: 'cobble_wet' if wet and material.startswith('cobble') else material for kind, material in WAY_MATERIAL.items()}
        mesh_roads(mesh, self.town.road_surface, height=self.height, wet=self.terrain.water, bounds=bounds, materials=materials,
                   crown=CROWN, wall=self._retaining_wall(mesh))
        mesh.color = saved

    def _retaining_wall(self, mesh: MeshBuilder) -> Callable[[np.ndarray, np.ndarray, np.ndarray, float, float], None]:
        """The callback that builds a wall behind a stretch of kerb where the ground beyond it stands above the road, unless a building
        stands at the edge.
        """
        def wall(p: np.ndarray, q: np.ndarray, outward: np.ndarray, yp: float, yq: float) -> None:
            beyond = p + outward * 0.8
            if self.town.building_at(float(beyond[0]), float(beyond[1])) is not None:
                return
            tops = []
            for point, y in ((p, yp), (q, yq)):
                probe = point + outward * 0.4
                tops.append(float(self.terrain.height(np.array([probe[0]]), np.array([probe[1]]))[0]) + 0.05 - y)
            if max(tops) < 0.3:
                return
            toward = np.array([-outward[0], 0.0, -outward[1]])
            low = np.array([0.0, 0.2, 0.0])
            bottom_p, bottom_q = np.array([p[0], yp, p[1]]) - low, np.array([q[0], yq, q[1]]) - low
            top_p, top_q = np.array([p[0], yp + max(tops[0], 0.05), p[1]]), np.array([q[0], yq + max(tops[1], 0.05), q[1]])
            _face(mesh, 'stone_warm', bottom_p, top_p, bottom_q, top_q, toward)
        return wall

    # -- water -----------------------------------------------------------------------------

    @property
    def water_level(self) -> float:
        level = getattr(self.terrain, 'water_level', None)
        return -0.4 if level is None else float(level)

    def water(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], cell: float = 6.0) -> None:
        """The surface of every river or lake in ``bounds``, as cells at the water level."""
        x0, z0, x1, z1 = bounds
        xs = np.arange(math.floor(x0 / cell) * cell, x1 + cell, cell)
        zs = np.arange(math.floor(z0 / cell) * cell, z1 + cell, cell)
        gx, gz = np.meshgrid(xs[:-1] + cell / 2, zs[:-1] + cell / 2)
        wet = self.terrain.water(gx, gz)
        y = self.water_level
        for j, i in zip(*np.nonzero(wet)):
            x, z = xs[i], zs[j]
            mesh.quad('water', (x, y, z + cell), (x + cell, y, z + cell), (x + cell, y, z), (x, y, z), cell=40.0)

    def bridges(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float]) -> None:
        x0, z0, x1, z1 = bounds
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, Weathering(Stream(self.seed, 'bridge'), age=0.7, height=6.0, size=(20, 6)))
        ways = self.town.roads()
        with frame.active():
            for k, (a, b, width) in enumerate(self.town.streets.bridges):
                mid = (a + b) / 2
                if not (x0 <= mid[0] <= x1 and z0 <= mid[1] <= z1):
                    continue
                # the roadway meets each road a hand's breadth above its crown
                deck_a, deck_b = (float(self.height(p[0], p[1])) + BRIDGE_LIFT for p in (a, b))
                houses = float(np.linalg.norm(b - a)) > 20.0 and self.town.plan.world.year < 1500
                # a bridge that carries houses is wide enough to hold them: a roadway and a house depth to each side
                deck_width = max(width + 1.2, BRIDGE_HOUSE_WIDTH) if houses else width + 1.2
                bridge(frame, a, b, deck_a, deck_b, deck_width, self.water_level, Stream(self.seed, 'bridge', k), houses=houses, roads=ways)

    def waterfront(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], detail: int) -> None:
        """Wharves with cranes, stacked goods and moored boats where the bank is inside the wall."""
        x0, z0, x1, z1 = bounds
        boundary = self.town.streets.boundary
        step = 6.0
        xs = np.arange(x0, x1, step)
        zs = np.arange(z0, z1, step)
        gx, gz = np.meshgrid(xs, zs)
        wet = self.terrain.water(gx, gz)
        edge = np.zeros_like(wet)
        edge[:, :-1] |= wet[:, :-1] & ~wet[:, 1:]
        edge[:, 1:] |= wet[:, 1:] & ~wet[:, :-1]
        edge[:-1, :] |= wet[:-1, :] & ~wet[1:, :]
        edge[1:, :] |= wet[1:, :] & ~wet[:-1, :]
        candidates = []
        for j, i in zip(*np.nonzero(edge)):
            p = np.array([gx[j, i], gz[j, i]])
            if not points_in_polygon(p[None, :], boundary)[0]:
                continue
            candidates.append((Stream(self.seed, 'quay', int(p[0]), int(p[1])).uniform(), p))
        candidates.sort(key=lambda c: c[0])
        chosen: list[np.ndarray] = []
        for _, p in candidates:
            if all(np.linalg.norm(p - q) > 30.0 for q in chosen):
                chosen.append(p)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, Weathering(Stream(self.seed, 'quays'), age=0.8, height=4.0, size=(20, 4)), detail=min(detail, 1))
        level = self.water_level
        closed = bool(self.town.plan.world.walls)
        with frame.active():
            for k, p in enumerate(chosen):
                dx = float(self.height(p[0] + 3, p[1]) - self.height(p[0] - 3, p[1]))
                dz = float(self.height(p[0], p[1] + 3) - self.height(p[0], p[1] - 3))
                out = -np.array([dx, dz])
                n = float(np.linalg.norm(out))
                if n < 1e-6:
                    continue
                out /= n
                bank = max(float(self.height(*(p - out * d))) for d in np.arange(0.0, QUAY_BANK_REACH + 0.5, 1.0))
                if bank - level < LOW_BANK and closed:
                    continue                    # a low bank where the river is shut in by the wall: nowhere for a boat to go
                s = Stream(self.seed, 'wharf', k)
                wharf(frame, p, out, level + 0.9, level, s, length=16.0, crane_at=0.5 if s.chance(0.6) else None, bank=bank)
                along = np.array([-out[1], out[0]])
                q = p + out * 7.5 + along * s.uniform(-4, 4)
                boat(frame, float(q[0]), level - 0.1, float(q[1]), math.atan2(along[0], along[1]) + math.pi / 2, s.child('boat'),
                     length=s.uniform(5.0, 8.0))

    # -- landmarks -----------------------------------------------------------------

    def landmarks(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], detail: int) -> None:
        x0, z0, x1, z1 = bounds
        for f in self.town.plan.features:
            px, pz = f.position
            if not (x0 <= px <= x1 and z0 <= pz <= z1):
                continue
            stream = Stream(self.seed, 'feature', f.id)
            y = float(self.height(px, pz))
            if f.kind in ('church', 'cathedral'):
                nave_l, tower_h = church_proportions(f.size)
                tx, tz = church_origin(f.position, f.angle, nave_l)
                frame = Frame(mesh, (tx, float(self.height(tx, tz)) - 0.05, tz), f.angle,
                              Weathering(stream.child('age'), age=0.7, height=19.0, size=(13, 30)), detail=min(detail, 1))
                mesh.uv_offset = (0.0, 0.0)
                with frame.active():
                    build_church(frame, stream, nave_l=nave_l, tower_h=tower_h)
            elif f.kind == 'castle':
                frame = Frame(mesh, (px, y - 0.5, pz), f.angle, Weathering(stream.child('age'), age=0.6, height=22.0, size=(13, 13)),
                              detail=min(detail, 1))
                with frame.active():
                    keep(frame, stream)
            elif f.kind in ('townhall', 'guildhall'):
                frame = Frame(mesh, (px - f.size[0] / 2, y - 0.1, pz + f.size[1] / 2), f.angle,
                              Weathering(stream.child('age'), age=0.55, height=12.0, size=(17, 10)), detail=min(detail, 1))
                with frame.active():
                    town_hall(frame, stream, width=f.size[0], depth=f.size[1])
            elif f.kind in ('barricade', 'gibbet'):
                frame = Frame(mesh, (px, y, pz), f.angle, None, detail=detail)
                if f.kind == 'barricade':
                    barricade(frame, f.size[0], stream)
                else:
                    gibbet(frame, stream)
            elif f.kind == 'market':
                frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
                if detail < 2:
                    market_square(frame, (px, pz), f.size, f.angle, lambda a, b: float(self.height(a, b)), stream, jumble=self._jumble)
                saved = mesh.color
                mesh.color = ground_color(self.seed + 23, 0.7)
                half = np.array(f.size) / 2
                c, s = math.cos(f.angle), math.sin(f.angle)
                corners = [(-half[0], -half[1]), (half[0], -half[1]), (half[0], half[1]), (-half[0], half[1])]
                pts = [(px + a * c - b * s, pz + a * s + b * c) for a, b in corners]
                hs = self.height(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
                a, b, cc, d = [np.array([p[0], hs[i] + 0.02, p[1]]) for i, p in enumerate(pts)]
                mesh.quad('cobble_grey', a, d, cc, b, cell=40.0)
                mesh.color = saved

    def squares(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Small squares at some junctions of three or more ways, away from the market."""
        graph = self.town.graph
        degree = {n: len(v) for n, v in graph.neighbours().items()}
        x0, z0, x1, z1 = bounds
        radius = self.town.plan.world.radius
        centre = np.array(self.town.plan.world.centre)
        for node, d in degree.items():
            if d < 3:
                continue
            p = np.array(graph.points[node])
            dist = float(np.linalg.norm(p - centre))
            if not (45.0 < dist < radius * 0.85) or not (x0 <= p[0] < x1 and z0 <= p[1] < z1):
                continue
            if _distance(focus, p[0], p[1]) > levels.mid:
                continue
            if Stream(self.seed, 'pocket-pick', node).uniform() > 0.22:
                continue
            pocket_square(mesh, p, self.height, self.seed, 0 if _distance(focus, p[0], p[1]) < levels.near else 1, trees=self.trees)

    def alleys(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Rooms built across lanes and stretches of lane roofed over, in the poorer quarters."""
        x0, z0, x1, z1 = bounds
        lines = [np.array([a, b]) for block in self.town.blocks for a, b in block.lanes]
        lines += [pts for _i, kind, pts in self.town.streets.lines if kind == 'lane']
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
        for n, line in enumerate(lines):
            if line[:, 0].max() < x0 or line[:, 0].min() >= x1 or line[:, 1].max() < z0 or line[:, 1].min() >= z1:
                continue
            dense = _resample(line, 5.5)
            if len(dense) < 3:
                continue
            direction = np.gradient(dense, axis=0)
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
            wealth = self.town.fields.wealth(dense)
            zones = self.town.fields.zone_kind_at(dense)
            for k in range(1, len(dense) - 1, 2):
                p = dense[k]
                if not (x0 <= p[0] < x1 and z0 <= p[1] < z1) or _distance(focus, p[0], p[1]) > levels.mid:
                    continue
                poor = wealth[k] < 0.27 or zones[k] == 'thieves'
                chance = (0.55 if zones[k] == 'thieves' else 0.16) if poor else 0.0
                s = Stream(self.seed, 'alley', n, k)
                across = np.array([-direction[k][1], direction[k][0]])
                y = float(self.height(p[0], p[1]))
                if chance == 0.0 and s.child('plank').uniform() < 0.1:
                    gap = self._facade_gap(p, across, y + 3.8 + 1.0)
                    if gap is not None:
                        plank_walk(frame, gap[0], gap[1], y + 3.8, s.child('plank'))
                if s.uniform() < chance:
                    if s.chance(0.35) and k + 2 < len(dense):
                        width = self._covered_width(p, dense[k + 2], y)
                        if width is not None:
                            covered_lane(frame, p, dense[k + 2], y, s.child('cov'), width=width)
                    else:
                        gap = self._facade_gap(p, across, y + 3.0 + 2.4)
                        if gap is not None:
                            middle = (gap[0] + gap[1]) / 2
                            lane_bridge(frame, middle, direction[k], y + 3.0, s.child('br'), span=float(np.linalg.norm(gap[1] - gap[0])) + 0.2)

    def verge_boundaries(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """A low wall, a hedge or a fence along open ground beside a street, in runs with a gap for a gate every so often."""
        from openglcontext_towns.yard import fence, stone_wall
        from openglcontext_towns.yards import _lifted, boundary_style, hedge
        x0, z0, x1, z1 = bounds
        for ident, kind, pts in self.town.streets.lines:
            if kind not in ('main', 'street'):
                continue
            if pts[:, 0].max() < x0 or pts[:, 0].min() >= x1 or pts[:, 1].max() < z0 or pts[:, 1].min() >= z1:
                continue
            dense = _resample(pts, 1.5)
            tangent = np.gradient(dense, axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
            normals = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
            for side in (-1.0, 1.0):
                edge = dense + normals * side * (self.way_width.get(kind, 5.0) / 2 + 2.0)
                valid = []
                for q in edge:
                    valid.append(x0 <= q[0] < x1 and z0 <= q[1] < z1 and _distance(focus, q[0], q[1]) <= levels.near + 20.0
                                 and self.town.building_at(q[0], q[1]) is None and not self._reserved_at(q[0], q[1]) and not self._in_square(q)
                                 and not self.terrain.water(np.array([q[0]]), np.array([q[1]]))[0] and not self._on_bridge(q)
                                 and not self._on_road(q[0], q[1]))
                for k in range(1, len(edge)):
                    middle = (edge[k - 1] + edge[k]) / 2
                    if valid[k] and (self._on_road(middle[0], middle[1]) or self._on_road(edge[k][0] + normals[k][0] * side * 1.0, edge[k][1] + normals[k][1] * side * 1.0)):
                        valid[k] = False
                k = 0
                while k < len(edge) - 1:
                    if not (valid[k] and valid[k + 1]):
                        k += 1
                        continue
                    end = k
                    while end + 1 < len(edge) and valid[end + 1] and end - k < 8:
                        end += 1
                    s = Stream(self.seed, 'verge', ident, int(side), k)
                    style = boundary_style(s.choice(('wall', 'hedge', 'fence', 'none'), (3.0, 3.0, 2.0, 1.5)))
                    if style != 'none' and end - k >= 3:
                        a, b = edge[k + 1], edge[end - 1]
                        if style == 'wall':
                            stone_wall(_lifted(mesh, self.height, a[0], a[1], 0), (a[0], a[1]), (b[0], b[1]), height=0.95, thickness=0.4)
                        elif style == 'fence':
                            fence(_lifted(mesh, self.height, a[0], a[1], 0), (a[0], a[1]), (b[0], b[1]), stream=s.child('f'))
                        else:
                            # a hedge takes the ground's height at each point, so its frame stands at 0
                            hedge(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), a, b, self.height, s.child('h'))
                    k = end + 2

    def _in_square(self, p: np.ndarray) -> bool:
        """Whether (x, z) lies in a block that is a public square."""
        return any(point_in_polygon(p, block.polygon) for block in self.town.squares)

    def _covered_width(self, start: np.ndarray, end: np.ndarray, y: float) -> float | None:
        """The width of a roof over the lane from ``start`` to ``end`` (x, z), None unless houses tall enough stand along both sides of its ends and middle."""
        along = end - start
        length = float(np.linalg.norm(along))
        if length < 1e-6:
            return None
        across = np.array([-along[1], along[0]]) / length
        widest = 0.0
        for point in (start, (start + end) / 2, end):
            gap = self._facade_gap(point, across, y + COVERED_CLEARANCE + 0.3)
            if gap is None:
                return None
            widest = max(widest, float(np.linalg.norm(gap[1] - gap[0])))
        return widest + 0.2

    #: The side of a cell of the index ``_building_at_wall`` looks in, metres.
    _FOOTPRINT_CELL = 16.0

    def _building_at_wall(self, p: np.ndarray) -> BuildingSpec | None:
        """The building whose walls, wings and jetties enclose (x, z)."""
        if self._footprint_index is None:
            index: dict[tuple[int, int], list[tuple[BuildingSpec, np.ndarray]]] = {}
            cell = self._FOOTPRINT_CELL
            for building in self.town.buildings:
                for shape in footprints(building):
                    low, high = shape.min(axis=0), shape.max(axis=0)
                    for ix in range(math.floor(low[0] / cell), math.floor(high[0] / cell) + 1):
                        for iz in range(math.floor(low[1] / cell), math.floor(high[1] / cell) + 1):
                            index.setdefault((ix, iz), []).append((building, shape))
            self._footprint_index = index
        cell = self._FOOTPRINT_CELL
        for building, shape in self._footprint_index.get((math.floor(p[0] / cell), math.floor(p[1] / cell)), ()):
            if point_in_polygon(p, shape):
                return building
        return None

    def _in_building(self, p: np.ndarray) -> bool:
        """Whether (x, z) is inside the walls of a building."""
        return self._building_at_wall(p) is not None

    def _facade_gap(self, p: np.ndarray, across: np.ndarray, top: float, reach: float = 5.0) -> tuple[np.ndarray, np.ndarray] | None:
        """The two wall faces either side of ``p`` across a lane, as points on them, where both are buildings tall enough to carry something at ``top``."""
        faces = []
        for sign in (-1.0, 1.0):
            found = None
            for step in np.arange(0.3, reach, 0.2):
                q = p + across * sign * step
                building = self._building_at_wall(q)
                if building is not None:
                    # the search steps 0.2 m; the face is somewhere in the last step
                    inside, outside = float(step), float(step) - 0.2
                    for _ in range(8):
                        middle = (inside + outside) / 2.0
                        if self._in_building(p + across * sign * middle):
                            inside = middle
                        else:
                            outside = middle
                    found = (p + across * sign * inside, building)
                    break
            if found is None or sum(found[1].house.storeys) < top - float(self.height(p[0], p[1])):
                return None
            faces.append(found[0])
        return faces[0], faces[1]

    def river_traffic(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Barges and boats at anchor or under way on the wider reaches of a river."""
        river = getattr(self.terrain, 'river', None)
        if river is None:
            return
        x0, z0, x1, z1 = bounds
        step = 26.0
        xs = np.arange(math.floor(x0 / step) * step, x1, step)
        zs = np.arange(math.floor(z0 / step) * step, z1, step)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
        level = self.water_level
        for z in zs:
            for x in xs:
                s = Stream(self.seed, 'traffic', int(x), int(z))
                px, pz = x + s.uniform(0, step), z + s.uniform(0, step)
                if not (x0 <= px < x1 and z0 <= pz < z1) or _distance(focus, px, pz) > levels.mid + 80.0 or s.uniform() > 0.35:
                    continue
                if not (self.terrain.water(np.array([px - 6, px + 6, px, px]), np.array([pz, pz, pz - 6, pz + 6])).all()):
                    continue
                # head along the river: the direction of the nearest piece of its polyline
                d = np.array(river[1:] - river[:-1], dtype='f8')
                mids = (river[1:] + river[:-1]) / 2
                k = int(np.argmin(np.linalg.norm(mids - np.array([px, pz]), axis=1)))
                yaw = math.atan2(d[k][1], d[k][0]) + s.uniform(-0.15, 0.15) + (math.pi if s.chance(0.5) else 0.0)
                if s.chance(0.45):
                    barge(frame, px, level - 0.1, pz, yaw, s.child('b'), length=s.uniform(12.0, 20.0))
                else:
                    boat(frame, px, level - 0.1, pz, yaw, s.child('r'), length=s.uniform(4.5, 7.0))

    def festoons(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Bunting across the streets near the market, on feast-day lines from one front to the other."""
        x0, z0, x1, z1 = bounds
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
        centre = np.array(self.town.plan.world.centre)
        for ident, kind, pts in self.town.streets.lines:
            if kind not in ('main', 'street'):
                continue
            dense = _resample(pts, 22.0)
            direction = np.gradient(dense, axis=0)
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
            for k, p in enumerate(dense):
                if not (x0 <= p[0] < x1 and z0 <= p[1] < z1) or float(np.linalg.norm(p - centre)) > 95.0:
                    continue
                if _distance(focus, p[0], p[1]) > levels.mid or Stream(self.seed, 'bunting', ident, k).uniform() > 0.4:
                    continue
                n = np.array([-direction[k, 1], direction[k, 0]])
                gap = self._facade_gap(p, n, float(self.height(p[0], p[1])) + FESTOON_HEIGHT + 0.5, reach=self.way_width.get(kind, 5.0) / 2 + 4.0)
                if gap is None:
                    continue
                # the string is tied to the walls of the two buildings facing each other across the way, a hand's breadth out from each
                a, b = gap[0] + n * 0.15, gap[1] - n * 0.15
                if self._in_building(a) or self._in_building(b):
                    continue
                ya, yb = float(self.height(a[0], a[1])) + FESTOON_HEIGHT, float(self.height(b[0], b[1])) + FESTOON_HEIGHT
                self.string_across(frame, np.array([a[0], ya, a[1]]), np.array([b[0], yb, b[1]]), Stream(self.seed, 'flags', ident, k))

    def string_across(self, frame: Frame, a: np.ndarray, b: np.ndarray, stream: Stream) -> None:
        """What hangs between two fronts across a street: a line of festival flags. A town of another mood overrides it."""
        bunting(frame, a, b, stream)

    def _wall_steps(self, frame: Frame, tip: np.ndarray, heading: np.ndarray) -> None:
        """Steps up the wall where a road stops at it: the flight runs along the wall to the side no building or tower stands on."""
        ring = self.town.streets.boundary
        k = int(np.argmin([float(distance_to_polyline(tip[None, :], np.array([ring[i], ring[(i + 1) % len(ring)]]))[0]) for i in range(len(ring))]))
        a, b = ring[k], ring[(k + 1) % len(ring)]
        top = max(float(self.height(a[0], a[1])), float(self.height(b[0], b[1]))) + WALL_HEIGHT
        face = tip - heading * 1.9
        base = float(self.height(face[0], face[1]))
        along = np.array([heading[1], -heading[0]])
        towers = [ring[i] for i in range(0, len(ring), 3)]

        def room(candidate: int) -> tuple[int, float]:
            """How many of three places along the flight are clear of buildings and towers, and how far the nearest tower is from them."""
            spots = [face - heading * 0.8 + along * candidate * reach for reach in (3.0, 7.0, 11.0)]
            nearest = min(float(np.linalg.norm(p - t)) for p in spots for t in towers) if towers else 99.0
            free = sum(self.town.building_at(float(p[0]), float(p[1])) is None and all(float(np.linalg.norm(p - t)) > 5.5 for t in towers) for p in spots)
            return free, nearest

        side = max((1, -1), key=room)
        wall_stair(frame, tip, heading, base=base, top=top, side=side, clear=self.way_width['street'] / 2.0 + 0.3)

    def _open_water(self, x: float, z: float, reach: float = 20.0) -> bool:
        """Whether the point and the points ``reach`` metres either side of it along both axes are all water: the sea or a wide river, not a stream a
        wall can stand across."""
        around = [(0.0, 0.0), (reach, 0.0), (-reach, 0.0), (0.0, reach), (0.0, -reach)]
        return bool(all(self.terrain.water(np.array([x + dx]), np.array([z + dz]))[0] for dx, dz in around))

    def _gate_half(self, index: int) -> float:
        """Half the width of gatehouse ``index``: the first gate of a town is the clock gate, the rest are gatehouses."""
        return CLOCK_GATE_HALF if index == 0 else GATEHOUSE_HALF

    def _outside_gateways(self, pa: np.ndarray, pb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """The parts of the wall from ``pa`` to ``pb`` that are not inside a gateway: the ground a gatehouse stands on, less the 30 cm of it the wall
        runs into. A wall that turns a corner at a gate has a piece to cut on the edge beside the gate's as well as on its own."""
        parts = [(0.0, 1.0)]
        direction = pb - pa
        length2 = float(direction @ direction)
        for index, gate in enumerate(self.town.streets.gates):
            radius = self._gate_half(index) - 0.3
            # the stretch of the piece within ``radius`` of the gate: the roots of |pa + t d - gate| = radius
            f = pa - gate
            b2, c = float(f @ direction), float(f @ f) - radius * radius
            discriminant = b2 * b2 - length2 * c
            if discriminant <= 0.0 or length2 < 1e-12:
                continue
            root = math.sqrt(discriminant)
            t0, t1 = (-b2 - root) / length2, (-b2 + root) / length2
            cut: list[tuple[float, float]] = []
            for lo, hi in parts:
                if t1 <= lo or t0 >= hi:
                    cut.append((lo, hi))
                    continue
                if t0 > lo:
                    cut.append((lo, t0))
                if t1 < hi:
                    cut.append((t1, hi))
            parts = cut
        return [(pa + direction * lo, pa + direction * hi) for lo, hi in parts if (hi - lo) * math.sqrt(length2) > 0.05]

    def tower_wanted(self, vertex: np.ndarray, number: int) -> bool:
        """Whether the wall has a tower at its ``number``-th corner, ``vertex``: one corner in three, never in open water and never within a
        tower's reach of a gateway."""
        if number % 3 != 0 or self._open_water(float(vertex[0]), float(vertex[1])):
            return False
        return all(float(np.linalg.norm(np.asarray(vertex) - g)) > self._gate_half(index) + GATE_CLEARANCE for index, g in enumerate(self.town.streets.gates))

    def wall(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], detail: int) -> None:
        """The town wall: runs of curtain between towers, and a gatehouse where each road leaves. It stops at open water."""
        if not self.town.plan.world.walls:
            return
        x0, z0, x1, z1 = bounds
        ring = self.town.streets.boundary
        n = len(ring)
        weathering = Weathering(Stream(self.seed, 'wall'), age=0.7, height=8.0, size=(40, 3))
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, weathering, detail=min(detail, 1))
        gates = self.town.streets.gates
        with frame.active():
            for i in range(n):
                a, b = ring[i], ring[(i + 1) % n]
                if max(a[0], b[0]) < x0 - 20 or min(a[0], b[0]) > x1 + 20 or max(a[1], b[1]) < z0 - 20 or min(a[1], b[1]) > z1 + 20:
                    continue
                ha = float(self.height(a[0], a[1]))
                length = float(np.linalg.norm(b - a))
                # a gap in the wall where a road goes out, filled by the gatehouse: the wall runs up to its sides and a little into them
                cuts = [0.0, 1.0]
                for index, g in enumerate(gates):
                    t = float(np.dot(g - a, b - a)) / (length * length)
                    if 0.0 < t < 1.0 and float(np.linalg.norm(a + t * (b - a) - g)) < 4.0:
                        half = (self._gate_half(index) - 0.3) / length
                        cuts = sorted({0.0, max(0.0, t - half), min(1.0, t + half), 1.0})
                for lo, hi in zip(cuts[0::1], cuts[1::1]):
                    # in pieces of a few metres, so that a run which reaches the shore ends there
                    pieces = max(1, math.ceil((hi - lo) * length / WALL_PIECE))
                    for k in range(pieces):
                        pa = a + (lo + (hi - lo) * k / pieces) * (b - a)
                        pb = a + (lo + (hi - lo) * (k + 1) / pieces) * (b - a)
                        if any(self._open_water(*p) for p in (pa, pb)):
                            continue
                        for qa, qb in self._outside_gateways(pa, pb):
                            wall_run(frame, qa, qb, float(self.height(qa[0], qa[1])), float(self.height(qb[0], qb[1])))
                if self.tower_wanted(a, i):
                    wall_tower(frame, a[0], a[1], ha)
            for tip, heading in self.town.streets.wall_ends:
                if x0 - 14.0 <= tip[0] <= x1 + 14.0 and z0 - 14.0 <= tip[1] <= z1 + 14.0:
                    self._wall_steps(frame, tip, heading)
            for gate_index, g in enumerate(gates):
                if x0 <= g[0] <= x1 and z0 <= g[1] <= z1 and not self._open_water(g[0], g[1]):
                    inward = np.array(self.town.plan.world.centre) - g
                    inward /= max(float(np.linalg.norm(inward)), 1e-9)
                    build = clock_gate if gate_index == 0 else gatehouse
                    build(frame, g[0], g[1], float(self.height(g[0], g[1])), inward, Stream(self.seed, 'gate', int(g[0]), int(g[1])))

    # -- a region -----------------------------------------------------------------------

    def region(self, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels | None = None,
               *, ground: bool = True, props: bool = True, apron: bool = True, cloths: list[ClothSheet] | None = None) -> Mesh:
        """Everything inside ``bounds``, each building at the detail its distance from the nearest viewer in ``focus`` asks for; ``focus`` is one (x, z) or several."""
        levels = levels or Levels()
        x0, z0, x1, z1 = bounds
        near, mid = self._builder(1.0), self._builder(4.0)
        far = self._builder(40.0)
        for spec in self.town.buildings:
            ox, oz = spec.origin
            if not (x0 <= ox < x1 and z0 <= oz < z1):
                continue
            distance = _distance(focus, ox, oz)
            if distance < levels.near:
                self.building(near, spec, 0)
            elif distance < levels.mid:
                self.building(mid, spec, 1)
            else:
                self.building(far, spec, 2)
        # landmarks are built once, at the detail of the region's middle
        middle = ((x0 + x1) / 2, (z0 + z1) / 2)
        reach = max(0.0, _distance(focus, *middle) - math.hypot(x1 - x0, z1 - z0) / 2)
        detail = 0 if reach < levels.near else 1 if reach < levels.mid else 2
        self.landmarks({0: near, 1: mid, 2: far}[detail], bounds, detail)
        self.wall(mid, bounds, 1)
        self.squares(mid, bounds, focus, levels)
        self.festoons(mid, bounds, focus, levels)
        self.river_traffic(mid, bounds, focus, levels)
        if ground and props:
            self.ground_cover(mid, bounds, focus, levels)
        if self.town.plan.world.mood != 'day':
            self.light_pools(mid, bounds, focus, levels)
        self.street_furniture(near, bounds, focus, levels)
        self.unbuilt(mid, bounds, focus, levels)
        self.street_trees(mid, bounds, focus, levels)
        self.verge_boundaries(near, bounds, focus, levels)
        if not self._flat_water:
            self.river_banks(mid, bounds)
        self.alleys(mid, bounds, focus, levels)
        if self._flat_water:
            self.water(far, bounds)
        self.bridges(mid, bounds)
        self.waterfront(mid, bounds, 1)
        if ground:
            self.ground(far, bounds)
            if apron:
                self.apron(far, bounds)
            self.ways(far, bounds)
        if cloths is not None:
            cloths.extend(c for builder in (near, mid, far) for c in builder.cloths)
        merged = near.mesh('near')
        for other in (mid, far):
            merged = _join(merged, other.mesh())
        merged = grime_mesh(merged, *self.town.plan.world.grime)
        return light_mesh(merged, self.light_sources(bounds))

    def _on_bridge(self, p: np.ndarray) -> bool:
        """Whether (x, z) lies on a bridge deck or within three metres of its ends."""
        for a, b, width in self.town.streets.bridges:
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
            if float(np.linalg.norm(a + ab * t - p)) < width / 2 + 3.0:
                return True
        return False

    def _lamp_sites(self, bounds: tuple[float, float, float, float], pad: float = 0.0
                    ) -> list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Where lamp posts stand along the main streets and streets whose centre lies within ``pad`` metres of ``bounds``: each as its
        way's name, its number along the way, the point on the way, the lamp's own point beside the way and the direction away from it.
        """
        x0, z0, x1, z1 = bounds
        sites = []
        for ident, kind, pts in self.town.streets.lines:
            if kind not in ('main', 'street'):
                continue
            dense = _resample(pts, 22.0)
            for k in range(1, len(dense) - 1):
                p = dense[k]
                if not (x0 - pad <= p[0] < x1 + pad and z0 - pad <= p[1] < z1 + pad):
                    continue
                tangent = dense[k + 1] - dense[k - 1]
                tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
                side = 1.0 if k % 2 == 0 else -1.0
                normal = np.array([-tangent[1], tangent[0]]) * side
                q = p + normal * (self.way_width.get(kind, 5.0) / 2 + 0.45)
                if (self.town.building_at(q[0], q[1]) is not None or bool(self.terrain.water(np.array([q[0]]), np.array([q[1]]))[0])
                        or self._on_bridge(q)):
                    continue
                sites.append((ident, k, p, q, normal))
        return sites

    def light_sources(self, bounds: tuple[float, float, float, float]) -> list[Emitter]:
        """The lamps and lit windows that light a tile at night: those within reach of ``bounds``, so that a lamp beside a tile lights its
        edge; none by day.
        """
        if self.town.plan.world.mood == 'day':
            return []
        reach = max(LAMP.radius, WINDOW.radius)
        x0, z0, x1, z1 = bounds
        sources = []
        for _ident, _k, _p, q, _normal in self._lamp_sites(bounds, reach):
            sources.append(replace(LAMP, position=(float(q[0]), float(self.height(q[0], q[1])) + 3.0, float(q[1]))))
        for spec in self.town.buildings:
            if spec.house.lit <= 0.0 or spec.plot is None or Stream(self.seed, 'pool', spec.id).uniform() > 0.7:
                continue
            p0, p1 = spec.plot.front
            at = (p0 + p1) / 2 - spec.plot.inward * 0.8
            if not (x0 - reach <= at[0] < x1 + reach and z0 - reach <= at[1] < z1 + reach):
                continue
            sources.append(replace(WINDOW, position=(float(at[0]), float(self.height(at[0], at[1])) + 1.9, float(at[1]))))
        return sources

    def light_pools(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """A warm pool of light on the street in front of each building that has lit windows."""
        x0, z0, x1, z1 = bounds
        saved = mesh.color
        mesh.color = None
        for spec in self.town.buildings:
            if spec.house.lit <= 0.0 or spec.plot is None:
                continue
            p0, p1 = spec.plot.front
            centre = (p0 + p1) / 2 - spec.plot.inward * 2.2
            if not (x0 <= centre[0] < x1 and z0 <= centre[1] < z1) or _distance(focus, centre[0], centre[1]) > levels.mid:
                continue
            s = Stream(self.seed, 'pool', spec.id)
            if s.uniform() > 0.7:
                continue
            half = s.uniform(1.6, 2.6)
            y = float(self.height(centre[0], centre[1])) + 0.05
            mesh.quad('light_pool', (centre[0] - half, y, centre[1] - half), (centre[0] - half, y, centre[1] + half),
                      (centre[0] + half, y, centre[1] + half), (centre[0] + half, y, centre[1] - half), cell=40.0,
                      uv=[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)])
        mesh.color = saved

    def street_furniture(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Lamp posts along the main streets and planters, barrels and crates beside doors, near the viewer."""
        x0, z0, x1, z1 = bounds
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
        saved = mesh.color
        mesh.color = None
        dusk = self.town.plan.world.mood != 'day'
        for ident, k, p, q, normal in self._lamp_sites(bounds):
            if _distance(focus, p[0], p[1]) > levels.mid:
                continue
            y = float(self.height(q[0], q[1]))
            lamp_post(frame, float(q[0]), y, float(q[1]), math.atan2(-normal[0], -normal[1]), Stream(self.seed, 'lamp', ident, k))
            if dusk:
                mesh.quad('light_pool', (q[0] - 3.0, y + 0.06, q[1] - 3.0), (q[0] - 3.0, y + 0.06, q[1] + 3.0),
                          (q[0] + 3.0, y + 0.06, q[1] + 3.0), (q[0] + 3.0, y + 0.06, q[1] - 3.0), cell=40.0,
                          uv=[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)])
        for spec in self.town.buildings:
            o = np.array(spec.origin)
            if not (x0 <= o[0] < x1 and z0 <= o[1] < z1) or _distance(focus, o[0], o[1]) > levels.near:
                continue
            s = Stream(self.seed, 'doorside', spec.id)
            if s.uniform() > 0.6 or spec.plot is None or spec.plot.kind not in ('main', 'street'):
                continue
            h = spec.house
            door = min(max(h.door_x * h.width, 0.35), h.width - 1.35) + 0.5
            side = 1.5 if door + 1.7 < h.width - 0.4 else -1.5
            c, sn = math.cos(spec.yaw), math.sin(spec.yaw)
            base, _ = self.floor_level(spec)
            fx = o[0] + c * (door + side) + sn * 0.55
            fz = o[1] - sn * (door + side) + c * 0.55
            choice = s.choice(('planter', 'barrels', 'crate'), (3.0, 1.5, 1.0))
            if choice == 'planter':
                planter(frame, float(fx), base + 0.02, float(fz), spec.yaw, s.child('p'), length=s.uniform(0.8, 1.2))
            elif choice == 'barrels':
                barrel(frame, (float(fx), base, float(fz)), 0.32, 0.85)
                barrel(frame, (float(fx + 0.55 * c), base, float(fz - 0.55 * sn)), 0.3, 0.8)
            else:
                crate(frame, (float(fx), base, float(fz)), (0.6, 0.5, 0.5))
        mesh.color = saved

    def unbuilt(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Plots with no building on them: most are gardens, orchards or work yards, fenced; a few are ruins or scrub."""
        x0, z0, x1, z1 = bounds
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
        built = {b.id for b in self.town.buildings}
        squares = {block.id for block in self.town.squares}
        for block in self.town.squares:
            m = centroid(block.polygon)
            if x0 <= m[0] < x1 and z0 <= m[1] < z1 and _distance(focus, m[0], m[1]) <= levels.mid:
                block_square(mesh, block.polygon, self.height, self.seed, 0 if _distance(focus, m[0], m[1]) < levels.near else 1, trees=self.trees)
        for plot in self.town.plots:
            c = plot.centre
            if plot.id in built or plot.block in squares or not (x0 <= c[0] < x1 and z0 <= c[1] < z1) or _distance(focus, c[0], c[1]) > levels.mid:
                continue
            if self._on_road(c[0], c[1]):
                continue
            s = Stream(self.seed, 'void', plot.id)
            roll = s.uniform()
            crowded = plot.crowding > 0.5
            if (roll < LOT_USED or crowded) and plot.width >= 3.0 and plot.depth >= 3.0:
                dress_lot(mesh, plot, self.height, 0 if _distance(focus, c[0], c[1]) < levels.near else 1, self.seed, self.plants, self.trees)
                continue
            if crowded:
                continue
            roll = s.child('left').uniform()
            along = (plot.front[1] - plot.front[0]) / max(plot.width, 1e-6)
            yaw = math.atan2(-along[1], along[0])
            if roll < 0.35 and plot.width > 6.0 and plot.depth > 6.0 and not self._on_road(*(plot.front[0] + along * 0.8 + plot.inward * 1.0)):
                w, d = min(plot.width - 1.5, 7.5), min(plot.depth - 2.0, 5.5)
                p = plot.front[0] + along * 0.8 + plot.inward * 1.0
                ruin(frame, float(p[0]), float(self.height(p[0], p[1])), float(p[1]), yaw, s.child('ruin'), width=w, depth=d)
            elif roll < 0.6:
                rock_cluster(frame, float(c[0]), float(self.height(c[0], c[1])), float(c[1]), 2.5, s.child('rocks'), count=s.integer(3, 6))
            shrubs = self.plants.species('shrub')
            if shrubs and roll >= 0.35 and _distance(focus, c[0], c[1]) < levels.near + 25.0:
                for k in range(s.integer(4, 9)):
                    p = s.child('bramble', k)
                    x, z = c[0] + p.uniform(-plot.width / 2, plot.width / 2) * 0.8, c[1] + p.uniform(-plot.depth / 2, plot.depth / 2) * 0.8
                    if self.terrain.water(np.array([x]), np.array([z]))[0] or self._reserved_at(x, z) or self._on_road(x, z):
                        continue
                    species = p.choice(shrubs)
                    place_plant(mesh, species, x, float(self.height(x, z)), z, p, scale=p.uniform(0.8, 1.5) * 0.9 / species.height, cards=3)

    def street_trees(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], focus: Focus, levels: Levels) -> None:
        """Trees standing in the verge of streets and lanes, leaning over them, now and then along the way."""
        x0, z0, x1, z1 = bounds
        for ident, kind, pts in self.town.streets.lines:
            if kind not in LANE_TREES:
                continue
            dense = _resample(pts, 26.0)
            for k in range(1, len(dense) - 1):
                p = dense[k]
                if not (x0 <= p[0] < x1 and z0 <= p[1] < z1) or _distance(focus, p[0], p[1]) > levels.mid:
                    continue
                s = Stream(self.seed, 'street-tree', ident, k)
                if s.uniform() > LANE_TREES[kind] * (1.0 - float(self._crowding_at(p[None, 0], p[None, 1])[0])) ** 2:
                    continue
                tangent = dense[k + 1] - dense[k - 1]
                tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
                normal = np.array([-tangent[1], tangent[0]]) * s.choice((-1.0, 1.0))
                q = p + normal * (self.way_width.get(kind, 5.0) / 2 + 1.6)
                if (self.town.building_at(q[0], q[1]) is not None or bool(self.terrain.water(np.array([q[0]]), np.array([q[1]]))[0])
                        or self._on_bridge(q) or self._reserved_at(q[0], q[1])):
                    continue
                plant_tree(mesh, self.trees, self.height, 0 if _distance(focus, q[0], q[1]) < levels.near else 1, q, 6.5 + 2.5 * s.uniform(), s.child('t'))

    def river_banks(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float]) -> None:
        """Stone embankments along a river where it runs through the town, with a flight of steps down to the water here and there."""
        from openglcontext_towns.rivers import river_course
        course = river_course(self.terrain, bounds, step=8.0, reach=0.0)
        if course is None:
            return
        points, widths = course
        boundary = self.town.streets.boundary
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=1)
        saved = mesh.color
        mesh.color = None
        level = self.water_level
        direction = np.gradient(points[:, [0, 2]], axis=0)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        normals = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
        for side in (-1.0, 1.0):
            edge = points[:, [0, 2]] + normals * side * (widths[:, None] / 2 + 0.3)
            for i in range(len(edge) - 1):
                a, b = edge[i], edge[i + 1]
                mid = (a + b) / 2
                if not points_in_polygon(mid[None, :], boundary)[0] or self._on_bridge(mid):
                    continue
                if self.terrain.water(np.array([mid[0]]), np.array([mid[1]]))[0]:
                    continue
                top = min(max(float(self.height(a[0], a[1])), float(self.height(b[0], b[1]))) + 0.25, level + 2.4)
                if top - level < 0.4:
                    continue
                embankment(frame, a, b, level - 0.5, top)
                if i % 6 == 3 and side > 0:
                    toward = -normals[i] * side
                    steps(frame, mid, np.array([direction[i][0], direction[i][1]]), toward, top, level + 0.05, Stream(self.seed, 'bankstep', i))
        mesh.color = saved


def _face(mesh: MeshBuilder, material: str, bottom_a: np.ndarray, top_a: np.ndarray, bottom_b: np.ndarray, top_b: np.ndarray,
          facing: np.ndarray) -> None:
    """A vertical face between two columns, wound to look along ``facing`` (a horizontal unit vector)."""
    right = cross(-facing, UP)
    if float(np.dot(bottom_b - bottom_a, right)) < 0:
        bottom_a, top_a, bottom_b, top_b = bottom_b, top_b, bottom_a, top_a
    mesh.quad(material, bottom_a, bottom_b, top_b, top_a, cell=40.0)


def _distance(focus: Focus, x: float, z: float) -> float:
    """The distance from (x, z) to the nearest viewer, ``focus`` being one (x, z) or a sequence of them."""
    if isinstance(focus[0], (int, float)):
        one = cast('tuple[float, float]', focus)
        return math.hypot(x - one[0], z - one[1])
    return min(math.hypot(x - f[0], z - f[1]) for f in cast('Sequence[tuple[float, float]]', focus))


def _resample(pts: np.ndarray, spacing: float) -> np.ndarray:
    from openglcontext_towns.geometry import resample_polyline
    return resample_polyline(np.asarray(pts, dtype='f8'), spacing)


def _join(a: Mesh, b: Mesh) -> Mesh:
    """Two meshes as one, primitives sharing a material combined."""
    from opengl_extrusions import Primitive
    names: list[str] = []
    batches: dict[str, list[Primitive]] = {}
    for mesh in (a, b):
        for primitive in mesh.primitives:
            name = primitive.extras['material']
            if name not in batches:
                names.append(name)
                batches[name] = []
            batches[name].append(primitive)
    primitives = []
    for index, name in enumerate(names):
        parts = batches[name]
        offset = 0
        attrs: dict[str, list[np.ndarray]] = {}
        indices = []
        for part in parts:
            for key, value in part.attributes.items():
                attrs.setdefault(key, []).append(value)
            indices.append(part.indices + np.uint32(offset))
            offset += len(part.positions)
        primitives.append(Primitive({k: np.concatenate(v) for k, v in attrs.items()}, np.concatenate(indices),
                                    material=index, extras={'material': name}))
    return Mesh(primitives, a.name, [{'name': n} for n in names])
