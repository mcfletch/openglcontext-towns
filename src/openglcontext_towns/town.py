"""A town: a plan and a terrain turned, stage by stage, into streets, blocks, plots and buildings.

Each stage is computed when first asked for and kept. :class:`Town` holds the stages for one plan; a
changed plan is a new :class:`Town`, and blocks, plots and buildings whose inputs did not change
come out identical, since each draws only from a stream seeded by its own id.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import cached_property

import numpy as np

from openglcontext_towns.biography import (
    BuildingSpec,
    _apply_override,
    _capped_pitch,
    clear_of_roads,
    derive_building,
    footprints,
    pool_designs,
    resolve_overlaps,
    space_civic,
    vary_neighbours,
)
from openglcontext_towns.blocks import Block, blocks_from_faces, half_widths, subdivide
from openglcontext_towns.fields import Fields
from openglcontext_towns.graph import RoadGraph, build_graph, join_ends
from openglcontext_towns.plan import Feature, TownPlan
from openglcontext_towns.plots import Plot, plots_for_block
from openglcontext_towns.roadnet import RoadSurface, build_surface
from openglcontext_towns.streets import StreetNetwork, generate_streets
from openglcontext_towns.terrain import FlatTerrain, Terrain

__all__ = ['Town', 'on_land']


def _footprint_points(feature: Feature, margin: float) -> np.ndarray:
    """The corners, edge midpoints and centre of a feature's footprint, grown by ``margin`` metres."""
    half = np.array(feature.size) / 2 + margin
    c, s = math.cos(feature.angle), math.sin(feature.angle)
    local = [(a * half[0], b * half[1]) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return np.array([(feature.position[0] + x * c - z * s, feature.position[1] + x * s + z * c) for x, z in local])


def on_land(plan: TownPlan, terrain: Terrain, margin: float = 6.0) -> TownPlan:
    """``plan`` with every feature that stands partly in water moved to the nearest dry ground.

    A feature is looked for at growing distances round its place, over sixteen directions, until its whole footprint
    and ``margin`` metres around it are dry; it stays where it is when nothing within 150 m is dry.
    """
    for feature in plan.features:
        pts = _footprint_points(feature, margin)
        if not terrain.water(pts[:, 0], pts[:, 1]).any():
            continue
        found = None
        for radius in np.arange(6.0, 150.0, 6.0):
            for a in np.linspace(0.0, 2 * math.pi, 16, endpoint=False):
                moved = replace(feature, position=(feature.position[0] + radius * math.cos(a), feature.position[1] + radius * math.sin(a)))
                probe = _footprint_points(moved, margin)
                if not terrain.water(probe[:, 0], probe[:, 1]).any():
                    found = moved
                    break
            if found is not None:
                break
        if found is not None:
            plan = plan.with_feature(found)
    return plan


class Town:
    """The generated town for a plan on a terrain."""

    def __init__(self, plan: TownPlan, terrain: Terrain | None = None) -> None:
        self.terrain: Terrain = terrain if terrain is not None else FlatTerrain()
        self.plan = on_land(plan, self.terrain)
        self.seed = plan.world.seed
        self.fields = Fields(plan)

    @cached_property
    def streets(self) -> StreetNetwork:
        net = generate_streets(self.plan, self.terrain, self.fields)
        self.fields.set_main_roads([pts for _i, kind, pts in net.lines if kind == 'main'])
        return net

    @cached_property
    def graph(self) -> RoadGraph:
        net = self.streets
        kind = 'wall' if self.plan.world.walls else 'edge'
        ring = np.vstack([net.boundary, net.boundary[:1]])
        return build_graph([*net.polylines(), (ring, kind)])

    @cached_property
    def road_graph(self) -> RoadGraph:
        """The ways a person walks as one graph: every main way, street and lane, and the lanes the blocks are cut by (each once, though the
        blocks either side of it both hold it, and none across reserved ground), without the wall.
        """
        lines = [(np.asarray(pts, dtype='f8'), kind) for _i, kind, pts in self.streets.lines if kind in ('main', 'street', 'lane')]
        from openglcontext_towns.geometry import point_in_polygon
        reserved = self.reserved_polygons()
        seen: set[tuple[float, ...]] = set()
        for block in self.blocks:
            for a, b in block.lanes:
                key = tuple(sorted((round(float(a[0]), 1), round(float(a[1]), 1), round(float(b[0]), 1), round(float(b[1]), 1))))
                # a block cut across ground held for a landmark (the market square) has no lane there
                if key not in seen and not any(point_in_polygon((a + b) / 2.0, polygon) for polygon in reserved):
                    seen.add(key)
                    lines.append((np.array([a, b], dtype='f8'), 'lane'))
        joined = join_ends(lines)
        # a lane carried on to the way beside it must not have been carried on into ground held for a landmark
        kept = [(line, kind) for line, kind in joined
                if kind != 'lane' or not any(point_in_polygon((line[0] + line[-1]) / 2.0, polygon) for polygon in reserved)]
        return build_graph(kept)

    @cached_property
    def road_surface(self) -> RoadSurface:
        """The paved surface of :attr:`road_graph`: offset ways trimmed at the junctions, with kerbs (:func:`~openglcontext_towns.roadnet.build_surface`)."""
        from openglcontext_towns.roads import way_widths
        halves = {kind: width / 2.0 for kind, width in way_widths(self.plan.world.crowding).items()}
        return build_surface(self.road_graph.points, self.road_graph.edges, halves)

    @cached_property
    def blocks(self) -> list[Block]:
        """Every leaf block, after lanes are cut."""
        _ = self.streets
        leaves: list[Block] = []
        for block in blocks_from_faces(self.graph.faces(), keep_clear=self.plan.world.crowding > 0.0, halves=half_widths(self.plan.world.crowding)):
            leaves.extend(subdivide(block, self.fields, self.seed))
        return leaves

    @cached_property
    def candidate_plots(self) -> list[Plot]:
        """Every plot the blocks hold that is on dry, buildable ground, before any reservation."""
        out: list[Plot] = []
        for block in self.blocks:
            out.extend(plots_for_block(block, self.fields, self.seed))
        centres = np.array([p.centre for p in out]) if out else np.zeros((0, 2))
        if len(centres):
            from openglcontext_towns.terrain import slope
            wet = self.terrain.water(centres[:, 0], centres[:, 1])
            limit = self.plan.world.slope_limit
            # the ground under the whole plot, not its middle alone: a plot at the rim of a gorge has a level centre and a cliff at its back
            corners = np.concatenate([np.asarray(p.polygon, dtype='f8') for p in out])
            sizes = np.array([len(p.polygon) for p in out])
            owner = np.repeat(np.arange(len(out)), sizes)
            worst = slope(self.terrain, centres[:, 0], centres[:, 1], step=3.0)
            np.maximum.at(worst, owner, slope(self.terrain, corners[:, 0], corners[:, 1], step=3.0))
            out = [p for p, bad in zip(out, wet | (worst > limit)) if not bad]
        return out

    @cached_property
    def plots(self) -> list[Plot]:
        """The plots left once the plan's reservations and landmarks have taken their ground."""
        reserved = self.reserved_polygons()
        if not reserved:
            return list(self.candidate_plots)
        from openglcontext_towns.geometry import area, clip_convex
        keep = []
        for plot in self.candidate_plots:
            if any(len(clip_convex(plot.polygon, r)) >= 3 and area(clip_convex(plot.polygon, r)) > 0.05 * area(plot.polygon)
                   for r in reserved):
                continue
            keep.append(plot)
        return keep

    #: A block is a square when it is at least this large, metres squared, and less than ``SQUARE_BUILT`` of it has a building.
    SQUARE_AREA = 260.0
    SQUARE_BUILT = 0.2

    @cached_property
    def squares(self) -> list[Block]:
        """The blocks that ground and its neighbours left with little or nothing built: public squares and small markets."""
        built: dict[str, float] = {}
        for b in self.buildings:
            if b.plot is not None:
                built[b.plot.block] = built.get(b.plot.block, 0.0) + b.house.width * b.house.depth
        reserved = self.reserved_polygons()
        from openglcontext_towns.geometry import centroid, point_in_polygon
        found = []
        for block in self.blocks:
            if block.area < self.SQUARE_AREA or built.get(block.id, 0.0) > self.SQUARE_BUILT * block.area:
                continue
            middle = centroid(block.polygon)
            if any(point_in_polygon(middle, r) for r in reserved) or self._wet(block.polygon):
                continue
            found.append(block)
        return found

    def _wet(self, polygon: np.ndarray) -> bool:
        """Whether any of the ground inside ``polygon``, sampled every 1.5 m, is under water."""
        from openglcontext_towns.geometry import points_in_polygon, polygon_bounds
        x0, z0, x1, z1 = polygon_bounds(polygon)
        gx, gz = np.meshgrid(np.arange(x0, x1 + 1.5, 1.5), np.arange(z0, z1 + 1.5, 1.5))
        points = np.stack([gx.ravel(), gz.ravel()], axis=1)
        inside = points[points_in_polygon(points, polygon)]
        return bool(len(inside)) and bool(self.terrain.water(inside[:, 0], inside[:, 1]).any())

    def reserved_polygons(self) -> list[np.ndarray]:
        """Ground held empty or for a landmark: the plan's reservations, and each feature's footprint."""
        from openglcontext_towns.geometry import ensure_ccw
        polys = [ensure_ccw(np.array(r.polygon, dtype='f8')) for r in self.plan.reserves if len(r.polygon) >= 3]
        for f in self.plan.features:
            if f.kind in ('well', 'cross', 'gate'):
                continue
            half = np.array(f.size) / 2 + (6.0 if f.kind != 'market' else 0.0)
            c, s = np.cos(f.angle), np.sin(f.angle)
            corners = np.array([[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]])
            rot = np.array([[c, s], [-s, c]])
            polys.append(ensure_ccw(corners @ rot + np.array(f.position)))
        for z in self.plan.zones:
            if z.kind in ('park', 'no-build') and len(z.polygon) >= 3:
                polys.append(ensure_ccw(np.array(z.polygon, dtype='f8')))
        return polys

    @cached_property
    def buildings(self) -> list[BuildingSpec]:
        # neighbours are compared before reservations take plots away, so reserving ground does not change
        # the look of the buildings left beside it
        base = []
        for plot in self.candidate_plots:
            building = derive_building(plot, self.plan, self.seed, with_override=False)
            if building is not None:
                base.append(building)
        arranged = self._arranged(base)
        for hall in self._civic_candidates(arranged):
            tried = self._arranged([hall if b.id == hall.id else b for b in base] if any(b.id == hall.id for b in base) else [*base, hall])
            if any(b.id == hall.id and b.kind == 'civic' for b in tried):
                arranged = tried
                break
        standing = {p.id for p in self.plots}
        placed = [_apply_override(b, self.plan.override_for(b.id)) for b in arranged if b.id in standing]
        # buildings are resized after their roofs are pitched; the roof is capped for the size each one ends at
        sized = [replace(b, house=replace(b.house, pitch=_capped_pitch(b.house))) for b in placed]
        return [b for b in sized if not self._in_water(b)]

    def _in_water(self, spec: BuildingSpec) -> bool:
        """Whether any corner of the ground ``spec`` occupies is under water: a plot is judged at its middle and corners, a building stands where its
        frontage puts it."""
        corners = np.concatenate(footprints(spec))
        return bool(self.terrain.water(corners[:, 0], corners[:, 1]).any())

    #: How near the middle of town, metres, a civic hall stands at the farthest.
    CIVIC_REACH = 130.0

    def _arranged(self, base: list[BuildingSpec]) -> list[BuildingSpec]:
        """``base`` as the town stands: neighbours varied, buildings over a way or each other removed, halls apart, houses sharing designs."""
        return pool_designs(space_civic(resolve_overlaps(clear_of_roads(vary_neighbours(base, self.seed, self.plan.world.style), self.roads()))),
                            self.seed, self.plan.world.designs)

    def _civic_candidates(self, arranged: list[BuildingSpec]) -> list[BuildingSpec]:
        """Halls to try where the town has none near its middle: one for each wide main-street plot there, nearest first; none when it has one."""
        centre = np.array(self.plan.world.centre)
        if any(b.kind == 'civic' and float(np.linalg.norm(np.array(b.origin) - centre)) < self.CIVIC_REACH for b in arranged):
            return []
        standing = {p.id for p in self.plots}
        plots = sorted((p for p in self.candidate_plots if p.id in standing and p.kind == 'main' and p.width >= 8.5
                        and float(np.linalg.norm(p.centre - centre)) < self.CIVIC_REACH),
                       key=lambda p: float(np.linalg.norm(p.centre - centre)))[:10]
        halls = [derive_building(plot, self.plan, self.seed, with_override=False, force_kind='civic') for plot in plots]
        return [hall for hall in halls if hall is not None]

    def roads(self) -> list[tuple[float, np.ndarray]]:
        """Every way's half width and centreline: the streets and the lanes that cut the blocks."""
        from openglcontext_towns.roads import way_widths
        widths = way_widths(self.plan.world.crowding)
        roads = [(widths.get(kind, 5.0) / 2.0, np.asarray(pts, dtype='f8')) for _i, kind, pts in self.streets.lines if kind != 'edge']
        roads += [(widths['lane'] / 2.0, np.array([a, b], dtype='f8')) for block in self.blocks for a, b in block.lanes]
        return roads

    def building(self, building_id: str) -> BuildingSpec | None:
        return next((b for b in self.buildings if b.id == building_id), None)

    #: The side of a cell of the index ``building_at`` looks in, metres.
    _INDEX_CELL = 16.0

    @cached_property
    def _building_index(self) -> dict[tuple[int, int], list[tuple[BuildingSpec, np.ndarray, tuple[float, float, float, float]]]]:
        """Each grid cell to the buildings whose plot may reach it, in building order, with the plot's outline and bounds."""
        from openglcontext_towns.geometry import polygon_bounds
        cell = self._INDEX_CELL
        index: dict[tuple[int, int], list[tuple[BuildingSpec, np.ndarray, tuple[float, float, float, float]]]] = {}
        for b in self.buildings:
            if b.plot is None:
                continue
            box = polygon_bounds(b.plot.polygon)
            for ix in range(math.floor(box[0] / cell), math.floor(box[2] / cell) + 1):
                for iz in range(math.floor(box[1] / cell), math.floor(box[3] / cell) + 1):
                    index.setdefault((ix, iz), []).append((b, b.plot.polygon, box))
        return index

    def building_at(self, x: float, z: float) -> BuildingSpec | None:
        """The building whose plot holds the point."""
        from openglcontext_towns.geometry import point_in_polygon
        cell = self._INDEX_CELL
        for b, polygon, box in self._building_index.get((math.floor(x / cell), math.floor(z / cell)), ()):
            if box[0] <= x <= box[2] and box[1] <= z <= box[3] and point_in_polygon((x, z), polygon):
                return b
        return None
