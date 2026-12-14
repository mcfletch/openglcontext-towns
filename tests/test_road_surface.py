"""The roads a tile lays: offset surfaces trimmed at junctions, with kerb stones, from the town's road graph."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan

BOUNDS = (-60.0, -60.0, 60.0, 60.0)
ROAD_MATERIALS = ('cobble_warm', 'cobble_wet', 'dirt_dark')


@pytest.fixture(scope='module')
def town() -> Town:
    return Town(small_plan(), RollingTerrain(3, relief=4.0))


@pytest.fixture(scope='module')
def geometry(town: Town, library) -> TownGeometry:
    return TownGeometry(town, library)


@pytest.fixture(scope='module')
def laid(geometry: TownGeometry, library) -> MeshBuilder:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    geometry.ways(mesh, BOUNDS)
    return mesh


def triangles(mesh: MeshBuilder, names: tuple[str, ...]) -> np.ndarray:
    """Each triangle of the named materials as three (x, y, z) corners."""
    out = []
    for p in mesh.mesh().primitives:
        if p.extras['material'] in names:
            out.append(p.positions[p.indices.reshape(-1, 3)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def covered(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Whether each (x, z) point lies inside one of the triangles seen from above."""
    a, b, c = tris[:, 0, [0, 2]], tris[:, 1, [0, 2]], tris[:, 2, [0, 2]]
    out = np.zeros(len(points), dtype=bool)
    for k, p in enumerate(points):
        d1 = (p[0] - b[:, 0]) * (a[:, 1] - b[:, 1]) - (a[:, 0] - b[:, 0]) * (p[1] - b[:, 1])
        d2 = (p[0] - c[:, 0]) * (b[:, 1] - c[:, 1]) - (b[:, 0] - c[:, 0]) * (p[1] - c[:, 1])
        d3 = (p[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[1] - a[:, 1])
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        out[k] = bool(np.any(~(neg & pos)))
    return out


def test_the_roads_are_one_graph_of_the_streets_and_the_lanes_between_blocks(town: Town) -> None:
    graph = town.road_graph
    assert set(graph.edges.values()) <= {'main', 'street', 'lane'}
    assert {'main', 'street', 'lane'} <= set(graph.edges.values())
    chords = [(round(float(a[0]), 1), round(float(a[1]), 1), round(float(b[0]), 1), round(float(b[1]), 1))
              for block in town.blocks for a, b in block.lanes]
    assert len(set(chords)) < len(chords)                                       # lanes are shared by the blocks either side
    surface = town.road_surface
    assert surface.ways and surface.junctions and surface.kerbs


def test_no_lane_runs_across_ground_held_for_a_landmark(town: Town) -> None:
    from openglcontext_towns.geometry import point_in_polygon
    reserved = town.reserved_polygons()
    pts = np.asarray(town.road_graph.points)
    for (a, b), kind in town.road_graph.edges.items():
        if kind == 'lane':
            middle = (pts[a] + pts[b]) / 2.0
            assert not any(point_in_polygon(middle, polygon) for polygon in reserved)


def test_the_surface_is_laid_in_the_ways_materials_with_kerb_stones(laid: MeshBuilder) -> None:
    assert len(triangles(laid, ROAD_MATERIALS)) > 200
    assert len(triangles(laid, ('stone_dark',))) > 100


def test_the_surface_follows_the_graded_ground(laid: MeshBuilder, geometry: TownGeometry) -> None:
    tris = triangles(laid, ROAD_MATERIALS)
    points = tris.reshape(-1, 3)
    ground = geometry.height(points[:, 0], points[:, 2])
    assert float(np.abs(points[:, 1] - ground).max()) < 0.2


def test_every_street_centre_inside_the_bounds_is_under_the_surface(town: Town, laid: MeshBuilder) -> None:
    tris = triangles(laid, ROAD_MATERIALS)
    samples = []
    for _ident, kind, pts in town.streets.lines:
        if kind not in ('main', 'street'):
            continue
        for p in pts:
            if abs(p[0]) < 50.0 and abs(p[1]) < 50.0 and not town.terrain.water(np.array([p[0]]), np.array([p[1]]))[0]:
                samples.append(p)
    assert len(samples) > 40
    assert float(np.mean(covered(np.array(samples), tris))) > 0.97


def test_no_road_is_laid_over_water(library) -> None:
    river = np.array([[-300.0, 20.0], [300.0, 20.0]])
    terrain = RollingTerrain(7, relief=3.0, river=river, river_width=30.0)
    geometry = TownGeometry(Town(small_plan(), terrain), library)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    geometry.ways(mesh, BOUNDS)
    centres = triangles(mesh, ROAD_MATERIALS).mean(axis=1)
    assert len(centres) and not terrain.water(centres[:, 0], centres[:, 2]).any()


def test_a_road_at_night_is_wet(library) -> None:
    geometry = TownGeometry(Town(small_plan(mood='night'), RollingTerrain(3, relief=4.0)), library)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    geometry.ways(mesh, BOUNDS)
    assert len(triangles(mesh, ('cobble_wet',))) > 100 and len(triangles(mesh, ('cobble_warm',))) == 0


def test_a_retaining_wall_holds_the_ground_where_a_road_is_cut_into_a_hill(library) -> None:
    hill = RollingTerrain(3, relief=12.0)
    geometry = TownGeometry(Town(small_plan(), hill), library)
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    geometry.ways(mesh, BOUNDS)
    assert len(triangles(mesh, ('stone_warm',))) > 0


def _open_ends(town: Town, within: float = 6.0) -> list[int]:
    """The dead ends of the road graph with another way ahead of them, along the direction they run, within ``within`` metres."""
    graph = town.road_graph
    pts = np.asarray(graph.points)
    neighbours = graph.neighbours()
    out = []
    for node, others in neighbours.items():
        if len(others) != 1:
            continue
        heading = pts[node] - pts[others[0]]
        heading = heading / np.linalg.norm(heading)
        for a, b in graph.edges:
            if node in (a, b):
                continue
            run = pts[b] - pts[a]
            s = float(np.clip(np.dot(pts[node] - pts[a], run) / np.dot(run, run), 0.0, 1.0))
            toward = pts[a] + run * s - pts[node]
            gap = float(np.linalg.norm(toward))
            if 0.05 < gap < within and float(np.dot(toward / gap, heading)) > 0.9:
                out.append(node)
                break
    return out


def test_a_lane_that_stops_short_of_a_way_ahead_of_it_is_carried_on_to_its_centreline(town: Town) -> None:
    assert _open_ends(town) == []


def test_the_ends_of_lanes_are_nodes_on_the_ways_they_reach() -> None:
    from openglcontext_towns.graph import build_graph, join_ends
    street = np.array([[0.0, 0.0], [40.0, 0.0]])
    lane = np.array([[10.0, 3.7], [10.0, 20.0]])
    lines = join_ends([(street, 'street'), (lane, 'lane')], reach=9.0)
    graph = build_graph(lines)
    pts = np.asarray(graph.points)
    assert any(np.allclose(p, (10.0, 0.0), atol=0.01) for p in pts)
    degree = {n: sum(n in e for e in graph.edges) for n in range(len(pts))}
    junction = next(n for n, p in enumerate(pts) if np.allclose(p, (10.0, 0.0), atol=0.01))
    assert degree[junction] == 3


def test_a_lane_is_not_carried_past_the_reach_or_across_its_own_line() -> None:
    from openglcontext_towns.graph import join_ends
    street = np.array([[0.0, 0.0], [40.0, 0.0]])
    far = np.array([[10.0, 12.0], [10.0, 30.0]])
    lines = join_ends([(street, 'street'), (far, 'lane')], reach=9.0)
    assert np.allclose(lines[1][0], far)


def _flat(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.zeros_like(x)


def _dry(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.zeros(np.shape(x), dtype=bool)


def _meshed(surface, library) -> MeshBuilder:
    from openglcontext_towns.roadmesh import mesh_roads
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    materials = {'main': 'cobble_warm', 'street': 'cobble_warm', 'lane': 'dirt_dark'}
    mesh_roads(mesh, surface, height=_flat, wet=_dry, bounds=(-60.0, -60.0, 60.0, 60.0), materials=materials)
    return mesh


def test_a_way_that_runs_into_another_at_a_shallow_angle_has_no_kerb_across_the_paving(library) -> None:
    from openglcontext_towns.roadnet import build_surface
    surface = build_surface([(0.0, 0.0), (40.0, 0.0), (20.0, 0.0), (70.0, 12.0)],
                            {(0, 2): 'street', (2, 1): 'street', (2, 3): 'lane'}, {'street': 2.5, 'lane': 1.3})
    paving = surface.paving
    tops = triangles(_meshed(surface, library), ('stone_dark',))
    flat_tops = tops[np.ptp(tops[:, :, 1], axis=1) < 1e-6]
    centres = flat_tops.mean(axis=1)[:, [0, 2]]
    assert len(centres) > 10
    assert not any(paving.covers(p) for p in centres)


def test_a_dead_end_against_paving_has_no_cap_kerb_over_it(library) -> None:
    from openglcontext_towns.roadnet import build_surface
    surface = build_surface([(0.0, 0.0), (40.0, 0.0), (20.0, 3.0), (20.0, 20.0)],
                            {(0, 1): 'street', (2, 3): 'lane'}, {'street': 2.5, 'lane': 1.3})
    tops = triangles(_meshed(surface, library), ('stone_dark',))
    flat_tops = tops[np.ptp(tops[:, :, 1], axis=1) < 1e-6]
    centres = flat_tops.mean(axis=1)[:, [0, 2]]
    assert not any(surface.paving.covers(p) for p in centres)
