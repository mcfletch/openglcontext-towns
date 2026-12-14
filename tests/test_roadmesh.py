"""Road surfaces as triangles: ribbons, junction fans and kerb stones laid at the height of the ground."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.geometry import area
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.roadmesh import KERB_HEIGHT, LIFT, mesh_roads
from openglcontext_towns.roadnet import build_surface

HALVES = {'main': 3.7, 'street': 2.5, 'lane': 1.3}
MATERIALS = {'main': 'cobble_warm', 'street': 'cobble_warm', 'lane': 'dirt_dark'}
BOUNDS = (-500.0, -500.0, 500.0, 500.0)


def flat(x, z):
    return np.zeros(np.broadcast(np.asarray(x), np.asarray(z)).shape)


def dry(x, z):
    return np.zeros(np.broadcast(np.asarray(x), np.asarray(z)).shape, dtype=bool)


def build(library, points, edges, *, height=flat, wet=dry):
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    mesh_roads(mesh, build_surface(points, edges, HALVES), height=height, wet=wet, bounds=BOUNDS, materials=MATERIALS)
    return mesh


def triangles(mesh: MeshBuilder, material: str) -> np.ndarray:
    arrays = mesh.chunks[material].arrays()
    return arrays['positions'][arrays['indices'].reshape(-1, 3)].astype('f8')


def up_area(tri: np.ndarray) -> float:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return float((np.linalg.norm(n, axis=1) / 2)[n[:, 1] > 0].sum())


def test_a_straight_way_is_a_surface_the_width_of_the_way_all_facing_up(library) -> None:
    mesh = build(library, [(0, 0), (40, 0)], {(0, 1): 'street'})
    tri = triangles(mesh, 'cobble_warm')
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (n[:, 1] > 0).all()
    assert up_area(tri) == np.float64(up_area(tri)) and abs(up_area(tri) - 40 * 5.0) < 2.0


def test_a_t_junction_is_one_surface_with_no_overlap(library) -> None:
    mesh = build(library, [(0, 0), (-30, 0), (30, 0), (0, 30)], {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street'})
    assert abs(up_area(triangles(mesh, 'cobble_warm')) - (60 * 7.4 + 26.3 * 5.0)) < 6.0


def test_the_surface_lies_on_the_ground_a_hand_above_it(library) -> None:
    slope = lambda x, z: 0.1 * np.asarray(x)  # noqa: E731 - ground rising 10 cm a metre along x
    tri = triangles(build(library, [(0, 0), (40, 0)], {(0, 1): 'street'}, height=slope), 'cobble_warm').reshape(-1, 3)
    assert np.allclose(tri[:, 1] - 0.1 * tri[:, 0], LIFT, atol=0.1)                  # on the ground at each point, give or take the crown


def test_kerb_stones_run_along_both_edges_a_step_above_the_road(library) -> None:
    mesh = build(library, [(0, 0), (40, 0)], {(0, 1): 'street'})
    kerb = triangles(mesh, 'stone_dark').reshape(-1, 3)
    top = kerb[kerb[:, 1] > LIFT + KERB_HEIGHT - 0.02]
    assert top[:, 2].min() < -2.4 and top[:, 2].max() > 2.4                            # one each side of the road
    assert np.isclose(top[:, 1].max(), LIFT + KERB_HEIGHT, atol=0.02)


def test_no_kerb_stands_across_the_mouth_of_a_street_that_meets_a_main_way(library) -> None:
    mesh = build(library, [(0, 0), (-30, 0), (30, 0), (0, 30)], {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street'})
    kerb = triangles(mesh, 'stone_dark').reshape(-1, 3)
    top = kerb[kerb[:, 1] > LIFT + KERB_HEIGHT - 0.02]
    mouth = top[(np.abs(top[:, 0]) < 2.3) & (np.abs(top[:, 2] - 3.7) < 0.5)]
    assert len(mouth) == 0


def test_nothing_is_laid_over_water(library) -> None:
    river = lambda x, z: (np.asarray(z) > 10.0) & (np.asarray(z) < 20.0)  # noqa: E731 - a river across the way
    mesh = build(library, [(0, 0), (0, 40)], {(0, 1): 'street'}, wet=river)
    tri = triangles(mesh, 'cobble_warm').reshape(-1, 3)
    assert not ((tri[:, 2] > 11.0) & (tri[:, 2] < 19.0)).any() and (tri[:, 2] > 20.0).any() and (tri[:, 2] < 10.0).any()


def test_a_way_whose_corners_have_crossed_is_not_laid(library) -> None:
    points = [(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30), (1.0, 1.2)]
    edges = {(0, 1): 'street', (0, 2): 'street', (0, 3): 'street', (0, 4): 'street', (0, 5): 'street'}
    mesh = build(library, points, edges)
    tri = triangles(mesh, 'cobble_warm').reshape(-1, 3)
    surface = build_surface(points, edges, HALVES)
    analytic = sum(abs(area(w.polygon)) for w in surface.ways.values() if not w.inverted) + sum(abs(area(p)) for p in surface.junctions.values())
    assert any(w.inverted for w in surface.ways.values()) and len(tri) > 0
    assert abs(up_area(triangles(mesh, 'cobble_warm')) - analytic) < 4.0


def test_ways_outside_the_bounds_are_left_for_another_tile(library) -> None:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    mesh_roads(mesh, build_surface([(0, 0), (40, 0)], {(0, 1): 'street'}, HALVES), height=flat, wet=dry, bounds=(200.0, 200.0, 300.0, 300.0), materials=MATERIALS)
    assert mesh.triangle_count() == 0


def test_a_kerb_stone_whose_back_reaches_into_water_is_not_laid(library) -> None:
    # the river's bank lies 0.1 m outside the road's edge: the stone's inner face is on dry ground and its back is in the water
    bank = lambda x, z: np.asarray(z) > 2.6  # noqa: E731 - water starting just outside the right edge of a street 2.5 m either side
    mesh = build(library, [(0, 0), (40, 0)], {(0, 1): 'street'}, wet=bank)
    kerb = triangles(mesh, 'stone_dark').reshape(-1, 3)
    assert not (kerb[:, 2] > 2.6).any()


def test_paving_is_mapped_in_world_space_whatever_way_the_road_runs(library) -> None:
    """Every triangle of a road surface has the one texture scale and no shear: the cobbles are the same size on a diagonal street,
    on a bend and on a junction fan."""
    points = [(0, 0), (-30, -12), (30, 25), (4, 40), (-20, 34)]
    mesh = build(library, points, {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street', (0, 4): 'street'})
    arrays = mesh.chunks['cobble_warm'].arrays()
    scale = library['cobble_warm'].scale
    positions, uvs = arrays['positions'][arrays['indices'].reshape(-1, 3)], arrays['uvs'][arrays['indices'].reshape(-1, 3)]
    worst = 0.0
    for p, uv in zip(positions, uvs, strict=True):
        edges, shifts = np.array([p[1, [0, 2]] - p[0, [0, 2]], p[2, [0, 2]] - p[0, [0, 2]]]), np.array([uv[1] - uv[0], uv[2] - uv[0]])
        if abs(np.linalg.det(edges)) < 1e-9:
            continue
        stretch = np.linalg.svd(np.linalg.solve(edges, shifts), compute_uv=False) * scale
        worst = max(worst, float(np.abs(stretch - 1.0).max()))
    assert worst < 0.01


def test_a_way_meets_its_junction_with_no_step_between_them(library) -> None:
    """The crown of a way dies away over its last row, so the way ends level with the junction fan and no open wedge shows the ground."""
    from openglcontext_towns.roadmesh import JUNCTION_LIFT
    points = [(0, 0), (-30, 0), (30, 0), (0, 30)]
    edges = {(0, 1): 'main', (0, 2): 'main', (0, 3): 'street'}
    surface = build_surface(points, edges, HALVES)
    mesh = build(library, points, edges)
    arrays = mesh.chunks['cobble_warm'].arrays()
    vertices = arrays['positions'][np.unique(arrays['indices'])]
    for polygon in surface.junctions.values():
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
            along = (b - a) / np.linalg.norm(b - a)
            offset = vertices[:, [0, 2]] - a
            on_edge = (np.abs(offset @ np.array([-along[1], along[0]])) < 0.02) & (offset @ along > -0.02) & (offset @ along < np.linalg.norm(b - a) + 0.02)
            assert on_edge.any()
            assert float(vertices[on_edge, 1].max()) < LIFT + JUNCTION_LIFT + 1e-6
