"""Roads graded to a level, and buildings kept off them."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from openglcontext_towns.biography import BuildingSpec, clear_of_roads
from openglcontext_towns.geometry import distance_to_polyline
from openglcontext_towns.house import HouseSpec
from openglcontext_towns.roads import SINK, WAY_WIDTH, RoadGrading, level_across

from .test_town import small_plan


def slope(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Ground that falls 0.2 m for every metre toward -z."""
    return 0.2 * np.asarray(z, dtype='f8')


def dry(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.zeros(np.broadcast(x, z).shape, dtype=bool)


def grading(ground=slope) -> RoadGrading:
    return RoadGrading(ground, dry, [('street', np.array([[-40.0, 0.0], [40.0, 0.0]]))], WAY_WIDTH)


def test_level_ground_gives_a_road_at_the_mean_and_a_slope_gives_one_near_the_lower_edge() -> None:
    assert float(level_across(np.array(1.0), np.array(1.1))) == 1.05
    lower = float(level_across(np.array(0.0), np.array(2.0)))
    assert 0.0 < lower < 0.5


def test_a_road_across_a_slope_is_cut_into_the_high_side_and_follows_the_ground_on_the_low_side() -> None:
    g = grading()
    half = WAY_WIDTH['street'] / 2
    at_high = float(g.delta(np.array(0.0), np.array(half - 0.3)))
    at_low = float(g.delta(np.array(0.0), np.array(-half + 0.3)))
    assert at_high < -0.3 and abs(at_low) < 0.1
    level = float(g.profiles[0].level[len(g.profiles[0].level) // 2])
    centre_ground = float(g.delta(np.array(0.0), np.array(0.0))) + float(slope(np.array(0.0), np.array(0.0)))
    assert abs(centre_ground - level) < 0.02


def test_ground_far_from_a_road_is_left_as_the_terrain_has_it() -> None:
    g = grading()
    assert abs(float(g.delta(np.array(0.0), np.array(30.0)))) < 1e-9
    assert abs(float(g.sink(np.array(0.0), np.array(30.0)))) < 1e-9


def test_the_ground_is_sunk_across_the_road_and_not_beside_it() -> None:
    g = grading(lambda x, z: np.zeros(np.broadcast(x, z).shape))
    assert float(g.sink(np.array(5.0), np.array(0.0))) > 0.99
    assert float(g.sink(np.array(5.0), np.array(WAY_WIDTH['street'] / 2 + 1.5))) < 0.01
    assert SINK > 0.05


def test_grading_answers_arrays_of_any_shape() -> None:
    g = grading()
    x, z = np.meshgrid(np.linspace(-60.0, 60.0, 7), np.linspace(-10.0, 10.0, 5))
    assert g.delta(x, z).shape == x.shape
    assert g.delta(np.array(3.0), np.array(1.0)).shape == ()


def test_a_building_over_a_road_is_dropped_and_one_at_its_edge_stays() -> None:
    road = (WAY_WIDTH['main'] / 2, np.array([[-30.0, 0.0], [30.0, 0.0]]))
    base = BuildingSpec('edge', 'house', HouseSpec(width=6.0, depth=8.0, jetty=(0.0, 0.0, 0.0)), (0.0, WAY_WIDTH['main'] / 2), 0.0, 40.0, 0.3)
    # yaw 0 puts the back toward -z: this one stands on the +z side with its front at the road edge, facing away from the road
    base = replace(base, yaw=3.14159265)
    on_it = replace(base, id='on', origin=(0.0, 0.5), yaw=0.0)
    kept = clear_of_roads([base, on_it], [road])
    assert [b.id for b in kept] == ['edge']


def test_no_building_in_a_town_stands_over_a_way(library) -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    town = Town(small_plan(), RollingTerrain(3, relief=5.0))
    from openglcontext_towns.biography import footprints
    for b in town.buildings:
        shape = footprints(b)[0]
        samples = np.concatenate([shape, shape.mean(axis=0, keepdims=True)])
        for half, line in town.roads():
            if line[:, 0].max() < samples[:, 0].min() - 8 or line[:, 0].min() > samples[:, 0].max() + 8:
                continue
            assert float(distance_to_polyline(samples, line).min()) >= half - 0.4 - 1e-6, b.id


def test_a_flat_pad_cuts_the_ground_to_one_level_and_sinks_the_mesh_under_it() -> None:
    outline = np.array([[-10.0, -8.0], [10.0, -8.0], [10.0, 8.0], [-10.0, 8.0]])
    g = RoadGrading(slope, dry, [], WAY_WIDTH, pads=[outline])
    level = g.pads[0][1]
    for x, z in ((0.0, 0.0), (8.0, 6.0), (-9.0, -7.0)):
        assert abs(float(slope(np.array(x), np.array(z))) + float(g.delta(np.array(x), np.array(z))) - level) < 0.02
        assert float(g.sink(np.array(x), np.array(z))) > 0.99
    assert abs(float(g.delta(np.array(0.0), np.array(30.0)))) < 1e-9


def test_the_market_floor_is_flat_and_the_ground_under_it_is_below(library) -> None:
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    geometry = TownGeometry(Town(small_plan(), RollingTerrain(3, relief=8.0)), library)
    corners = [(-14.0, -10.0), (14.0, -10.0), (14.0, 10.0), (-14.0, 10.0), (0.0, 0.0)]
    heights = [float(geometry.height(np.array(x), np.array(z))) for x, z in corners]
    assert max(heights) - min(heights) < 0.03
    sunk = float(geometry.height(np.array(0.0), np.array(0.0))) - 0.03 - 0.22 * float(geometry.grading.sink(np.array(0.0), np.array(0.0)))
    assert sunk < min(heights) - 0.2


def test_where_a_way_runs_into_a_wider_one_the_wider_draws_the_crossing_and_the_levels_meet() -> None:
    ground = lambda x, z: 0.05 * np.asarray(x, dtype='f8') + 0.0 * np.asarray(z, dtype='f8')  # noqa: E731 a plain slope along x
    main = ('main', np.array([[-40.0, 0.0], [40.0, 0.0]]))
    side = ('street', np.array([[0.0, -40.0], [0.0, 40.0]]))
    g = RoadGrading(ground, dry, [side, main], WAY_WIDTH)
    by_kind = {p.kind: p for p in g.profiles}
    narrow, wide = by_kind['street'], by_kind['main']
    assert wide.covered is not None and not wide.covered.any()
    assert narrow.covered is not None and narrow.covered.any()
    inside = np.hypot(narrow.centre[:, 0], narrow.centre[:, 1] - 0.0) <= WAY_WIDTH['main'] / 2
    assert bool(narrow.covered[inside].all())
    assert bool(narrow.covered[~(np.abs(narrow.centre[:, 1]) <= WAY_WIDTH['main'] / 2 + 0.1)].sum() == 0)
    at_join = int(np.argmin(np.abs(narrow.centre[:, 1])))
    assert abs(float(narrow.level[at_join]) - float(wide.level[np.argmin(np.abs(wide.centre[:, 0]))])) < 0.02


def test_a_verge_run_is_never_laid_across_another_street(library) -> None:
    from openglcontext_towns.tiles import Levels
    geometry = _geometry_for_roads(library)
    mesh = geometry._builder(1.0)
    geometry.verge_boundaries(mesh, (-120.0, -120.0, 120.0, 120.0), (0.0, 0.0), Levels(200.0, 300.0))
    points = np.concatenate([p.positions for p in mesh.mesh().primitives])
    sink = geometry.grading.sink(points[:, 0], points[:, 2])
    assert float((sink > 0.5).mean()) < 0.01


def _geometry_for_roads(library):
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.town import Town
    return TownGeometry(Town(small_plan(), RollingTerrain(3, relief=5.0)), library)


def test_building_colliders_cover_each_footprint_and_stay_close_to_it() -> None:
    from openglcontext_towns.biography import footprints
    from openglcontext_towns.terrain import RollingTerrain
    from openglcontext_towns.town import Town
    from openglcontext_towns.walk import building_colliders
    town = Town(small_plan(), RollingTerrain(3, relief=5.0))
    positions, radii = building_colliders(town)
    assert len(positions) >= len(town.buildings) and len(positions) == len(radii)
    spec = town.buildings[0]
    shape = footprints(spec)[0]
    centre = shape.mean(axis=0)
    inside = np.hypot(positions[:, 0] - centre[0], positions[:, 2] - centre[1])
    assert float(inside.min()) < max(np.linalg.norm(shape[1] - shape[0]), np.linalg.norm(shape[3] - shape[0])) / 2
    for corner in shape:
        reach = np.hypot(positions[:, 0] - corner[0], positions[:, 2] - corner[1]) - radii
        assert float(reach.min()) < 0.21 * min(np.linalg.norm(shape[1] - shape[0]), np.linalg.norm(shape[3] - shape[0])) + 0.05
