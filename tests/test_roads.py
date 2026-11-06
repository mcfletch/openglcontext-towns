"""Roads graded to a level, and buildings kept off them."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from opengl_towns.biography import BuildingSpec, clear_of_roads
from opengl_towns.geometry import distance_to_polyline
from opengl_towns.house import HouseSpec
from opengl_towns.roads import SINK, WAY_WIDTH, RoadGrading, level_across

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
    from opengl_towns.terrain import RollingTerrain
    from opengl_towns.town import Town
    town = Town(small_plan(), RollingTerrain(3, relief=5.0))
    from opengl_towns.biography import footprints
    for b in town.buildings:
        shape = footprints(b)[0]
        samples = np.concatenate([shape, shape.mean(axis=0, keepdims=True)])
        for half, line in town._roads():
            if line[:, 0].max() < samples[:, 0].min() - 8 or line[:, 0].min() > samples[:, 0].max() + 8:
                continue
            assert float(distance_to_polyline(samples, line).min()) >= half - 0.4 - 1e-6, b.id
