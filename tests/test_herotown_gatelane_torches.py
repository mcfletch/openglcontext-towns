"""A torch of the lane is fixed on a wall."""
import numpy as np
import pytest

from openglcontext_towns.herotown.gatelane import layout as gl


@pytest.fixture(scope='module')
def plan():
    return gl.plan_gatelane(7)


def _distance_to_front(plan, point):
    best = float('inf')
    for house in plan.houses:
        edge = house.end - house.start
        t = float(np.clip(np.dot(point - house.start, edge) / np.dot(edge, edge), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(house.start + edge * t - point)))
    return best


def test_every_wanted_torch_has_a_wall_to_hang_on(plan):
    assert len(gl.lane_torches(plan)) == len(gl.TORCH_WANTS)


def test_each_torch_touches_the_ground_floor_front_of_a_house(plan):
    for point, _out in gl.lane_torches(plan):
        assert _distance_to_front(plan, point) < 0.05
