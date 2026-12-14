"""The gate's and the postern's leaves hang from the jambs, meet in the middle when shut and open into the close; the colliders stand in for what they replace."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral.yard_doors import (
    GATE_LEAF,
    POSTERN_LEAF,
    collider_model,
    leaf_model,
    leaf_poses,
    trunk_collider_model,
)
from openglcontext_towns.heroes.cathedral.yard_sizes import GATE_REACH, WALL_HEIGHT, WALL_THICK


def rotate(yaw, vector):
    """A model vector turned ``yaw`` about +y the way a node's rotation turns it."""
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = vector
    return np.array([x * c + z * s, y, -x * s + z * c])


def tip(pose, width, yaw):
    return np.array(pose.hinge) + rotate(yaw, (pose.extends * width, 0.0, 0.0))


@pytest.mark.parametrize('yaw', [0.0, math.pi / 2.0, math.pi, -math.pi / 2.0])
class TestHanging:
    def test_the_leaves_hang_from_the_two_jambs(self, yaw):
        x, z, half = 10.0, -20.0, 1.3
        west, east = leaf_poses(x, z, yaw, half)
        assert math.dist((west.hinge[0], west.hinge[2]), (east.hinge[0], east.hinge[2])) == pytest.approx(2.0 * half)
        mid = ((west.hinge[0] + east.hinge[0]) / 2.0, (west.hinge[2] + east.hinge[2]) / 2.0)
        assert mid == pytest.approx((x, z))

    def test_shut_the_leaves_meet_at_the_middle(self, yaw):
        west, east = leaf_poses(0.0, 0.0, yaw, 1.3)
        a, b = tip(west, 1.3, west.shut), tip(east, 1.3, east.shut)
        assert np.linalg.norm(a - b) < 1e-9

    def test_open_the_leaves_lie_inside_the_close_along_the_wall(self, yaw):
        west, east = leaf_poses(0.0, 0.0, yaw, 1.3)
        outward = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
        for pose in (west, east):
            end = tip(pose, 1.28, pose.opened)
            assert float(np.dot(end - np.array(pose.hinge), outward)) == pytest.approx(-1.28)


class TestTheLeafModels:
    def test_a_gate_leaf_extends_from_its_hinge_and_rises_with_the_arch(self, hero_lib):
        width, arch = GATE_LEAF
        west = leaf_model(hero_lib, 'gate-w', width, arch, 1)
        east = leaf_model(hero_lib, 'gate-e', width, arch, -1)
        low, high = west.bounds()
        assert low[0] == pytest.approx(0.0, abs=0.01) and high[0] == pytest.approx(width, abs=0.02)
        assert high[1] == pytest.approx(arch.crown, abs=0.06) and -0.01 <= low[1] <= 0.05 and high[2] - low[2] < 0.25
        low, high = east.bounds()
        assert high[0] == pytest.approx(0.0, abs=0.01) and low[0] == pytest.approx(-width, abs=0.02)

    def test_the_gate_leaves_fill_the_clear_width_of_the_gate(self):
        assert 2.0 * GATE_LEAF[0] == pytest.approx(2.0 * 1.3 - 0.02)
        assert 2.0 * GATE_REACH['yard_gate'] - 2.0 * 1.3 == pytest.approx(2.0)

    def test_the_postern_door_fills_its_opening(self, hero_lib):
        width, arch = POSTERN_LEAF
        door = leaf_model(hero_lib, 'postern', width, arch, -1, straps=2)
        low, high = door.bounds()
        assert width == pytest.approx(arch.span - 0.02)
        assert low[0] == pytest.approx(-width, abs=0.02) and high[1] == pytest.approx(arch.crown, abs=0.06)

    def test_each_leaf_has_three_levels_that_get_smaller(self, hero_lib):
        width, arch = GATE_LEAF
        leaf = leaf_model(hero_lib, 'gate-w', width, arch, 1)
        counts = [leaf.triangles(level) for level in range(3)]
        assert counts[0] > counts[1] > counts[2] > 0 and counts[0] <= 2500, counts

    def test_the_leaf_is_drawn_from_boards_that_are_less_than_the_opening_high(self, hero_lib):
        width, arch = GATE_LEAF
        leaf = leaf_model(hero_lib, 'gate-w', width, arch, 1)
        assert leaf.bounds()[1][1] < WALL_HEIGHT + 1.0


class TestTheColliders:
    def test_the_bay_collider_lies_inside_the_bays_core_and_is_a_dozen_triangles(self, hero_lib):
        model = collider_model(hero_lib)
        low, high = model.bounds()
        assert low[0] > -1.5 and high[0] < 1.5 and high[1] < WALL_HEIGHT and max(abs(low[2]), high[2]) < WALL_THICK / 2.0 and model.triangles() <= 12
        assert (high - low)[0] > 2.8 and (high - low)[2] > 0.4

    def test_the_trunk_collider_is_a_column_inside_the_trunk_to_the_fork(self, hero_lib):
        model = trunk_collider_model(hero_lib)
        low, high = model.bounds()
        assert 1.3 <= high[1] <= 1.4 and (high[0] - low[0]) <= 0.45 and model.triangles() < 100
