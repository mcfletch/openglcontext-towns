"""The fields round the gate lane's town: outside the palisade, fenced, standing with crops and left with things in them."""
import numpy as np
import pytest

from openglcontext_towns.farmland import FieldMap
from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.gatelane import fields
from openglcontext_towns.herotown.gatelane import layout as gl


@pytest.fixture(scope='module')
def parcels():
    return fields.plan_fields(7)


@pytest.fixture(scope='module')
def things(parcels):
    return fields.plan_things(7, parcels)


def test_fields_lie_outside_the_palisade_on_every_side(parcels):
    wall = gl.village_polygon()
    middles = np.array([p.polygon.mean(axis=0) for p in parcels])
    assert not any(gl.inside(wall, corner) for p in parcels for corner in p.polygon)
    assert (middles[:, 0] < -70).sum() >= 8 and (middles[:, 0] > 70).sum() >= 8
    assert (middles[:, 1] < -95).sum() >= 8 and (middles[:, 1] > 165).sum() >= 4


def test_the_fields_grow_several_things_and_most_are_fenced(parcels):
    assert len({p.crop for p in parcels}) >= 5
    assert sum(p.boundary == 'fence' for p in parcels) > len(parcels) / 2


def test_scarecrows_tools_and_a_shed_or_two_are_left_in_them(parcels, things):
    kinds = [t.kind for t in things]
    assert kinds.count('scarecrow') >= 6 and 2 <= kinds.count('shed') <= 4
    assert len({'rake', 'fork', 'hoe', 'spade', 'bucket', 'barrow'} & set(kinds)) >= 4
    fieldmap = FieldMap(parcels, 7)
    assert all(fieldmap.parcel_at(t.x, t.z) >= 0 for t in things)


@pytest.fixture(scope='module')
def copses():
    return fields.plan_copses(7)


def test_copses_are_left_uncleared_among_the_fields(parcels, copses):
    wall, road = gl.village_polygon(), fields.gate_road()
    assert len(copses) >= 8
    fieldmap = FieldMap(parcels, 7)
    trees = np.array([(t.x, t.z) for c in copses for t in c.trees])
    assert not points_in_polygon(trees, wall).any() and distance_to_polyline(trees, road).min() > 4.0
    assert distance_to_polyline(trees, wall).min() > 3.0
    assert all(fieldmap.parcel_at(x, z) < 0 for x, z in trees), 'no tree stands in a sown field'
    near = [c for c in copses if distance_to_polyline(c.middle[None], wall)[0] < fields.NEAR]
    assert 2 <= len(near) < len(copses)


def test_a_copse_is_of_several_kinds_and_heights_with_its_tall_trees_inside(copses):
    for copse in copses:
        heights = np.array([t.height for t in copse.trees])
        assert len(copse.trees) >= 8 and heights.max() > 2.0 * heights.min()
        out = np.array([np.hypot(t.x - copse.middle[0], t.z - copse.middle[1]) for t in copse.trees])
        inner = out < np.median(out)
        assert heights[inner].mean() > heights[~inner].mean()
    assert {'oak', 'maple', 'fir'} <= {t.species for c in copses for t in c.trees}


def test_a_copse_near_the_town_is_drawn_as_trees_and_a_far_one_as_cards(copses):
    class Planted:
        def __init__(self):
            self.levels, self.tufted = [], 0

        def plant(self, mesh, ground, species, x, z, yaw, height, variant, level):
            self.levels.append(level)

        def tufts(self, mesh, x, y, z, scale, yaw, pick):
            self.tufted += len(x)

    wall = gl.village_polygon()
    by_distance = sorted(copses, key=lambda c: distance_to_polyline(c.middle[None], wall)[0])
    for copse, level in ((by_distance[0], 1), (by_distance[-1], 2)):
        planted = Planted()
        fields.draw_copse(None, planted, copse, lambda x, z: np.zeros_like(x), 7)
        assert planted.levels == [level] * len(copse.trees) and planted.tufted > len(copse.trees)
