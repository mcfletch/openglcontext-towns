"""The forest round the gate lane's fields: its edge, its depth and what grows in it."""
import numpy as np
import pytest

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.gatelane import fields, wood
from openglcontext_towns.herotown.gatelane import layout as gl


@pytest.fixture(scope='module')
def parcels():
    return fields.plan_fields(7)


@pytest.fixture(scope='module')
def trees(parcels):
    return wood.plan_wood(7, parcels)


@pytest.fixture(scope='module')
def placed(trees):
    """Each tree's (x, z), bearing from the middle of the town in [0, 1) and depth into the forest, metres."""
    at = np.array([(t.x, t.z) for t in trees])
    out = at - wood.CENTRE
    bearing = np.arctan2(out[:, 1], out[:, 0])
    return at, bearing % (2 * np.pi) / (2 * np.pi), np.linalg.norm(out, axis=1) - wood.wood_edge(bearing, 7)


def test_the_edge_of_the_forest_comes_in_and_draws_back():
    edge = wood.wood_edge(np.linspace(-np.pi, np.pi, 720, endpoint=False), 7)
    bends = ((edge > np.roll(edge, 1)) & (edge >= np.roll(edge, -1))).sum()
    assert edge.max() - edge.min() > 50.0 and bends >= 5
    assert edge.min() > 125.0, 'the fields keep their room'


def test_the_forest_stands_clear_of_the_town_its_road_and_the_fields(parcels, placed):
    at = placed[0]
    assert not points_in_polygon(at, gl.village_polygon()).any()
    assert distance_to_polyline(at, wood.gate_road()).min() > 4.0
    for parcel in parcels:
        assert not points_in_polygon(at, parcel.polygon).any(), parcel.id


def test_the_forest_is_deep_on_every_side_with_stragglers_before_it(placed):
    _, bearing, depth = placed
    for low in np.arange(0.0, 1.0, 1.0 / 12.0):
        here = depth[(bearing >= low) & (bearing < low + 1.0 / 12.0)]
        assert ((here >= 0.0) & (here < 20.0)).sum() > 20 and (here > 80.0).sum() > 20
    assert 30 < (depth < -3.0).sum() < len(depth) / 10


def test_the_forest_has_stands_of_several_kinds_and_a_broken_skyline(trees, placed):
    species = np.array([t.species for t in trees])
    heights = np.array([t.height for t in trees])
    _, _, depth = placed
    for kind in ('fir', 'oak', 'maple'):
        assert (species == kind).mean() > 0.12, kind
    assert heights.std() > 0.25 * heights.mean() and heights.max() > 19.0 and heights.min() < 4.0
    assert heights[(depth >= 0) & (depth < 6)].mean() < heights[depth > 30].mean()
