"""The fields round the gate lane's town: outside the palisade, fenced, standing with crops and left with things in them."""
import numpy as np
import pytest

from openglcontext_towns.farmland import FieldMap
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
