"""What the gate lane's town shows of the attack it expects: repairs, claw marks, watch fires and a shed given up."""
import numpy as np
import pytest

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.gatelane import fields, omens, wood
from openglcontext_towns.herotown.gatelane import layout as gl


@pytest.fixture(scope='module')
def parcels():
    return fields.plan_fields(7)


@pytest.fixture(scope='module')
def signs(parcels):
    return omens.plan_omens(7, parcels)


def test_the_palisade_is_patched_with_new_stakes_on_its_outer_side(signs):
    wall = gl.village_polygon()
    assert len(signs.repairs) >= 3
    for repair in signs.repairs:
        at, out = np.array(repair.middle), np.array(repair.outward)
        assert distance_to_polyline(at[None], wall)[0] < 0.05 and not gl.inside(wall, at + out) and gl.inside(wall, at - out)


def test_claw_marks_are_on_the_gate_and_the_wall_and_fires_burn_outside(signs):
    wall = gl.village_polygon()
    assert len(signs.claws) >= 4 and any(abs(c.x) < 2.1 and abs(c.z - gl.GATE_Z) < 0.2 for c in signs.claws)
    assert len(signs.fires) >= 2 and not points_in_polygon(np.array(signs.fires), wall).any()


def test_a_shed_far_out_by_the_forest_is_given_up_with_room_clear_of_trees(parcels, signs):
    x, z, _ = signs.shed
    out = np.array((x, z)) - wood.CENTRE
    assert np.linalg.norm(out) > 130.0 and all(not points_in_polygon(np.array([[x, z]]), p.polygon)[0] for p in parcels)
    assert distance_to_polyline(np.array([[x, z]]), wood.gate_road())[0] < 30.0, 'it is seen from the road'
    trees = wood.plan_wood(7, parcels, clearings=[(x, z, omens.SHED_CLEARING)])
    assert min(np.hypot(t.x - x, t.z - z) for t in trees) > omens.SHED_CLEARING
