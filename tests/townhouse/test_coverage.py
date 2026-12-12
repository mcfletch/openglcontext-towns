"""Buildings of the demonstration town that the planner holds a plan for, and the rule that stops those it does not."""
import pytest

from opengl_towns.townhouse.survey import examine

#: Buildings that had no plan under the first rules of the planner: no place for a stair (houses and tenements under 5 m wide, a merchant
#: of four storeys), a stair that left the ground floor unwalkable, and a cross wing in front of the main block.
PLANNED = {
    'pd436a9517f6e': 'house of two storeys 4.8 m wide',
    'pcd5f08542d84': 'house of two storeys 4.9 m wide',
    'pef66965adc2e': 'merchant of four storeys',
    'pc03cb903a2d3': 'shop of three storeys',
    'pb6712eae1f03': 'tenement of two storeys 4.4 m wide',
    'pda5e9cfb4591': 'tenement of three storeys 3.7 m wide',
    'p0e558b845f3e': 'house whose first stair left a room cut off',
    'pf177991cf42f': 'shop whose first stair left a room cut off',
    'pfcf1dfbaaac2': 'tenement whose first stair left a room cut off',
    'p859ab130bb59': 'house with a cross wing',
    'p715046121092': 'merchant with a cross wing',
    'p34eb407a1fa0': 'shop with a cross wing',
}

#: Buildings the planner gives no floor plan, with the rule that fails.
UNPLANNED = {
    'p4c1b015ba8b0': 'the front door stands behind the cross wing',
    'p68bd64d7b218': 'no place for a stair',
    'p8bd27b0d08cd': 'the ground floor cannot be walked round its stair',
    'p1c79828b0ce2': 'a carriage arch runs through the ground floor',
}


@pytest.mark.parametrize('building', PLANNED)
def test_a_building_planned_by_the_rules_is_walkable(building, town, hero_lib):
    found = examine(town.building(building), town.seed, hero_lib)
    assert (found.outcome, found.reason) == ('walkable', ''), PLANNED[building]


@pytest.mark.parametrize('building', UNPLANNED)
def test_a_building_with_no_plan_is_given_its_reason(building, town, hero_lib):
    found = examine(town.building(building), town.seed, hero_lib)
    assert (found.outcome, found.reason) == ('unplanned', UNPLANNED[building])
