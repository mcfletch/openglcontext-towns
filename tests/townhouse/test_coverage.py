"""Buildings of the demonstration town that the planner holds a plan for, and the rule that stops those it does not."""
import pytest

from openglcontext_towns.townhouse.survey import examine

#: Buildings that had no plan under the first rules of the planner: no place for a stair (houses and tenements under 5 m wide, a merchant
#: of four storeys, a storey under 2.5 m under a stair), a stair that left the ground floor unwalkable, a cross wing in front of the
#: main block, an arcade in front of the ground floor a fireplace in the way of the door and a carriage passage through the ground floor.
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
    'p68bd64d7b218': 'house with a newel stair',
    'p4ffcc21153c6': 'tenement with a newel stair',
    'p52605bb82b09': 'tenement of three storeys with a newel stair',
    'p3e09aa4d76ef': 'tenement of three storeys with a newel stair and no back door',
    'p0d15453b92b4': 'tenement of three storeys with no back door',
    'p4c1b015ba8b0': 'merchant of four storeys with a cross wing',
    'p44a213c3264c': 'merchant behind an arcade',
    'p22074deaf4b7': 'merchant behind an arcade, with a cross wing',
    'p756452690c9f': 'hovel whose fireplace stands where the door is',
    'p1c79828b0ce2': 'inn of three storeys with a carriage passage',
}

#: Buildings the planner gives no floor plan, with the rule that fails.
UNPLANNED = {
    'p8bd27b0d08cd': 'no place for a stair',
    'p3000e74e56d0': 'no place for a stair',
    'p178fe9e28d08': 'no place for a stair',
}


@pytest.mark.parametrize('building', PLANNED)
def test_a_building_planned_by_the_rules_is_walkable(building, town, hero_lib):
    found = examine(town.building(building), town.seed, hero_lib)
    assert (found.outcome, found.reason) == ('walkable', ''), PLANNED[building]


@pytest.mark.parametrize('building', UNPLANNED)
def test_a_building_with_no_plan_is_given_its_reason(building, town, hero_lib):
    found = examine(town.building(building), town.seed, hero_lib)
    assert (found.outcome, found.reason) == ('unplanned', UNPLANNED[building])
