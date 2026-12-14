"""The planner and furnisher run over many houses, and the figures they give."""
from dataclasses import replace

import pytest

from openglcontext_towns.townhouse.survey import Result, Survey, examine, survey


def test_a_house_that_can_be_walked_is_counted_so(town, spec, hero_lib):
    found = examine(spec, town.seed, hero_lib)
    assert (found.id, found.outcome, found.reason) == (spec.id, 'walkable', '')


def test_a_house_with_no_plan_is_given_the_rule_that_found_none(town, spec, hero_lib):
    ruin = replace(spec, house=replace(spec.house, state='ruin'))
    found = examine(ruin, town.seed, hero_lib)
    assert (found.outcome, found.reason) == ('unplanned', 'the house is a ruin')


def test_a_survey_covers_the_buildings_it_is_given(town, hero_lib):
    some = town.buildings[:12]
    found = survey(town, hero_lib, some)
    assert [r.id for r in found.results] == [b.id for b in some]
    assert sum(found.counts().values()) == 12


def test_the_report_gives_the_share_by_kind_and_why_the_rest_fail():
    found = Survey((Result('a', 'house', 2, 'walkable', ''), Result('b', 'house', 2, 'unplanned', 'no place for a stair'),
                    Result('c', 'hovel', 1, 'walkable', ''), Result('d', 'inn', 3, 'blocked', 'first-bedchamber')))
    text = found.report()
    assert '4 buildings: 2 walkable (50%), 1 with no floor plan, 1 blocked' in text
    assert 'house' in text and '1 of 2' in text
    assert 'no place for a stair' in text
    assert found.counts() == pytest.approx({'walkable': 2, 'unplanned': 1, 'blocked': 1})


def test_the_report_gives_the_share_by_trade():
    found = Survey((Result('a', 'shop', 2, 'walkable', '', 'smithy'), Result('b', 'shop', 2, 'blocked', 'cannot reach a door', 'smithy'),
                    Result('c', 'house', 2, 'walkable', '', 'tavern'), Result('d', 'house', 2, 'walkable', '')))
    text = found.report()
    assert 'by trade:' in text
    assert 'smithy' in text and '1 of 2' in text
    assert 'tavern' in text


def test_a_survey_names_the_trade_of_each_building(town, hero_lib):
    shops = [b for b in town.buildings if b.house.trade][:4]
    assert shops
    assert [r.trade for r in survey(town, hero_lib, shops).results] == [b.house.trade for b in shops]
