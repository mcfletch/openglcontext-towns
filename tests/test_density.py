"""The density of a town, from the airy sample (1) to a packed city of narrow plots, tall houses and no open ground (3)."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.fields import Fields
from openglcontext_towns.plan import Feature, TownPlan, World, Zone
from openglcontext_towns.terrain import FlatTerrain
from openglcontext_towns.town import Town
from openglcontext_towns.yards import yard_kind


def plan(density: float, *zones: Zone, radius: float = 140.0) -> TownPlan:
    made = (TownPlan(world=World(seed=4, radius=radius, density=density, style='fantasy'))
            .with_feature(Feature('m', 'market', (0.0, 0.0), size=(30.0, 22.0)))
            .with_feature(Feature('c', 'church', (45.0, -35.0), size=(14.0, 30.0), angle=1.2)))
    for zone in zones:
        made = made.with_zone(zone)
    return made


@pytest.fixture(scope='module')
def airy() -> Town:
    return Town(plan(1.0), FlatTerrain())


@pytest.fixture(scope='module')
def packed() -> Town:
    return Town(plan(3.0), FlatTerrain())


@pytest.mark.parametrize(('density', 'crowding'), [(0.4, 0.0), (1.0, 0.0), (2.0, 0.5), (3.0, 1.0), (7.0, 1.0)])
def test_the_world_crowding_runs_from_the_airy_sample_to_the_packed_city(density: float, crowding: float) -> None:
    assert World(density=density).crowding == pytest.approx(crowding)


def test_a_thieves_quarter_is_more_crowded_than_the_town_round_it() -> None:
    ring = tuple((30.0 * np.cos(a), 30.0 * np.sin(a)) for a in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False))
    fields = Fields(plan(1.0, Zone('t', 'thieves', ring)))
    inside, outside = fields.crowding_at(np.array([[0.0, 0.0], [90.0, 90.0]]))
    assert inside > 0.5 > outside


def test_a_denser_town_holds_more_buildings_and_more_floor_of_the_same_ground(airy: Town, packed: Town) -> None:
    def floor(town: Town) -> float:
        return sum(b.house.width * b.house.depth * len(b.house.storeys) for b in town.buildings)
    assert len(packed.buildings) > 1.2 * len(airy.buildings)
    assert floor(packed) > 1.3 * floor(airy)


def test_buildings_in_a_dense_town_are_higher_but_never_towers(airy: Town, packed: Town) -> None:
    def storeys(town: Town) -> list[int]:
        return [len(b.house.storeys) for b in town.buildings if b.kind != 'civic']
    assert np.mean(storeys(packed)) > np.mean(storeys(airy)) + 0.6
    assert np.mean(storeys(packed)) < 4.0
    assert max(storeys(packed)) <= 5


def test_a_dense_town_builds_on_nearly_every_plot(packed: Town) -> None:
    built = {b.id for b in packed.buildings}
    assert sum(p.id not in built for p in packed.plots) / len(packed.plots) < 0.12


def test_a_dense_towns_houses_stand_on_the_street_edge_and_reach_back_through_their_plots(airy: Town, packed: Town) -> None:
    def reach(town: Town) -> float:
        return float(np.mean([b.house.depth / b.plot.depth for b in town.buildings if b.plot is not None]))
    assert reach(packed) > 0.72
    assert reach(packed) > reach(airy) + 0.1


def test_a_dense_town_has_no_gardens(packed: Town) -> None:
    kinds = {yard_kind(b, 4) for b in packed.buildings if isinstance(b, BuildingSpec) and b.plot is not None and b.plot.crowding > 0.9}
    assert kinds and not kinds & {'garden', 'orchard', 'kitchen'}


def test_an_airy_town_keeps_its_gardens(airy: Town) -> None:
    assert {yard_kind(b, 4) for b in airy.buildings} & {'garden', 'orchard'}


def test_streets_and_lanes_narrow_with_crowding_and_the_main_road_does_not() -> None:
    from openglcontext_towns.roads import WAY_WIDTH, way_widths
    assert way_widths(0.0) == WAY_WIDTH
    packed = way_widths(1.0)
    assert packed['street'] < 0.8 * WAY_WIDTH['street'] and packed['lane'] < 0.8 * WAY_WIDTH['lane']
    assert packed['main'] == WAY_WIDTH['main'] and packed['wall'] == WAY_WIDTH['wall']


def test_a_blocks_margin_from_the_street_is_the_streets_half_width_and_a_verge() -> None:
    from openglcontext_towns.blocks import HALF_WIDTH, half_widths
    from openglcontext_towns.roads import WAY_WIDTH, way_widths
    assert half_widths(0.0) == pytest.approx(HALF_WIDTH)
    for crowding in (0.0, 0.5, 1.0):
        for kind, width in way_widths(crowding).items():
            assert half_widths(crowding)[kind] > width / 2.0, kind
    assert half_widths(1.0)['street'] < HALF_WIDTH['street'] and WAY_WIDTH['street'] > way_widths(1.0)['street']


def test_a_packed_towns_streets_are_narrower_and_so_are_the_roads_buildings_keep_clear_of(airy: Town, packed: Town) -> None:
    halves_airy = sorted({round(h, 2) for h, _l in airy.roads()})
    halves_packed = sorted({round(h, 2) for h, _l in packed.roads()})
    assert halves_airy == [1.3, 2.5, 3.7]
    assert halves_packed == [0.9, 1.8, 3.7]
