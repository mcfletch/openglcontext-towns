"""The village inside the palisade: how many buildings, where, how well off, and what trades."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from openglcontext_towns.geometry import area, clip_convex, points_in_polygon
from openglcontext_towns.herotown.site import WELL, Site, make_site
from openglcontext_towns.herotown.village import (
    HILL_CLEAR,
    Slot,
    assign_roles,
    pens_of,
    place_slots,
    ring_of,
    village_lanes,
    wealth_at,
)

BUILDINGS = ('house', 'smithy', 'bakery', 'barn')


@pytest.fixture(scope='module')
def site() -> Site:
    return make_site(7)


@pytest.fixture(scope='module')
def slots(site: Site) -> list[Slot]:
    return assign_roles(place_slots(site, village_lanes(site), 7), site, 7)


def test_between_25_and_40_buildings(slots: list[Slot]) -> None:
    n = sum(1 for s in slots if s.role in BUILDINGS)
    assert 25 <= n <= 40


def test_exactly_two_trades_a_smithy_and_a_bakery(slots: list[Slot]) -> None:
    roles = Counter(s.role for s in slots)
    assert roles['smithy'] == 1 and roles['bakery'] == 1
    assert set(roles) <= {'house', 'smithy', 'bakery', 'barn', 'pen'}


def test_animal_pens_and_barns_are_there(slots: list[Slot], site: Site) -> None:
    roles = Counter(s.role for s in slots)
    assert roles['pen'] >= 3 and roles['barn'] >= 2
    assert len(pens_of(slots, 7)) == roles['pen']


def test_no_footprints_overlap(slots: list[Slot]) -> None:
    polygons = [s.polygon for s in slots]
    for i, a in enumerate(polygons):
        for b in polygons[i + 1:]:
            shared = clip_convex(a, b)
            assert len(shared) < 3 or area(shared) < 0.05


def test_everything_is_inside_the_palisade_and_off_the_hill_and_causeway(slots: list[Slot], site: Site) -> None:
    for s in slots:
        poly = s.polygon
        assert points_in_polygon(poly, site.ring).all()
        assert site.hill_distance(poly[:, 0], poly[:, 1]).min() >= HILL_CLEAR - 1e-6
        assert not site.hill.on_causeway(poly[:, 0], poly[:, 1], 2.0).any()
        assert np.hypot(poly[:, 0] - WELL[0], poly[:, 1] - WELL[1]).min() > 8.5


def test_wealth_falls_with_distance_from_the_hill(slots: list[Slot], site: Site) -> None:
    houses = [s for s in slots if s.role in ('house', 'barn')]
    centres = np.array([s.polygon.mean(axis=0) for s in houses])
    distance = site.hill_distance(centres[:, 0], centres[:, 1])
    wealth = np.array([s.wealth for s in houses])
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)  # noqa: E731 - a one-line rank for the correlation
    rho = float(np.corrcoef(rank(distance), rank(wealth))[0, 1])
    assert rho < -0.8
    near = [s.wealth for s in houses if ring_of(s.wealth) == 'near']
    edge = [s.wealth for s in houses if ring_of(s.wealth) == 'edge']
    assert near and edge and min(near) > max(edge)


def test_the_wealth_function_is_monotone_away_from_the_hill(site: Site) -> None:
    z = np.linspace(-60.0, 150.0, 300)
    x = np.full_like(z, 90.0)
    near = site.hill_distance(x, z)
    w = wealth_at(site, x, z)
    order = np.argsort(near)
    assert (np.diff(w[order]) <= 1e-9).all()


def test_slots_are_the_same_for_the_same_seed(site: Site) -> None:
    a = place_slots(site, village_lanes(site), 7)
    b = place_slots(site, village_lanes(site), 7)
    assert [(s.id, s.x, s.z) for s in a] == [(s.id, s.x, s.z) for s in b]
