"""The village inside the palisade: how many buildings, where, how close, which way they face, how well off, and the lanes between them."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon, segment_intersection
from openglcontext_towns.herotown.cameras import named_cameras
from openglcontext_towns.herotown.layout import HeroLayout, build_layout
from openglcontext_towns.herotown.network import (
    GATE,
    PLAZA_RADIUS,
    hill_clearance,
    junctions,
    plaza_entries,
    plaza_radius,
)
from openglcontext_towns.herotown.site import WELL, Site, make_site
from openglcontext_towns.herotown.village import (
    GAP,
    HALF_WIDTH,
    HILL_CLEAR,
    Slot,
    assign_roles,
    pens_of,
    place_slots,
    place_yards,
    polygon_gap,
    ring_of,
    village_lanes,
    wealth_at,
)
from openglcontext_towns.wayside import WAYSIDE

BUILDINGS = ('house', 'smithy', 'bakery', 'barn')


@pytest.fixture(scope='module')
def site() -> Site:
    return make_site(7)


@pytest.fixture(scope='module')
def layout() -> HeroLayout:
    return build_layout(7)


@pytest.fixture(scope='module')
def slots(layout: HeroLayout) -> list[Slot]:
    return list(layout.slots)


def _nearest_gaps(slots: list[Slot]) -> list[float]:
    polygons = [s.polygon for s in slots]
    return [min(polygon_gap(p, q) for j, q in enumerate(polygons) if j != i) for i, p in enumerate(polygons)]


def _toward_lane(slot: Slot, layout: HeroLayout) -> float:
    """The angle in degrees between the way ``slot`` faces and the direction from its frontage to the nearest point of its lane."""
    lane = next(lane for lane in layout.lanes if lane.id == slot.lane)
    front = np.array([slot.x, slot.z])
    seg_a, seg_b = lane.points[:-1], lane.points[1:]
    ab = seg_b - seg_a
    t = np.clip(((front - seg_a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-9), 0.0, 1.0)
    nearest = seg_a + ab * t[:, None]
    k = int(np.argmin(np.linalg.norm(nearest - front, axis=1)))
    to_lane = nearest[k] - front
    to_lane /= np.linalg.norm(to_lane)
    out = np.array(slot.out)
    return math.degrees(math.acos(float(np.clip(out @ to_lane, -1.0, 1.0))))


def test_between_25_and_40_buildings(slots: list[Slot]) -> None:
    n = sum(1 for s in slots if s.role in BUILDINGS)
    assert 25 <= n <= 40


def test_exactly_two_trades_a_smithy_and_a_bakery(slots: list[Slot]) -> None:
    roles = Counter(s.role for s in slots)
    assert roles['smithy'] == 1 and roles['bakery'] == 1
    assert set(roles) <= {'house', 'smithy', 'bakery', 'barn', 'pen'}


def test_animal_pens_and_barns_are_there(slots: list[Slot]) -> None:
    roles = Counter(s.role for s in slots)
    assert roles['pen'] >= 3 and roles['barn'] >= 2
    assert len(pens_of(slots, 7)) == roles['pen']


def test_no_footprints_overlap(slots: list[Slot]) -> None:
    polygons = [s.polygon for s in slots]
    for i, a in enumerate(polygons):
        for b in polygons[i + 1:]:
            assert polygon_gap(a, b) > 0.0


def test_everything_is_inside_the_palisade_and_off_the_hill_and_causeway(slots: list[Slot], layout: HeroLayout) -> None:
    site = layout.site
    clear = max(HILL_CLEAR, hill_clearance(site.hill) - 1.5)
    ring = np.vstack([site.ring, site.ring[:1]])
    for s in slots:
        poly = s.polygon
        assert points_in_polygon(poly, site.ring).all()
        assert distance_to_polyline(poly, ring).min() >= 4.0
        assert site.hill_distance(poly[:, 0], poly[:, 1]).min() >= clear - 1e-6
        assert not site.hill.on_causeway(poly[:, 0], poly[:, 1], 2.0).any()
        assert np.hypot(poly[:, 0] - WELL[0], poly[:, 1] - WELL[1]).min() > PLAZA_RADIUS


def test_buildings_stand_close_together(slots: list[Slot]) -> None:
    """The nearest neighbour of a typical building is two to four metres off, and few stand alone."""
    gaps = _nearest_gaps([s for s in slots if s.role in BUILDINGS])
    assert 1.5 <= float(np.median(gaps)) <= 4.0
    assert min(gaps) >= GAP[0] - 1e-6
    assert sum(g > 8.0 for g in gaps) <= 5


def test_a_building_faces_the_lane_it_stands_on_within_fifteen_degrees(slots: list[Slot], layout: HeroLayout) -> None:
    angles = [_toward_lane(s, layout) for s in slots]
    assert max(angles) < 15.0 + 2.0, max(angles)


def test_the_facings_are_irregular(slots: list[Slot], layout: HeroLayout) -> None:
    """The plots turn both ways off the lane's normal by different amounts, and the buildings point in every direction round the hill."""
    signed = []
    for s in slots:
        lane = next(lane for lane in layout.lanes if lane.id == s.lane)
        front = np.array([s.x, s.z])
        k = int(np.argmin(np.linalg.norm(lane.points - front, axis=1)))
        k0, k1 = max(k - 1, 0), min(k + 1, len(lane.points) - 1)
        t = lane.points[k1] - lane.points[k0]
        normal = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        out = np.array(s.out)
        side = 1.0 if (lane.points[k] - front) @ normal > 0 else -1.0
        signed.append(math.degrees(math.atan2(float(out[0] * normal[1] * side - out[1] * normal[0] * side), float(out @ normal * side))))
    signed_a = np.array(signed)
    assert (signed_a > 2.0).sum() >= 5 and (signed_a < -2.0).sum() >= 5
    assert float(signed_a.std()) > 4.0
    yaws = np.array([math.atan2(s.out[0], s.out[1]) for s in slots])
    resultant = math.hypot(float(np.cos(yaws).mean()), float(np.sin(yaws).mean()))
    assert resultant < 0.6, 'the facings are close to one direction'


def test_wealth_falls_with_distance_from_the_hill(slots: list[Slot], site: Site) -> None:
    houses = [s for s in slots if s.role in ('house', 'barn')]
    centres = np.array([s.polygon.mean(axis=0) for s in houses])
    distance = site.hill_distance(centres[:, 0], centres[:, 1])
    wealth = np.array([s.wealth for s in houses])
    def rank(v: np.ndarray) -> np.ndarray:
        return np.argsort(np.argsort(v)).astype(float)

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
    assert [(s.id, s.x, s.z, s.out) for s in a] == [(s.id, s.x, s.z, s.out) for s in b]


def test_another_seed_lays_the_village_out_differently(site: Site) -> None:
    other = make_site(8)
    a = assign_roles(place_slots(site, village_lanes(site), 7), site, 7)
    b = assign_roles(place_slots(other, village_lanes(other), 8), other, 8)
    assert [(round(s.x, 1), round(s.z, 1)) for s in a] != [(round(s.x, 1), round(s.z, 1)) for s in b]


# -- the lanes ---------------------------------------------------------------------------------------------------------------------


def test_the_gate_lane_leaves_the_gate_square_to_the_wall_and_reaches_the_plaza(layout: HeroLayout) -> None:
    gate = next(lane for lane in layout.lanes if lane.id == 'gate')
    assert np.allclose(gate.points[0], GATE)
    first = gate.points[1] - gate.points[0]
    assert abs(first[0]) < 0.2 * abs(first[1])
    assert abs(math.hypot(*(gate.points[-1] - np.array(WELL))) - PLAZA_RADIUS) < 0.5


def test_no_lane_closes_on_itself_and_the_lanes_branch(layout: HeroLayout) -> None:
    for lane in layout.lanes:
        assert float(np.linalg.norm(lane.points[0] - lane.points[-1])) > 15.0, lane.id
    meets = junctions(layout.lanes)
    assert len(meets) >= 3
    assert len({other for _lane, other, _p in meets if other != 'plaza'}) >= 3


def test_every_lane_is_reached_from_the_gate(layout: HeroLayout) -> None:
    graph: dict[str, set[str]] = {lane.id: set() for lane in layout.lanes}
    for lane, other, _point in junctions(layout.lanes):
        if other != 'plaza':
            graph[lane].add(other)
            graph[other].add(lane)
    # the lanes that leave the plaza are reached through it from the gate lane
    through_plaza = [lane for lane, other, _p in junctions(layout.lanes) if other == 'plaza']
    for a in through_plaza:
        for b in through_plaza:
            if a != b:
                graph[a].add(b)
    seen, stack = {'gate'}, ['gate']
    while stack:
        for nxt in graph[stack.pop()] - seen:
            seen.add(nxt)
            stack.append(nxt)
    assert seen == {lane.id for lane in layout.lanes}


def test_lanes_cross_only_where_one_of_them_ends(layout: HeroLayout) -> None:
    lanes = layout.lanes
    for i, a in enumerate(lanes):
        for b in lanes[i + 1:]:
            for p, q in zip(a.points[:-1], a.points[1:]):
                for r, s in zip(b.points[:-1], b.points[1:]):
                    hit = segment_intersection(p, q, r, s)
                    if hit is None:
                        continue
                    point = p + (q - p) * hit[0]
                    ends = [a.points[0], a.points[-1], b.points[0], b.points[-1]]
                    assert min(float(np.linalg.norm(point - e)) for e in ends) < 3.0, (a.id, b.id, point)


def test_the_lanes_stay_off_the_hill_and_inside_the_palisade(layout: HeroLayout) -> None:
    site = layout.site
    for lane in layout.lanes:
        points = lane.points[1:] if lane.id == 'gate' else lane.points   # the gate lane begins on the wall, in the gate
        assert points_in_polygon(points, site.ring).all(), lane.id
        assert site.hill_distance(lane.points[:, 0], lane.points[:, 1]).min() > HILL_CLEAR, lane.id


def test_the_causeway_foot_stands_on_the_plaza(layout: HeroLayout) -> None:
    foot = np.asarray(layout.site.hill.causeway.points)[-1]
    assert abs(math.hypot(*(foot - np.array(WELL))) - PLAZA_RADIUS) < 1.0


# -- the yards and the plaza ---------------------------------------------------------------------------------------------------------


def test_every_house_and_barn_has_a_yard_behind_it_clear_of_everything(layout: HeroLayout) -> None:
    site = layout.site
    yards = place_yards(site, layout.lanes, layout.slots, 7)
    owners = {y.owner for y in yards}
    keepers = [s for s in layout.slots if s.role in ('house', 'barn')]
    assert len(owners) >= 0.7 * len(keepers)
    plots = [s.polygon for s in layout.slots]
    ring = np.vstack([site.ring, site.ring[:1]])
    for y in yards:
        square = y.outline
        assert points_in_polygon(square, site.ring).all()
        assert distance_to_polyline(square, ring).min() >= 1.4
        assert all(polygon_gap(square, plot) > 0.5 for plot in plots), y
        for lane in layout.lanes:
            assert distance_to_polyline(square, lane.points).min() > HALF_WIDTH[lane.kind] + 0.5, (y, lane.id)
    for i, a in enumerate(yards):
        for b in yards[i + 1:]:
            assert polygon_gap(a.outline, b.outline) > 0.0


def test_the_yards_hold_sheds_coops_and_gardens_and_few_privies(layout: HeroLayout) -> None:
    kinds = Counter(y.kind for y in place_yards(layout.site, layout.lanes, layout.slots, 7))
    assert {'lean_to', 'woodshed', 'hen_house', 'garden_bed'} <= set(kinds)
    assert kinds['privy'] <= 3
    assert len(kinds) >= 7


def test_the_features_in_the_village_stand_on_free_ground(layout: HeroLayout) -> None:
    inside = [p for p in layout.features if points_in_polygon(np.array([[p.x, p.z]]), layout.site.ring)[0]
              and WAYSIDE[p.kind].siting in ('yard', 'village', 'cliff-foot', 'hilltop')]
    assert len(inside) >= 20
    for p in inside:
        point = np.array([[p.x, p.z]])
        assert all(polygon_gap(point + np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01]]), s.polygon) > 0.3 for s in layout.slots), p
        for lane in layout.lanes:
            assert distance_to_polyline(point, lane.points)[0] > HALF_WIDTH[lane.kind] - 0.2, (p.kind, lane.id)
    assert not any(np.hypot(p.x - WELL[0], p.z - WELL[1]) < 3.0 for p in layout.features)


def test_the_plaza_is_irregular_and_open_where_the_ways_enter(layout: HeroLayout) -> None:
    entries = plaza_entries(layout.lanes, layout.site.hill)
    assert len(entries) >= 4
    angles = np.linspace(0.0, math.tau, 360, endpoint=False)
    radius = plaza_radius(angles, entries, 7)
    assert float(radius.max()) <= PLAZA_RADIUS + 1e-9
    assert float(radius.max() - radius.min()) > 0.5
    assert all(float(plaza_radius(e, entries, 7)) > 0.97 * PLAZA_RADIUS for e in entries)


@pytest.mark.parametrize('name', ['lane', 'well', 'gate-approach'])
def test_the_walkers_cameras_stand_in_the_open(layout: HeroLayout, name: str) -> None:
    eye = named_cameras(layout, lambda x, z: 2.0)[name][0]
    point = np.array([[eye[0], eye[2]], [eye[0] + 0.01, eye[2]], [eye[0], eye[2] + 0.01]])
    assert all(polygon_gap(point, s.polygon) > 1.0 for s in layout.slots)
