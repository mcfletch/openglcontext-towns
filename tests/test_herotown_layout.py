"""The hero town's layout and its town: counts, trades, the palisade, the road, the fields, the clumps and the small features."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.biography import footprints
from openglcontext_towns.enclosure import outline_roughness
from openglcontext_towns.farmland_alloc import CONTOUR_SLOPE, MIN_AREA, fall_line
from openglcontext_towns.fortifications import palisade_pieces
from openglcontext_towns.geometry import (
    area,
    clip_convex,
    distance_to_polyline,
    is_convex,
    points_in_polygon,
    polygon_bounds,
    segment_intersection,
)
from openglcontext_towns.herotown.clumps import direction_coverage
from openglcontext_towns.herotown.layout import FIELD_REACH, HeroLayout, build_layout, feature_kinds
from openglcontext_towns.herotown.site import GATE, PALISADE_TOWER_EVERY, PLATFORM_CENTRE, WELL
from openglcontext_towns.herotown.town import HeroTown
from openglcontext_towns.herotown.village import HILL_CLEAR, ring_of
from openglcontext_towns.wayside import WAYSIDE


@pytest.fixture(scope='module')
def layout() -> HeroLayout:
    return build_layout(7)


@pytest.fixture(scope='module')
def town(layout: HeroLayout) -> HeroTown:
    return HeroTown(layout)


def test_the_layout_is_the_same_for_the_same_seed(layout: HeroLayout) -> None:
    again = build_layout(7)
    assert [(s.id, s.x, s.z, s.role) for s in again.slots] == [(s.id, s.x, s.z, s.role) for s in layout.slots]
    assert [(c.x, c.z) for c in again.clumps] == [(c.x, c.z) for c in layout.clumps]
    other = build_layout(8)
    assert [(c.x, c.z) for c in other.clumps] != [(c.x, c.z) for c in layout.clumps]


def test_the_palisade_is_closed_but_for_one_gate(layout: HeroLayout) -> None:
    ring = layout.site.ring
    pieces, towers = palisade_pieces(ring, 0, 5.6, tower_every=PALISADE_TOWER_EVERY)
    gaps = [float(np.linalg.norm(b0 - a1)) for (_a0, b0), (a1, _b1) in zip(pieces, pieces[1:] + pieces[:1])]
    open_gaps = [g for g in gaps if g > 0.05]
    assert len(open_gaps) == 1
    assert open_gaps[0] == pytest.approx(11.2, abs=0.2)
    assert towers
    assert np.allclose((ring[0] + ring[1]) / 2.0, GATE, atol=0.05)


def test_the_palisade_follows_the_village_and_is_not_an_oval(layout: HeroLayout) -> None:
    ring = layout.site.ring
    assert area(ring) > 0.0
    assert 20000.0 <= area(ring) <= 45000.0
    centre = ring.mean(axis=0)
    radius = np.hypot(*(ring - centre).T)
    assert float(radius.max() - radius.min()) > 30.0
    assert outline_roughness(ring) > 10.0
    # no stretch of it is longer than a long wall of a village this size
    edges = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    assert float(edges[1:].max()) < 75.0


def test_the_palisade_has_a_tower_at_every_corner_and_one_at_most_every_60_metres(layout: HeroLayout) -> None:
    ring = layout.site.ring
    _pieces, towers = palisade_pieces(ring, 0, 5.6, tower_every=PALISADE_TOWER_EVERY)
    assert len(towers) >= 10
    closed = np.vstack([ring, ring[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arcs = np.concatenate([[0.0], np.cumsum(seg)])

    def arc_of(p: np.ndarray) -> float:
        best, where = math.inf, 0.0
        for k in range(len(ring)):
            a, b = closed[k], closed[k + 1]
            ab = b - a
            t = float(np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0))
            d = float(np.linalg.norm(p - (a + ab * t)))
            if d < best:
                best, where = d, float(arcs[k] + t * seg[k])
        return where

    marks = sorted(arc_of(t) for t in towers)
    gate_arc = float(seg[0] / 2.0)
    marks = [gate_arc + 11.6] + marks + [float(arcs[-1]) + gate_arc - 11.6]
    assert max(b - a for a, b in zip(marks, marks[1:])) <= 60.0


def test_exactly_one_well_at_the_middle_of_the_village(layout: HeroLayout, town: HeroTown) -> None:
    assert [f.position for f in town.plan.features if f.kind == 'well'] == [WELL]
    centres = np.array([s.polygon.mean(axis=0) for s in layout.buildings])
    assert np.hypot(*(centres.mean(axis=0) - np.array(WELL))) < 45.0


def test_the_buildings_are_generated_and_only_two_are_shops(town: HeroTown, layout: HeroLayout) -> None:
    specs = town.buildings
    assert len(specs) == len(layout.buildings)
    trades = sorted(b.house.trade for b in specs if b.house.trade)
    assert trades == ['bakery', 'smithy']
    assert not any(b.house.shop or b.house.civic for b in specs if b.house.trade not in ('bakery', 'smithy'))
    assert {b.id for b in specs} == {s.id for s in layout.buildings}


def test_no_building_is_on_the_hill_or_over_another(town: HeroTown, layout: HeroLayout) -> None:
    site = layout.site
    rects = []
    for spec in town.buildings:
        for poly in footprints(spec):
            assert site.hill_distance(poly[:, 0], poly[:, 1]).min() > HILL_CLEAR - 6.0
            assert not site.hill.on_causeway(poly[:, 0], poly[:, 1], 1.0).any()
            assert points_in_polygon(poly, site.ring).all()
            rects.append((spec.id, poly))
    for i, (ia, a) in enumerate(rects):
        for ib, b in rects[i + 1:]:
            if ia == ib:
                continue
            shared = clip_convex(a, b)
            assert len(shared) < 3 or area(shared) < 0.05


def test_nicer_homes_are_nearer_the_hill(town: HeroTown, layout: HeroLayout) -> None:
    by_ring: dict[str, list[float]] = {'near': [], 'middle': [], 'edge': []}
    for slot in layout.buildings:
        c = slot.polygon.mean(axis=0)
        by_ring[ring_of(slot.wealth)].append(float(layout.site.hill_distance(c[0:1], c[1:2])[0]))
    assert all(by_ring.values())
    assert max(by_ring['near']) < min(by_ring['edge'])
    assert np.mean(by_ring['near']) < np.mean(by_ring['middle']) < np.mean(by_ring['edge'])
    # the generator's own reading of the plot's wealth is the layout's
    assert all(abs(b.plot.wealth - s.wealth) < 1e-9 for b, s in zip(town.buildings, layout.buildings))


def test_a_road_passes_the_gate_and_leaves_both_ways(layout: HeroLayout) -> None:
    d = distance_to_polyline(np.array([GATE]), layout.road)[0]
    assert d < 15.0
    assert layout.road[:, 0].min() < -500.0 and layout.road[:, 0].max() > 500.0
    assert (layout.road[:, 1] > GATE[1]).all() or (layout.road[:, 1] > GATE[1] - 30.0).all()


def test_fields_ring_the_village_out_to_400_metres(layout: HeroLayout) -> None:
    ring = layout.site.ring
    reach = []
    for p in layout.parcels:
        c = p.polygon.mean(axis=0)
        assert not points_in_polygon(c[None, :], ring)[0]
        assert layout.site.hill_distance(c[0:1], c[1:2])[0] > 70.0
        reach.append(float(distance_to_polyline(c[None, :], np.vstack([ring, ring[:1]]))[0]))
    assert max(reach) > FIELD_REACH * 0.7 and max(reach) < FIELD_REACH + 60.0
    assert len({p.crop for p in layout.parcels}) >= 6
    # every compass quarter has fields
    angles = [math.atan2(*(p.polygon.mean(axis=0) - np.array([0.0, 28.0]))[::-1]) for p in layout.parcels]
    assert len({int((a + math.pi) / (math.pi / 2)) for a in angles}) == 4


def test_fields_are_not_on_steep_ground(layout: HeroLayout) -> None:
    h = layout.site.terrain.height
    for p in layout.parcels:
        c = p.polygon.mean(axis=0)
        gx = (h(c[0] + 3.0, c[1]) - h(c[0] - 3.0, c[1])) / 6.0
        gz = (h(c[0], c[1] + 3.0) - h(c[0], c[1] - 3.0)) / 6.0
        assert math.hypot(float(gx), float(gz)) < 0.5


def test_every_field_is_a_simple_polygon_of_a_workable_size(layout: HeroLayout) -> None:
    for p in layout.parcels:
        poly = p.polygon
        assert 3 <= len(poly) <= 12 and area(poly) > 0.0 and is_convex(poly), p.id
        assert MIN_AREA <= abs(area(poly)) <= 60000.0, p.id
        n = len(poly)
        for i in range(n):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                hit = segment_intersection(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n])
                assert hit is None, (p.id, i, j)


def test_no_field_lies_on_ground_steeper_than_the_limit(layout: HeroLayout) -> None:
    h = layout.site.terrain.height
    for p in layout.parcels:
        x0, z0, x1, z1 = polygon_bounds(p.polygon)
        gx, gz = np.meshgrid(np.arange(x0, x1, 6.0), np.arange(z0, z1, 6.0))
        pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
        pts = pts[points_in_polygon(pts, p.polygon)]
        if not len(pts):
            continue
        dx = (h(pts[:, 0] + 2.0, pts[:, 1]) - h(pts[:, 0] - 2.0, pts[:, 1])) / 4.0
        dz = (h(pts[:, 0], pts[:, 1] + 2.0) - h(pts[:, 0], pts[:, 1] - 2.0)) / 4.0
        slope = np.hypot(dx, dz)
        assert float(slope.mean()) < 0.2, p.id
        assert float(slope.max()) < 0.35, p.id


def test_rows_follow_the_contours_where_the_ground_slopes(layout: HeroLayout) -> None:
    h = layout.site.terrain.height
    sloping = 0
    for p in layout.parcels:
        fall = fall_line(p.polygon, h)
        slope = float(np.hypot(*fall))
        rows = np.array([math.cos(p.angle), math.sin(p.angle)])
        if slope >= CONTOUR_SLOPE:
            sloping += 1
            between = math.degrees(math.acos(min(1.0, abs(float(rows @ fall)) / slope)))
            assert abs(between - 90.0) < 10.0, (p.id, between)
        assert 0.0 <= p.angle < math.pi
    assert sloping >= 5


def test_fields_have_hedges_walls_fences_and_open_edges(layout: HeroLayout) -> None:
    fields = layout.fields()
    length: dict[str, float] = {}
    for e in fields._edges:
        length[e.style] = length.get(e.style, 0.0) + e.length
    total = sum(length.values())
    assert set(length) == {'hedge', 'wall', 'fence', 'open'}
    assert 0.2 < length['hedge'] / total < 0.5 and 0.2 < length['wall'] / total < 0.5 and 0.1 < length['open'] / total < 0.4
    assert any(p.boundary == 'open' for p in layout.parcels)
    assert all(p.edges is not None and len(p.edges) == len(p.polygon) for p in layout.parcels)


def test_clumps_have_five_to_ten_trees_and_every_direction_has_trees(layout: HeroLayout) -> None:
    assert all(5 <= len(c.trees) <= 10 for c in layout.clumps)
    hilltop = (0.0, PLATFORM_CENTRE[1])
    for view in (hilltop, WELL, GATE, (0.0, 28.0), (250.0, 120.0)):
        assert direction_coverage(view, layout.clumps) >= 0.8


def test_no_clump_in_the_village_or_on_a_field(layout: HeroLayout) -> None:
    from openglcontext_towns.farmland import FieldMap
    fields = FieldMap(layout.parcels, 7)
    for c in layout.clumps:
        assert not points_in_polygon(np.array([[c.x, c.z]]), layout.site.ring)[0]
        assert not bool(fields.covers(np.array([c.x]), np.array([c.z]))[0])


def test_at_least_twenty_kinds_of_small_feature(layout: HeroLayout) -> None:
    kinds = feature_kinds(layout)
    assert len(kinds) >= 20
    assert all(p.kind in WAYSIDE for p in layout.features)


def test_there_is_no_water(layout: HeroLayout) -> None:
    xx, zz = np.meshgrid(np.linspace(-520.0, 520.0, 60), np.linspace(-480.0, 560.0, 60))
    assert not np.asarray(layout.site.terrain.water(xx, zz)).any()
    assert not any(f.kind in ('bridge', 'wharf') for f in HeroTown(layout).plan.features)


def test_changing_the_generator_changes_the_buildings_and_not_the_layout(layout: HeroLayout, town: HeroTown) -> None:
    """Styling seed and style are the generator's; the slots, and so each building's place, yaw, footprint and kind, are the layout's."""
    def where(t: HeroTown) -> list[tuple]:
        return [(b.id, tuple(round(v, 6) for v in b.origin), round(b.yaw, 6), b.kind, b.house.trade,
                 tuple(tuple(np.round(p, 4).ravel()) for p in b.plot.polygon[None])) for b in t.buildings]

    def look(t: HeroTown) -> list[tuple]:
        return [(b.house.roof, b.house.facade, b.house.pitch, b.house.width, b.house.depth) for b in t.buildings]

    other_seed = HeroTown(layout, styling_seed=99)
    other_style = HeroTown(layout, style='english')
    assert where(other_seed) == where(town) == where(other_style)
    assert look(other_seed) != look(town)
    assert look(other_style) != look(town)
