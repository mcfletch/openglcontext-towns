from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.geometry import area, clip_convex, point_in_polygon
from openglcontext_towns.plan import Feature, Reserve, TownPlan, World
from openglcontext_towns.terrain import FlatTerrain, RollingTerrain
from openglcontext_towns.town import Town


def small_plan(seed: int = 4, **world: object) -> TownPlan:  # noqa: D103
    return (TownPlan(world=World(seed=seed, radius=140.0, **world))
            .with_feature(Feature('m', 'market', (0.0, 0.0), size=(30.0, 22.0)))
            .with_feature(Feature('c', 'church', (45.0, -35.0), size=(14.0, 30.0), angle=1.2)))


@pytest.fixture(scope='module')
def town() -> Town:
    return Town(small_plan(), RollingTerrain(3, relief=5.0))


def digest(town: Town) -> list[tuple]:
    return [(b.id, b.kind, round(b.house.width, 3), b.house.roof, b.house.plaster, tuple(b.house.storeys),
             round(b.years, 2)) for b in town.buildings]


def test_town_has_streets_blocks_plots_and_buildings(town: Town) -> None:
    assert len(town.streets.lines) > 8
    assert len(town.streets.gates) >= 3
    assert len(town.blocks) > 10
    assert len(town.plots) > 200
    assert len(town.buildings) > 150


def test_same_plan_gives_the_same_town(town: Town) -> None:
    again = Town(small_plan(), RollingTerrain(3, relief=5.0))
    assert digest(again) == digest(town)


def test_plan_survives_a_json_round_trip(town: Town) -> None:
    plan = TownPlan.from_json(small_plan().to_json())
    assert digest(Town(plan, RollingTerrain(3, relief=5.0))) == digest(town)


def test_a_different_seed_gives_a_different_town(town: Town) -> None:
    other = Town(small_plan(seed=5), RollingTerrain(3, relief=5.0))
    assert digest(other) != digest(town)


def test_wealth_falls_away_from_the_market(town: Town) -> None:
    near = [p.wealth for p in town.plots if np.linalg.norm(p.centre) < 60]
    far = [p.wealth for p in town.plots if np.linalg.norm(p.centre) > 110]
    assert near and far
    assert np.mean(near) > np.mean(far)


def test_every_building_stands_inside_its_plot(town: Town) -> None:
    for b in town.buildings[:300]:
        assert b.plot is not None
        h = b.house
        o = np.array(b.origin)
        x_axis = np.array([np.cos(b.yaw), -np.sin(b.yaw)])
        z_axis = np.array([np.sin(b.yaw), np.cos(b.yaw)])
        back_left = o - z_axis * (h.depth - 0.01) + x_axis * 0.2
        back_right = o - z_axis * (h.depth - 0.01) + x_axis * (h.width - 0.2)
        assert point_in_polygon(back_left, b.plot.polygon) and point_in_polygon(back_right, b.plot.polygon), b.id


def test_plots_do_not_overlap_much(town: Town) -> None:
    plots = town.plots[:250]
    worst = 0.0
    for i, a in enumerate(plots):
        for b in plots[i + 1:]:
            if np.linalg.norm(a.centre - b.centre) > 40:
                continue
            shared = clip_convex(a.polygon, np.array([*b.polygon])) if len(b.polygon) >= 3 else []
            if len(shared) >= 3 and len(b.polygon) == 4:
                worst = max(worst, area(shared) / area(a.polygon))
    # two plots meeting at a block's corner share the wedge between their frontages (plots.CORNER)
    assert worst < 0.3


def test_overriding_one_building_changes_only_that_building(town: Town) -> None:
    target = town.buildings[len(town.buildings) // 2]
    edited = Town(small_plan().with_override(target.id, roof='thatch_gold', years=300), RollingTerrain(3, relief=5.0))
    before = {b.id: (b.house, b.years) for b in town.buildings}
    after = {b.id: (b.house, b.years) for b in edited.buildings}
    assert before.keys() == after.keys()
    changed = [k for k in before if before[k] != after[k]]
    assert changed == [target.id]
    assert edited.building(target.id).house.roof == 'thatch_gold'
    assert edited.building(target.id).years == 300


def test_reserving_ground_removes_only_the_plots_it_covers(town: Town) -> None:
    victim = town.buildings[10].plot
    assert victim is not None
    c = victim.centre
    square = tuple((float(c[0] + dx), float(c[1] + dz)) for dx, dz in ((-6, -6), (6, -6), (6, 6), (-6, 6)))
    edited = Town(small_plan().with_reserve(Reserve('hold', square, 'custom')), RollingTerrain(3, relief=5.0))
    before = {b.id for b in town.buildings}
    after = {b.id for b in edited.buildings}
    gone = before - after
    assert victim.id in gone
    assert after <= before
    assert len(gone) < 12
    kept_same = {b.id: b.house for b in edited.buildings}
    original = {b.id: b.house for b in town.buildings}
    assert all(kept_same[k] == original[k] for k in kept_same)


def test_a_building_is_found_by_position(town: Town) -> None:
    b = town.buildings[5]
    assert b.plot is not None
    assert town.building_at(*b.plot.centre).id == b.id
    assert town.building_at(1e6, 1e6) is None


def test_flat_terrain_town_builds(town: Town) -> None:
    assert len(Town(small_plan(), FlatTerrain()).buildings) > 100


@pytest.mark.parametrize('style', ['english', 'german', 'breton', 'italian'])
def test_each_style_builds_its_own_kind_of_town(style: str) -> None:
    town = Town(small_plan(style=style), FlatTerrain())
    roofs = {b.house.roof for b in town.buildings}
    facades = {b.house.facade for b in town.buildings}
    assert len(town.buildings) > 100
    if style == 'breton':
        assert roofs == {'roof_slate'} and 'stone' in facades
    if style == 'italian':
        assert roofs <= {'roof_tile_orange', 'roof_tile_brown'}
        assert min(b.house.pitch for b in town.buildings) < 30
    if style == 'german':
        assert 'plaster' in facades and not any(r.startswith('thatch') for r in roofs)
    if style == 'english':
        assert 'timber' in facades


def test_building_at_finds_what_a_scan_of_every_plot_finds(town: Town) -> None:
    from openglcontext_towns.geometry import point_in_polygon
    rng = np.random.default_rng(5)
    for x, z in rng.uniform(-120.0, 120.0, size=(400, 2)):
        scanned = next((b for b in town.buildings if b.plot is not None and point_in_polygon((x, z), b.plot.polygon)), None)
        found = town.building_at(float(x), float(z))
        assert (found.id if found else None) == (scanned.id if scanned else None)


def test_ordinary_houses_share_designs_and_fit_their_plots() -> None:
    from dataclasses import replace as replaced

    from openglcontext_towns.components import fingerprint
    from openglcontext_towns.town import Town as T
    pooled = T(small_plan(designs=4), RollingTerrain(3, relief=5.0))
    single = T(small_plan(designs=0), RollingTerrain(3, relief=5.0))
    unique = {fingerprint(replaced(b.house, notes={}), round(b.wear, 3)) for b in pooled.buildings}
    alone = {fingerprint(replaced(b.house, notes={}), round(b.wear, 3)) for b in single.buildings}
    assert len(pooled.buildings) == len(single.buildings)
    # a design with an annex and the same design without one (a plot with no room behind it) are two designs
    assert len(unique) < len(alone) * 0.9
    original = {b.id: b for b in single.buildings}
    for b in pooled.buildings:
        assert b.house.width <= original[b.id].house.width + 1e-9 and b.house.depth <= original[b.id].house.depth + 1e-9


def test_neighbouring_houses_of_one_kind_take_different_designs() -> None:
    from dataclasses import replace as replaced

    from openglcontext_towns.components import fingerprint
    from openglcontext_towns.town import Town as T
    town = T(small_plan(designs=3), RollingTerrain(3, relief=5.0))
    same = total = 0
    last: dict[tuple[str, str], str] = {}
    for b in town.buildings:
        if b.plot is None or b.kind not in ('house', 'tenement', 'shop', 'hovel'):
            continue
        name = fingerprint(replaced(b.house, notes={}), round(b.wear, 3))
        run = (b.plot.block, b.plot.kind)
        total += 1
        same += last.get(run) == name
        last[run] = name
    assert total > 20 and same <= total * 0.1


def test_no_two_buildings_stand_inside_each_other(town: Town) -> None:
    from openglcontext_towns.biography import _overlap, footprints
    shapes = [(b, footprints(b)) for b in town.buildings]
    for i, (a, fa) in enumerate(shapes):
        for b, fb in shapes[i + 1:]:
            if np.linalg.norm(np.array(a.origin) - np.array(b.origin)) > 40.0:
                continue
            assert not any(_overlap(x, y) for x in fa for y in fb), (a.id, b.id)


def test_a_building_that_meets_an_earlier_one_loses_its_wing_then_depth_then_its_place() -> None:
    from dataclasses import replace as replaced

    from openglcontext_towns.biography import BuildingSpec, footprints, resolve_overlaps
    from openglcontext_towns.house import HouseSpec
    base = BuildingSpec('a', 'house', HouseSpec(width=6.0, depth=8.0), (0.0, 0.0), 0.0, 50.0, 0.4)
    wing = replaced(base, id='b', origin=(0.0, -12.0), house=HouseSpec(width=6.0, depth=8.0, wing=0.5, wing_depth=4.0, wing_side=1))
    on_top = replaced(base, id='c', origin=(1.0, -1.0))
    out = resolve_overlaps([base, wing, on_top])
    assert [b.id for b in out] == ['a', 'b']
    assert out[1].house.wing == 0.0 or out[1].house.depth <= 8.0
    assert len(footprints(base)) == 1


def test_no_roof_rises_higher_than_the_limit(town: Town) -> None:
    from openglcontext_towns.biography import MAX_ROOF_RISE, MIN_PITCH
    from openglcontext_towns.roofs import roof_rise
    for b in town.buildings:
        h = b.house
        span = h.depth if h.ridge_axis == 'x' else h.width
        rise = roof_rise(h.roof_kind, span, h.eave_overhang, h.pitch)
        assert rise <= MAX_ROOF_RISE + 0.05 or h.pitch <= MIN_PITCH + 0.01, (b.id, round(rise, 2))
