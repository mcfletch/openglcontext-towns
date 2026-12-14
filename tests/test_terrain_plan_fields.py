from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.fields import Fields
from openglcontext_towns.noise import fractal_noise, value_noise
from openglcontext_towns.plan import Feature, Reserve, Road, TownPlan, World, Zone
from openglcontext_towns.terrain import FlatTerrain, GridTerrain, RollingTerrain, slope


def test_noise_is_deterministic_and_bounded() -> None:
    x = np.linspace(0, 500, 200)
    a = value_noise(3, x, x * 0.3, 40.0)
    assert (a == value_noise(3, x, x * 0.3, 40.0)).all()
    assert ((a >= 0) & (a <= 1)).all()
    assert not np.allclose(a, value_noise(4, x, x * 0.3, 40.0))
    assert a.std() > 0.05


def test_fractal_noise_range() -> None:
    f = fractal_noise(1, np.linspace(0, 900, 300), np.linspace(900, 0, 300), 200.0)
    assert ((f >= 0) & (f <= 1)).all()


def test_flat_terrain() -> None:
    t = FlatTerrain(2.0)
    assert t.height(np.array([0.0, 5.0]), np.array([1.0, 2.0])).tolist() == [2.0, 2.0]
    assert not t.water(np.array([0.0]), np.array([0.0])).any()


def test_rolling_terrain_with_river_has_water_and_banks() -> None:
    river = np.array([[-300.0, 0.0], [300.0, 0.0]])
    t = RollingTerrain(5, relief=6.0, river=river, river_width=16.0)
    x = np.array([0.0, 0.0, 0.0])
    z = np.array([0.0, 40.0, 120.0])
    wet = t.water(x, z)
    assert wet[0]
    assert t.water(np.linspace(-200, 200, 40), np.zeros(40)).all()
    assert t.height(x, z)[0] < t.height(x, z)[2]


def test_grid_terrain_bilinear() -> None:
    grid = np.array([[0.0, 10.0], [0.0, 10.0]])
    t = GridTerrain(grid, (0.0, 0.0), 10.0)
    assert t.height(np.array([5.0]), np.array([0.0]))[0] == pytest.approx(5.0, abs=0.2)


def test_slope() -> None:
    grid = np.tile(np.arange(20.0), (20, 1))
    t = GridTerrain(grid, (0.0, 0.0), 1.0)
    assert slope(t, np.array([10.0]), np.array([10.0]))[0] == pytest.approx(1.0, abs=0.05)


def test_plan_edits_return_new_plans_and_leave_the_old_alone() -> None:
    a = TownPlan()
    b = a.with_feature(Feature('m', 'market', (0.0, 0.0)))
    assert a.features == () and len(b.features) == 1
    c = b.with_override('house1', roof='thatch')
    assert c.override_for('house1') == {'roof': 'thatch'}
    d = c.with_override('house1', age=100)
    assert d.override_for('house1') == {'age': 100, 'roof': 'thatch'}
    assert c.override_for('house1') == {'roof': 'thatch'}
    assert d.without_override('house1').override_for('house1') == {}


def test_plan_json_round_trip_and_digest() -> None:
    plan = (TownPlan(world=World(seed=9, year=1400))
            .with_feature(Feature('m', 'market', (5.0, 6.0), size=(30.0, 20.0), angle=0.2, name='Cheap'))
            .with_road(Road('r1', ((0.0, 0.0), (10.0, 5.0)), 'main'))
            .with_zone(Zone('z1', 'noble', ((0, 0), (10, 0), (10, 10))))
            .with_reserve(Reserve('x', ((0, 0), (1, 0), (1, 1)), 'custom'))
            .with_override('b', roof='slate'))
    again = TownPlan.from_json(plan.to_json())
    assert again == plan
    assert again.digest() == plan.digest()
    assert plan.with_world(year=1300).digest() != plan.digest()


def test_without_removes_by_id_from_every_collection() -> None:
    plan = TownPlan().with_feature(Feature('a', 'well', (0.0, 0.0))).with_road(Road('b', ((0.0, 0.0), (1.0, 1.0))))
    assert plan.without('a').features == ()
    assert plan.without('b').roads == ()


def test_wealth_falls_with_distance_from_the_market() -> None:
    plan = TownPlan(world=World(seed=2, radius=240.0)).with_feature(Feature('m', 'market', (0.0, 0.0)))
    fields = Fields(plan)
    rng = np.random.default_rng(0)
    near = rng.normal(0, 25, (200, 2))
    far = rng.normal(0, 25, (200, 2)) + np.array([210.0, 0.0])
    assert fields.wealth(near).mean() > fields.wealth(far).mean() + 0.3
    assert fields.age(near).mean() < fields.age(far).mean()
    assert fields.density(near).mean() > fields.density(far).mean()


def test_zone_pulls_wealth_toward_its_target() -> None:
    zone = Zone('z', 'slum', ((100, -50), (200, -50), (200, 50), (100, 50)))
    plan = TownPlan(world=World(radius=240.0)).with_feature(Feature('m', 'market', (0.0, 0.0))).with_zone(zone)
    fields = Fields(plan)
    inside = np.array([[150.0, 0.0]] * 20)
    outside = np.array([[150.0, 120.0]] * 20)
    assert fields.wealth(inside).mean() < 0.15
    assert fields.wealth(outside).mean() > fields.wealth(inside).mean()
    assert fields.zone_kind_at(inside)[0] == 'slum'


def test_standing_water_is_confined_to_the_river_channel() -> None:
    river = np.array([[-300.0, 0.0], [300.0, 0.0]])
    terrain = RollingTerrain(7, relief=3.0, river=river, river_width=20.0)
    xs = np.linspace(-200, 200, 41)
    zs = np.linspace(-200, 200, 41)
    gx, gz = np.meshgrid(xs, zs)
    wet = terrain.water(gx, gz)
    assert wet.any()
    assert np.abs(gz[wet]).max() <= 20.0
