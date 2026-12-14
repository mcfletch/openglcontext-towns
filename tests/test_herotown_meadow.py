"""The meadow's tufts: thick under the clumps, thin in the open, off fields, ways, the village and the hill, and the same for any tile that asks."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.layout import HeroLayout, build_layout
from openglcontext_towns.herotown.meadow import DENSITY, MARGINS, Meadow

#: A tile's side, metres.
TILE = 80.0


@pytest.fixture(scope='module')
def layout() -> HeroLayout:
    return build_layout(7)


@pytest.fixture(scope='module')
def meadow(layout: HeroLayout) -> Meadow:
    return Meadow(layout)


def _tile_with_a_clump(layout: HeroLayout) -> tuple[float, float, float, float]:
    clump = layout.clumps[len(layout.clumps) // 2]
    x0, z0 = np.floor(clump.x / TILE) * TILE, np.floor(clump.z / TILE) * TILE
    return (x0, z0, x0 + TILE, z0 + TILE)


def test_tufts_stand_inside_the_region_asked_for(layout: HeroLayout, meadow: Meadow) -> None:
    x0, z0, x1, z1 = _tile_with_a_clump(layout)
    for band in (0, 1):
        t = meadow.tufts((x0, z0, x1, z1), band)
        assert len(t) > 0
        assert np.all((t.x >= x0) & (t.x < x1) & (t.z >= z0) & (t.z < z1))
        assert np.all((t.pick >= 0.0) & (t.pick < 1.0))


def test_two_tiles_that_meet_choose_the_tufts_one_tile_over_both_would(layout: HeroLayout, meadow: Meadow) -> None:
    x0, z0, x1, z1 = _tile_with_a_clump(layout)
    for band in (0, 1):
        whole = meadow.tufts((x0, z0, x1 + TILE, z1), band)
        left, right = meadow.tufts((x0, z0, x1, z1), band), meadow.tufts((x1, z0, x1 + TILE, z1), band)
        assert len(left) + len(right) == len(whole)
        joined = np.sort(np.concatenate([left.x, right.x]))
        assert np.allclose(joined, np.sort(whole.x))


def test_the_same_region_gives_the_same_tufts(layout: HeroLayout, meadow: Meadow) -> None:
    bounds = _tile_with_a_clump(layout)
    a, b = meadow.tufts(bounds, 0), Meadow(layout).tufts(bounds, 0)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.scale, b.scale)


def test_the_ground_under_a_clump_is_denser_than_the_open_meadow(layout: HeroLayout, meadow: Meadow) -> None:
    clump = layout.clumps[0]
    under = meadow.density(np.array([clump.x]), np.array([clump.z]), 0)[0]
    open_ground = meadow.density(np.array([clump.x + 400.0]), np.array([clump.z + 400.0]), 0)[0]
    assert under == pytest.approx(DENSITY[0][1])
    assert open_ground >= DENSITY[0][0]
    assert under > 1.8 * DENSITY[0][0]


def test_a_tile_with_a_clump_has_between_one_tuft_per_two_and_per_four_square_metres_in_the_open(layout: HeroLayout, meadow: Meadow) -> None:
    far = np.array([[x, z] for x in np.arange(-300, 300, 12.0) for z in np.arange(-300, 300, 12.0)])
    open_ground = meadow.allowed(far[:, 0], far[:, 1]) & (meadow.density(far[:, 0], far[:, 1], 0) == DENSITY[0][0])
    assert open_ground.any()
    count = sum(len(meadow.tufts((x, z, x + 12.0, z + 12.0), 0)) for x, z in far[open_ground][:20])
    per_square_metre = count / (20 * 144.0)
    assert 0.2 <= per_square_metre <= 0.4


def test_no_tuft_stands_on_a_field_a_way_the_village_or_the_hill(layout: HeroLayout, meadow: Meadow) -> None:
    for x0 in range(-480, 480, 160):
        for z0 in range(-480, 480, 160):
            t = meadow.tufts((x0, z0, x0 + 160.0, z0 + 160.0), 0)
            if not len(t):
                continue
            points = np.stack([t.x, t.z], axis=1)
            for p in layout.parcels:
                assert not points_in_polygon(points, p.polygon).any()
            assert distance_to_polyline(points, np.asarray(layout.road)).min() >= MARGINS['road'] - 1e-6
            assert not points_in_polygon(points, np.asarray(layout.site.ring)).any()
            assert (layout.site.hill_distance(t.x, t.z) > MARGINS['hill']).all()


def test_a_band_zero_tile_stays_inside_the_triangle_budget_for_vegetation(layout: HeroLayout, meadow: Meadow) -> None:
    most = 0
    for x0 in range(-480, 480, 80):
        for z0 in range(-480, 480, 80):
            most = max(most, len(meadow.tufts((x0, z0, x0 + 80.0, z0 + 80.0), 0)))
    assert most * 8 < 60_000, 'two crossed cards wound both ways, eight triangles a tuft; the trees of a clump are most of the 150 000'
