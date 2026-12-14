"""How far above a river's water the ground beside it stands."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.terrain import RollingTerrain

RIVER = np.array([(-200.0, 0.0), (0.0, 0.0), (200.0, 0.0)])


def beside(terrain: RollingTerrain) -> np.ndarray:
    """The bank's height over the water at points just beyond the channel, along the river."""
    xs = np.linspace(-120.0, 120.0, 25)
    out = []
    for offset in (1.02, 1.1, 1.2):
        z = terrain.river_width / 2 * offset
        out.append(terrain.height(xs, np.full_like(xs, z)) - terrain.water_level)
    return np.concatenate(out)


def test_the_banks_stand_the_bank_height_above_the_water() -> None:
    terrain = RollingTerrain(6, relief=3.0, river=RIVER, river_width=18.0)
    assert np.abs(beside(terrain) - terrain.bank_height).max() < 0.35


def test_a_higher_bank_height_lifts_the_banks_not_the_water() -> None:
    low = RollingTerrain(6, relief=3.0, river=RIVER, river_width=18.0, bank_height=1.2)
    high = RollingTerrain(6, relief=3.0, river=RIVER, river_width=18.0, bank_height=2.0)
    assert high.water_level == low.water_level
    assert float(beside(high).mean() - beside(low).mean()) > 0.6


def test_the_default_bank_is_five_to_six_feet_over_the_water() -> None:
    assert 1.5 <= RollingTerrain(1, river=RIVER).bank_height <= 1.8


def test_water_stands_in_the_channel_and_not_on_the_banks() -> None:
    terrain = RollingTerrain(6, relief=3.0, river=RIVER, river_width=18.0)
    assert bool(terrain.water(np.array([0.0]), np.array([0.0]))[0])
    assert not bool(terrain.water(np.array([0.0]), np.array([terrain.river_width * 0.7]))[0])
