"""The layout of a market square's stalls, orderly or jumbled."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.landmarks import stall_layout
from openglcontext_towns.rng import Stream


def layout(jumble: float, seed: int = 3):
    return stall_layout((40.0, 28.0), 0.4, Stream(seed, 'market'), jumble=jumble)


def test_an_orderly_market_has_stalls_in_straight_rows_facing_the_aisles() -> None:
    stalls = layout(0.0)
    assert len(stalls) > 15
    for stall in stalls:
        assert stall.yaw == 0.4 or abs(stall.yaw - (0.4 + np.pi)) < 1e-12
    rows = {round(s.row_z, 6) for s in stalls}
    assert len(rows) >= 2 and all(s.offset == (0.0, 0.0) for s in stalls)


def test_a_jumbled_market_turns_and_shifts_its_stalls_and_leaves_more_gaps() -> None:
    tidy, mess = layout(0.0), layout(1.0)
    turns = np.array([s.yaw - (0.4 if abs(s.yaw - 0.4) < 1.0 else 0.4 + np.pi) for s in mess])
    assert float(np.std(turns)) > 0.1
    assert any(s.offset != (0.0, 0.0) for s in mess)
    assert len(mess) < len(tidy)


def test_a_jumbled_market_spills_crates_and_barrels_into_the_aisles_and_a_tidy_one_does_not() -> None:
    assert sum(len(s.clutter) for s in layout(0.0)) == 0
    assert sum(len(s.clutter) for s in layout(1.0)) >= 5


def test_the_layout_is_the_same_each_time_and_stalls_do_not_stand_on_one_another() -> None:
    a, b = layout(0.8), layout(0.8)
    assert [(s.x, s.z, s.yaw) for s in a] == [(s.x, s.z, s.yaw) for s in b]
    centres = np.array([(s.x, s.z) for s in a])
    for i in range(len(centres)):
        gaps = np.linalg.norm(centres[i + 1:] - centres[i], axis=1)
        assert (gaps > 1.1).all()
