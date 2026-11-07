"""A trade's blade sign: a board that stands out from the wall, with a picture of the trade that reads from down the street."""
from __future__ import annotations

import numpy as np
import pytest

from opengl_towns.frame import Frame
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.trades import BOARD, TRADES, pictogram, trade_sign


def signed(library, trade: str) -> np.ndarray:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.5)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    trade_sign(frame, trade, 3.0, 3.0, 0.0)
    return np.concatenate([p.positions for p in mesh.mesh().primitives])


def test_every_trade_has_a_picture_and_a_board_colour() -> None:
    assert {'bakery', 'smithy', 'tavern', 'butcher', 'chandler', 'potter', 'draper', 'inn'} <= set(TRADES)
    for trade in TRADES:
        assert trade in BOARD and pictogram(trade)


def test_no_two_trades_share_a_board_and_a_picture() -> None:
    seen = {}
    for trade in TRADES:
        signature = (BOARD[trade], tuple(sorted({m for m, *_ in pictogram(trade)})))
        assert signature not in seen, (trade, seen.get(signature))
        seen[signature] = trade


@pytest.mark.parametrize('trade', TRADES)
def test_a_picture_fills_the_board_and_stays_on_it(trade: str) -> None:
    rects = pictogram(trade)
    left = min(u for _m, u, _v, _du, _dv in rects)
    right = max(u + du for _m, u, _v, du, _dv in rects)
    bottom = min(v for _m, _u, v, _du, _dv in rects)
    top = max(v + dv for _m, _u, v, _du, dv in rects)
    assert right - left >= 0.4 and top - bottom >= 0.4          # at least 40 cm across, 3 degrees at 8 m
    assert left >= -0.32 and right <= 0.32 and bottom >= -0.36 and top <= 0.36


@pytest.mark.parametrize('trade', TRADES)
def test_the_board_stands_out_from_the_wall_on_an_arm_and_is_large(library, trade: str) -> None:
    points = signed(library, trade)
    assert np.isfinite(points).all()
    assert points[:, 2].max() >= 0.85                            # it hangs at the end of an arm 0.9 m out
    board = points[(points[:, 2] > 0.2) & (points[:, 1] < 3.0) & (points[:, 1] > 1.9)]
    assert board[:, 1].max() - board[:, 1].min() >= 0.7          # a board at least 70 cm tall
