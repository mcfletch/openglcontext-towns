"""A trade's blade sign: a board that stands out from the wall, with a picture of the trade that reads from down the street."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.trades import BOARD, TRADES, pictogram, trade_board, trade_sign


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


def board_of(library, trade: str) -> tuple[np.ndarray, np.ndarray]:
    """The positions of the board of ``trade`` and of its picture, laid flat on the wall z = 0 at x = 3, y = 3."""
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.5)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    trade_board(frame, trade, 3.0, 3.0, 0.0)
    chunks = {p.extras['material']: p.positions for p in mesh.mesh().primitives}
    return chunks[BOARD[trade]], np.concatenate([v for k, v in chunks.items() if k not in (BOARD[trade], 'oak_dark')] or [np.zeros((1, 3))])


@pytest.mark.parametrize('trade', TRADES)
def test_a_painted_board_on_the_wall_is_at_least_80_by_40_cm_and_stands_a_little_off_it(library, trade: str) -> None:
    board, _picture = board_of(library, trade)
    width, height = np.ptp(board[:, 0]), np.ptp(board[:, 1])
    assert width >= 0.8 and height >= 0.5, (width, height)
    assert board[:, 2].min() > 0.0 and board[:, 2].max() < 0.25                    # in front of the wall, close to it
    assert abs(board[:, 0].mean() - 3.0) < 0.05                                    # centred where it was asked


@pytest.mark.parametrize('trade', TRADES)
def test_the_picture_of_a_wall_board_lies_inside_it_and_in_front_of_it(library, trade: str) -> None:
    board, picture = board_of(library, trade)
    assert picture[:, 0].min() >= board[:, 0].min() - 1e-6 and picture[:, 0].max() <= board[:, 0].max() + 1e-6
    assert picture[:, 1].min() >= board[:, 1].min() - 1e-6 and picture[:, 1].max() <= board[:, 1].max() + 1e-6
    assert picture[:, 2].max() > board[:, 2].max() - 1e-6


def test_a_shop_front_carries_its_board_above_the_ground_floor(library) -> None:
    from openglcontext_towns.house import HouseSpec, build_house
    from openglcontext_towns.rng import Stream
    spec = HouseSpec(trade='draper', shop=True, jetty=(0.0, 0.0, 0.0), shutters=None)          # shutters of another colour, so the board is the only white one
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=0.8)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None)
    build_house(frame, spec, Stream(1, 'shop'))
    points = np.concatenate([p.positions for p in mesh.mesh().primitives if p.extras['material'] == BOARD['draper']])
    face = points[np.abs(points[:, 2] - 0.07) < 0.03]                          # on the front wall, a hand's breadth out
    assert len(face) and np.ptp(face[:, 0]) >= 0.8, 'no board of 80 cm or more stands on the front wall'
    assert face[:, 1].min() >= spec.storeys[0] - 0.05                          # above the ground floor
