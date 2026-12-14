"""The shop's hanging sign: an iron bracket reaching over the street from the first storey's front, a board of an open eye in a hand hung from it on chains.

The model's origin is the bracket's wall plate with the arm running along +x; the node that places it turns the arm toward the street.
The board and the chains it hangs on are the part ``board``, whose pivot is the arm's underside midway between the chains: the board swings there about the arm's axis, +x.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court_signs import _framed_board, _spiral, _strip
from openglcontext_towns.heroes.furnishings_base import bar, chain
from openglcontext_towns.parts import EYE

__all__ = ['build_shop_sign', 'SIGN_REACH', 'SIGN_ARM', 'BOARD_BOTTOM', 'BOARD_PIVOT']

#: How far the arm reaches, the height of the arm above the model's origin and of the board's lower edge.
SIGN_REACH = 1.3
SIGN_ARM = 1.3
BOARD_BOTTOM = 0.0
#: The board's pivot in the model's frame: on the arm, midway between the two chains.
BOARD_PIVOT = (0.8, SIGN_ARM, 0.0)


def build_shop_sign(frame: Frame) -> None:
    """The bracket and its board; the board's lower edge is at the origin's height, the arm 1.3 m above it."""
    reach, arm = SIGN_REACH, SIGN_ARM
    cx = BOARD_PIVOT[0]
    hung = frame.split('board', BOARD_PIVOT)
    top, _half_w = _framed_board(hung, 'sign_eye', cx, BOARD_BOTTOM, (0.765, 0.9), 0.065)
    bar(frame, 'iron', (0.02, arm, 0.0), (reach, arm, 0.0), 0.04, 0.04)
    if frame.detail >= 2:
        return
    frame.box('iron', np.array([0.0, arm - 0.4, -0.04]), EYE, (0.025, 0.8, 0.08), long_axis=1)
    _strip(frame, [(0.03 + 0.7 * t, arm - 0.35 + 0.33 * (1 - (1 - t) ** 2.2)) for t in np.linspace(0.0, 1.0, 8 if frame.detail == 0 else 3)], 0.0, 0.024)
    if frame.detail == 0:
        _strip(frame, _spiral((reach - 0.02, arm - 0.1), 0.1, 0.03, math.pi / 2, 1.2, 12), 0.0)
        # an eye cut from iron hangs under the arm's tip
        _strip(frame, [(reach - 0.12, arm - 0.2), (reach - 0.06, arm - 0.24), (reach, arm - 0.2), (reach - 0.06, arm - 0.16), (reach - 0.12, arm - 0.2)], 0.0, 0.016)
    for dx in (-0.33, 0.33):
        x = cx + dx
        bar(hung, 'iron', (x, arm - 0.02, 0.0), (x, arm - 0.06, 0.0), 0.02, 0.02)
        chain(hung, (x, arm - 0.06, 0.0), (x, top + 0.02, 0.0), link=0.05)
