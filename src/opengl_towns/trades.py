"""What a trade puts in front of its door: a bakery's loaf board, a smithy's anvil and forge glow, a tavern's tables, a butcher's rail.

Each trade has a sign on an iron arm from the wall (a loaf, a horseshoe, a bush, a ham, candles, a pot, a bolt of cloth) and
goods or tools on the footpath, within a metre of the frontage so the way stays clear.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.parts import beam, prism
from opengl_towns.props import barrel, blob, crate
from opengl_towns.rng import Stream

__all__ = ['TRADES', 'trade_front', 'trade_sign']

#: The trades a house or shop may carry, and which kind of building each belongs to.
TRADES = ('bakery', 'butcher', 'chandler', 'potter', 'smithy', 'draper', 'tavern')
UP = np.array([0.0, 1.0, 0.0])


def trade_sign(frame: Frame, trade: str, x: float, y: float, z: float, direction: float = 1.0) -> None:
    """The trade's sign hung from an iron arm that reaches ``0.9`` m out from the wall at (x, y, z)."""
    reach = 0.9
    beam(frame, 'iron', np.array([x, y, z]), np.array([x, y, z + reach]), 0.04, 0.04, UP)
    beam(frame, 'iron', np.array([x, y - 0.4, z + 0.05]), np.array([x, y, z + reach * 0.9]), 0.03, 0.03, UP)
    end = z + reach
    if trade == 'bakery':
        for k in (-0.18, 0.0, 0.18):
            blob(frame, 'loaf', (x + k, y - 0.28, end), 0.11, squash=0.7)
    elif trade == 'smithy':
        for k in range(7):
            a = math.pi * (0.1 + 0.8 * k / 6)
            frame.box('iron', np.array([x - 0.02 + 0.2 * math.cos(a) * 0.0, y - 0.62 + 0.2 * math.sin(a), end - 0.2 * math.cos(a) - 0.03]), np.eye(3), (0.04, 0.07, 0.06))
    elif trade == 'tavern':
        beam(frame, 'oak_dark', np.array([x, y - 0.1, end]), np.array([x, y + 0.5, end]), 0.05, 0.05, UP)
        blob(frame, 'leaf', (x, y + 0.7, end), 0.28, squash=0.9)
    elif trade == 'butcher':
        blob(frame, 'meat', (x, y - 0.4, end), 0.14, squash=1.2)
        frame.box('oak_dark', np.array([x - 0.2, y - 0.2, end - 0.03]), np.eye(3), (0.4, 0.05, 0.06))
    elif trade == 'chandler':
        for k in (-0.1, 0.0, 0.1):
            prism(frame, 'trim_white', (x + k, y - 0.55, end), 0.025, 0.3 + 0.05 * k * 10, sides=6)
            blob(frame, 'flower_yellow', (x + k, y - 0.2 + 0.05 * k * 10, end), 0.025)
    elif trade == 'potter':
        prism(frame, 'clay_pot', (x, y - 0.5, end), 0.1, 0.2, sides=8, radius_top=0.13)
    else:
        frame.box('curtain', np.array([x - 0.2, y - 0.5, end - 0.04]), np.eye(3), (0.4, 0.4, 0.08))


def trade_front(frame: Frame, trade: str, width: float, z: float, door_x: float, stream: Stream, *, shop: bool = True) -> None:
    """The goods and tools of ``trade`` along the front wall at ``z`` of a house ``width`` wide, away from the door at ``door_x``."""
    side = 1.0 if door_x < width / 2 else -1.0
    far = width - 1.2 if side > 0 else 1.2
    mid = (door_x + width) / 2 + 0.3 if side > 0 else door_x / 2 - 0.3
    mid = float(np.clip(mid, 0.9, width - 0.9))
    if trade == 'bakery':
        frame.box('oak_mid', np.array([mid - 0.9, 0.8, z + 0.05]), np.eye(3), (1.8, 0.06, 0.45))
        for k in range(6):
            blob(frame, 'loaf', (mid - 0.7 + 0.28 * k, 0.9, z + 0.28), 0.1, squash=0.6)
        for x in (mid - 0.8, mid + 0.8):
            frame.box('oak_dark', np.array([x - 0.04, 0.0, z + 0.2]), np.eye(3), (0.08, 0.8, 0.08))
        blob(frame, 'sack', (far, 0.28, z + 0.5), 0.3, squash=0.9)
    elif trade == 'smithy':
        frame.box('oak_dark', np.array([mid - 0.25, 0.0, z + 0.45]), np.eye(3), (0.5, 0.6, 0.5))
        frame.box('iron', np.array([mid - 0.35, 0.6, z + 0.5]), np.eye(3), (0.7, 0.14, 0.26))
        frame.box('iron', np.array([mid + 0.25, 0.62, z + 0.55]), np.eye(3), (0.22, 0.1, 0.16))
        barrel(frame, (mid + 0.95, 0.0, z + 0.5), 0.3, 0.75)
        for k in range(5):
            frame.box('iron', np.array([far - 0.5 + 0.05 * k, 0.0, z + 0.2]), np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), (0.04, 1.2 + 0.05 * k, 0.04))
    elif trade == 'tavern':
        table_z = z + 0.65
        frame.box('oak_mid', np.array([mid - 0.7, 0.75, table_z - 0.25]), np.eye(3), (1.4, 0.06, 0.5))
        for x in (mid - 0.6, mid + 0.5):
            frame.box('oak_dark', np.array([x, 0.0, table_z - 0.2]), np.eye(3), (0.08, 0.75, 0.4))
        frame.box('oak_weathered', np.array([mid - 0.7, 0.42, table_z + 0.3]), np.eye(3), (1.4, 0.05, 0.22))
        frame.box('oak_weathered', np.array([mid - 0.7, 0.42, table_z - 0.52]), np.eye(3), (1.4, 0.05, 0.22))
        for k in range(3):
            barrel(frame, (far + (0.5 if side < 0 else -0.5) * (k % 2), 0.0 if k < 2 else 0.85, z + 0.5), 0.3, 0.8)
    elif trade == 'butcher':
        frame.box('oak_dark', np.array([mid - 1.0, 2.05, z + 0.3]), np.eye(3), (2.0, 0.07, 0.07))
        for k in range(4):
            x = mid - 0.75 + 0.5 * k
            beam(frame, 'iron', np.array([x, 2.05, z + 0.33]), np.array([x, 1.75, z + 0.33]), 0.015, 0.015, UP)
            blob(frame, 'meat', (x, 1.45, z + 0.33), 0.17, squash=1.5)
        frame.box('oak_dark', np.array([far - 0.25, 0.0, z + 0.4]), np.eye(3), (0.5, 0.6, 0.5))
    elif trade == 'chandler':
        frame.box('oak_mid', np.array([mid - 0.7, 0.8, z + 0.05]), np.eye(3), (1.4, 0.05, 0.4))
        for k in range(7):
            prism(frame, 'trim_white', (mid - 0.6 + 0.2 * k, 0.85, z + 0.25), 0.025, 0.25, sides=6)
        crate(frame, (far - 0.3, 0.0, z + 0.3), (0.6, 0.45, 0.45))
    elif trade == 'potter':
        for r in range(2):
            for k in range(5 - r):
                prism(frame, 'clay_pot', (mid - 0.8 + 0.4 * k + 0.2 * r, 0.0 + 0.3 * r, z + 0.45), 0.13, 0.28 + 0.04 * (k % 3), sides=8, radius_top=0.16)
        prism(frame, 'clay_pot', (far, 0.0, z + 0.5), 0.22, 0.5, sides=8, radius_top=0.28)
    else:
        for k in range(3):
            frame.box(stream.child('cloth', k).choice(('awning_red', 'awning_blue', 'curtain', 'awning_green')),
                      np.array([mid - 0.7 + 0.5 * k, 0.8, z + 0.2]), np.eye(3), (0.4, 0.14, 0.5))
        frame.box('oak_mid', np.array([mid - 0.85, 0.65, z + 0.1]), np.eye(3), (1.7, 0.05, 0.6))
