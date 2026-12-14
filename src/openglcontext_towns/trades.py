"""What a trade puts in front of its door: a bakery's loaf board, a smithy's anvil and forge glow, a tavern's tables, a butcher's rail.

Each trade has a blade board on an iron arm from the wall, square to it, with the trade's picture on both faces (a loaf, an anvil, a mug, a cleaver, a candle, a pot, bolts of cloth, a key) and
goods or tools on the footpath, within a metre of the frontage so the way stays clear.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.props import barrel, blob, crate
from openglcontext_towns.rng import Stream

__all__ = ['TRADES', 'BOARD', 'BOARD_HEIGHT', 'pictogram', 'shop_centre', 'trade_board', 'trade_front', 'trade_sign']

#: The trades a house or shop may carry, and which kind of building each belongs to.
TRADES = ('bakery', 'butcher', 'chandler', 'potter', 'smithy', 'draper', 'tavern', 'inn')
UP = np.array([0.0, 1.0, 0.0])
EYE = np.eye(3)


#: The colour of each trade's blade board. The picture on it is a different colour again, so the pair identifies the trade from down the street.
BOARD = {'bakery': 'shutter_blue', 'smithy': 'oak_dark', 'tavern': 'shutter_green', 'butcher': 'shutter_red', 'chandler': 'plaster_ochre',
         'potter': 'plaster_sage', 'draper': 'shutter_white', 'inn': 'plaster_terracotta'}

#: Each trade's picture as rectangles ``(material, u, v, width, height)`` in metres on a board 0.64 wide and 0.72 tall, ``u`` across from
#: the left edge of the picture area (-0.32) and ``v`` up from the middle.
_PICTURES: dict[str, tuple[tuple[str, float, float, float, float], ...]] = {
    'bakery': (('loaf', -0.22, -0.20, 0.44, 0.10), ('loaf', -0.26, -0.10, 0.52, 0.12), ('loaf', -0.20, 0.02, 0.40, 0.12), ('loaf', -0.12, 0.14, 0.24, 0.08),
               ('trim_white', -0.12, -0.06, 0.03, 0.12), ('trim_white', 0.0, -0.06, 0.03, 0.12), ('trim_white', 0.12, -0.06, 0.03, 0.12)),
    'smithy': (('trim_white', -0.16, -0.26, 0.32, 0.10), ('trim_white', -0.08, -0.16, 0.16, 0.14), ('trim_white', -0.28, -0.02, 0.56, 0.14),
               ('trim_white', 0.22, 0.12, 0.08, 0.06), ('gold', -0.04, 0.12, 0.06, 0.20), ('gold', -0.14, 0.26, 0.26, 0.08)),
    'tavern': (('oak_mid', -0.18, -0.26, 0.30, 0.40), ('trim_white', -0.20, 0.14, 0.34, 0.10), ('oak_mid', 0.12, -0.14, 0.12, 0.05),
               ('oak_mid', 0.20, -0.14, 0.05, 0.25), ('oak_mid', 0.12, 0.06, 0.12, 0.05)),
    'butcher': (('trim_white', -0.28, -0.12, 0.44, 0.34), ('oak_dark', 0.16, -0.02, 0.14, 0.09), ('oak_dark', 0.26, -0.02, 0.04, 0.09),
                ('meat', -0.22, -0.30, 0.32, 0.12)),
    'chandler': (('trim_white', -0.07, -0.26, 0.14, 0.40), ('flower_yellow', -0.05, 0.14, 0.10, 0.16), ('oak_mid', -0.24, -0.32, 0.48, 0.06)),
    'potter': (('clay_pot', -0.20, -0.28, 0.40, 0.34), ('clay_pot', -0.12, 0.06, 0.24, 0.10), ('clay_pot', -0.17, 0.16, 0.34, 0.06),
               ('clay_pot', 0.20, -0.12, 0.06, 0.20), ('clay_pot', -0.26, -0.12, 0.06, 0.20)),
    'draper': (('awning_red', -0.28, -0.26, 0.56, 0.16), ('awning_ochre', -0.28, -0.08, 0.56, 0.16), ('awning_green', -0.28, 0.10, 0.56, 0.16)),
    'inn': (('gold', -0.28, -0.16, 0.26, 0.05), ('gold', -0.28, 0.20, 0.26, 0.05), ('gold', -0.28, -0.16, 0.05, 0.41), ('gold', -0.07, -0.16, 0.05, 0.41),
            ('gold', -0.02, 0.02, 0.30, 0.07), ('gold', 0.18, -0.12, 0.06, 0.14), ('gold', 0.06, -0.06, 0.06, 0.08)),
}


def pictogram(trade: str) -> tuple[tuple[str, float, float, float, float], ...]:
    """The picture on ``trade``'s sign board: rectangles of ``(material, u, v, width, height)``, in metres across and up from the board's middle."""
    return _PICTURES[trade]


def trade_sign(frame: Frame, trade: str, x: float, y: float, z: float, direction: float = 1.0) -> None:
    """The trade's blade sign: a board 0.7 m across and 0.8 m tall hung from an iron arm that reaches 0.9 m out from the wall at (x, y, z).

    The board stands square to the wall, so it is seen along the street, and carries the trade's picture on both faces.
    """
    del direction
    reach = 0.9
    beam(frame, 'iron', np.array([x, y, z]), np.array([x, y, z + reach]), 0.04, 0.04, UP)
    beam(frame, 'iron', np.array([x, y - 0.4, z + 0.05]), np.array([x, y, z + reach * 0.9]), 0.03, 0.03, UP)
    centre_y, centre_z = y - 0.55, z + 0.55
    for hang in (0.3, 0.8):
        beam(frame, 'iron', np.array([x, y, z + hang]), np.array([x, centre_y + 0.4, z + hang]), 0.012, 0.012, UP)
    frame.box('oak_dark', np.array([x - 0.03, centre_y - 0.43, centre_z - 0.38]), EYE, (0.06, 0.86, 0.76))
    for face in (-1, 1):
        edge = x + face * 0.03
        near = edge if face > 0 else edge - 0.015
        frame.box(BOARD[trade], np.array([near, centre_y - 0.36, centre_z - 0.32]), EYE, (0.015, 0.72, 0.64))
        relief = edge + 0.015 if face > 0 else edge - 0.045
        for material, u, v, width, height in _PICTURES[trade]:
            frame.box(material, np.array([relief, centre_y + v, centre_z + u]), EYE, (0.03, height, width))


def shop_centre(width: float, door_x: float) -> float:
    """Where along a front ``width`` wide the goods and the sign board of a trade are centred: the middle of the wall beside the door at ``door_x``."""
    side = 1.0 if door_x < width / 2 else -1.0
    mid = (door_x + width) / 2 + 0.3 if side > 0 else door_x / 2 - 0.3
    return float(np.clip(mid, 0.9, width - 0.9))


#: A wall board is this tall, metres, unless the wall leaves less room. Its picture is the blade board's (0.72 tall) at 0.9 of the board's height.
BOARD_HEIGHT = 0.6


def trade_board(frame: Frame, trade: str, x: float, y: float, z: float, width: float = 1.6, height: float = BOARD_HEIGHT) -> None:
    """The trade's painted board on the wall at ``z`` facing +z, centred on (x, y): a framed board of the trade's colour, ``width`` across, with
    its picture in the middle (``height`` tall, 0.6 m by default). It faces the street, so it names the trade to someone looking at the front where the blade sign is seen edge-on."""
    scale = 0.9 * height / 0.72
    frame.box('oak_dark', np.array([x - width / 2 - 0.05, y - height / 2 - 0.05, z + 0.01]), EYE, (width + 0.1, height + 0.1, 0.05))
    frame.box(BOARD[trade], np.array([x - width / 2, y - height / 2, z + 0.06]), EYE, (width, height, 0.02))
    for material, u, v, w, h in _PICTURES[trade]:
        frame.box(material, np.array([x + scale * u, y + scale * v, z + 0.08]), EYE, (scale * w, scale * h, 0.02))


def trade_front(frame: Frame, trade: str, width: float, z: float, door_x: float, stream: Stream, *, shop: bool = True) -> None:
    """The goods and tools of ``trade`` along the front wall at ``z`` of a house ``width`` wide, away from the door at ``door_x``."""
    side = 1.0 if door_x < width / 2 else -1.0
    far = width - 1.2 if side > 0 else 1.2
    mid = shop_centre(width, door_x)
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
    elif trade in ('tavern', 'inn'):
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
