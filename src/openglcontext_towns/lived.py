"""The things that make a yard look worked in: colonnades, an outdoor kitchen, a trade workshop, a washing line.

Each builder takes a frame whose origin stands where the structure's open front meets the yard and whose +z looks
back toward the house; the structure runs back from there along -z, ``x`` runs along its front. Heights are metres
above the frame's origin.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.props import barrel, crate
from openglcontext_towns.rng import Stream
from openglcontext_towns.yard import trough, woodpile

__all__ = ['colonnade', 'kitchen', 'workshop', 'TRADES', 'washing_line', 'ladder', 'wall_gate']

UP = np.array([0.0, 1.0, 0.0])
EYE = np.eye(3)
TRADES = ('smith', 'dyer', 'cooper', 'potter', 'carpenter')


def _lean_to(frame: Frame, width: float, depth: float, front_h: float, back_h: float, tile: str, stream: Stream, *,
             posts: int = 2, stone_posts: bool = False) -> None:
    """A roof that slopes down toward the open front on posts, with its back against a wall: posts, a front beam and the roof."""
    over = 0.3
    xs = [width * k / max(posts - 1, 1) for k in range(posts)] if posts > 1 else [0.0, width]
    for x in xs:
        if stone_posts:
            prism(frame, 'stone_blocks', (x, 0.0, 0.0), 0.2, front_h - 0.25, sides=8, radius_top=0.17)
            frame.box('stone_blocks', np.array([x - 0.26, front_h - 0.25, -0.26]), EYE, (0.52, 0.25, 0.52), cell=1.0)
        else:
            beam(frame, 'oak_dark', np.array([x, 0.0, 0.0]), np.array([x, front_h, 0.0]), 0.2, 0.2, np.array([0.0, 0.0, 1.0]))
    beam(frame, 'oak_dark', np.array([-0.15, front_h, 0.0]), np.array([width + 0.15, front_h, 0.0]), 0.22, 0.2, UP)
    for k in range(6):
        x = width * k / 5
        beam(frame, 'oak_weathered', np.array([x, front_h, 0.05]), np.array([x, back_h, -depth]), 0.1, 0.1, UP)
    a = (-over, front_h + 0.05, over)
    b = (width + over, front_h + 0.05, over)
    c = (width + over, back_h + 0.05, -depth)
    d = (-over, back_h + 0.05, -depth)
    frame.quad(tile, a, b, c, d, cell=0.6)
    frame.quad('oak_weathered', d, c, b, a, cell=1.0)


def colonnade(frame: Frame, length: float, depth: float, stream: Stream, *, stone: bool = False, height: float = 2.7) -> None:
    """A covered walk of ``length`` metres along the front of a wall: posts or stone columns, a beam, a lean-to roof and a flagged floor."""
    bays = max(2, int(length / 2.0))
    frame.quad('flagstone', (0.0, 0.02, 0.0), (length, 0.02, 0.0), (length, 0.02, -depth), (0.0, 0.02, -depth), cell=2.0)
    _lean_to(frame, length, depth, height, height + 0.9, 'roof_tile_red', stream, posts=bays + 1, stone_posts=stone)
    # the wall behind carries a plinth and, between the columns, a bench
    frame.box('stone_warm', np.array([0.0, 0.0, -depth - 0.2]), EYE, (length, 0.45, 0.2))
    for k in range(bays):
        if stream.child('b', k).chance(0.5):
            x = length * (k + 0.5) / bays
            frame.box('oak_mid', np.array([x - 0.6, 0.42, -depth + 0.1]), EYE, (1.2, 0.06, 0.4))
            for dx in (-0.5, 0.5):
                frame.box('oak_dark', np.array([x + dx - 0.04, 0.0, -depth + 0.15]), EYE, (0.08, 0.42, 0.3))


def kitchen(frame: Frame, stream: Stream, *, width: float = 3.4, depth: float = 2.6) -> None:
    """An outdoor kitchen: a roofed bay with a domed bread oven and chimney against the back wall, a cauldron on a tripod, a table, hung pots and firewood."""
    _lean_to(frame, width, depth, 2.2, 2.9, 'roof_planks', stream, posts=2)
    back = -depth
    # the oven: a stone plinth, a dome and a chimney stack
    ox = width * 0.2
    frame.box('stone_warm', np.array([ox, 0.0, back]), EYE, (1.3, 0.85, 1.0))
    prism(frame, 'stone_rubble', (ox + 0.65, 0.85, back + 0.5), 0.62, 0.55, sides=10, radius_top=0.12)
    frame.box('stone_dark', np.array([ox + 0.35, 0.3, back + 0.98]), EYE, (0.5, 0.35, 0.04))
    frame.box('stone_warm', np.array([ox + 0.3, 0.85, back]), EYE, (0.55, 3.1, 0.55))
    frame.box('stone_dark', np.array([ox + 0.25, 3.95, back - 0.05]), EYE, (0.65, 0.12, 0.65))
    # a cauldron over a fire on three legs
    cx = width * 0.68
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        beam(frame, 'oak_dark', np.array([cx + 0.45 * math.cos(a), 0.0, -depth * 0.45 + 0.45 * math.sin(a)]),
             np.array([cx, 1.15, -depth * 0.45]), 0.06, 0.06, UP)
    prism(frame, 'iron', (cx, 0.62, -depth * 0.45), 0.36, 0.45, sides=9, radius_top=0.3)
    prism(frame, 'stone_dark', (cx, 0.0, -depth * 0.45), 0.5, 0.08, sides=9)
    # a table with bowls, and pots hung from the front beam
    frame.box('oak_mid', np.array([width * 0.4, 0.82, -depth + 0.1]), EYE, (1.1, 0.07, 0.55))
    for dx in (0.05, 1.0):
        frame.box('oak_dark', np.array([width * 0.4 + dx, 0.0, -depth + 0.15]), EYE, (0.07, 0.82, 0.45))
    for k in range(3):
        prism(frame, 'clay_pot', (width * 0.4 + 0.25 + 0.3 * k, 0.89, -depth + 0.38), 0.12, 0.1, sides=8, radius_top=0.15)
    for k in range(4):
        x = width * (0.15 + 0.22 * k)
        beam(frame, 'iron', np.array([x, 2.2, 0.0]), np.array([x, 1.85, 0.0]), 0.025, 0.025, np.array([0.0, 0.0, 1.0]))
        prism(frame, 'iron' if k % 2 else 'clay_pot', (x, 1.45, 0.0), 0.13, 0.4, sides=8, radius_top=0.1)
    woodpile(frame, width + 0.35, -depth + 0.1, 1.2, 1.0, 0.0, stream.child('wood'))
    barrel(frame, (width * 0.9, 0.0, -depth + 0.45), 0.3, 0.8)


def workshop(frame: Frame, trade: str, stream: Stream, *, width: float = 4.2, depth: float = 3.0) -> None:
    """An open-fronted workshop of a trade: a smithy, a dyer's vats, a cooper's stock, a potter's kiln or a carpenter's bench."""
    _lean_to(frame, width, depth, 2.4, 3.0, 'roof_planks', stream, posts=3)
    back = -depth
    frame.box('oak_dark', np.array([-0.05, 0.0, back - 0.1]), EYE, (width + 0.1, 2.9, 0.1), long_axis=1)
    if trade == 'smith':
        frame.box('stone_dark', np.array([width * 0.55, 0.0, back]), EYE, (1.3, 0.9, 0.9))
        frame.box('stone_dark', np.array([width * 0.55 + 0.15, 0.9, back]), EYE, (1.0, 0.1, 0.9))
        prism(frame, 'stone_dark', (width * 0.55 + 0.65, 1.0, back + 0.4), 0.55, 2.0, sides=6, radius_top=0.18)
        frame.box('oak_dark', np.array([width * 0.55 - 0.7, 0.5, back + 0.1]), EYE, (0.5, 0.35, 0.3))
        prism(frame, 'oak_dark', (width * 0.2, 0.0, -depth * 0.5), 0.22, 0.55, sides=7)
        frame.box('iron', np.array([width * 0.2 - 0.28, 0.55, -depth * 0.5 - 0.12]), EYE, (0.56, 0.12, 0.24))
        frame.box('iron', np.array([width * 0.2 - 0.12, 0.67, -depth * 0.5 - 0.08]), EYE, (0.24, 0.12, 0.16))
        trough(frame, width * 0.3, -depth + 0.5, 1.2, 0.0)
        for k in range(5):
            x = width * (0.08 + 0.1 * k)
            beam(frame, 'iron', np.array([x, 2.3, back + 0.1]), np.array([x, 1.7, back + 0.1]), 0.03, 0.03, np.array([0.0, 0.0, 1.0]))
    elif trade == 'dyer':
        for k, material in enumerate(('awning_red', 'awning_blue', 'awning_ochre')):
            x = width * (0.18 + 0.28 * k)
            prism(frame, 'oak_weathered', (x, 0.0, -depth * 0.55), 0.5, 0.75, sides=10)
            top = [(x + 0.44 * math.cos(2 * math.pi * j / 10), 0.7, -depth * 0.55 + 0.44 * math.sin(2 * math.pi * j / 10)) for j in range(10)]
            frame.polygon(material, top[::-1])
        for k in range(2):
            x = width * (0.3 + 0.4 * k)
            beam(frame, 'oak_dark', np.array([x, 0.0, 0.3]), np.array([x, 2.0, 0.3]), 0.1, 0.1, UP)
        beam(frame, 'oak_dark', np.array([width * 0.3, 1.95, 0.3]), np.array([width * 0.7, 1.95, 0.3]), 0.08, 0.08, UP)
        for k, material in enumerate(('awning_red', 'awning_blue', 'awning_green')):
            x = width * (0.34 + 0.1 * k)
            frame.quad(material, (x, 1.95, 0.32), (x + 0.4, 1.95, 0.32), (x + 0.4, 1.0, 0.32), (x, 1.0, 0.32), cell=0.4)
            frame.quad(material, (x, 1.0, 0.28), (x + 0.4, 1.0, 0.28), (x + 0.4, 1.95, 0.28), (x, 1.95, 0.28), cell=0.4)
    elif trade == 'cooper':
        for k in range(4):
            barrel(frame, (width * (0.15 + 0.2 * k), 0.0, back + 0.5 + 0.2 * (k % 2)), 0.34, 0.9)
        for k in range(3):
            barrel(frame, (width * (0.25 + 0.2 * k), 0.9, back + 0.5), 0.3, 0.8)
        prism(frame, 'oak_mid', (width * 0.55, 0.0, -depth * 0.35), 0.4, 0.7, sides=12, radius_top=0.32, cap=False)
        for h in (0.15, 0.55):
            prism(frame, 'iron', (width * 0.55, h, -depth * 0.35), 0.41 - 0.1 * h, 0.04, sides=12)
    elif trade == 'potter':
        prism(frame, 'stone_warm', (width * 0.78, 0.0, back + 0.9), 0.85, 1.2, sides=10, radius_top=0.35)
        frame.box('stone_dark', np.array([width * 0.78 - 0.25, 0.0, back + 1.7]), EYE, (0.5, 0.5, 0.1))
        for row, y in enumerate((0.5, 1.1)):
            frame.box('oak_mid', np.array([0.2, y, back + 0.05]), EYE, (width * 0.5, 0.05, 0.5))
            for k in range(5):
                prism(frame, 'clay_pot', (0.5 + k * 0.62, y + 0.05, back + 0.3), 0.14 + 0.02 * ((k + row) % 3), 0.28, sides=8, radius_top=0.1)
        prism(frame, 'oak_dark', (width * 0.35, 0.0, -depth * 0.5), 0.3, 0.6, sides=8)
        prism(frame, 'clay_pot', (width * 0.35, 0.6, -depth * 0.5), 0.14, 0.12, sides=8)
    else:
        frame.box('oak_mid', np.array([width * 0.25, 0.8, -depth * 0.55]), EYE, (2.0, 0.1, 0.7), long_axis=0)
        for dx in (0.1, 1.8):
            frame.box('oak_dark', np.array([width * 0.25 + dx, 0.0, -depth * 0.55 + 0.1]), EYE, (0.1, 0.8, 0.5))
        for k in range(6):
            frame.box('oak_mid', np.array([width * 0.62, 0.1 * k, back + 0.1]), EYE, (2.2, 0.08, 0.35 + 0.02 * (k % 3)), long_axis=0)
        woodpile(frame, 0.2, back + 0.6, 1.4, 1.0, 0.0, stream.child('logs'))
        for k in range(2):
            beam(frame, 'oak_dark', np.array([width * 0.25 + 0.3 + 0.6 * k, 0.0, -depth * 0.55 - 0.45]),
                 np.array([width * 0.25 + 0.3 + 0.6 * k, 0.8, -depth * 0.55 - 0.1]), 0.1, 0.1, UP)
    # a signboard on a bracket at the front
    beam(frame, 'iron', np.array([width + 0.1, 2.2, 0.1]), np.array([width + 0.1, 2.2, 0.9]), 0.04, 0.04, UP)
    frame.box('oak_mid', np.array([width + 0.06, 1.7, 0.7]), EYE, (0.06, 0.45, 0.4))
    crate(frame, (width + 0.2, 0.0, back + 0.2), (0.55, 0.4, 0.4))


def washing_line(frame: Frame, length: float, stream: Stream, *, height: float = 1.9) -> None:
    """Two posts and a line along +x with cloths hung on it."""
    for x in (0.0, length):
        beam(frame, 'oak_weathered', np.array([x, 0.0, 0.0]), np.array([x, height + 0.15, 0.0]), 0.1, 0.1, np.array([0.0, 0.0, 1.0]))
    beam(frame, 'oak_weathered', np.array([0.0, height, 0.0]), np.array([length, height, 0.0]), 0.02, 0.02, np.array([0.0, 0.0, 1.0]))
    cloths = ('awning_red', 'awning_blue', 'awning_green', 'awning_ochre', 'sail')
    x = 0.3
    k = 0
    while x < length - 0.6:
        w = stream.child('w', k).uniform(0.4, 0.7)
        h = stream.child('h', k).uniform(0.5, 1.0)
        m = stream.child('m', k).choice(cloths)
        frame.quad(m, (x, height, 0.02), (x + w, height, 0.02), (x + w, height - h, 0.02), (x, height - h, 0.02), cell=0.4)
        frame.quad(m, (x, height, -0.02), (x, height - h, -0.02), (x + w, height - h, -0.02), (x + w, height, -0.02), cell=0.4)
        x += w + stream.child('g', k).uniform(0.12, 0.35)
        k += 1


def ladder(frame: Frame, height: float = 3.2, lean: float = 0.9) -> None:
    """A ladder standing on the ground at the origin and leaning back (-z) against a wall."""
    for dx in (-0.22, 0.22):
        beam(frame, 'oak_weathered', np.array([dx, 0.0, lean]), np.array([dx, height, 0.0]), 0.06, 0.05, np.array([0.0, 0.0, 1.0]))
    for k in range(1, int(height / 0.32)):
        t = k * 0.32 / height
        y, z = height * t, lean * (1.0 - t)
        beam(frame, 'oak_weathered', np.array([-0.22, y, z]), np.array([0.22, y, z]), 0.04, 0.04, UP)


def wall_gate(frame: Frame, width: float = 1.3, height: float = 2.1) -> None:
    """A plank gate under a stone lintel set on two piers, drawn on the face of a wall that runs along +x, front toward +z."""
    frame.box('stone_blocks', np.array([-0.3, 0.0, -0.05]), EYE, (0.3, height + 0.35, 0.4))
    frame.box('stone_blocks', np.array([width, 0.0, -0.05]), EYE, (0.3, height + 0.35, 0.4))
    frame.box('stone_blocks', np.array([-0.3, height, -0.05]), EYE, (width + 0.6, 0.35, 0.4))
    frame.box('door_oak', np.array([0.0, 0.0, 0.0]), EYE, (width, height, 0.1), long_axis=1)
    frame.box('iron', np.array([0.1, 0.55, 0.1]), EYE, (width - 0.2, 0.05, 0.02))
    frame.box('iron', np.array([0.1, 1.5, 0.1]), EYE, (width - 0.2, 0.05, 0.02))
