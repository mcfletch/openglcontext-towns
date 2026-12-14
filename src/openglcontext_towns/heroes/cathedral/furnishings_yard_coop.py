"""The hen house and what stands in its run: a feed trough, a water dish, an egg basket and the lath fence with its gate.

The hen house is a coop on four legs 1.3 m wide and 1.15 m deep, faded red clapboard under a pitched roof of shakes, with a ramp of battens
down from its pop-hole, a small door standing open on the perches inside, a roosting window with a propped shutter and a row of two nesting
boxes on its left side under a hinged lid, open to show straw and eggs. Its front is toward +z.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.yard_sizes import YARD_SIZES
from openglcontext_towns.heroes.furnishings_base import EYE, disc, face, nail, obox
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, rough, tube
from openglcontext_towns.heroes.yard_shapes import board, rod, slope_slab, tone

Opening = tuple[float, float, float, float]

#: The coop body: its half-width, the front and back planes, the floor, the eaves and the ridge.
HALF, FRONT, BACK, FLOOR, EAVE, RIDGE = 0.62, 0.15, -1.0, 0.55, 1.25, 1.62
WALL = 0.03


def _clapboard(f: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z: float, openings: Sequence[Opening], key: str, *, row: float = 0.11) -> None:
    """Horizontal boards across a wall plane at ``z`` from ``x0`` to ``x1`` and ``y0`` to ``y1``, left out where an opening ``(x0, x1, y0, y1)`` is.

    Each board overlaps the one below by a quarter. At detail 1 and above the boards are three times as tall.
    """
    step = row * (1.0 if f.detail == 0 else 3.0)
    count = max(1, round((y1 - y0) / step))
    height = (y1 - y0) / count
    for k in range(count):
        lo, hi = y0 + k * height, y0 + (k + 1) * height + 0.012
        cuts = sorted([(max(x0, a), min(x1, b)) for a, b, c, d in openings if c < hi and d > lo and a < x1 and b > x0])
        cursor = x0
        for a, b in [*cuts, (x1, x1)]:
            if a - cursor > 0.01:
                board(f, material, (cursor, lo, z - WALL / 2.0 + 0.004 * (k % 2)), (a, hi, z + WALL / 2.0 + 0.004 * (k % 2)), shade=tone(key, k, int(cursor * 100)), grain=0)
            cursor = max(cursor, b)


def _side_wall(f: Frame, material: str, x: float, z0: float, z1: float, key: str) -> None:
    """A side wall of boards at ``x`` from the floor to the eaves, with a gable triangle above it."""
    step = 0.11 * (1.0 if f.detail == 0 else 3.0)
    count = max(1, round((EAVE - FLOOR) / step))
    height = (EAVE - FLOOR) / count
    for k in range(count):
        board(f, material, (x - WALL / 2.0, FLOOR + k * height, z0), (x + WALL / 2.0, FLOOR + (k + 1) * height + 0.012, z1), shade=tone(key, k), grain=2)
    mid = (z0 + z1) / 2.0
    for dx, sign in ((WALL / 2.0 + 0.001, 1.0), (-WALL / 2.0 - 0.001, -1.0)):
        face(f, material, [np.array([x + dx, EAVE, z0]), np.array([x + dx, EAVE, z1]), np.array([x + dx, RIDGE, mid])], np.array([sign, 0.0, 0.0]),
             u_axis=np.array([0.0, 0.0, 1.0]), v_up=np.array([0.0, 1.0, 0.0]))


def _roof(f: Frame) -> None:
    """The pitched roof of shakes over the coop, a ridge board, bargeboards and the dark soffit."""
    over = 0.16
    x0, x1 = -HALF - 0.12, HALF + 0.12
    front, back = FRONT + over, BACK - over
    mid = (FRONT + BACK) / 2.0
    eave_y = EAVE - 0.1
    slope_slab(f, 'coop_shakes', x0, x1, (RIDGE + 0.035, mid), (eave_y, front), 0.04)
    slope_slab(f, 'coop_shakes', x0, x1, (RIDGE + 0.035, mid), (eave_y, back), 0.04)
    if f.detail >= 2:
        return
    board(f, 'oak_dark', (x0 - 0.02, RIDGE + 0.02, mid - 0.04), (x1 + 0.02, RIDGE + 0.08, mid + 0.04), grain=0)
    for z, sign in ((front, 1.0), (back, -1.0)):
        board(f, 'coop_grey', (x0 - 0.02, eave_y - 0.02, z - 0.03 * sign - 0.015), (x1 + 0.02, eave_y + 0.07, z - 0.03 * sign + 0.015), grain=0)
    if f.detail == 0:
        for x in (x0 - 0.01, x1 + 0.01):
            for z_end in (front, back):
                a, b = np.array([x, RIDGE + 0.02, mid]), np.array([x, eave_y, z_end])
                along = (b - a) / np.linalg.norm(b - a)
                normal = np.array([1.0, 0.0, 0.0])
                obox(f, 'coop_grey', (a + b) / 2.0, np.stack([along, np.cross(normal, along), normal]), (float(np.linalg.norm(b - a)) / 2.0, 0.03, 0.012), grain=0)


def _legs(f: Frame) -> None:
    """Four square legs with a rail between them and a pair of diagonal braces under the floor."""
    for x in (-HALF + 0.05, HALF - 0.05):
        for z in (BACK + 0.07, FRONT - 0.07):
            board(f, 'post_oak', (x - 0.045, 0.0, z - 0.045), (x + 0.045, FLOOR, z + 0.045), shade=tone('leg', x, z), grain=1)
    if f.detail >= 2:
        return
    for z in (BACK + 0.07, FRONT - 0.07):
        board(f, 'post_oak', (-HALF + 0.05, 0.26, z - 0.02), (HALF - 0.05, 0.31, z + 0.02), grain=0)
    for x in (-HALF + 0.05, HALF - 0.05):
        board(f, 'post_oak', (x - 0.02, 0.26, BACK + 0.07), (x + 0.02, 0.31, FRONT - 0.07), grain=2)
    board(f, 'oak_dark', (-HALF, FLOOR - 0.05, BACK), (HALF, FLOOR, FRONT), grain=0)


def _ramp(f: Frame) -> None:
    """A ramp of one plank with cleats from the sill of the pop-hole down to the ground, and two straw tufts at its foot."""
    x0, x1 = -0.5, -0.14
    top, foot = (FLOOR + 0.02, FRONT + 0.02), (0.02, FRONT + 0.95)
    slope_slab(f, 'oak_weathered', x0, x1, top, foot, 0.035)
    length = math.hypot(foot[0] - top[0], foot[1] - top[1])
    down = np.array([0.0, foot[0] - top[0], foot[1] - top[1]]) / length
    cleats = 7 if f.detail == 0 else 3 if f.detail == 1 else 0
    for k in range(cleats):
        t = 0.1 + 0.85 * k / max(1, cleats - 1)
        y, z = top[0] + (foot[0] - top[0]) * t, top[1] + (foot[1] - top[1]) * t
        normal = np.array([0.0, -down[2], down[1]])
        obox(f, 'oak_dark', np.array([(x0 + x1) / 2.0, y, z]) + normal * 0.02, np.stack([np.array([1.0, 0.0, 0.0]), normal, down]), (0.17, 0.012, 0.018), grain=0)
    if f.detail == 0:
        for dx in (-0.12, 0.02):
            ellipsoid(f, 'straw', (x0 + 0.1 + dx, 0.015, foot[1] + 0.05), (0.07, 0.015, 0.05), count=6, rows=3)


def _front(f: Frame) -> None:
    """The front wall: boards around the pop-hole, the little door, the roosting window and their frames; the door stands open on the perches."""
    pop = (-0.5, -0.14, FLOOR, FLOOR + 0.42)
    door = (0.16, 0.56, FLOOR + 0.02, EAVE - 0.05)
    window = (-0.52, -0.2, 0.95, 1.2)
    openings: list[Opening] = [pop, door, window]
    _clapboard(f, 'coop_red', -HALF, HALF, FLOOR, EAVE, FRONT, openings, 'front')
    for a, b, c, d in openings:
        board(f, 'coop_grey', (a - 0.03, c - 0.03, FRONT + WALL / 2.0), (a, d + 0.03, FRONT + WALL / 2.0 + 0.012), grain=1)
        board(f, 'coop_grey', (b, c - 0.03, FRONT + WALL / 2.0), (b + 0.03, d + 0.03, FRONT + WALL / 2.0 + 0.012), grain=1)
        board(f, 'coop_grey', (a - 0.03, d, FRONT + WALL / 2.0), (b + 0.03, d + 0.03, FRONT + WALL / 2.0 + 0.012), grain=0)
        board(f, 'coop_grey', (a - 0.03, c - 0.03, FRONT + WALL / 2.0), (b + 0.03, c, FRONT + WALL / 2.0 + 0.012), grain=0)
    if f.detail >= 2:
        return
    # the sliding hatch drawn up on a cord and the dark inside seen through the pop-hole
    board(f, 'opening_dark', (pop[0], pop[2], FRONT - 0.2), (pop[1], pop[3], FRONT - 0.18), grain=0)
    board(f, 'oak_weathered', (pop[0] - 0.015, pop[3] + 0.08, FRONT + WALL / 2.0 + 0.012), (pop[1] + 0.015, pop[3] + 0.34, FRONT + WALL / 2.0 + 0.03), shade=0.9, grain=1)
    board(f, 'rope_silk', (-0.335, pop[3] + 0.34, FRONT + 0.04), (-0.325, EAVE - 0.05, FRONT + 0.05), grain=1)
    # the window's shutter, hinged at its top and held out on a stick
    sx0, sx1, sy0, sy1 = window
    slope_slab(f, 'coop_grey', sx0, sx1, (sy1, FRONT + WALL / 2.0 + 0.02), (sy1 - 0.12, FRONT + 0.28), 0.02)
    rod(f, 'oak_dark', (sx0 + 0.05, sy0 - 0.02, FRONT + WALL / 2.0 + 0.03), (sx0 + 0.05, sy1 - 0.11, FRONT + 0.27), 0.01)
    board(f, 'opening_dark', (sx0, sy0, FRONT - 0.18), (sx1, sy1, FRONT - 0.16), grain=0)
    # the little door, swung open about its right-hand hinge to stand against the wall
    hinge_x = door[1]
    leaf = door[1] - door[0]
    obox(f, 'coop_red', np.array([hinge_x + 0.02, (door[2] + door[3]) / 2.0, FRONT + 0.2]), np.stack([np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])]),
         (leaf / 2.0, (door[3] - door[2]) / 2.0, 0.015), grain=1)
    obox(f, 'oak_dark', np.array([hinge_x + 0.035, (door[2] + door[3]) / 2.0, FRONT + 0.2]), np.stack([np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])]),
         (leaf / 2.0, 0.04, 0.03), grain=0)
    for y in (door[2] + 0.12, door[3] - 0.12):
        board(f, 'iron', (hinge_x - 0.03, y, FRONT + 0.005), (hinge_x + 0.06, y + 0.04, FRONT + 0.03), grain=0)
    nail(f, (hinge_x + 0.065, door[3] - 0.25, FRONT + 0.22))


def _inside(f: Frame) -> None:
    """The inside seen through the door and the pop-hole: a back wall, a floor of straw, two perches and a lit patch of boards."""
    if f.detail >= 2:
        return
    board(f, 'oak_dark', (-HALF + 0.02, FLOOR, BACK + 0.02), (HALF - 0.02, FLOOR + 0.04, FRONT - 0.02), shade=0.7, grain=0)
    for z, y in ((-0.45, 0.88), (-0.75, 0.74)):
        rod(f, 'oak_weathered', (-HALF + 0.03, y, z), (HALF - 0.03, y, z), 0.022)
    if f.detail == 0:
        for k in range(6):
            ellipsoid(f, 'straw', (-0.45 + 0.2 * k, FLOOR + 0.06, -0.3 - 0.1 * (k % 3)), (0.09, 0.02, 0.05), count=6, rows=3)
    board(f, 'oak_dark', (-HALF + 0.03, FLOOR + 0.04, BACK + 0.03), (HALF - 0.03, EAVE - 0.05, BACK + 0.05), shade=0.6, grain=0)


def _nest_boxes(f: Frame) -> None:
    """Two nesting boxes against the left wall, a hinged lid propped open on the nearer one, straw and eggs inside."""
    x0, x1 = -HALF - 0.3, -HALF
    y0, y1 = FLOOR + 0.05, FLOOR + 0.4
    z0, z1 = BACK + 0.1, FRONT - 0.3
    zm = (z0 + z1) / 2.0
    board(f, 'coop_red', (x0, y0, z0), (x1, y0 + 0.03, z1), grain=2)
    board(f, 'coop_red', (x0, y0, z0), (x0 + WALL, y1, z1), grain=2)
    board(f, 'coop_red', (x0, y0, z0 - 0.0), (x1, y1, z0 + WALL), grain=0)
    board(f, 'coop_red', (x0, y0, z1 - WALL), (x1, y1, z1), grain=0)
    board(f, 'coop_red', (x0, y0, zm - WALL / 2.0), (x1, y1, zm + WALL / 2.0), grain=0)
    # a lip along the front of each box that keeps the straw in
    board(f, 'coop_grey', (x0 - 0.02, y0, z1 - 0.01), (x1, y0 + 0.14, z1 + 0.015), grain=0)
    if f.detail >= 2:
        return
    for a, b in ((z0 + WALL, zm - WALL / 2.0), (zm + WALL / 2.0, z1 - WALL)):
        ellipsoid(f, 'straw', ((x0 + x1) / 2.0 + 0.02, y0 + 0.06, (a + b) / 2.0), ((x1 - x0) / 2.0 - 0.03, 0.04, (b - a) / 2.0 - 0.02), count=8, rows=3)
    if f.detail == 0:
        for z, material in ((zm - 0.18, 'egg_shell'), (zm + 0.2, 'egg_shell_brown'), (zm + 0.28, 'egg_shell')):
            ellipsoid(f, material, ((x0 + x1) / 2.0, y0 + 0.11, z), (0.027, 0.034, 0.027), count=8, rows=6)
    # the lid, hinged along the wall at the top and propped up against it by a stick
    lid_z0, lid_z1 = z0 - 0.02, zm - 0.02
    board(f, 'coop_shakes', (x0 - 0.04, y1 + 0.0, lid_z1 - 0.02), (x1 + 0.02, y1 + 0.03, z1 + 0.02), grain=0)
    lean = 0.95
    obox(f, 'coop_shakes', np.array([x1 + 0.0 - 0.14, y1 + 0.2, (lid_z0 + lid_z1) / 2.0]), np.stack([np.array([math.sin(lean), math.cos(lean), 0.0]), np.array([-math.cos(lean), math.sin(lean), 0.0]), np.array([0.0, 0.0, 1.0])]),
         (0.17, 0.015, (lid_z1 - lid_z0) / 2.0), grain=0)
    rod(f, 'oak_dark', (x0 + 0.04, y1, lid_z0 + 0.03), (x1 - 0.12, y1 + 0.3, lid_z0 + 0.03), 0.012)


def _lamp_hook(f: Frame) -> None:
    """An iron hook under the eave and a bucket hanging from it."""
    if f.detail > 0:
        return
    board(f, 'iron', (HALF - 0.1, EAVE - 0.14, FRONT + 0.02), (HALF - 0.08, EAVE - 0.02, FRONT + 0.05), grain=1)
    lathe(f, 'oak_mid', (HALF - 0.09, EAVE - 0.45, FRONT + 0.1), [(0.0, 0.0), (0.07, 0.0), (0.09, 0.2), (0.0, 0.2)], count=10)
    rod(f, 'iron', (HALF - 0.09, EAVE - 0.14, FRONT + 0.05), (HALF - 0.09, EAVE - 0.25, FRONT + 0.1), 0.004, count=4)


@piece('yard_hen_house', YARD_SIZES['yard_hen_house'], 'a hen house on four legs: faded red clapboard under shakes, a ramp to the pop-hole, a little door open on the perches, a roosting window and two nesting boxes under a lid',
       kind='coop', budget=9000, tags=('poultry', 'prop'))
def hen_house(f: Frame) -> None:
    """The coop with its ramp and nesting boxes, standing on the ground with its front toward +z."""
    if f.detail >= 2:
        board(f, 'coop_red', (-HALF, FLOOR, BACK), (HALF, EAVE, FRONT), grain=0)
        slope_slab(f, 'coop_shakes', -HALF - 0.12, HALF + 0.12, (RIDGE + 0.035, (FRONT + BACK) / 2.0), (EAVE - 0.1, FRONT + 0.16), 0.04)
        slope_slab(f, 'coop_shakes', -HALF - 0.12, HALF + 0.12, (RIDGE + 0.035, (FRONT + BACK) / 2.0), (EAVE - 0.1, BACK - 0.16), 0.04)
        board(f, 'post_oak', (-HALF, 0.0, BACK), (HALF, FLOOR, FRONT), grain=1)
        board(f, 'coop_red', (-HALF - 0.3, FLOOR, BACK + 0.1), (-HALF, FLOOR + 0.4, FRONT - 0.3), grain=0)
        slope_slab(f, 'oak_weathered', -0.5, -0.14, (FLOOR + 0.02, FRONT + 0.02), (0.02, FRONT + 0.95), 0.035)
        return
    _legs(f)
    _front(f)
    _clapboard(f, 'coop_red', -HALF, HALF, FLOOR, EAVE, BACK, [], 'back')
    _side_wall(f, 'coop_red', -HALF, BACK, FRONT, 'left')
    _side_wall(f, 'coop_red', HALF, BACK, FRONT, 'right')
    _inside(f)
    _roof(f)
    _ramp(f)
    _nest_boxes(f)
    _lamp_hook(f)
    board(f, 'oak_dark', (-HALF - 0.01, FLOOR - 0.01, BACK - 0.01), (HALF + 0.01, FLOOR + 0.02, FRONT + 0.01), grain=0)
    for x in (-HALF, HALF):
        for z in (BACK, FRONT):
            board(f, 'coop_grey', (x - 0.03, FLOOR, z - 0.03), (x + 0.03, EAVE, z + 0.03), grain=1)


@piece('yard_feed_trough', YARD_SIZES['yard_feed_trough'], 'a plank feed trough 1 m long on two crossed legs, grain heaped in its bottom', kind='trough', budget=700, tags=('poultry',))
def feed_trough(f: Frame) -> None:
    """A V-section trough of two planks and two end boards on crossed legs, with a heap of grain."""
    if f.detail >= 2:
        rough(f, 'oak_weathered', (1.0, 0.26, 0.3))
        return
    length, half = 1.0, 0.15
    for x in (-length / 2.0 + 0.04, length / 2.0 - 0.04):
        board(f, 'oak_dark', (x - 0.02, 0.0, -0.1), (x + 0.02, 0.18, -0.08), grain=1)
        board(f, 'oak_dark', (x - 0.02, 0.0, 0.08), (x + 0.02, 0.18, 0.1), grain=1)
    for side in (-1.0, 1.0):
        slope_slab(f, 'oak_weathered', -length / 2.0, length / 2.0, (0.26, side * half), (0.14, side * 0.05), 0.02)
    for x in (-length / 2.0, length / 2.0 - 0.02):
        obox(f, 'oak_weathered', np.array([x + 0.01, 0.2, 0.0]), EYE, (0.01, 0.07, 0.12), grain=1)
    if f.detail == 0:
        ellipsoid(f, 'straw', (0.0, 0.17, 0.0), (0.42, 0.04, 0.05), count=10, rows=4)
        for k in range(7):
            ellipsoid(f, 'hay', (-0.4 + 0.13 * k, 0.012, 0.18 * math.sin(k * 2.1)), (0.012, 0.006, 0.008), count=5, rows=3)


@piece('yard_water_dish', YARD_SIZES['yard_water_dish'], 'a glazed clay dish of water on the ground, 0.3 m across', kind='dish', budget=400, tags=('poultry',))
def water_dish(f: Frame) -> None:
    """A shallow dish with a rolled rim and a disc of still water."""
    n = 16 if f.detail == 0 else 8
    lathe(f, 'clay_pot', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.11, 0.0), (0.16, 0.035), (0.165, 0.085), (0.155, 0.1), (0.145, 0.085), (0.12, 0.05), (0.0, 0.05)], count=n)
    if f.detail >= 2:
        return
    disc(f, 'water_still', (0.0, 0.072, 0.0), 0.14, n)


@piece('yard_egg_basket', YARD_SIZES['yard_egg_basket'], 'a wicker basket of straw with five eggs and a bent-willow handle', kind='basket', budget=1200, tags=('poultry',))
def egg_basket(f: Frame) -> None:
    """A round wicker basket 0.3 m across with a rim, a handle, straw and eggs."""
    n = 14 if f.detail == 0 else 8
    lathe(f, 'wicker', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.14, 0.05), (0.155, 0.12), (0.16, 0.14), (0.145, 0.14), (0.13, 0.1), (0.0, 0.04)], count=n)
    if f.detail >= 2:
        return
    lathe(f, 'straw', (0.0, 0.1, 0.0), [(0.0, 0.0), (0.13, 0.0), (0.0, 0.03)], count=n)
    if f.detail == 0:
        for k, (x, z, m) in enumerate(((-0.04, 0.0, 'egg_shell'), (0.04, 0.03, 'egg_shell_brown'), (0.0, -0.05, 'egg_shell'), (0.07, -0.03, 'egg_shell'), (-0.07, 0.05, 'egg_shell_brown'))):
            ellipsoid(f, m, (x, 0.135 + 0.01 * (k % 2), z), (0.021, 0.027, 0.021), count=7, rows=5, axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    arc = [(0.16 * math.cos(t), 0.14 + 0.15 * math.sin(t), 0.0) for t in np.linspace(0.0, math.pi, 9)]
    tube(f, 'wicker', arc, 0.01, count=5, ends=True)


@piece('yard_fence_lath', YARD_SIZES['yard_fence_lath'], 'two metres of lath fence: a post at each end, two rails and upright split-chestnut laths of uneven height', kind='fence', budget=1000, tags=('poultry', 'fence'))
def fence_lath(f: Frame) -> None:
    """A fence section 2 m long and 1.1 m high; each end carries half a post, so that two sections side by side make one."""
    if f.detail >= 2:
        board(f, 'lath', (-1.0, 0.0, -0.04), (1.0, 1.0, 0.04), grain=1)
        return
    for sign in (-1.0, 1.0):
        x = sign * 0.965
        board(f, 'post_oak', (x - 0.035, 0.0, -0.06), (x + 0.035, 1.1, 0.06), shade=tone('post', sign), grain=1)
    count = 17 if f.detail == 0 else 8
    pitch = 1.82 / count
    for k in range(count):
        x = -0.91 + pitch * (k + 0.5)
        top = 0.9 + 0.1 * (0.5 + 0.5 * math.sin(k * 12.9898)) if f.detail == 0 else 0.95
        board(f, 'lath', (x - pitch * (0.32 if f.detail == 0 else 0.45), 0.04, 0.025), (x + pitch * (0.32 if f.detail == 0 else 0.45), top, 0.045), shade=tone('lath', k), grain=1)
    for y in (0.3, 0.72):
        board(f, 'post_oak', (-0.93, y, -0.03), (0.93, y + 0.06, 0.025), shade=0.95, grain=0)


@piece('yard_fence_gate', YARD_SIZES['yard_fence_gate'], 'a one-metre lath gate with a z-brace, a wooden latch and a leather hinge', kind='gate', budget=700, tags=('poultry', 'fence'))
def fence_gate(f: Frame) -> None:
    """A gate leaf 1 m wide and 1.2 m high in a frame of two stiles and three rails, braced across, with a latch."""
    if f.detail >= 2:
        board(f, 'lath', (-0.5, 0.0, -0.04), (0.5, 1.2, 0.04), grain=1)
        return
    for x in (-0.45, 0.45):
        board(f, 'post_oak', (x - 0.035, 0.0, -0.04), (x + 0.035, 1.1, 0.04), grain=1)
    for y in (0.15, 0.58, 1.02):
        board(f, 'post_oak', (-0.45, y, -0.045), (0.45, y + 0.07, -0.005), grain=0)
    count = 9 if f.detail == 0 else 4
    pitch = 0.84 / count
    for k in range(count):
        x = -0.42 + pitch * (k + 0.5)
        board(f, 'lath', (x - pitch * 0.4, 0.08, 0.0), (x + pitch * 0.4, 1.08, 0.02), shade=tone('gate', k), grain=1)
    a, b = np.array([-0.4, 0.2, 0.045]), np.array([0.4, 1.02, 0.045])
    along = (b - a) / np.linalg.norm(b - a)
    obox(f, 'post_oak', (a + b) / 2.0, np.stack([along, np.cross(np.array([0.0, 0.0, 1.0]), along), np.array([0.0, 0.0, 1.0])]), (float(np.linalg.norm(b - a)) / 2.0, 0.035, 0.015), grain=0)
    if f.detail == 0:
        board(f, 'oak_dark', (0.3, 0.62, 0.045), (0.55, 0.68, 0.075), grain=0)
        board(f, 'leather', (-0.47, 0.2, 0.04), (-0.3, 0.24, 0.05), grain=0)
        board(f, 'leather', (-0.47, 0.95, 0.04), (-0.3, 0.99, 0.05), grain=0)
