"""A walker gets round the common room: past every table, cask and stair, by either side, to every door and alcove.

The floor is a grid of cells, each blocked where a walker's body there would meet the wall, a column, the bar, the stair or a
piece of furniture; what a walker can reach is what the open cells connect to the front door.
"""
import math
from collections import deque

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS
from openglcontext_towns.heroes.tavern.layout import layout
from openglcontext_towns.heroes.tavern.plan import TavernPlan

PLAN = TavernPlan()
CELL = 0.1
#: The radius of a walker's body.
BODY = 0.35
#: What hangs over a walker's head or lies flat on the wall or the floor.
OUT_OF_THE_WAY = ('lantern_hanging', 'chandelier_wheel', 'pot_rack', 'wall_torch', 'wall_pegs', 'iron_hooks', 'tapestry_', 'curtain_', 'rug_')

EXTENT = PLAN.r_in + 0.5
AXIS = np.arange(-EXTENT, EXTENT, CELL)
X, Z = np.meshgrid(AXIS, AXIS)
RADIUS = np.hypot(X, Z)
ANGLE = np.arctan2(X, Z)


def at(radius, angle):
    return (radius * math.sin(angle), radius * math.cos(angle))


def footprint(x, z, yaw, width, depth, grow):
    """The cells within ``grow`` of a ``width`` by ``depth`` rectangle centred on ``(x, z)`` and turned ``yaw`` about +y."""
    dx, dz = X - x, Z - z
    along = dx * math.cos(yaw) - dz * math.sin(yaw)
    across = dx * math.sin(yaw) + dz * math.cos(yaw)
    return np.hypot(np.maximum(np.abs(along) - width / 2.0, 0.0), np.maximum(np.abs(across) - depth / 2.0, 0.0)) < grow


def blocked_cells():
    """True where a walker's middle cannot stand."""
    blocked = PLAN.r_in - BODY < RADIUS
    for angle in PLAN.column_angles:
        x, z = at(PLAN.column_ring, angle)
        blocked |= np.hypot(X - x, Z - z) < 0.34 + BODY
    # the bar and everything inside it is the staff's
    half_x, half_z = PLAN.stadium
    blocked |= footprint(0.0, 0.0, 0.0, 2 * half_x - 5.0, 2 * half_z - 5.0, 2.5 + BODY)
    # the stair along the wall
    low, high = PLAN.stair
    pad = BODY / PLAN.column_ring
    blocked |= (PLAN.column_ring - 0.2 - BODY < RADIUS) & (low - pad * 0.5 < ANGLE) & (high + pad > ANGLE)
    for item in layout(PLAN):
        if item.room not in ('common', 'kitchen') or item.y > 0.3 or item.name.startswith(OUT_OF_THE_WAY):
            continue
        width, height, depth = FURNISHINGS[item.name].size
        if height > 0.25:
            blocked |= footprint(item.x, item.z, item.yaw, width, depth, BODY)
    return blocked


def cell_of(x, z):
    return (int(round((z + EXTENT) / CELL)), int(round((x + EXTENT) / CELL)))


def reached(blocked, start):
    """The cells connected to ``start`` through open cells."""
    seen = np.zeros(blocked.shape, dtype=bool)
    first = cell_of(*start)
    assert not blocked[first], 'the walk starts inside something'
    seen[first] = True
    queue = deque([first])
    while queue:
        row, column = queue.popleft()
        for r, c in ((row + 1, column), (row - 1, column), (row, column + 1), (row, column - 1)):
            if 0 <= r < blocked.shape[0] and 0 <= c < blocked.shape[1] and not blocked[r, c] and not seen[r, c]:
                seen[r, c] = True
                queue.append((r, c))
    return seen


FRONT_DOOR = at(PLAN.r_in - 0.7, 0.0)
YARD_DOOR = at(PLAN.r_in - 0.7, PLAN.stable_door)


def near(seen, x, z, within=0.3):
    return bool(np.any(seen & (np.hypot(X - x, Z - z) < within)))


@pytest.fixture(scope='module')
def floor():
    return blocked_cells()


@pytest.mark.parametrize('name, point', [
    ('the yard door', YARD_DOOR),
    ('the passage to the annex', at(PLAN.r_in - 0.5, PLAN.passage)),
    ('the foot of the stair', at(PLAN.r_in - 0.75, PLAN.stair[0] - math.radians(4.0))),
    ('the front of the bar', (0.0, PLAN.stadium[1] + 1.1)),
])
def test_a_walker_reaches_it_from_the_front_door(floor, name, point):
    assert near(reached(floor, FRONT_DOOR), *point), name


@pytest.mark.parametrize('alcove', PLAN.alcoves(), ids=lambda a: '%d' % round(math.degrees(a.angle)))
def test_a_walker_reaches_the_mouth_of_every_alcove(floor, alcove):
    assert near(reached(floor, FRONT_DOOR), *at(PLAN.r_in - 0.45, alcove.angle))


@pytest.mark.parametrize('side, half', [('by the east side', X > -0.6), ('by the west side', X < 0.6)])
def test_there_is_a_way_to_the_back_of_the_room(floor, side, half):
    assert near(reached(floor | ~half, FRONT_DOOR), *YARD_DOOR), side


def test_no_alcove_is_behind_the_stair():
    low, high = PLAN.stair
    for alcove in PLAN.alcoves():
        half = alcove.width / 2.0 / PLAN.r_in
        assert alcove.angle + half < low or alcove.angle - half > high
