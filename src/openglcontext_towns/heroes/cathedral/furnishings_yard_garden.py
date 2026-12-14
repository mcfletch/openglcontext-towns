"""The kitchen garden: raised beds of six crops, a cane teepee, a compost heap, a watering can, a wheelbarrow and a skep stand.

A bed is 1.2 m by 3.0 m, a frame of weathered boards 0.3 m high holding furrowed soil. The crops are cabbages (savoy heads in two rows), leeks,
runner beans climbing three cane teepees, herbs (sage, chives and mint in clumps), roots (carrot tops and turnips) and bare turned soil with a
fork stuck in it. Their leaves are cut-out cards, the heads and bulbs smooth solids. Every model stands on the ground with its length along z.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.yard_sizes import YARD_SIZES
from openglcontext_towns.heroes.furnishings_base import obox
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, rough, skin, tube
from openglcontext_towns.heroes.yard_shapes import board, card, cross_cards, rod, slope_slab, tone
from openglcontext_towns.rng import Stream

#: The bed's half-width and half-length inside its boards, and the height of the soil.
HALF_W, HALF_L, SOIL = 0.57, 1.47, 0.25
RIDGES = (-0.36, 0.0, 0.36)


def _frame(f: Frame, key: str) -> None:
    """The bed's frame: a board each side and end two planks high, a post at each corner, and the soil between."""
    thick = 0.035
    rows = 2 if f.detail == 0 else 1
    height = 0.3 / rows
    for k in range(rows):
        y0 = k * height
        for sign in (-1.0, 1.0):
            board(f, 'oak_weathered', (sign * (HALF_W + thick) - thick / 2.0 - 0.0, y0, -HALF_L - thick), (sign * (HALF_W + thick) + thick / 2.0, y0 + height - 0.005, HALF_L + thick),
                  shade=tone(key, 'side', sign, k), grain=2)
            board(f, 'oak_weathered', (-HALF_W - thick, y0, sign * (HALF_L + thick) - thick / 2.0), (HALF_W + thick, y0 + height - 0.005, sign * (HALF_L + thick) + thick / 2.0),
                  shade=tone(key, 'end', sign, k), grain=0)
    if f.detail >= 2:
        return
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            board(f, 'post_oak', (sx * (HALF_W + thick) - 0.035, 0.0, sz * (HALF_L + thick) - 0.035), (sx * (HALF_W + thick) + 0.035, 0.34, sz * (HALF_L + thick) + 0.035), shade=tone(key, 'post', sx, sz), grain=1)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            board(f, 'post_oak', (sx * (HALF_W + thick) - 0.03, 0.0, -0.03), (sx * (HALF_W + thick) + 0.03, 0.32, 0.03), shade=0.95, grain=1)


def _soil(f: Frame, key: str, ridges: tuple[float, ...] = RIDGES, *, height: float = 0.05, lumps: float = 0.012) -> None:
    """The soil of a bed as one smooth surface: a ridge along z at each ``ridges`` x and low furrows between, with small clods."""
    nx, nz = (15, 31) if f.detail == 0 else (7, 15)
    if f.detail >= 2:
        board(f, 'soil_furrow', (-HALF_W, 0.0, -HALF_L), (HALF_W, SOIL + 0.03, HALF_L), grain=2)
        return
    stream = Stream(key)
    xs = np.linspace(-HALF_W, HALF_W, nx)
    zs = np.linspace(-HALF_L, HALF_L, nz)
    grid = np.zeros((nx, nz, 3))
    for i, x in enumerate(xs):
        ridge = sum(math.exp(-((x - r) / 0.12) ** 2) for r in ridges)
        for j, z in enumerate(zs):
            clod = lumps * math.sin(z * 17.0 + i * 3.1) * math.sin(x * 23.0 + j * 1.7) + lumps * 0.8 * (stream.child(i, j).uniform() - 0.5)
            grid[i, j] = (x, SOIL + height * ridge + clod, z)
    skin(f, 'soil_furrow', grid, around=(0.0, -5.0, 0.0), away=False)


def _bed(key: str, crop: Callable[[Frame, Stream], None], *, ridges: tuple[float, ...] = RIDGES, height: float = 0.05) -> Callable[[Frame], None]:
    def build(f: Frame) -> None:
        _frame(f, key)
        _soil(f, key, ridges, height=height)
        crop(f, Stream(key, 'crop'))

    return build


def _savoy(seed: int) -> Callable[[np.ndarray], np.ndarray]:
    """The factor that ruffles a cabbage head: blisters of a few millimetres over its surface."""

    def bumps(d: np.ndarray) -> np.ndarray:
        return 1.0 + 0.09 * np.sin(d[:, 0] * 9.0 + seed) * np.sin(d[:, 2] * 8.0 + seed * 2.0) + 0.04 * d[:, 1]

    return bumps


def _cabbage(f: Frame, stream: Stream) -> None:
    """Twelve savoy cabbages in two rows, each a ruffled head in a skirt of flattened outer leaves; one is bolting."""
    if f.detail >= 2:
        board(f, 'cabbage_leaf', (-0.5, SOIL, -1.35), (0.5, SOIL + 0.24, 1.35), grain=2)
        return
    step = 1 if f.detail == 0 else 2
    for row, x in enumerate((-0.26, 0.26)):
        for k in range(0, 6, step):
            s = stream.child(row, k)
            z = -1.25 + 0.5 * k + s.uniform(-0.05, 0.05)
            xx = x + s.uniform(-0.04, 0.04)
            r = s.uniform(0.11, 0.14)
            material = 'cabbage_red' if (row + k) % 5 == 4 else 'cabbage_leaf'
            ellipsoid(f, material, (xx, SOIL + 0.07 + r * 0.7, z), (r, r * 0.88, r), count=10 if f.detail == 0 else 6, rows=7 if f.detail == 0 else 4, bumps=_savoy(k + 3 * row))
            for leaf in range(5 if f.detail == 0 else 3):
                a = leaf * math.tau / (5 if f.detail == 0 else 3) + s.child('a').uniform(0.0, 1.0)
                lift = s.child('l', leaf).uniform(0.15, 0.4)
                centre = (xx + math.cos(a) * r * 1.2, SOIL + 0.06 + r * 0.45, z + math.sin(a) * r * 1.2)
                axes = np.array([[math.cos(a), math.sin(lift), math.sin(a)], [-math.sin(lift) * math.cos(a), math.cos(lift), -math.sin(lift) * math.sin(a)], [-math.sin(a), 0.0, math.cos(a)]])
                ellipsoid(f, material, centre, (r * 0.95, r * 0.22, r * 0.8), axes=axes, count=8 if f.detail == 0 else 5, rows=4 if f.detail == 0 else 3)


def _leek(f: Frame, stream: Stream) -> None:
    """Thirty leeks in three rows, a card of blue-green blades over a white shaft earthed up in the ridge."""
    if f.detail >= 2:
        board(f, 'crop_green', (-0.5, SOIL, -1.35), (0.5, SOIL + 0.4, 1.35), grain=2)
        return
    count = 10 if f.detail == 0 else 5
    for row, x in enumerate(RIDGES):
        for k in range(count):
            s = stream.child(row, k)
            z = -1.3 + 2.6 * (k + 0.5) / count + s.uniform(-0.04, 0.04)
            height = s.uniform(0.38, 0.52)
            yaw = s.uniform(0.0, math.pi)
            for c in range(2 if f.detail == 0 else 1):
                card(f, 'card_leek', 'leek', (x + s.uniform(-0.03, 0.03), SOIL + 0.04 + height / 2.0, z), height * 0.95, height, yaw + c * math.pi / 2.0)


def _teepee(f: Frame, x: float, z: float, *, height: float = 1.8, radius: float = 0.42, poles: int = 6, base: float = SOIL, foliage: bool = True) -> None:
    """Cane poles leaning to a bound apex, a ring of twine, and bean vines in flower and pod climbing them."""
    top = np.array([x, base + height, z])
    count = poles if f.detail == 0 else 4 if f.detail == 1 else 3
    for k in range(count):
        a = math.tau * k / count + 0.3
        foot = np.array([x + math.cos(a) * radius, base - 0.03, z + math.sin(a) * radius])
        rod(f, 'cane', foot, top + (math.cos(a + 1.0) * 0.012, 0.0, math.sin(a + 1.0) * 0.012), 0.011, count=4)
    if f.detail >= 2:
        return
    ellipsoid(f, 'twine', (x, base + height - 0.12, z), (0.035, 0.04, 0.035), count=6, rows=4)
    if f.detail == 0:
        for level, r in ((0.45, 0.62), (0.9, 0.36)):
            ring = [(x + math.cos(t) * radius * r, base + height * level / 1.8, z + math.sin(t) * radius * r) for t in np.linspace(0.0, math.tau, 13)]
            tube(f, 'twine', ring, 0.004, count=3, ends=False)
    if foliage:
        cross_cards(f, 'card_bean', 'bean', (x, base + height * 0.46, z), radius * 2.1, height * 0.9, count=3 if f.detail == 0 else 2, yaw=x * 3.7)


def _beans(f: Frame, stream: Stream) -> None:
    """Three cane teepees along the bed with runner beans on them, and lettuce between."""
    for k, z in enumerate((-0.95, 0.0, 0.95)):
        _teepee(f, 0.0 + stream.child(k).uniform(-0.03, 0.03), z, radius=0.4)


def _herbs(f: Frame, stream: Stream) -> None:
    """Clumps of sage, chives and mint in a row either side of the bed, with a stone marking each."""
    kinds = ('sage', 'chive', 'mint', 'sage', 'mint', 'chive')
    if f.detail >= 2:
        board(f, 'crop_green', (-0.5, SOIL, -1.35), (0.5, SOIL + 0.4, 1.35), grain=2)
        return
    for k in range(len(kinds)):
        for side in (-1.0, 1.0):
            s = stream.child(k, side)
            name = kinds[(k + (1 if side > 0 else 0)) % len(kinds)]
            z = -1.25 + 0.5 * k + s.uniform(-0.05, 0.05)
            x = side * 0.27 + s.uniform(-0.04, 0.04)
            size = s.uniform(0.34, 0.46)
            for c in range(3 if f.detail == 0 else 2):
                card(f, 'card_' + name, name, (x, SOIL + 0.03 + size / 2.0, z), size, size, s.uniform(0.0, math.pi) + c * math.pi / 3.0)


def _roots(f: Frame, stream: Stream) -> None:
    """Two rows of carrots under their ferny tops and a row of turnips, half out of the ground, purple at the shoulder."""
    if f.detail >= 2:
        board(f, 'crop_green', (-0.5, SOIL, -1.35), (0.5, SOIL + 0.3, 1.35), grain=2)
        return
    count = 9 if f.detail == 0 else 5
    for row, x in enumerate(RIDGES):
        for k in range(count):
            s = stream.child(row, k)
            z = -1.3 + 2.6 * (k + 0.5) / count + s.uniform(-0.04, 0.04)
            if row == 1:
                r = s.uniform(0.045, 0.06)
                ellipsoid(f, 'turnip_white', (x, SOIL + 0.06 + r * 0.6, z), (r, r * 0.9, r), count=8 if f.detail == 0 else 5, rows=6 if f.detail == 0 else 3)
                ellipsoid(f, 'turnip_purple', (x, SOIL + 0.06 + r * 1.2, z), (r * 1.02, r * 0.45, r * 1.02), count=8 if f.detail == 0 else 5, rows=4 if f.detail == 0 else 3, cut=(0.4, 1.0))
                card(f, 'card_carrot', 'carrot', (x, SOIL + 0.1 + 0.14, z), 0.3, 0.3, s.uniform(0.0, math.pi))
            else:
                card(f, 'card_carrot', 'carrot', (x, SOIL + 0.03 + 0.17, z), 0.34, 0.34, s.uniform(0.0, math.pi))
                if f.detail == 0:
                    card(f, 'card_carrot', 'carrot', (x, SOIL + 0.03 + 0.17, z), 0.34, 0.34, s.uniform(0.0, math.pi) + 1.4)
                    ellipsoid(f, 'carrot_orange', (x, SOIL + 0.045, z), (0.016, 0.02, 0.016), count=5, rows=3)


def _soil_bed(f: Frame, stream: Stream) -> None:
    """Turned soil in clods with a garden fork driven in at one end, a handful of weeds and a heap of pulled stalks."""
    if f.detail >= 2:
        return
    for k in range(6 if f.detail == 0 else 3):
        s = stream.child('weed', k)
        cross_cards(f, 'card_chive', 'chive', (s.uniform(-0.4, 0.4), SOIL + 0.1, s.uniform(-1.3, 1.3)), 0.24, 0.22, count=2, yaw=s.uniform(0.0, math.pi))
    # a fork driven into the soil, leaning a little
    x, z, tilt = 0.25, -1.0, 0.18
    shaft_top = (x + 0.12 * math.sin(tilt) * 3.0, SOIL + 0.95, z)
    rod(f, 'oak_mid', (x, SOIL - 0.02, z), shaft_top, 0.016, count=6)
    board(f, 'oak_mid', (shaft_top[0] - 0.1, shaft_top[1], z - 0.015), (shaft_top[0] + 0.1, shaft_top[1] + 0.03, z + 0.015), grain=0)
    for dx in (-0.06, -0.02, 0.02, 0.06):
        rod(f, 'iron', (x + dx, SOIL - 0.18, z), (x + dx, SOIL + 0.12, z), 0.006, count=4)
    board(f, 'iron', (x - 0.075, SOIL + 0.1, z - 0.008), (x + 0.075, SOIL + 0.13, z + 0.008), grain=0)
    if f.detail == 0:
        ellipsoid(f, 'straw', (-0.2, SOIL + 0.05, 0.7), (0.25, 0.05, 0.14), count=9, rows=4)


def _register() -> None:
    for kind, crop, notes, ridges, budget in (
        ('cabbage', _cabbage, 'a raised bed of twelve savoy cabbages in two rows', RIDGES, 6000),
        ('leek', _leek, 'a raised bed of thirty leeks in three rows', RIDGES, 2500),
        ('beans', _beans, 'a raised bed with three cane teepees of runner beans in flower', RIDGES, 3500),
        ('herbs', _herbs, 'a raised bed of sage, chives and mint in clumps', (-0.27, 0.27), 3000),
        ('roots', _roots, 'a raised bed of carrots and a row of turnips', RIDGES, 3500),
        ('soil', _soil_bed, 'a raised bed of turned soil with a fork stuck in it and a few weeds', RIDGES, 2500),
    ):
        name = 'yard_bed_' + kind
        piece(name, YARD_SIZES[name], notes, kind='bed', budget=budget, tags=('garden', 'bed'))(_bed(name, crop, ridges=ridges))


_register()


@piece('yard_cane_teepee', YARD_SIZES['yard_cane_teepee'], 'six bamboo-coloured canes bound at the top in a ring of twine, with runner beans climbing them', kind='plant', budget=1800, tags=('garden',))
def cane_teepee(f: Frame) -> None:
    """A teepee 0.9 m across at its foot and 1.9 m tall, standing on the ground."""
    _teepee(f, 0.0, 0.0, height=1.9, radius=0.44, base=0.0)


@piece('yard_compost_heap', YARD_SIZES['yard_compost_heap'], 'a compost bin of three plank sides with a steaming heap of peelings, straw and cabbage stalks, a fork leaning on it',
       kind='compost', budget=3500, tags=('garden', 'prop'))
def compost_heap(f: Frame) -> None:
    """A bin 2.4 m by 1.6 m open toward +z, a heap of dark compost above its walls, straw and leaves on top and a fork leaning against it."""
    w, d = 1.1, 0.7
    for k in range(3 if f.detail < 2 else 1):
        board(f, 'oak_weathered', (-w, 0.05 + k * 0.28, -d), (w, 0.3 + k * 0.28, -d + 0.04), shade=tone('compost', 'back', k), grain=0)
    for sign in (-1.0, 1.0):
        for k in range(3 if f.detail < 2 else 1):
            board(f, 'oak_weathered', (sign * w - 0.02, 0.05 + k * 0.28, -d), (sign * w + 0.02, 0.3 + k * 0.28, d), shade=tone('compost', 'side', sign, k), grain=2)
    if f.detail >= 2:
        rough(f, 'compost_mud', (2.2, 1.0, 1.4), lift=0.0)
        return
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            board(f, 'post_oak', (sx * w - 0.05, 0.0, sz * d - 0.05), (sx * w + 0.05, 1.0, sz * d + 0.05), shade=tone('compost', 'post', sx, sz), grain=1)
    nx, nz = (13, 9) if f.detail == 0 else (7, 5)
    stream = Stream('compost-heap')
    grid = np.zeros((nx, nz, 3))
    for i in range(nx):
        for j in range(nz):
            u, v = i / (nx - 1) * 2.0 - 1.0, j / (nz - 1) * 2.0 - 1.0
            hill = max(0.0, 1.0 - (u * u * 0.9 + v * v * 1.1)) ** 0.7
            grid[i, j] = (u * (w - 0.05), 0.2 + 0.85 * hill + 0.04 * stream.child(i, j).uniform(), v * (d + 0.05 if v > 0 else d - 0.05))
    skin(f, 'compost_mud', grid, around=(0.0, -3.0, 0.0), away=False)
    if f.detail == 0:
        for k in range(26):
            s = stream.child('scrap', k)
            x, z = s.uniform(-0.8, 0.8), s.uniform(-0.45, 0.5)
            y = 0.2 + 0.85 * max(0.0, 1.0 - ((x / (w - 0.05)) ** 2 * 0.9 + (z / d) ** 2 * 1.1)) ** 0.7 + 0.02
            material = ('straw', 'egg_shell', 'moss_green', 'turnip_purple', 'cabbage_pale')[k % 5]
            ellipsoid(f, material, (x, y, z), (0.07, 0.02, 0.05), count=6, rows=3, axes=np.eye(3))
        for k in range(5):
            s = stream.child('weed', k)
            x, z = s.uniform(-0.7, 0.7), s.uniform(-0.4, 0.45)
            y = 0.2 + 0.85 * max(0.0, 1.0 - ((x / (w - 0.05)) ** 2 * 0.9 + (z / d) ** 2 * 1.1)) ** 0.7
            cross_cards(f, 'card_chive', 'chive', (x, y + 0.12, z), 0.3, 0.26, count=2, yaw=k)
        rod(f, 'oak_mid', (0.9, 0.0, 0.85), (0.72, 1.35, 0.72 - 0.05), 0.016, count=5)
        for dx in (-0.05, 0.0, 0.05):
            rod(f, 'iron', (0.9 + dx * 0.9, 0.0, 0.86), (0.9 + dx * 0.9, 0.2, 0.86), 0.006, count=4)


@piece('yard_watering_can', YARD_SIZES['yard_watering_can'], 'a galvanised watering can with a long spout and a rose, a handle arched over the top', kind='tool', budget=1200, tags=('garden',))
def watering_can(f: Frame) -> None:
    """A can 0.22 m across and 0.32 m tall, the spout reaching 0.3 m toward +z."""
    n = 14 if f.detail == 0 else 8
    lathe(f, 'pewter', (0.0, 0.0, -0.06), [(0.0, 0.0), (0.095, 0.0), (0.1, 0.01), (0.1, 0.22), (0.085, 0.235), (0.0, 0.235)], count=n)
    if f.detail >= 2:
        rough(f, 'pewter', (0.22, 0.32, 0.55), centre=(0.0, 0.0))
        return
    lathe(f, 'iron', (0.0, 0.22, -0.06), [(0.1, 0.0), (0.105, 0.01), (0.105, 0.02), (0.1, 0.02)], count=n)
    tube(f, 'pewter', [(0.0, 0.03, 0.03), (0.0, 0.14, 0.13), (0.0, 0.26, 0.26), (0.0, 0.3, 0.3)], [0.026, 0.02, 0.014, 0.012], count=8 if f.detail == 0 else 5, ends=False)
    lathe(f, 'pewter', (0.0, 0.3, 0.3), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.03), (0.0, 0.035)], count=n, axis=(0.0, 0.5, 0.85))
    arc = [(0.0, 0.14 + 0.18 * math.sin(t), -0.06 - 0.12 * math.cos(t)) for t in np.linspace(-0.2, math.pi + 0.1, 11)]
    tube(f, 'iron', arc, 0.009, count=5 if f.detail == 0 else 4, ends=True)
    if f.detail == 0:
        tube(f, 'water_still', [(0.0, 0.2, 0.31), (0.0, 0.18, 0.34), (0.0, 0.1, 0.36)], 0.003, count=3)


@piece('yard_wheelbarrow', YARD_SIZES['yard_wheelbarrow'], 'a wooden wheelbarrow with an iron-rimmed wheel, worn handles and soil and weeds in its tub', kind='tool', budget=3000, tags=('garden',))
def wheelbarrow(f: Frame) -> None:
    """A barrow 1.3 m long with its wheel toward +z, its two handles behind and a tub 0.6 m wide of soil."""
    if f.detail >= 2:
        board(f, 'oak_weathered', (-0.3, 0.25, -0.2), (0.3, 0.55, 0.55), grain=2)
        board(f, 'oak_weathered', (-0.3, 0.2, -0.65), (0.3, 0.26, 0.0), grain=2)
        return
    wheel_z, wheel_y = 0.5, 0.2
    # the tub: a sloped floor, sides and a front board
    slope_slab(f, 'oak_weathered', -0.27, 0.27, (0.32, -0.15), (0.3, 0.55), 0.025)
    for sign in (-1.0, 1.0):
        a, b = np.array([sign * 0.3, 0.3, -0.18]), np.array([sign * 0.3, 0.3, 0.62])
        axes = np.stack([np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])])
        obox(f, 'oak_weathered', (a + b) / 2.0 + np.array([0.0, 0.1, 0.0]), axes, (0.4, 0.1, 0.012), grain=0)
    board(f, 'oak_weathered', (-0.3, 0.2, 0.62), (0.3, 0.55, 0.64), grain=0)
    board(f, 'oak_dark', (-0.3, 0.2, -0.2), (0.3, 0.45, -0.18), grain=0)
    # two long handles that run forward under the tub to the axle, and the legs
    for sign in (-1.0, 1.0):
        rod(f, 'oak_mid', (sign * 0.27, 0.42, -0.62), (sign * 0.12, wheel_y, wheel_z + 0.02), 0.022, count=6)
        board(f, 'oak_mid', (sign * 0.27 - 0.02, 0.0, -0.36), (sign * 0.27 + 0.02, 0.34, -0.32), grain=1)
        board(f, 'iron', (sign * 0.12 - 0.01, wheel_y - 0.02, wheel_z - 0.01), (sign * 0.12 + 0.01, wheel_y + 0.02, wheel_z + 0.04), grain=2)
    n = 16 if f.detail == 0 else 9
    lathe(f, 'iron', (-0.045, wheel_y, wheel_z), [(0.0, 0.0), (0.2, 0.0), (0.205, 0.02), (0.2, 0.04), (0.0, 0.04)], count=n, axis=(1.0, 0.0, 0.0))
    lathe(f, 'oak_dark', (-0.035, wheel_y, wheel_z), [(0.0, 0.0), (0.185, 0.0), (0.185, 0.02), (0.0, 0.02)], count=n, axis=(1.0, 0.0, 0.0))
    if f.detail == 0:
        ellipsoid(f, 'soil_furrow', (0.0, 0.36, 0.2), (0.24, 0.08, 0.36), count=10, rows=5)
        for k in range(4):
            card(f, 'card_chive', 'chive', (-0.1 + 0.07 * k, 0.45, 0.1 + 0.12 * k), 0.2, 0.2, k * 0.9)


@piece('yard_skep_stand', YARD_SIZES['yard_skep_stand'], 'a plank stand holding three straw bee skeps under pent hackles of thatch', kind='hives', budget=2200, tags=('garden', 'bees'))
def skep_stand(f: Frame) -> None:
    """A stand 0.9 m wide and 0.5 m high with three skeps, each with a thatch hackle and an entrance cut low in front."""
    for x in (-0.38, 0.38):
        board(f, 'oak_weathered', (x - 0.04, 0.0, -0.22), (x + 0.04, 0.48, -0.14), grain=1)
        board(f, 'oak_weathered', (x - 0.04, 0.0, 0.14), (x + 0.04, 0.48, 0.22), grain=1)
    board(f, 'oak_weathered', (-0.45, 0.46, -0.27), (0.45, 0.5, 0.27), shade=tone('skep', 'top'), grain=0)
    n = 14 if f.detail == 0 else 8
    for x in (-0.29, 0.0, 0.29):
        if f.detail >= 2:
            ellipsoid(f, 'skep_straw', (x, 0.67, 0.0), (0.15, 0.2, 0.15), count=6, rows=4)
            continue
        lathe(f, 'skep_straw', (x, 0.5, 0.0), [(0.0, 0.0), (0.15, 0.0), (0.162, 0.05), (0.155, 0.16), (0.12, 0.26), (0.06, 0.33), (0.0, 0.36)], count=n)
        lathe(f, 'thatch_gold', (x, 0.5 + 0.2, 0.0), [(0.0, 0.2), (0.07, 0.15), (0.17, 0.0), (0.19, -0.04), (0.17, -0.03), (0.0, 0.13)], count=n)
        if f.detail == 0:
            ellipsoid(f, 'opening_dark', (x, 0.53, 0.152), (0.04, 0.012, 0.01), count=6, rows=3)
            board(f, 'oak_weathered', (x - 0.05, 0.5, 0.15), (x + 0.05, 0.505, 0.21), grain=2)
