"""The working yard and the garth: a woodpile, a chopping block with an axe, a washing line, a rain barrel under a downpipe, a stone well, a stone bench and the fountain.

Every model stands on the ground with its front toward +z. The woodpile and the rain barrel are meant to stand with their backs to a wall (the
woodpile against the close wall, the barrel against the range), so their back faces are flat; the washing line runs along x between two posts.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.yard_sizes import YARD_SIZES
from openglcontext_towns.heroes.furnishings_base import disc, obox, revolve
from openglcontext_towns.heroes.furnishings_workshop_shapes import cloth_hang, ellipsoid, lathe, tube
from openglcontext_towns.heroes.yard_shapes import board, rod, slope_slab, tone
from openglcontext_towns.rng import Stream


def _log(f: Frame, x: float, y: float, radius: float, z0: float, z1: float, *, sides: int) -> None:
    """A round log of ``radius`` along z from ``z0`` to ``z1`` centred on ``(x, y)``: bark on its side and a cut end toward +z."""
    revolve(f, 'bark_apple', (x, y, z0), [(0.0, 0.0), (radius, 0.0), (radius, z1 - z0)], sides, axis=(0.0, 0.0, 1.0), materials=['log_end', 'bark_apple'])
    revolve(f, 'log_end', (x, y, z1), [(radius, 0.0), (0.0, 0.0)], sides, axis=(0.0, 0.0, 1.0))


@piece('yard_woodpile', YARD_SIZES['yard_woodpile'], 'firewood 2.4 m long and 1.2 m high stacked end-on between four posts under a pent roof of shakes, the cut ends toward +z',
       kind='woodpile', budget=7000, tags=('yard', 'prop'))
def woodpile(f: Frame) -> None:
    """Rows of split and round logs, laid with their ends to the front, between end posts under a lean-to roof; the back faces a wall."""
    width, depth, rows = 2.4, 0.7, 7
    if f.detail >= 2:
        board(f, 'oak_dark', (-width / 2.0, 0.0, -depth / 2.0), (width / 2.0, 1.25, depth / 2.0), grain=0)
        slope_slab(f, 'coop_shakes', -1.3, 1.3, (1.55, -0.52), (1.35, 0.5), 0.04)
        return
    sides = 8 if f.detail == 0 else 5
    stream = Stream('woodpile')
    pitch = 1.25 / rows
    for row in range(rows):
        radius = pitch * 0.5
        count = int((width - 0.1) / (radius * 2.0)) - (row % 2)
        for k in range(count):
            s = stream.child(row, k)
            x = -width / 2.0 + 0.1 + radius + (row % 2) * radius + k * (width - 0.2 - 2 * radius) / max(1, count - 1 + (row % 2) - (row % 2))
            r = radius * s.uniform(0.82, 0.97)
            _log(f, min(max(x, -width / 2.0 + radius), width / 2.0 - radius), 0.01 + radius + row * pitch * 0.94, r, -depth / 2.0 + s.uniform(0.0, 0.04), depth / 2.0 - s.uniform(0.0, 0.08), sides=sides)
    for sx in (-1.0, 1.0):
        for z in (-depth / 2.0, depth / 2.0 - 0.02):
            board(f, 'post_oak', (sx * (width / 2.0 + 0.05) - 0.05, 0.0, z - 0.04), (sx * (width / 2.0 + 0.05) + 0.05, 1.45 if z < 0 else 1.25, z + 0.04), shade=tone('pile', sx, z), grain=1)
    slope_slab(f, 'coop_shakes', -1.3, 1.3, (1.55, -0.52), (1.35, 0.5), 0.04)
    if f.detail == 0:
        for k in range(3):
            ellipsoid(f, 'bark_apple', (-0.9 + 0.9 * k, 0.02, 0.6), (0.1, 0.02, 0.05), count=6, rows=3)


@piece('yard_chopping_block', YARD_SIZES['yard_chopping_block'], 'a stump chopping block with a felling axe stuck in it, a heap of kindling and chips round it', kind='block', budget=2600, tags=('yard', 'prop'))
def chopping_block(f: Frame) -> None:
    """A stump 0.5 m high and 0.5 m across, scarred on top, an axe in it with its haft leaning, and split kindling."""
    sides = 14 if f.detail == 0 else 8
    top = 0.48
    sx = -0.28
    lathe(f, 'bark_apple', (sx, 0.0, 0.0), [(0.0, 0.0), (0.3, 0.0), (0.27, 0.06), (0.245, 0.2), (0.25, top - 0.03), (0.25, top)], count=sides)
    disc(f, 'log_end', (sx, top, 0.0), 0.25, sides)
    if f.detail >= 2:
        return
    stream = Stream('chopping-block')
    # the axe: a long haft rising at a lean from a head buried in the top
    base, tip = np.array([sx, top - 0.02, 0.05]), np.array([sx + 0.07, top + 0.62, 0.3])
    rod(f, 'oak_mid', base, tip, 0.018, count=6)
    head_at = base + (tip - base) * 0.05
    obox(f, 'iron', head_at + np.array([0.0, 0.06, 0.0]), np.stack([np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]), (0.07, 0.06, 0.011), grain=0)
    obox(f, 'steel_bright', head_at + np.array([0.0, 0.0, 0.0]), np.stack([np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]), (0.012, 0.05, 0.003), grain=0)
    count = 18 if f.detail == 0 else 7
    for k in range(count):
        s = stream.child('stick', k)
        angle = s.uniform(0.0, math.pi)
        pile = s.uniform(0.0, 1.0) ** 0.7
        cx, cz = 0.36 + math.cos(angle * 2.0) * pile * 0.28, 0.1 + math.sin(angle * 2.0) * pile * 0.3
        y = 0.03 + (1.0 - pile) * 0.1 + s.uniform(0.0, 0.03)
        half = s.uniform(0.11, 0.17)
        yaw = s.uniform(0.0, math.pi)
        a = np.array([cx - math.cos(yaw) * half, y, cz - math.sin(yaw) * half])
        b = np.array([cx + math.cos(yaw) * half, y + s.uniform(0.0, 0.03), cz + math.sin(yaw) * half])
        rod(f, 'oak_mid', a, b, s.uniform(0.014, 0.022), count=5)
    if f.detail == 0:
        for k in range(14):
            s = stream.child('chip', k)
            ellipsoid(f, 'log_end', (s.uniform(-0.8, 0.6), 0.005, s.uniform(-0.45, 0.6)), (0.035, 0.006, 0.02), count=5, rows=3, axes=np.eye(3))


def _garment(f: Frame, material: str, x: float, top: float, length: float, top_width: float, bottom_width: float, key: int) -> None:
    """A piece of laundry pegged out at ``x`` from the line at height ``top``: a cloth hanging in pleats, narrower at the head than at the hem."""
    def edges(y: float) -> tuple[float, float]:
        t = (top - y) / max(length, 1e-6)
        w = top_width + (bottom_width - top_width) * t
        return x - w / 2.0, x + w / 2.0

    cloth_hang(f, material, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), top, top - length, edges, folds=2.5 + 0.4 * key, amplitude=lambda t: 0.035 * (0.3 + 0.7 * t), depth=0.0,
               columns=18, rows=6, phase=key * 1.3)
    if f.detail == 0:
        for dx in (-0.4, 0.4):
            board(f, 'oak_mid', (x + dx * top_width - 0.012, top - 0.05, -0.02), (x + dx * top_width + 0.012, top + 0.07, 0.02), grain=1)


@piece('yard_washing_line', YARD_SIZES['yard_washing_line'], 'a washing line 6 m long between two forked posts with sheets, shifts, black scapulars and veils pegged out to dry', kind='washing', budget=5500,
       tags=('yard', 'prop'))
def washing_line(f: Frame) -> None:
    """Two posts 2.1 m high with forked heads, a sagging rope and eight pieces of laundry, the cloths hanging in folds."""
    span = 2.9
    for sx in (-1.0, 1.0):
        board(f, 'post_oak', (sx * span - 0.06, 0.0, -0.06), (sx * span + 0.06, 1.95, 0.06), shade=tone('line', sx), grain=1)
        if f.detail < 2:
            rod(f, 'post_oak', (sx * span, 1.9, 0.0), (sx * span - sx * 0.12, 2.1, 0.0), 0.025, count=5)
            rod(f, 'post_oak', (sx * span, 1.9, 0.0), (sx * span + sx * 0.12, 2.1, 0.0), 0.025, count=5)
    if f.detail >= 2:
        board(f, 'linen_white', (-2.4, 0.9, -0.02), (2.4, 1.9, 0.02), grain=0)
        return
    n = 20 if f.detail == 0 else 8
    line = [(-span + 2.0 * span * k / n, 1.9 - 0.12 * math.sin(math.pi * k / n), 0.0) for k in range(n + 1)]
    tube(f, 'rope_silk', line, 0.007, count=4, ends=True)
    top = 1.84
    pieces = (
        ('linen_white', -2.3, 1.15, 0.9, 1.05),
        ('linen_cream', -1.3, 1.1, 0.42, 0.78),
        ('habit_black', -0.45, 1.3, 0.4, 0.72),
        ('linen_white', 0.2, 0.9, 0.34, 0.38),
        ('linen_grey', 0.65, 0.55, 0.26, 0.26),
        ('linen_white', 1.3, 1.05, 0.42, 0.7),
        ('habit_black', 2.1, 1.25, 0.4, 0.78),
        ('linen_cream', 2.75, 0.7, 0.3, 0.3),
    )
    for key, (material, x, length, w0, w1) in enumerate(pieces):
        sag = 0.12 * math.sin(math.pi * (x + span) / (2.0 * span))
        _garment(f, material, x, top - sag, length, w0, w1, key)


@piece('yard_rain_barrel', YARD_SIZES['yard_rain_barrel'], 'an iron-hooped oak rain barrel full of water under a lead downpipe that comes down a wall to a hopper head 3 m up, a brass tap low on the front',
       kind='barrel', budget=3000, tags=('yard', 'water'))
def rain_barrel(f: Frame) -> None:
    """A barrel 0.75 m across and 0.8 m high in front of a square lead downpipe 3 m tall; its back, toward -z, stands against a wall."""
    n = 18 if f.detail == 0 else 10
    cz = 0.0
    if f.detail >= 2:
        board(f, 'oak_mid', (-0.37, 0.0, -0.37), (0.37, 0.8, 0.37), grain=1)
        board(f, 'lead', (-0.07, 0.8, -0.37), (0.07, 3.0, -0.3), grain=1)
        return
    profile = [(0.0, 0.0), (0.33, 0.0), (0.36, 0.08), (0.375, 0.4), (0.36, 0.72), (0.33, 0.8), (0.31, 0.78), (0.0, 0.78)]
    lathe(f, 'oak_mid', (0.0, 0.0, cz), profile, count=n)
    disc(f, 'water_still', (0.0, 0.7, cz), 0.33, n)
    for y, r in ((0.1, 0.355), (0.28, 0.372), (0.52, 0.372), (0.71, 0.352)):
        lathe(f, 'iron', (0.0, y - 0.015, cz), [(r + 0.006, 0.0), (r + 0.012, 0.0), (r + 0.012, 0.03), (r + 0.006, 0.03)], count=n)
    # the pipe: square lead from a hopper head near the eave down to a bend over the barrel's mouth
    pz = -0.34
    board(f, 'lead', (-0.04, 1.0, pz - 0.04), (0.04, 3.0, pz + 0.04), grain=1)
    board(f, 'lead', (-0.1, 2.85, pz - 0.05), (0.1, 3.0, pz + 0.07), grain=1)
    tube(f, 'lead', [(0.0, 1.05, pz), (0.0, 0.95, pz + 0.05), (0.0, 0.88, pz + 0.16), (0.0, 0.84, pz + 0.2)], 0.04, count=6, ends=False)
    for y in (1.3, 1.95, 2.6):
        board(f, 'iron', (-0.06, y, pz - 0.07), (0.06, y + 0.03, pz + 0.055), grain=0)
    if f.detail == 0:
        lathe(f, 'brass', (0.0, 0.16, 0.375), [(0.012, 0.0), (0.014, 0.09)], count=6, axis=(0.0, 0.0, 1.0))
        lathe(f, 'brass', (0.0, 0.2, 0.375 + 0.02), [(0.016, 0.0), (0.02, 0.04), (0.0, 0.05)], count=6, axis=(0.0, 0.0, 1.0))
        board(f, 'moss_green', (-0.12, 0.0, 0.36), (0.12, 0.02, 0.4), grain=0)


@piece('yard_well', YARD_SIZES['yard_well'], 'a stone well: a ring of dressed blocks, two oak posts with a windlass and crank, a rope and a hooped bucket, a small roof of shakes', kind='well',
       budget=6500, tags=('yard', 'water'))
def well(f: Frame) -> None:
    """A well head 1.4 m across and 0.9 m high under a gabled roof carried on two posts 2.4 m tall; its windlass runs along x."""
    n = 20 if f.detail == 0 else 10
    if f.detail >= 2:
        lathe(f, 'well_stone', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.72, 0.0), (0.72, 0.9), (0.0, 0.9)], count=8)
        board(f, 'oak_weathered', (-0.9, 0.0, -0.06), (-0.78, 2.4, 0.06), grain=1)
        board(f, 'oak_weathered', (0.78, 0.0, -0.06), (0.9, 2.4, 0.06), grain=1)
        slope_slab(f, 'coop_shakes', -0.95, 0.95, (2.7, 0.0), (2.3, 0.75), 0.04)
        slope_slab(f, 'coop_shakes', -0.95, 0.95, (2.7, 0.0), (2.3, -0.75), 0.04)
        return
    lathe(f, 'well_stone', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.78, 0.0), (0.76, 0.06), (0.72, 0.1), (0.72, 0.88), (0.76, 0.9), (0.76, 0.98), (0.44, 0.98), (0.44, 0.9), (0.46, 0.06)], count=n)
    disc(f, 'opening_dark', (0.0, 0.03, 0.0), 0.46, n)
    if f.detail == 0:
        stream = Stream('well')
        for k in range(14):
            a0 = math.tau * k / 14
            mid = a0 + math.pi / 14
            s = stream.child(k)
            half = 0.57 * math.sin(math.pi / 14)
            axes = np.array([[-math.sin(mid), 0.0, math.cos(mid)], [0.0, 1.0, 0.0], [math.cos(mid), 0.0, math.sin(mid)]])
            obox(f, 'coping_stone', np.array([math.cos(mid) * 0.6, 0.99, math.sin(mid) * 0.6]), axes, (half, 0.03, 0.16), bevel=0.012, grain=0)
            if k % 3 == 0:
                ellipsoid(f, 'moss_green', (math.cos(mid) * 0.74, 0.12 + 0.05 * s.uniform(), math.sin(mid) * 0.74), (0.14, 0.05, 0.14), count=6, rows=3, axes=np.eye(3))
    for sx in (-1.0, 1.0):
        board(f, 'oak_weathered', (sx * 0.84 - 0.07, 0.0, -0.07), (sx * 0.84 + 0.07, 2.4, 0.07), shade=tone('well', sx), grain=1)
        board(f, 'oak_dark', (sx * 0.84 - 0.1, 0.0, -0.1), (sx * 0.84 + 0.1, 0.1, 0.1), grain=1)
    rod(f, 'oak_mid', (-0.9, 1.9, 0.0), (1.0, 1.9, 0.0), 0.075, count=8)
    crank_end = 1.0
    rod(f, 'iron', (crank_end, 1.9, 0.0), (crank_end + 0.12, 1.9, 0.0), 0.012, count=5)
    rod(f, 'iron', (crank_end + 0.12, 1.9, 0.0), (crank_end + 0.12, 1.65, 0.0), 0.012, count=5)
    rod(f, 'oak_mid', (crank_end + 0.12, 1.65, 0.0), (crank_end + 0.3, 1.65, 0.0), 0.02, count=5)
    # the rope winds twice round the drum and hangs to the bucket in the well's mouth
    wind = [(-0.2 + 0.4 * t, 1.9 + 0.085 * math.cos(6.0 * math.tau * t), 0.085 * math.sin(6.0 * math.tau * t)) for t in np.linspace(0.0, 1.0, 20)]
    tube(f, 'rope_silk', wind, 0.008, count=4, ends=False)
    rod(f, 'rope_silk', (0.2, 1.9 - 0.085, 0.0), (0.2, 1.25, 0.0), 0.008, count=4)
    lathe(f, 'oak_mid', (0.2, 1.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.12, 0.25), (0.11, 0.25), (0.09, 0.02), (0.0, 0.02)], count=n)
    lathe(f, 'iron', (0.2, 1.0, 0.0), [(0.1, 0.03), (0.105, 0.03), (0.105, 0.06), (0.1, 0.06)], count=n)
    rod(f, 'iron', (0.2 - 0.12, 1.25, 0.0), (0.2 + 0.12, 1.25, 0.0), 0.008, count=4)
    slope_slab(f, 'coop_shakes', -1.0, 1.0, (2.7, 0.0), (2.3, 0.75), 0.04)
    slope_slab(f, 'coop_shakes', -1.0, 1.0, (2.7, 0.0), (2.3, -0.75), 0.04)
    board(f, 'oak_dark', (-1.0, 2.66, -0.05), (1.0, 2.74, 0.05), grain=0)


@piece('yard_bench_stone', YARD_SIZES['yard_bench_stone'], 'a stone bench of one worn slab on two block ends, lichen on its corners', kind='bench', budget=1500, tags=('garth', 'seat'))
def bench_stone(f: Frame) -> None:
    """A bench 1.6 m long and 0.45 m deep with its seat 0.45 m high; the seat is a single slab with softened edges."""
    for sx in (-1.0, 1.0):
        obox(f, 'bench_stone', np.array([sx * 0.62, 0.17, 0.0]), np.eye(3), (0.1, 0.17, 0.25), bevel=0.012 if f.detail == 0 else 0.0, grain=1)
    obox(f, 'bench_stone', np.array([0.0, 0.4, 0.0]), np.eye(3), (0.84, 0.05, 0.26), bevel=0.02 if f.detail == 0 else 0.0, grain=0)
    if f.detail >= 2:
        return
    for sx in (-1.0, 1.0):
        obox(f, 'bench_stone', np.array([sx * 0.62, 0.02, 0.0]), np.eye(3), (0.12, 0.02, 0.27), grain=1)
    if f.detail == 0:
        stream = Stream('bench')
        for k in range(6):
            s = stream.child(k)
            ellipsoid(f, 'moss_green', (s.uniform(-0.8, 0.8), 0.455, s.uniform(-0.2, 0.2)), (0.07, 0.008, 0.045), count=6, rows=3, axes=np.eye(3))


@piece('yard_fountain', YARD_SIZES['yard_fountain'], 'the cloister garth fountain: a round stone basin 1.9 m across on a stepped foot, a fluted column with a small upper bowl and a bronze crescent over a spout of water',
       kind='fountain', budget=6500, tags=('garth', 'water'))
def fountain(f: Frame) -> None:
    """A basin 0.5 m high with a rolled rim, a column to 0.95 m carrying a bowl, a bronze crescent finial and a jet falling into both."""
    n = 28 if f.detail == 0 else 14
    lathe(f, 'bench_stone', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.97, 0.0), (0.97, 0.06), (0.92, 0.1), (0.85, 0.3), (0.93, 0.44), (0.95, 0.5), (0.9, 0.52), (0.84, 0.5), (0.8, 0.44), (0.0, 0.44)], count=n)
    if f.detail >= 2:
        lathe(f, 'bench_stone', (0.0, 0.44, 0.0), [(0.0, 0.0), (0.12, 0.0), (0.1, 0.5), (0.0, 0.5)], count=8)
        return
    disc(f, 'water_still', (0.0, 0.43, 0.0), 0.8, n)
    lathe(f, 'bench_stone', (0.0, 0.4, 0.0), [(0.0, 0.0), (0.2, 0.0), (0.16, 0.06), (0.12, 0.1), (0.1, 0.35), (0.13, 0.4), (0.12, 0.45), (0.36, 0.6), (0.38, 0.68), (0.3, 0.64), (0.0, 0.58)], count=n)
    disc(f, 'water_still', (0.0, 0.99, 0.0), 0.3, n)
    lathe(f, 'bench_stone', (0.0, 0.98, 0.0), [(0.04, 0.0), (0.05, 0.2), (0.0, 0.22)], count=8)
    arc = [(0.17 * math.cos(t), 1.3 + 0.17 * math.sin(t), 0.0) for t in np.linspace(math.radians(40), math.radians(320), 15)]
    tube(f, 'brass', arc, [0.012, 0.022, 0.03, 0.034, 0.03, 0.022, 0.012, 0.01, 0.012, 0.022, 0.03, 0.034, 0.03, 0.022, 0.012], count=8)
    rod(f, 'brass', (0.0, 1.17, 0.0), (0.0, 1.3, 0.0), 0.013, count=6)
    if f.detail == 0:
        for angle in np.linspace(0.0, math.tau, 8, endpoint=False):
            reach = 0.27
            tube(f, 'glass_clear', [(0.0, 1.2, 0.0), (math.cos(angle) * reach * 0.5, 1.28, math.sin(angle) * reach * 0.5), (math.cos(angle) * reach, 1.04, math.sin(angle) * reach)], 0.005, count=3)
        for k in range(8):
            a = math.tau * k / 8
            lathe(f, 'bench_stone', (math.cos(a) * 0.9, 0.5, math.sin(a) * 0.9), [(0.0, 0.0), (0.045, 0.0), (0.045, 0.04), (0.0, 0.05)], count=6)
