"""The workshop's bed corner: an unmade bed and what lies about it, a washstand with a basin of reddened water, a dresser with its drawers hanging open, mirrors, a rug, and one tidy tray of instruments."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, massing, nail, revolve, sheet, turned_leg
from openglcontext_towns.heroes.furnishings_workshop_curios import witch_candle
from openglcontext_towns.heroes.furnishings_workshop_shapes import (
    cloth_hang,
    cloth_over,
    ellipsoid,
    lathe,
    rough,
    tube,
    workshop,
)

WOOD = 'ws_oak_stained'


def _cloth(f: Frame, material: str, x0: float, x1: float, z0: float, z1: float, base: float, rng: np.random.Generator, *, rumple: float = 0.05,
           sag: Callable[[float, float], float] | None = None, columns: int = 14, rows: int = 22) -> None:
    """A piece of cloth thrown over a surface: a grid from ``(x0, z0)`` to ``(x1, z1)`` at height ``base`` plus a smooth random rumple of up to ``rumple`` metres."""
    if f.detail >= 1:
        columns, rows = max(3, columns // 3), max(4, rows // 3)
    phases = rng.uniform(0, 2 * math.pi, (4,))
    grid = np.zeros((columns + 1, rows + 1, 3))
    for i in range(columns + 1):
        for j in range(rows + 1):
            u, v = i / columns, j / rows
            h = (math.sin(5.0 * u + phases[0]) * math.sin(3.0 * v + phases[1]) + 0.6 * math.sin(11.0 * u + 7.0 * v + phases[2]) + 0.4 * math.sin(4.0 * u - 13.0 * v + phases[3]))
            y = base + rumple * (0.5 + 0.5 * h / 2.0) + (sag(u, v) if sag else 0.0)
            grid[i, j] = (x0 + (x1 - x0) * u, y, z0 + (z1 - z0) * v)
    cloth_over(f, material, grid)


@workshop('ws_bed', (1.06, 0.8, 2.18), 'an unmade bed: a plank frame, a lumpy straw tick, a grey blanket and a red one kicked half off, grimy sheets and a flattened pillow', kind='bed',
          budget=3200, tags=('bed',))
def bed(f: Frame) -> None:
    w, d, base = 1.0, 2.05, 0.34
    hw, hd = w / 2, d / 2
    if f.detail >= 2:
        massing(f, (WOOD, (-hw, 0.0, -hd), (hw, 0.46, hd)), (WOOD, (-hw, 0.46, -hd), (hw, 0.8, -hd + 0.06)), ('ws_wool_grey', (-hw + 0.04, 0.46, -hd + 0.4), (hw - 0.04, 0.55, hd - 0.1)))
        return
    rng = np.random.default_rng(404)
    for sx in (-1, 1):
        for sz in (-1, 1):
            turned_leg(f, WOOD, sx * (hw - 0.04), sz * (hd - 0.04), 0.0, base + 0.04, 0.035, count=8 if f.detail == 0 else 5)
    for sx in (-1, 1):
        box(f, WOOD, (sx * hw - 0.03, base - 0.1, -hd), (sx * hw + 0.03, base + 0.04, hd), bevel=0.006, grain=2)
    box(f, WOOD, (-hw, base - 0.1, -hd), (hw, base + 0.04, -hd + 0.06), bevel=0.006, grain=0)
    box(f, WOOD, (-hw, base - 0.1, hd - 0.06), (hw, base + 0.01, hd), bevel=0.006, grain=0)
    box(f, WOOD, (-hw - 0.01, base - 0.12, -hd - 0.02), (hw + 0.01, 0.8, -hd + 0.04), bevel=0.01, grain=1)
    box(f, WOOD, (-hw - 0.01, base + 0.02, hd - 0.04), (hw + 0.01, base + 0.34, hd + 0.02), bevel=0.01, grain=1)
    # the tick, the sheet, the blanket, and the red one hanging off the side
    _cloth(f, 'sack', -hw + 0.05, hw - 0.05, -hd + 0.07, hd - 0.07, base + 0.12, rng, rumple=0.04)
    _cloth(f, 'ws_linen_old', -hw + 0.07, hw - 0.1, -hd + 0.2, hd - 0.2, base + 0.19, rng, rumple=0.06)
    _cloth(f, 'ws_wool_grey', -hw + 0.08, hw - 0.06, -hd + 0.6, hd - 0.12, base + 0.22, rng, rumple=0.085, sag=lambda u, v: -0.06 * u ** 3)
    # the red blanket thrown over the foot rail and hanging down its outside
    path = ((hd - 0.62, base + 0.23), (hd - 0.3, base + 0.26), (hd - 0.02, base + 0.37), (hd + 0.05, base + 0.3), (hd + 0.08, base + 0.16), (hd + 0.1, 0.1))
    columns, rows = (12, len(path) - 1) if f.detail == 0 else (4, len(path) - 1)
    grid = np.zeros((columns + 1, rows + 1, 3))
    for i in range(columns + 1):
        u = i / columns
        for j, (z, y) in enumerate(path):
            drop = 0.1 * math.sin(u * 7.0 + 1.0) * (j >= 4) + 0.14 * (u < 0.35) * (j >= 4)
            grid[i, j] = (-hw + 0.1 + (w - 0.3) * u + 0.02 * math.sin(j * 2.0 + u * 5.0), max(0.06, y - drop), z + 0.015 * math.sin(u * 9.0 + j))
    cloth_over(f, 'ws_wool_red', grid)
    # the pillow, flat, with the dent of a head
    ellipsoid(f, 'ws_linen_old', (0.0, base + 0.26, -hd + 0.22), (0.27, 0.06, 0.16), count=12 if f.detail == 0 else 6, rows=6 if f.detail == 0 else 4,
              bumps=lambda n: 1.0 - 0.18 * np.exp(-((n[:, 0] * 2.0) ** 2 + (n[:, 2] * 3.0) ** 2) * 2.0) * (n[:, 1] > 0))


@workshop('ws_pillow', (0.54, 0.1, 0.32), 'a grimy pillow dropped on the floor', kind='bedding', budget=400, tags=('bedding',))
def pillow(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_linen_old', (0.46, 0.1, 0.32))
        return
    ellipsoid(f, 'ws_linen_old', (0.0, 0.05, 0.0), (0.24, 0.05, 0.16), count=14 if f.detail == 0 else 7, rows=7 if f.detail == 0 else 4,
              bumps=lambda n: 1.0 + 0.12 * np.sin(n[:, 0] * 6.0) * np.cos(n[:, 2] * 5.0))
    if f.detail == 0:
        for sx in (-1, 1):
            tube(f, 'ws_linen_old', [(sx * 0.2, 0.05, 0.07), (sx * 0.23, 0.07, 0.1), (sx * 0.27, 0.05, 0.12)], 0.006, count=4)


@workshop('ws_boot', (0.39, 0.13, 0.22), 'a worn leather boot lying on its side, the shaft slumped sideways from the foot, the sole cracked and the lace trailing', kind='clothes', budget=900,
          tags=('clothes',))
def boot(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'leather', (0.3, 0.11, 0.12))
        return
    n, rows = (10, 6) if f.detail == 0 else (6, 4)
    ellipsoid(f, 'leather', (0.04, 0.058, 0.0), (0.12, 0.056, 0.05), count=n, rows=rows)
    tube(f, 'leather', [(-0.07, 0.056, 0.0), (-0.13, 0.054, 0.05), (-0.18, 0.05, 0.12)], [0.05, 0.05, 0.056], count=8 if f.detail == 0 else 5, ends=False)
    box(f, 'leather_black', (-0.1, 0.0, -0.01), (0.15, 0.115, 0.0), grain=0)
    if f.detail == 0:
        lathe(f, 'leather', (-0.18, 0.05, 0.12), [(0.0, 0.0), (0.05, 0.0), (0.062, 0.035), (0.05, 0.04)], count=n, axis=(0.0, 0.2, 1.0))
        box(f, 'leather_black', (-0.12, 0.0, -0.05), (-0.05, 0.04, 0.05), bevel=0.004)
        for k in range(4):
            tube(f, 'rope_silk', [(0.06 - k * 0.03, 0.108, -0.02), (0.06 - k * 0.03, 0.114, 0.0), (0.06 - k * 0.03, 0.108, 0.02)], 0.002, count=3)
        tube(f, 'rope_silk', [(-0.02, 0.1, 0.02), (0.02, 0.05, 0.1), (0.1, 0.0, 0.14)], 0.0025, count=3)


@workshop('ws_chamber_pot', (0.39, 0.16, 0.29), 'a glazed chamber pot with a chipped rim and a handle, its lid set askew', kind='vessel', budget=500, tags=('vessel',))
def chamber_pot(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_porcelain', (0.22, 0.17, 0.22), centre=(-0.02, 0.0))
        return
    n = 14 if f.detail == 0 else 8
    lathe(f, 'ws_porcelain', (-0.02, 0.0, 0.0), [(0.0, 0.0), (0.07, 0.0), (0.1, 0.03), (0.11, 0.09), (0.1, 0.14), (0.11, 0.155)], count=n)
    lathe(f, 'ws_porcelain', (-0.02, 0.0, 0.0), [(0.11, 0.155), (0.098, 0.15), (0.095, 0.1), (0.0, 0.1)], count=n, inside=True)
    if f.detail == 0:
        tube(f, 'ws_porcelain', [(0.085, 0.14, 0.0), (0.15, 0.13, 0.0), (0.16, 0.08, 0.0), (0.1, 0.04, 0.0)], 0.012, count=6)
        lathe(f, 'ws_porcelain', (-0.12, 0.0, -0.09), [(0.0, 0.0), (0.095, 0.0), (0.09, 0.02), (0.03, 0.035), (0.012, 0.05), (0.0, 0.05)], count=n)


@workshop('ws_washstand', (0.65, 1.02, 0.46), 'a washstand: a turned frame holding a porcelain basin of water gone pink, an ewer on the shelf below, a grey towel over the rail and a splashback of scored boards',
          kind='bed-corner', budget=2400, tags=('washstand', 'hint'))
def washstand(f: Frame) -> None:
    w, d, h = 0.6, 0.46, 0.8
    hw, hd = w / 2, d / 2
    if f.detail >= 2:
        massing(f, (WOOD, (-hw, 0.0, -hd), (hw, h, hd)), (WOOD, (-hw, h, -hd), (hw, 1.0, -hd + 0.04)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            turned_leg(f, WOOD, sx * (hw - 0.03), sz * (hd - 0.03), 0.0, h, 0.026, count=8 if f.detail == 0 else 5)
    box(f, WOOD, (-hw, h - 0.03, -hd), (hw, h, hd), bevel=0.006, grain=0)
    box(f, WOOD, (-hw, 0.2, -hd + 0.02), (hw, 0.225, hd - 0.02), grain=0)
    box(f, WOOD, (-hw, h, -hd), (hw, 1.0, -hd + 0.035), bevel=0.006, grain=1)
    box(f, WOOD, (-hw - 0.01, 0.98, -hd - 0.005), (hw + 0.01, 1.02, -hd + 0.045), bevel=0.006, grain=0)
    for sx in (-1, 1):
        box(f, WOOD, (sx * hw - 0.012, 0.5, -hd), (sx * hw + 0.012, 0.6, hd - 0.02), grain=2)
    # the basin, its water pink and a darker thread curling in it
    n = 16 if f.detail == 0 else 8
    lathe(f, 'ws_porcelain', (0.0, h, 0.02), [(0.0, 0.0), (0.09, 0.0), (0.16, 0.05), (0.2, 0.1), (0.205, 0.115)], count=n)
    lathe(f, 'ws_porcelain', (0.0, h, 0.02), [(0.205, 0.115), (0.19, 0.11), (0.15, 0.06), (0.0, 0.03)], count=n, inside=True)
    revolve(f, 'ws_water_red', (0.0, h + 0.082, 0.02), [(0.0, 0.0), (0.17, 0.0)], n)
    if f.detail == 0:
        tube(f, 'ws_blood', [(-0.08, h + 0.083, 0.0), (-0.02, h + 0.083, 0.05), (0.04, h + 0.083, 0.0), (0.09, h + 0.083, 0.06)], 0.006, squash=0.2, count=4)
        # the ewer on the lower shelf and the soap
        lathe(f, 'ws_porcelain', (0.14, 0.225, 0.02), [(0.0, 0.0), (0.05, 0.0), (0.07, 0.07), (0.05, 0.16), (0.04, 0.2), (0.06, 0.225), (0.0, 0.2)], count=12)
        tube(f, 'ws_porcelain', [(0.19, 0.38, 0.02), (0.24, 0.33, 0.02), (0.2, 0.27, 0.02)], 0.01, count=5)
        box(f, 'ws_grease', (-0.2, h, -0.15), (-0.14, h + 0.03, -0.1), bevel=0.006)
        # the towel hung over the left rail, a grey cloth gone stiff
        cloth_hang(f, 'ws_linen_old', (-hw - 0.025, 0.0, -0.03), (0.0, 0.0, 1.0), 0.6, 0.18, lambda y: (-0.17, 0.17), folds=2.0, amplitude=lambda t: 0.012, depth=0.0, columns=8, rows=4,
              outward=(-1.0, 0.0, 0.0))


@workshop('ws_mirror_wall', (0.5, 0.7, 0.06), 'a wall mirror in a carved oak frame, its silvering clouded brown with grime and wiped clear in one sweep', kind='mirror', budget=350, tags=('mirror',))
def mirror_wall(f: Frame) -> None:
    w, h = 0.5, 0.7
    hw = w / 2
    if f.detail >= 2:
        rough(f, WOOD, (w, h, 0.05))
        return
    box(f, WOOD, (-hw, 0.0, 0.0), (hw, 0.06, 0.06), bevel=0.01, grain=0)
    box(f, WOOD, (-hw, h - 0.06, 0.0), (hw, h, 0.06), bevel=0.01, grain=0)
    for sx in (-1, 1):
        box(f, WOOD, (min(sx * hw, sx * (hw - 0.06)), 0.06, 0.0), (max(sx * hw, sx * (hw - 0.06)), h - 0.06, 0.06), bevel=0.01, grain=1)
    f.quad('ws_mirror_grime', (-hw + 0.06, 0.06, 0.03), (hw - 0.06, 0.06, 0.03), (hw - 0.06, h - 0.06, 0.03), (-hw + 0.06, h - 0.06, 0.03), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    if f.detail == 0:
        box(f, 'ws_gilt', (-hw + 0.052, 0.052, 0.04), (hw - 0.052, 0.06, 0.046))
        box(f, 'ws_gilt', (-hw + 0.052, h - 0.06, 0.04), (hw - 0.052, h - 0.052, 0.046))


@workshop('ws_mirror_tall', (0.88, 1.9, 0.44), 'a door-sized standing mirror on swivel posts, turned to face the wall so only its plain boarded back shows, a black cloth thrown over one corner of the frame',
          kind='mirror', budget=900, tags=('mirror', 'hint'))
def mirror_tall(f: Frame) -> None:
    w, h = 0.8, 1.9
    hw = w / 2
    if f.detail >= 2:
        massing(f, (WOOD, (-hw, 0.0, -0.1), (hw, h, 0.1)))
        return
    for sx in (-1, 1):
        box(f, WOOD, (sx * hw - 0.04, 0.0, -0.22), (sx * hw + 0.04, 1.55, -0.18), bevel=0.008, grain=1)
        box(f, WOOD, (sx * hw - 0.04, 0.0, -0.22), (sx * hw + 0.04, 0.06, 0.22), bevel=0.008, grain=2)
    # the frame and its boarded back, which faces the room
    box(f, WOOD, (-hw + 0.02, 0.2, -0.04), (hw - 0.02, 1.9, 0.0), bevel=0.01, grain=1)
    for k in range(5):
        x0 = -hw + 0.04 + k * (w - 0.08) / 5
        box(f, 'oak_weathered', (x0, 0.22, 0.0), (x0 + (w - 0.08) / 5 - 0.006, 1.88, 0.02), bevel=0.003, grain=1)
    box(f, WOOD, (-hw + 0.02, 0.2, 0.02), (hw - 0.02, 0.26, 0.04), bevel=0.006, grain=0)
    box(f, WOOD, (-hw + 0.02, 1.84, 0.02), (hw - 0.02, 1.9, 0.04), bevel=0.006, grain=0)
    f.quad('ws_mirror_grime', (hw - 0.04, 0.26, -0.041), (-hw + 0.04, 0.26, -0.041), (-hw + 0.04, 1.84, -0.041), (hw - 0.04, 1.84, -0.041), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    for sx in (-1, 1):
        nail(f, (sx * (hw - 0.01), 1.55, -0.2), size=0.03)
    cloth_hang(f, 'ws_cloth_black', (0.18, 0.0, 0.0), (1.0, 0.0, 0.0), 1.9, 1.4, lambda y: (-0.2 + 0.4 * (1.9 - y), 0.2), folds=3.0, amplitude=lambda t: 0.012, depth=0.045, columns=10, rows=5)


@workshop('ws_dresser', (0.88, 1.15, 0.78), 'a small chest of three drawers, the upper two pulled out with shirts and a cloak hanging from them, a stub of black candle and a tray of instruments on top',
          kind='dresser', budget=2800, tags=('dresser',))
def dresser(f: Frame) -> None:
    w, d, h = 0.85, 0.5, 1.0
    hw, hd = w / 2, d / 2
    if f.detail >= 2:
        massing(f, (WOOD, (-hw, 0.0, -hd), (hw, h, hd)), ('wool_grey', (-0.3, 0.3, hd), (0.3, 0.9, hd + 0.12)))
        return
    box(f, WOOD, (-hw, 0.1, -hd), (hw, h, hd - 0.1), bevel=0.008, grain=1)
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, WOOD, (sx * (hw - 0.05) - 0.03, 0.0, sz * (hd - 0.05) - 0.03), (sx * (hw - 0.05) + 0.03, 0.12, sz * (hd - 0.05) + 0.03), bevel=0.004, grain=1)
    box(f, WOOD, (-hw - 0.02, h, -hd - 0.01), (hw + 0.02, h + 0.04, hd + 0.01), bevel=0.01, grain=0)
    heights = (0.1, 0.43, 0.76)
    outs = (0.0, 0.2, 0.32)
    for y0, out in zip(heights, outs, strict=True):
        z_front = hd - 0.1 + out
        box(f, 'oak_mid', (-hw + 0.03, y0 + 0.03, z_front - 0.02), (hw - 0.03, y0 + 0.3, z_front + 0.02), bevel=0.005, grain=0)
        if out:
            for sx in (-1, 1):
                box(f, WOOD, (sx * (hw - 0.04) - 0.012, y0 + 0.06, hd - 0.1), (sx * (hw - 0.04) + 0.012, y0 + 0.28, z_front), grain=2)
            box(f, 'ws_wool_grey', (-hw + 0.05, y0 + 0.06, hd - 0.1), (hw - 0.05, y0 + 0.12, z_front - 0.02))
        if f.detail == 0:
            for knob in (-0.2, 0.2):
                revolve(f, 'ws_brass_dark', (knob, y0 + 0.17, z_front + 0.02), [(0.014, 0.0), (0.014, 0.012), (0.0, 0.016)], 8, axis=(0.0, 0.0, 1.0))
    # clothes hanging out of the open drawers
    if f.detail == 0:
        cloth_hang(f, 'ws_linen_old', (-0.22, 0.0, hd - 0.1 + outs[1]), (1.0, 0.0, 0.0), heights[1] + 0.3, heights[1] - 0.2, lambda y: (-0.17, 0.17), folds=3.0, amplitude=lambda t: 0.02, depth=0.025,
              columns=12, rows=5, outward=(0.0, 0.0, 1.0))
        cloth_hang(f, 'ws_wool_red', (0.2, 0.0, hd - 0.1 + outs[2]), (1.0, 0.0, 0.0), heights[2] + 0.3, heights[2] - 0.35, lambda y: (-0.2, 0.2), folds=4.0, amplitude=lambda t: 0.03, depth=0.025,
              columns=12, rows=6, outward=(0.0, 0.0, 1.0))
        cloth_hang(f, 'wool_grey', (-0.25, 0.0, hd - 0.1 + outs[2]), (1.0, 0.0, 0.0), heights[2] + 0.3, heights[2] - 0.1, lambda y: (-0.12, 0.12), folds=2.0, amplitude=lambda t: 0.02, depth=0.025,
              columns=8, rows=4, outward=(0.0, 0.0, 1.0))
    witch_candle(f, 0.35, h + 0.04, -0.05, colour='violet', height=0.06)
    box(f, 'ws_porcelain', (0.28, h + 0.04, 0.05), (0.42, h + 0.045, 0.1))


@workshop('ws_instruments', (0.44, 0.02, 0.31), 'a white cloth, laid flat and clean, with a row of surgical instruments set parallel and exactly spaced: a saw, three knives, pincers, a hook and a probe', kind='bed-corner',
          budget=700, tags=('instruments', 'hint'))
def instruments(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'linen', (0.44, 0.02, 0.28))
        return
    box(f, 'linen', (-0.22, 0.0, -0.14), (0.22, 0.004, 0.14), grain=0)
    lengths = (0.22, 0.17, 0.17, 0.17, 0.14, 0.13, 0.16)
    for k, length in enumerate(lengths):
        x = -0.17 + k * 0.057
        bar(f, 'steel_bright', (x, 0.012, -0.12), (x, 0.012, -0.12 + length * 0.55), 0.008 + (0.01 if k == 0 else 0.0), 0.004, bevel=0.0)
        bar(f, 'oak_dark' if k % 2 else 'bone', (x, 0.012, -0.12 + length * 0.55), (x, 0.014, -0.12 + length + 0.07), 0.014, 0.016, bevel=0.003)


@workshop('ws_rug_worn', (1.3, 0.01, 0.9), 'a woven rug in dark red, soot and old gold, worn through at the middle and stained dark along one edge', kind='rug', budget=160, tags=('rug',))
def rug_worn(f: Frame) -> None:
    if f.detail >= 2:
        f.quad('ws_rug', (-0.65, 0.012, 0.45), (0.65, 0.012, 0.45), (0.65, 0.012, -0.45), (-0.65, 0.012, -0.45), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        return
    columns, rows = (10, 7) if f.detail == 0 else (1, 1)
    grid = np.zeros((columns + 1, rows + 1, 3))
    for i in range(columns + 1):
        for j in range(rows + 1):
            u, v = i / columns, j / rows
            dip = 0.004 * math.sin(u * 9.0 + v * 4.0) * (columns > 1) - 0.003 * math.exp(-((u - 0.5) ** 2 + (v - 0.5) ** 2) * 12.0) * (columns > 1)
            grid[i, j] = (-0.65 + 1.3 * u, 0.008 + dip, -0.45 + 0.9 * v)
    sheet(f, 'ws_rug', grid, (0.0, 0.0, 1.0, 1.0), facing=(0.0, 1.0, 0.0))
    box(f, 'ws_rug', (-0.65, 0.0, -0.45), (0.65, 0.008, 0.45), faces='xXzZ')
