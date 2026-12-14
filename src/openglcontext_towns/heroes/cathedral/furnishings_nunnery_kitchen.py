"""The kitchen, the larder, the washroom and the linen store: a hearth fire, a bread oven, herbs hung to dry, a water barrel, a stone wash trough and shelves of stores and of linen.

Each piece is drawn at the origin on the floor (a hanging piece from its top at ``y = 0``), centred on its footprint, the front toward +z,
at three levels of detail.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, face, massing, revolve
from openglcontext_towns.heroes.furnishings_family import sides
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, tube
from openglcontext_towns.rng import unit

FRAME, DARK, WEATHERED = 'oak_mid', 'oak_dark', 'oak_weathered'


@piece('nun_hearth_fire', (1.6, 0.89, 0.68), 'a wood fire on a bed of ash between two iron firedogs: five split logs, flames and a heap of embers', kind='fire', budget=2000)
def hearth_fire(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.8, 0.0, -0.3), (0.8, 0.12, 0.3)), ('fire_orange', (-0.4, 0.12, -0.2), (0.4, 0.55, 0.2)))
        return
    box(f, 'scorch', (-0.8, 0.0, -0.34), (0.8, 0.05, 0.34), grain=0, faces='yxXzZ')
    for sx in (-1, 1):
        x = sx * 0.62
        box(f, 'iron', (x - 0.025, 0.0, -0.3), (x + 0.025, 0.4, -0.25), bevel=0.004, grain=1)
        box(f, 'iron', (x - 0.025, 0.0, 0.25), (x + 0.025, 0.4, 0.3), bevel=0.004, grain=1)
        box(f, 'iron', (x - 0.02, 0.2, -0.28), (x + 0.02, 0.24, 0.28), grain=2)
    logs = ((-0.5, 0.06, -0.12, 0.5, 0.6), (-0.45, 0.06, 0.1, 0.5, 0.55), (-0.3, 0.2, -0.02, 0.3, 0.7), (0.15, 0.17, -0.08, 0.2, 0.62), (-0.2, 0.3, 0.05, 0.1, 0.5))
    for x, y, z, tilt, length in logs:
        bar(f, 'oak_dark', (x, y, z), (x + length, y + 0.04 + tilt * 0.08, z + 0.02), 0.09, 0.09, bevel=0.01)
    if f.detail == 0:
        for k in range(9):
            a = 0.9 * k
            box(f, 'tavern_ember', (-0.5 + 0.12 * k, 0.05, 0.09 * math.sin(a) - 0.04), (-0.4 + 0.12 * k, 0.065, 0.09 * math.sin(a) + 0.05), grain=0, faces='yxXzZ')
    for x, z, h, r, lean in ((-0.45, 0.0, 0.42, 0.075, 0.5), (-0.2, 0.05, 0.6, 0.1, -0.3), (0.05, -0.03, 0.72, 0.11, 0.2), (0.28, 0.04, 0.55, 0.09, -0.5), (0.5, 0.0, 0.38, 0.07, 0.4),
                                            (-0.05, 0.1, 0.45, 0.07, 0.1)):
        tongue(f, 'tavern_ember', x, 0.17, z, h, r, lean)
        tongue(f, 'flame', x, 0.19, z, h * 0.62, r * 0.55, lean * 0.8)


def tongue(f: Frame, material: str, x: float, y: float, z: float, height: float, radius: float, lean: float) -> None:
    """A tongue of flame rising from ``(x, y, z)``: a curved tube that swells low and ends in a point, leaning ``lean`` metres at its tip."""
    steps = 8
    path = [(x + lean * (t ** 2) * height * 0.5, y + height * t, z + 0.15 * lean * math.sin(3.0 * t) * height * 0.3) for t in (k / (steps - 1) for k in range(steps))]
    radii = [radius * math.sin(math.pi * (0.18 + 0.82 * k / (steps - 1)) ** 0.8) if k < steps - 1 else 0.0 for k in range(steps)]
    tube(f, material, path, radii, count=sides(f, 8))


@piece('nun_bread_oven', (1.5, 1.6, 1.2), 'a domed brick bread oven on a stone base with an arched mouth and an iron door, a flue behind and a long peel leaning at its side', kind='oven', budget=2600)
def bread_oven(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('stone_warm', (-0.75, 0.0, -0.6), (0.75, 0.95, 0.6)), ('cellar_brick', (-0.7, 0.95, -0.55), (0.7, 1.55, 0.5)))
        return
    box(f, 'stone_warm', (-0.75, 0.0, -0.6), (0.75, 0.92, 0.6), bevel=0.012, grain=0)
    box(f, 'stone_blocks', (-0.78, 0.9, -0.62), (0.78, 0.97, 0.62), bevel=0.01, grain=0)
    ellipsoid(f, 'cellar_brick', (0.0, 0.97, -0.02), (0.68, 0.58, 0.52), count=16 if f.detail == 0 else 10, rows=8 if f.detail == 0 else 5, cut=(0.5, 1.0), uv=(2.0, 2.0))
    # the mouth, an arch of dressed stone with the iron door propped beside it, and the dark inside
    face(f, 'cellar_dark', [np.array(p) for p in ((-0.24, 0.97, 0.505), (0.24, 0.97, 0.505), (0.24, 1.3, 0.505), (-0.24, 1.3, 0.505))], np.array([0.0, 0.0, 1.0]))
    box(f, 'stone_blocks', (-0.32, 0.97, 0.4), (-0.24, 1.34, 0.56), bevel=0.006, grain=1)
    box(f, 'stone_blocks', (0.24, 0.97, 0.4), (0.32, 1.34, 0.56), bevel=0.006, grain=1)
    box(f, 'stone_blocks', (-0.32, 1.3, 0.4), (0.32, 1.38, 0.56), bevel=0.006, grain=0)
    box(f, 'iron', (-0.22, 0.46, 0.58), (0.22, 0.88, 0.6), grain=1)
    box(f, 'brick_chimney', (-0.2, 1.4, -0.45), (0.2, 1.6, -0.1), grain=1)
    if f.detail == 0:
        bar(f, 'iron', (-0.2, 0.67, 0.61), (0.2, 0.67, 0.61), 0.02, 0.012)
        bar(f, 'oak_weathered', (0.62, 0.0, 0.62), (0.58, 1.5, 0.58), 0.04, 0.02, up=(1.0, 0.0, 0.0))
        box(f, 'oak_weathered', (0.5, 1.4, 0.55), (0.7, 1.58, 0.59), grain=1)
        box(f, 'scorch', (-0.3, 0.97, 0.0), (0.3, 0.99, 0.56), grain=0)


@piece('nun_hanging_herbs', (1.0, 0.74, 0.24), 'a pole hung on two cords with six bunches of herbs tied by their stems and drying head down, among them sage, thyme and yarrow', kind='herbs', budget=2600, rests='hanging')
def hanging_herbs(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.5, -0.12, -0.03), (0.5, -0.08, 0.03)), ('leaf_dark', (-0.45, -0.8, -0.08), (0.45, -0.15, 0.08)))
        return
    bar(f, FRAME, (-0.5, -0.1, 0.0), (0.5, -0.1, 0.0), 0.04, 0.04, bevel=0.005)
    if f.detail == 0:
        for sx in (-1, 1):
            bar(f, 'twine', (sx * 0.45, 0.0, 0.0), (sx * 0.45, -0.1, 0.0), 0.008, 0.008)
    for k, mat in enumerate(('leaf_dark', 'leaf', 'hay', 'leaf_light', 'leaf_dark', 'flower_white')):
        x = -0.4 + 0.16 * k
        length = 0.4 + 0.2 * unit('herb', k)
        stems = 5 if f.detail == 0 else 3
        for j in range(stems):
            a = 2.0 * math.pi * (j + 0.3 * k) / stems
            spread = 0.05 + 0.04 * unit('herb', k, j)
            end = (x + spread * math.cos(a), -0.12 - length, spread * math.sin(a))
            bar(f, 'root', (x, -0.12, 0.0), end, 0.016, 0.016)
            revolve(f, mat, (end[0], end[1] - 0.04, end[2]), [(0.0, 0.0), (0.03, 0.03), (0.045, 0.09), (0.03, 0.15), (0.0, 0.2)], 6, axis=(0.0, 1.0, 0.0))
        if f.detail == 0:
            bar(f, 'twine', (x, -0.12, 0.0), (x, -0.2, 0.0), 0.02, 0.02)


@piece('nun_water_barrel', (0.72, 0.96, 0.72), 'an oak barrel of staves and three iron hoops with a half lid, a copper dipper hung from its rim and a wet ring on the floor round its foot', kind='barrel', budget=1000)
def water_barrel(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.32, 0.0, -0.32), (0.32, 0.9, 0.32)))
        return
    n = 16 if f.detail == 0 else 8
    profile = [(0.0, 0.0), (0.28, 0.0), (0.3, 0.05), (0.345, 0.3), (0.355, 0.45), (0.345, 0.6), (0.3, 0.85), (0.285, 0.9), (0.26, 0.9), (0.0, 0.88)]
    revolve(f, FRAME, (0.0, 0.0, 0.0), profile, n)
    for y, r in ((0.08, 0.31), (0.25, 0.343), (0.65, 0.343), (0.82, 0.305)):
        revolve(f, 'iron', (0.0, y, 0.0), [(r, 0.0), (r + 0.012, 0.0), (r + 0.012, 0.035), (r, 0.035)], n)
    if f.detail == 0:
        box(f, DARK, (-0.27, 0.9, -0.26), (0.0, 0.93, 0.26), bevel=0.004, grain=2)
        face(f, 'water', [np.array(p) for p in ((0.0, 0.875, -0.26), (0.26, 0.875, -0.2), (0.26, 0.875, 0.2), (0.0, 0.875, 0.26))], np.array([0.0, 1.0, 0.0]))
        revolve(f, 'copper', (0.12, 0.74, 0.37), [(0.0, 0.0), (0.045, 0.0), (0.05, 0.05), (0.055, 0.08)], 8)
        bar(f, 'copper', (0.12, 0.82, 0.37), (0.12, 0.84, 0.15), 0.014, 0.01)


@piece('nun_wash_trough', (1.8, 1.05, 0.62), 'a long stone trough of water on two plinths with a copper pipe and two brass taps above it, a plank shelf with soap and a linen towel on a rail', kind='trough', budget=2000)
def wash_trough(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('stone_grey', (-0.9, 0.0, -0.25), (0.9, 0.62, 0.25)), ('copper', (-0.6, 0.85, -0.3), (0.6, 0.95, -0.24)))
        return
    for sx in (-1, 1):
        box(f, 'stone_blocks', (sx * 0.72 - 0.14, 0.0, -0.22), (sx * 0.72 + 0.14, 0.34, 0.22), bevel=0.01, grain=1)
    box(f, 'stone_grey', (-0.9, 0.34, -0.26), (0.9, 0.64, 0.26), bevel=0.012, grain=0, faces='xXzZ')
    inner = 0.07
    for p in (((-0.9, -0.26), (0.9, -0.26), (0.9 - inner, -0.26 + inner), (-0.9 + inner, -0.26 + inner)), ((0.9, 0.26), (-0.9, 0.26), (-0.9 + inner, 0.26 - inner), (0.9 - inner, 0.26 - inner)),
              ((-0.9, 0.26), (-0.9, -0.26), (-0.9 + inner, -0.26 + inner), (-0.9 + inner, 0.26 - inner)), ((0.9, -0.26), (0.9, 0.26), (0.9 - inner, 0.26 - inner), (0.9 - inner, -0.26 + inner))):
        face(f, 'stone_grey', [np.array((x, 0.64, z)) for x, z in p], np.array([0.0, 1.0, 0.0]))
    face(f, 'stone_blocks', [np.array(p) for p in ((-0.9 + inner, 0.63, 0.26 - inner), (0.9 - inner, 0.63, 0.26 - inner), (0.9 - inner, 0.34 + 0.07, 0.26 - inner), (-0.9 + inner, 0.34 + 0.07, 0.26 - inner))], np.array([0.0, 0.0, -1.0]))
    face(f, 'stone_blocks', [np.array(p) for p in ((-0.9 + inner, 0.63, -0.26 + inner), (0.9 - inner, 0.63, -0.26 + inner), (0.9 - inner, 0.41, -0.26 + inner), (-0.9 + inner, 0.41, -0.26 + inner))], np.array([0.0, 0.0, 1.0]))
    for sx in (-1, 1):
        face(f, 'stone_blocks', [np.array(p) for p in ((sx * (0.9 - inner), 0.63, -0.26 + inner), (sx * (0.9 - inner), 0.63, 0.26 - inner), (sx * (0.9 - inner), 0.41, 0.26 - inner), (sx * (0.9 - inner), 0.41, -0.26 + inner))], np.array([-sx, 0.0, 0.0]))
    face(f, 'stone_blocks', [np.array(p) for p in ((-0.9 + inner, 0.41, -0.26 + inner), (0.9 - inner, 0.41, -0.26 + inner), (0.9 - inner, 0.41, 0.26 - inner), (-0.9 + inner, 0.41, 0.26 - inner))], np.array([0.0, 1.0, 0.0]))
    face(f, 'water', [np.array(p) for p in ((-0.9 + inner, 0.58, 0.26 - inner), (0.9 - inner, 0.58, 0.26 - inner), (0.9 - inner, 0.58, -0.26 + inner), (-0.9 + inner, 0.58, -0.26 + inner))], np.array([0.0, 1.0, 0.0]))
    # the pipe along the back wall and its two taps
    bar(f, 'copper', (-0.7, 0.95, -0.29), (0.7, 0.95, -0.29), 0.04, 0.04, bevel=0.008)
    for x in (-0.35, 0.35):
        bar(f, 'brass', (x, 0.95, -0.27), (x, 0.9, 0.0), 0.03, 0.03, bevel=0.005)
        bar(f, 'brass', (x, 0.9, 0.0), (x, 0.8, 0.0), 0.025, 0.025)
    if f.detail == 0:
        box(f, DARK, (0.55, 0.78, -0.3), (0.9, 0.82, -0.12), bevel=0.004, grain=0)
        box(f, 'candle', (0.65, 0.82, -0.25), (0.73, 0.86, -0.19), grain=0)
        bar(f, 'oak_dark', (-0.9, 1.0, -0.3), (-0.5, 1.0, -0.3), 0.03, 0.03)
        face(f, 'ws_linen_old', [np.array(p) for p in ((-0.88, 1.0, -0.27), (-0.55, 1.0, -0.27), (-0.56, 0.7, -0.27), (-0.87, 0.7, -0.27))], np.array([0.0, 0.0, 1.0]))


def _shelves(f: Frame, w: float, h: float, d: float, tiers: int) -> list[float]:
    """The standing frame of an open shelf unit: two end boards, a plinth and ``tiers`` boards; the tops of the boards from the lowest."""
    box(f, FRAME, (-w / 2, 0.0, -d / 2), (-w / 2 + 0.035, h, d / 2), bevel=0.006, grain=1)
    box(f, FRAME, (w / 2 - 0.035, 0.0, -d / 2), (w / 2, h, d / 2), bevel=0.006, grain=1)
    box(f, WEATHERED, (-w / 2 + 0.035, 0.0, -d / 2), (w / 2 - 0.035, h, -d / 2 + 0.015), grain=1)
    tops = []
    for k in range(tiers):
        y = 0.12 + k * (h - 0.2) / tiers
        box(f, FRAME, (-w / 2 + 0.035, y, -d / 2 + 0.015), (w / 2 - 0.035, y + 0.03, d / 2), bevel=0.004, grain=0)
        tops.append(y + 0.03)
    box(f, DARK, (-w / 2 - 0.02, h - 0.04, -d / 2 - 0.01), (w / 2 + 0.02, h, d / 2 + 0.02), bevel=0.006, grain=0)
    return tops


@piece('nun_larder_shelves', (1.5, 1.95, 0.5), 'open oak shelves of crocks with wooden lids, wheels of cheese, loaves and jars, and two hams and a string of onions hung from a bar above', kind='shelves', budget=3000)
def larder_shelves(f: Frame) -> None:
    w, h, d = 1.5, 1.95, 0.5
    if f.detail >= 2:
        massing(f, (FRAME, (-w / 2, 0.0, -d / 2), (w / 2, 1.8, -d / 2 + 0.05)), ('clay_pot', (-0.6, 0.15, -0.15), (0.6, 1.5, 0.2)), ('meat', (-0.4, 1.4, -0.1), (0.4, 1.85, 0.1)))
        return
    tops = _shelves(f, w, h, d, 4)
    for k, y in enumerate(tops[:3]):
        x = -0.6
        while x < 0.55:
            kind = int(unit('larder', k, x) * 4)
            if kind == 0:
                revolve(f, 'clay_pot', (x + 0.1, y, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.11, 0.1), (0.1, 0.19), (0.12, 0.2), (0.0, 0.2)], sides(f, 10))
                if f.detail == 0:
                    box(f, DARK, (x + 0.0, y + 0.2, -0.1), (x + 0.2, y + 0.22, 0.1), grain=0)
                x += 0.27
            elif kind == 1:
                revolve(f, 'ws_cheese', (x + 0.11, y, 0.02), [(0.0, 0.0), (0.11, 0.0), (0.11, 0.09), (0.0, 0.09)], sides(f, 10))
                x += 0.27
            elif kind == 2:
                revolve(f, 'loaf', (x + 0.08, y + 0.04, 0.0), [(0.0, 0.0), (0.08, 0.0), (0.085, 0.05), (0.0, 0.07)], sides(f, 8))
                x += 0.2
            else:
                revolve(f, 'jar_glass', (x + 0.05, y, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.05, 0.12), (0.03, 0.14), (0.0, 0.14)], sides(f, 8))
                x += 0.14
    bar(f, DARK, (-0.7, 1.75, 0.2), (0.7, 1.75, 0.2), 0.04, 0.04, bevel=0.006)
    for x in (-0.4, 0.15):
        revolve(f, 'meat', (x, 1.45, 0.2), [(0.0, 0.0), (0.04, 0.0), (0.09, 0.12), (0.1, 0.22), (0.05, 0.3), (0.0, 0.3)], sides(f, 10))
    if f.detail == 0:
        for k in range(6):
            revolve(f, 'hay', (0.5, 1.64 - 0.05 * k, 0.2), [(0.0, 0.0), (0.03, 0.0), (0.045, 0.03), (0.0, 0.07)], 8)


@piece('nun_linen_shelves', (1.5, 1.95, 0.5), 'open shelves of folded linen sheets, grey wool blankets and veils in neat stacks, a lidded basket on the top board', kind='shelves', budget=3800)
def linen_shelves(f: Frame) -> None:
    w, h, d = 1.5, 1.95, 0.5
    if f.detail >= 2:
        massing(f, (FRAME, (-w / 2, 0.0, -d / 2), (w / 2, 1.9, -d / 2 + 0.05)), ('ws_linen_old', (-0.65, 0.15, -0.15), (0.65, 1.6, 0.2)))
        return
    tops = _shelves(f, w, h, d, 4)
    for k, y in enumerate(tops[:4]):
        x = -0.65
        j = 0
        while x < 0.55:
            width = 0.28 + 0.1 * unit('ws_linen_old', k, j)
            layers = 3 + int(unit('stack', k, j) * 4)
            material = ('ws_linen_old', 'ws_wool_grey', 'ws_linen_old', 'ws_linen_old')[(k + j) % 4]
            thickness = 0.025 if material == 'ws_linen_old' else 0.04
            top = y
            for _layer in range(layers if f.detail == 0 else 1):
                box(f, material, (x, top, -0.18), (x + width, top + (thickness if f.detail == 0 else thickness * layers), 0.2), bevel=0.006, grain=0)
                top += thickness
            x += width + 0.04
            j += 1


@piece('nun_bucket_rack', (0.9, 0.44, 0.4), 'two staved buckets and a scrubbing brush on a plank rack against the wall', kind='rack', budget=900)
def bucket_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.45, 0.0, -0.2), (0.45, 0.06, 0.2)), (FRAME, (-0.35, 0.06, -0.15), (-0.05, 0.45, 0.15)), (FRAME, (0.05, 0.06, -0.15), (0.35, 0.45, 0.15)))
        return
    box(f, FRAME, (-0.45, 0.0, -0.2), (0.45, 0.06, 0.2), bevel=0.006, grain=0)
    n = 12 if f.detail == 0 else 7
    for x in (-0.2, 0.2):
        revolve(f, FRAME, (x, 0.06, 0.0), [(0.0, 0.0), (0.12, 0.0), (0.15, 0.38), (0.0, 0.38)], n)
        revolve(f, 'iron', (x, 0.14, 0.0), [(0.128, 0.0), (0.134, 0.0), (0.134, 0.03), (0.128, 0.03)], n)
        revolve(f, 'iron', (x, 0.32, 0.0), [(0.144, 0.0), (0.15, 0.0), (0.15, 0.03), (0.144, 0.03)], n)
        disc(f, 'water', (x, 0.4, 0.0), 0.138, n)
    if f.detail == 0:
        box(f, 'hay', (0.34, 0.06, -0.05), (0.43, 0.1, 0.12), bevel=0.01, grain=2)
        box(f, FRAME, (0.34, 0.1, -0.05), (0.43, 0.14, 0.12), bevel=0.01, grain=2)
