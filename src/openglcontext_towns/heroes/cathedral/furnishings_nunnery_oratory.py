"""The oratory: a plain altar of stone with a cloth and a crescent, a kneeler, and the stone niche that holds the figure of the goddess.

Each piece is drawn at the origin on the floor, centred on its footprint, the front toward +z, at three levels of detail.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.arches import Arch
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.furnishings_base import bar, box, face, massing
from openglcontext_towns.heroes.furnishings_vessels import candle
from openglcontext_towns.heroes.furnishings_workshop_shapes import tube

FRAME, DARK = 'oak_mid', 'oak_dark'


def crescent(f: Frame, x: float, y: float, z: float, radius: float, *, material: str = 'brass') -> None:
    """The goddess's emblem: a crescent moon upright in the plane of ``x`` and ``y`` with its horns up, its lowest point at ``y``.

    A tube along an arc of 160 degrees of a circle of ``radius``, thickest in the middle and pointed at the horns.
    """
    count = 14 if f.detail == 0 else 8
    angles = np.linspace(math.radians(190.0), math.radians(350.0), count)
    path = [(x + radius * math.cos(a), y + radius + radius * math.sin(a), z) for a in angles]
    thickness = [radius * 0.16 * math.sin(math.pi * k / (count - 1)) for k in range(count)]
    tube(f, material, path, thickness, count=6 if f.detail == 0 else 4)


@piece('nun_altar', (1.5, 1.31, 0.63), 'a plain stone altar table with a linen cloth hanging over its front and a blue band along the edge, two candles and a brass crescent on a foot', kind='altar', budget=2400)
def altar(f: Frame) -> None:
    w, d = 1.5, 0.62
    if f.detail >= 2:
        massing(f, ('stone_blocks', (-w / 2, 0.0, -d / 2), (w / 2, 1.0, d / 2)), ('brass', (-0.06, 1.0, -0.04), (0.06, 1.5, 0.04)))
        return
    box(f, 'stone_blocks', (-w / 2 + 0.05, 0.0, -d / 2 + 0.05), (w / 2 - 0.05, 0.12, d / 2 - 0.05), bevel=0.01, grain=0)
    box(f, 'stone_blocks', (-w / 2 + 0.08, 0.12, -d / 2 + 0.08), (w / 2 - 0.08, 0.9, d / 2 - 0.08), bevel=0.01, grain=0)
    box(f, 'ashlar_pale', (-w / 2, 0.9, -d / 2), (w / 2, 1.0, d / 2), bevel=0.012, grain=0)
    # the cloth over the top and down the front, with a fringe of blue
    box(f, 'ws_linen_old', (-w / 2 + 0.06, 1.0, -d / 2 + 0.03), (w / 2 - 0.06, 1.012, d / 2 - 0.03), grain=0, faces='yY')
    face(f, 'ws_linen_old', [np.array(p) for p in ((-w / 2 + 0.06, 1.012, d / 2 - 0.03), (w / 2 - 0.06, 1.012, d / 2 - 0.03), (w / 2 - 0.06, 0.55, d / 2 + 0.005), (-w / 2 + 0.06, 0.55, d / 2 + 0.005))], np.array([0.0, 0.0, 1.0]))
    face(f, 'velvet_blue', [np.array(p) for p in ((-w / 2 + 0.06, 0.62, d / 2 + 0.006), (w / 2 - 0.06, 0.62, d / 2 + 0.006), (w / 2 - 0.06, 0.55, d / 2 + 0.006), (-w / 2 + 0.06, 0.55, d / 2 + 0.006))], np.array([0.0, 0.0, 1.0]))
    for sx in (-1, 1):
        face(f, 'ws_linen_old', [np.array(p) for p in ((sx * (w / 2 - 0.06), 1.012, -d / 2 + 0.03), (sx * (w / 2 - 0.06), 1.012, d / 2 - 0.03), (sx * (w / 2 - 0.06), 0.75, d / 2 - 0.03), (sx * (w / 2 - 0.06), 0.75, -d / 2 + 0.03))],
             np.array([sx, 0.0, 0.0]))
    for x in (-0.5, 0.5):
        bar(f, 'brass', (x, 1.012, 0.0), (x, 1.05, 0.0), 0.09, 0.09, bevel=0.01)
        candle(f, x, 1.05, 0.0, 0.22, 0.022, drips=f.detail == 0)
    bar(f, 'brass', (0.0, 1.012, 0.0), (0.0, 1.08, 0.0), 0.12, 0.12, bevel=0.01)
    crescent(f, 0.0, 1.14, 0.0, 0.18)
    if f.detail == 0:
        bar(f, 'brass', (0.0, 1.08, 0.0), (0.0, 1.16, 0.0), 0.02, 0.02)
        box(f, 'ws_book_oxblood', (-0.25, 1.012, 0.12), (-0.05, 1.05, 0.28), bevel=0.004, grain=0)


@piece('nun_kneeler', (1.3, 0.95, 0.5), 'a kneeling bench with a long stuffed cushion worn flat in two places and a rail at hand height behind it', kind='kneeler', budget=800)
def kneeler(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (FRAME, (-0.65, 0.0, -0.25), (0.65, 0.2, 0.25)), (FRAME, (-0.65, 0.2, -0.25), (0.65, 0.95, -0.18)))
        return
    for sx in (-1, 1):
        x = sx * 0.6
        box(f, FRAME, (x - 0.03, 0.0, -0.25), (x + 0.03, 0.22, 0.25), bevel=0.006, grain=1)
        box(f, FRAME, (x - 0.03, 0.0, -0.25), (x + 0.03, 0.95, -0.19), bevel=0.006, grain=1)
    box(f, DARK, (-0.62, 0.2, -0.25), (0.62, 0.23, 0.25), bevel=0.005, grain=0)
    box(f, 'ws_wool_red', (-0.58, 0.23, -0.02), (0.58, 0.27, 0.22), bevel=0.015, grain=0)
    bar(f, DARK, (-0.62, 0.92, -0.22), (0.62, 0.92, -0.22), 0.07, 0.05, bevel=0.01)
    if f.detail == 0:
        box(f, DARK, (-0.62, 0.5, -0.25), (0.62, 0.55, -0.19), bevel=0.004, grain=0)
        box(f, 'oak_weathered', (-0.62, 0.23, 0.22), (0.62, 0.24, 0.25), grain=0)


@piece('nun_niche', (0.8, 1.9, 0.3), 'a stone niche in the wall under a pointed arch with a moulded surround, a plinth for a figure and a plastered back', kind='niche', budget=1700)
def niche(f: Frame) -> None:
    w, h = 0.8, 1.9
    inner = Arch(0.0, 0.56, 1.25, 0.5)
    outer = Arch(0.0, 0.56, 1.25, 0.5).offset(0.11)
    if f.detail >= 2:
        massing(f, ('ashlar_pale', (-w / 2, 0.0, -0.15), (-0.28, h, 0.15)), ('ashlar_pale', (0.28, 0.0, -0.15), (w / 2, h, 0.15)), ('ashlar_pale', (-w / 2, 1.25, -0.15), (w / 2, h, 0.15)))
        return
    ip, op = inner.points(8 if f.detail == 0 else 4), outer.points(8 if f.detail == 0 else 4)
    back = -0.12
    # the plastered back and the returns of the arch
    face(f, 'plaster_smoked', [np.array((x, y, back)) for x, y in (*ip,)] + [np.array((ip[0][0], 0.0, back)), np.array((ip[-1][0], 0.0, back))][::-1], np.array([0.0, 0.0, 1.0]))
    for (x0, y0), (x1, y1) in zip(ip, ip[1:]):
        face(f, 'ashlar_pale', [np.array((x0, y0, back)), np.array((x1, y1, back)), np.array((x1, y1, 0.14)), np.array((x0, y0, 0.14))], np.array([-(x0 + x1) / 2.0, 1.25 - (y0 + y1) / 2.0, 0.0]))
    for sx in (-1, 1):
        x = sx * 0.28
        face(f, 'ashlar_pale', [np.array((x, 0.0, back)), np.array((x, 1.25, back)), np.array((x, 1.25, 0.14)), np.array((x, 0.0, 0.14))], np.array([-sx, 0.0, 0.0]))
    # the front surround: jamb strips and the band round the arch
    for sx in (-1, 1):
        face(f, 'ashlar_pale', [np.array(p) for p in ((sx * 0.28, 0.0, 0.14), (sx * 0.39, 0.0, 0.14), (sx * 0.39, 1.25, 0.14), (sx * 0.28, 1.25, 0.14))], np.array([0.0, 0.0, 1.0]))
        face(f, 'ashlar_pale', [np.array(p) for p in ((sx * 0.39, 0.0, -0.15), (sx * 0.39, 0.0, 0.14), (sx * 0.39, 1.25, 0.14), (sx * 0.39, 1.25, -0.15))], np.array([sx, 0.0, 0.0]))
    for (x0, y0), (x1, y1), (u0, v0), (u1, v1) in zip(ip, ip[1:], op, op[1:]):
        face(f, 'ashlar_pale', [np.array((x0, y0, 0.14)), np.array((x1, y1, 0.14)), np.array((u1, v1, 0.14)), np.array((u0, v0, 0.14))], np.array([0.0, 0.0, 1.0]))
    # the plinth the figure stands on and a sill under it
    box(f, 'ashlar_pale', (-0.3, 0.42, back), (0.3, 0.5, 0.14), bevel=0.008, grain=0)
    box(f, 'ashlar_pale', (-0.42, 0.34, -0.15), (0.42, 0.42, 0.18), bevel=0.01, grain=0)
    if f.detail == 0:
        bar(f, 'ashlar_pale', (-0.34, 0.5, 0.14), (0.34, 0.5, 0.14), 0.03, 0.02)
