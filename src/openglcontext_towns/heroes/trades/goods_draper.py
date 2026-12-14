"""The draper's goods: bolts, folded lengths, thread, wool, ribbons, shears, a rolled rug, a hat and a coiled belt."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import box, massing
from openglcontext_towns.heroes.trades.containers import wicker_basket
from openglcontext_towns.heroes.trades.draper_cloth import bolt_section, folded_cloth, sub_frame, wound_bolt
from openglcontext_towns.heroes.trades.draper_tools import draw_shears, thread_spool
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import blob, lathe, ring, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()

#: A bolt on its board, in the dyes a draper stocks and the patterned weaves: name to (material, how often it is picked).
BOLTS: dict[str, tuple[str, float]] = {
    'bolt_madder': ('cloth_madder', 1.0), 'bolt_woad': ('cloth_woad', 1.0), 'bolt_lincoln_green': ('cloth_lincoln_green', 0.8),
    'bolt_weld': ('cloth_weld', 0.6), 'bolt_undyed_wool': ('cloth_undyed_wool', 1.0), 'bolt_stripe': ('cloth_stripe_red', 0.6),
    'bolt_check': ('cloth_check_blue', 0.6),
}

#: A folded stack in each of four weaves: name to material.
STACKS: dict[str, str] = {'cloth_stack_woad': 'cloth_woad', 'cloth_stack_russet': 'cloth_russet', 'cloth_stack_linen': 'cloth_linen',
                          'cloth_stack_green': 'cloth_lincoln_green'}

BOLT_SIZE = (0.56, 0.147, 0.27)
STACK_SIZE = (0.36, 0.09, 0.25)


def _bolt(name: str, material: str, weight: float) -> None:
    @good(name, 'draper', BOLT_SIZE, 'a bolt of cloth wound on a board, tied with a cord and a lead seal; lies along x', weight=weight, aligned=True, stack=2, triangles=500)
    def build(f: Frame) -> None:
        if f.detail >= 2:
            massing(f, (material, (-0.28, 0.0, -0.13), (0.28, 0.147, 0.13)))
            return
        wound_bolt(f, material, 0.56, 0.13, 0.07, roundness=0.55, y=0.0735)
        for x in (-0.14, 0.14) if f.detail == 0 else (0.0,):
            around = [np.array([x, 0.0735 + y, z]) for z, y in (bolt_section(k / 16, 0.1345, 0.0725, 0.55) for k in range(16))]
            tube(f, 'hemp', around, 0.004, 4, closed=True)
        if f.detail == 0:
            # the end of the wound cloth, a low step along the length of the bolt
            z, y = bolt_section(0.19, 0.1316, 0.0716, 0.55)
            tube(f, material, [np.array([x, 0.0735 + y, z]) for x in np.linspace(-0.268, 0.268, 9)], 0.0032, 4, squash=0.6)
            box(f, 'lead', (-0.147, 0.02, 0.1335), (-0.133, 0.048, 0.1375), bevel=0.0015, grain=1)


def _stack(name: str, material: str) -> None:
    @good(name, 'draper', STACK_SIZE, 'a length of cloth folded flat, folded edges to the front (+z)', weight=1.0, aligned=True, stack=3, triangles=320)
    def build(f: Frame) -> None:
        if f.detail >= 2:
            massing(f, (material, (-0.18, 0.0, -0.125), (0.18, 0.09, 0.125)))
            return
        folded_cloth(f, material, (-0.18, 0.0, -0.125), (0.18, 0.09, 0.125), layers=2, tuck=0.42)


for _name, (_material, _weight) in BOLTS.items():
    _bolt(_name, _material, _weight)
for _name, _material in STACKS.items():
    _stack(_name, _material)


def _folded_pair(name: str, material: str, notes: str) -> None:
    @good(name, 'draper', (0.4, 0.18, 0.28), notes, weight=0.8, aligned=True, stack=2, triangles=520)
    def build(f: Frame) -> None:
        if f.detail >= 2:
            massing(f, (material, (-0.2, 0.0, -0.14), (0.2, 0.18, 0.14)))
            return
        folded_cloth(f, material, (-0.2, 0.0, -0.14), (0.2, 0.1, 0.14), layers=2, tuck=0.4)
        folded_cloth(f, material, (-0.17, 0.1, -0.12), (0.17, 0.18, 0.12), layers=2, tuck=0.4, lay=0.07)


_folded_pair('cloth_fold_check', 'cloth_check_blue', 'a patterned length folded in two layers, the top one turned a little on the one below')
_folded_pair('cloth_fold_stripe', 'cloth_stripe_ochre', 'a striped length folded in two layers, the top one turned a little on the one below')


@good('thread_tray', 'draper', (0.22, 0.079, 0.13), 'a shallow oak tray of four spools of thread in madder, woad, weld and undyed linen', weight=1.2, aligned=True, triangles=1050)
def thread_tray(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.11, 0.0, -0.065), (0.11, 0.02, 0.065)), ('cloth_madder', (-0.1, 0.02, -0.05), (0.1, 0.07, 0.05)))
        return
    box(f, 'oak_mid', (-0.11, 0.0, -0.065), (0.11, 0.014, 0.065), bevel=0.003, grain=0)
    for x0, x1, z0, z1, g in ((-0.11, 0.11, -0.065, -0.055, 0), (-0.11, 0.11, 0.055, 0.065, 0), (-0.11, -0.1, -0.055, 0.055, 2), (0.1, 0.11, -0.055, 0.055, 2)):
        box(f, 'oak_dark', (x0, 0.014, z0), (x1, 0.034, z1), bevel=0.002, grain=g)
    columns = 10 if f.detail == 0 else 6
    on_tray = sub_frame(f, (0.0, 0.014, 0.0))
    for thread, x in (('cloth_fine_madder', -0.072), ('cloth_fine_woad', -0.024), ('cloth_fine_weld', 0.024), ('cloth_fine_linen', 0.072)):
        thread_spool(on_tray, (x, 0.0, 0.0), thread, columns=columns)


@good('wool_skein_madder', 'draper', (0.19, 0.048, 0.1), 'a skein of madder-red wool, twisted and tied in two places', weight=0.8, aligned=True, triangles=900)
def wool_skein_madder(f: Frame) -> None:
    _skein(f, 'cloth_madder')


@good('wool_skein_woad', 'draper', (0.19, 0.048, 0.1), 'a skein of woad-blue wool, twisted and tied in two places', weight=0.8, aligned=True, triangles=900)
def wool_skein_woad(f: Frame) -> None:
    _skein(f, 'cloth_woad')


def _skein(f: Frame, material: str) -> None:
    if f.detail >= 2:
        massing(f, (material, (-0.095, 0.0, -0.05), (0.095, 0.048, 0.05)))
        return
    per_turn = 6 if f.detail == 0 else 3
    turns = 6
    steps = per_turn * turns
    sides = 5 if f.detail == 0 else 4
    radius = 0.0105
    for strand in range(2):
        path = []
        for k in range(steps):
            t = 2 * math.pi * k / steps
            # the hank is a long loop, and its two strands wind about each other round the whole of it
            centre = np.array([0.075 * math.cos(t), 0.0225, 0.03 * math.sin(t)])
            side = np.array([-0.03 * math.cos(t), 0.0, -0.075 * math.sin(t)])
            side /= np.linalg.norm(side)
            wind = 2 * math.pi * turns * k / steps + math.pi * strand
            path.append(centre + (side * math.cos(wind) + np.array([0.0, math.sin(wind), 0.0])) * radius * 0.95)
        tube(f, material, path, radius * 1.02, sides, closed=True)
    if f.detail == 0:
        for x in (-0.075, 0.075):
            around = [np.array([x, 0.0235 + 0.0205 * math.sin(a), 0.0205 * math.cos(a)]) for a in np.linspace(0.0, 2 * math.pi * 7 / 8, 8)]
            tube(f, 'hemp', around, 0.0035, 4, closed=True)


def _ball(name: str, material: str, tail: str, weight: float) -> None:
    @good(name, 'draper', (0.136, 0.098, 0.092), 'a ball of wound yarn with a loose end lying on its right', weight=weight, circular=True, triangles=640)
    def build(f: Frame) -> None:
        r = 0.046
        c = np.array([-0.02, r + 0.003, 0.0])
        if f.detail >= 2:
            blob(f, material, c, (r, r, r), columns=6, rows=3)
            return
        blob(f, material, c, (r, r, r), columns=14 if f.detail == 0 else 8, rows=8 if f.detail == 0 else 4, stream=Stream(name), lump=0.025)
        if f.detail == 0:
            for tilt, phase in ((0.6, 0.0), (-0.5, 1.9), (1.0, 3.5)):
                band = [c + np.array([r * 1.012 * math.cos(a) * math.cos(tilt), r * 1.012 * math.sin(a), r * 1.012 * math.cos(a) * math.sin(tilt)]) for a in np.linspace(phase, phase + 2 * math.pi * 15 / 16, 16)]
                tube(f, material, band, 0.0034, 4, closed=True)
            end = [np.array([0.01, 0.085, 0.012]), np.array([0.03, 0.075, 0.02]), np.array([0.048, 0.035, 0.035]), np.array([0.066, 0.0035, 0.03])]
            tube(f, tail, end, 0.0028, 4)


_ball('yarn_ball_woad', 'cloth_fine_woad', 'cloth_fine_woad', 1.0)
_ball('yarn_ball_madder', 'cloth_fine_madder', 'cloth_fine_madder', 1.0)
_ball('yarn_ball_wool', 'cloth_fine_undyed_wool', 'cloth_fine_undyed_wool', 0.8)


@good('ribbon_rolls', 'draper', (0.17, 0.05, 0.12), 'five rolls of ribbon in madder, woad, weld, green and murrey standing together, bound with a linen thread', weight=1.0, aligned=True, triangles=600)
def ribbon_rolls(f: Frame) -> None:
    spots = [(-0.052, -0.02, 'cloth_fine_madder'), (0.0, -0.025, 'cloth_fine_woad'), (0.052, -0.02, 'cloth_fine_weld'), (-0.026, 0.026, 'cloth_fine_lincoln_green'),
             (0.028, 0.028, 'cloth_fine_murrey')]
    if f.detail >= 2:
        massing(f, ('cloth_fine_woad', (-0.08, 0.0, -0.05), (0.08, 0.05, 0.05)))
        return
    columns = 12 if f.detail == 0 else 6
    for x, z, dye in spots:
        r = 0.025
        profile = [(0.009, 0.0), (r, 0.0), (r, 0.05), (0.009, 0.05)]
        lathe(f, dye, (x, 0.0, z), profile, columns, crease=60.0)
        if f.detail == 0:
            lathe(f, 'oak_mid', (x, 0.0, z), [(0.0, 0.0), (0.009, 0.0), (0.009, 0.05), (0.0, 0.05)], 6)
    if f.detail == 0:
        around = [np.array([0.085 * math.cos(a), 0.027, 0.058 * math.sin(a)]) for a in np.linspace(0.0, 2 * math.pi * 11 / 12, 12)]
        tube(f, 'linen', around, 0.003, 4, closed=True)


@good('flax_hank', 'draper', (0.34, 0.074, 0.14), 'a hank of dressed flax laid flat, its ends loose, tied in two places with hemp cord', weight=0.7, aligned=True, triangles=950)
def flax_hank(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('hay', (-0.16, 0.0, -0.05), (0.16, 0.074, 0.05)))
        return
    count = 13 if f.detail == 0 else 7
    steps = 7 if f.detail == 0 else 4
    for index in range(count):
        # a strand lies in the bundle at its own angle and radius, and turns slowly about the axis along the hank
        angle = index * 2.4
        spread = 0.0 if index == 0 else 0.008 + 0.014 * ((index * 5) % 7) / 6
        path = []
        for k in range(steps + 1):
            t = k / steps
            fray = max(0.0, (abs(2 * t - 1) - 0.6) / 0.4) ** 1.4
            turn = angle + 0.9 * math.pi * t
            reach = spread + 0.03 * fray * (0.6 + 0.4 * ((index * 3) % 5) / 4)
            path.append(np.array([-0.16 + 0.32 * t + 0.01 * fray * math.cos(angle), 0.0385 + math.sin(turn) * reach * 0.8, math.cos(turn) * reach * 1.4]))
        tube(f, 'hay', path, 0.0058 if f.detail == 0 else 0.0075, 4 if f.detail == 0 else 3)
    if f.detail == 0:
        for x in (-0.07, 0.07):
            around = [np.array([x, 0.0385 + 0.03 * math.sin(a), 0.04 * math.cos(a)]) for a in np.linspace(0.0, 2 * math.pi * 9 / 10, 10)]
            tube(f, 'hemp', around, 0.0042, 4, closed=True)


@good('shears', 'draper', (0.244, 0.013, 0.126), 'a pair of cloth shears lying open on a counter, steel blades and blued bows', weight=0.8, aligned=True, triangles=400)
def shears(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('steel_bright', (-0.1, 0.0, -0.055), (0.13, 0.013, 0.055)))
        return
    draw_shears(f)


@good('fleece_basket', 'draper', (0.43, 0.41, 0.43), 'a wicker basket heaped with raw wool fleece', weight=0.9, circular=True, triangles=1800)
def fleece_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('wicker', (-0.2, 0.0, -0.2), (0.2, 0.2, 0.2)), ('linen', (-0.18, 0.2, -0.18), (0.18, 0.3, 0.18)))
        return
    wicker_basket(f, (0.0, 0.0, 0.0), 0.21, 0.15, 0.2, handle=True)
    stream = Stream('fleece_basket')
    lumps = [(0.0, 0.0, 0.0, 0.1), (0.1, 0.02, 0.07, 0.075), (-0.1, 0.01, 0.07, 0.08), (-0.04, 0.03, -0.1, 0.08), (0.1, 0.0, -0.08, 0.07), (0.0, 0.07, 0.01, 0.08),
             (0.05, 0.06, 0.1, 0.06), (-0.11, 0.05, -0.04, 0.06), (0.04, 0.09, -0.06, 0.06)]
    for k, (x, y, z, r) in enumerate(lumps[: (9 if f.detail == 0 else 5)]):
        blob(f, 'linen', (x, 0.2 + y + 0.02, z), (r, r * 0.7, r), columns=9 if f.detail == 0 else 6, rows=5 if f.detail == 0 else 3, stream=stream.child(k), lump=0.28)


@good('rug_roll', 'draper', (0.63, 0.218, 0.215), 'a rolled woven rug, tied with two cords', weight=0.6, aligned=True, triangles=550)
def rug_roll(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('cloth_stripe_red', (-0.31, 0.0, -0.1), (0.31, 0.21, 0.1)))
        return
    wound_bolt(f, 'cloth_stripe_red', 0.62, 0.1, 0.1, board=None, roundness=1.0, y=0.108)
    for x in (-0.2, 0.2) if f.detail == 0 else (0.0,):
        around = [np.array([x, 0.108 + 0.1035 * math.sin(a), 0.1035 * math.cos(a)]) for a in np.linspace(0.0, 2 * math.pi * 15 / 16, 16)]
        tube(f, 'hemp', around, 0.0045, 4, closed=True)
    if f.detail == 0:
        for direction in (-1.0, 1.0):
            # the wound layers show on each end as a spiral
            spiral = [np.array([direction * 0.3115, 0.108 + r * math.sin(a), r * math.cos(a)]) for a, r in ((2 * math.pi * k / 8 * 1.5, 0.088 - 0.075 * k / 12) for k in range(13))]
            tube(f, 'cloth_stripe_ochre', spiral, 0.004, 3, squash=0.5)


@good('hat_wool', 'draper', (0.3, 0.14, 0.3), 'a woollen hat with a broad brim, a leather band and a small brass buckle', weight=0.7, circular=True, triangles=520)
def hat_wool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('cloth_russet', (-0.15, 0.0, -0.15), (0.15, 0.05, 0.15)), ('cloth_russet', (-0.09, 0.05, -0.09), (0.09, 0.14, 0.09)))
        return
    columns = 20 if f.detail == 0 else 10
    # up the outside of the brim and crown; the underside of the brim is a flat disc
    outside = [(0.145, 0.0), (0.15, 0.012), (0.15, 0.03), (0.095, 0.042), (0.09, 0.07), (0.082, 0.1), (0.066, 0.13), (0.03, 0.14), (0.0, 0.14)]
    lathe(f, 'cloth_russet', (0.0, 0.0, 0.0), outside, columns, crease=70.0)
    lathe(f, 'cloth_russet', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.145, 0.0)], columns)
    if f.detail == 0:
        lathe(f, 'leather', (0.0, 0.0, 0.0), [(0.0905, 0.047), (0.0905, 0.064), (0.0875, 0.064), (0.0875, 0.047)], columns)
        box(f, 'brass', (-0.01, 0.046, 0.0895), (0.01, 0.065, 0.0925), bevel=0.0012, grain=1)


@good('belt_coil', 'draper', (0.22, 0.046, 0.22), 'a leather belt coiled on its edge, its brass buckle on top', weight=0.7, circular=True, triangles=520)
def belt_coil(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('leather', (-0.11, 0.0, -0.11), (0.11, 0.043, 0.11)))
        return
    turns = 3.0
    steps = int(turns * (18 if f.detail == 0 else 9))
    path = []
    for k in range(steps + 1):
        t = k / steps
        a = 2 * math.pi * turns * t
        r = 0.108 - 0.036 * t
        path.append(np.array([r * math.cos(a), 0.0215, r * math.sin(a)]))
    tube(f, 'leather', path, 0.0042, 4, squash=5.0, caps=True)
    if f.detail == 0:
        end = path[-1]
        ring(f, "brass", (end[0], 0.0215, end[2]), 0.0125, 0.0023, axis='z', sides=4, segments=10)
