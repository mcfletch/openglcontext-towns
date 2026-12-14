"""Butcher goods: joints, sausages, hams, bacon, a board of cuts, hanging hares, a plucked fowl, a cleaver, a tub of lard and a tied roast."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import massing
from openglcontext_towns.heroes.trades.butcher_tools import (
    board,
    cleaver,
    count,
    hanger_stand,
    knife,
    oriented,
    place_coarser,
    rounded_block,
    sausage_string,
    stave_vessel,
    taper,
)
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import blob, lathe, ring, spindle, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _leg_profile(t: float) -> float:
    """The radius of a leg of lamb along its length, 0 to 1 from the shank to the haunch: a thin shank swelling into the meat."""
    return math.sin(math.pi * min(max(t, 0.0), 1.0)) ** 0.5 * (0.3 + 0.7 * _smooth(t * 1.5))


@good('joint_leg', 'butcher', (0.42, 0.102, 0.24), 'a leg of lamb on a board under a fat cap, tied with cord, the shank bone showing at one end', weight=2.0, aligned=True, triangles=1000)
def joint_leg(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.42, 0.24)
    if f.detail >= 2:
        massing(f, ('meat_raw', (-0.14, top, -0.05), (0.16, top + 0.09, 0.05)))
        return
    name = 'joint_leg'
    stream = Stream(name)
    cx, half = 0.04, (0.14, 0.047, 0.042)
    columns, rows = count(f, 12, 8, 6), count(f, 14, 8, 5)
    lift = top + 0.003
    centre_y = lift + half[1] * 0.6
    taper(f, 'meat_raw', (cx, 0.0, 0.0), half, _leg_profile, columns=columns, rows=rows, base=lift, flat=0.2, stream=stream, lump=0.04)
    # the fat cap is a narrow strip: the upper part of a slimmer leg standing proud of the meat along the top
    taper(f, 'fat', (cx, centre_y + half[1] * 0.4, 0.0), (half[0] * 0.95, half[1] * 0.66, half[2] * 0.62), lambda t: _leg_profile(t) * _smooth((t - 0.12) / 0.2), columns=columns, rows=rows,
          flat=0.5, stream=Stream(name), lump=0.04)
    # the shank bone with a knuckle
    shank = np.array([cx - half[0] + 0.01, lift + half[1] * 0.6, 0.0])
    tube(f, 'bone', [shank, shank + np.array([-0.055, 0.0, 0.0])], 0.0095, count(f, 7, 5, 4), caps=False)
    blob(f, 'bone', tuple(shank + np.array([-0.062, 0.0, 0.0])), (0.017, 0.015, 0.016), columns=count(f, 8, 6, 4), rows=count(f, 5, 4, 2))
    if f.detail == 0:
        for t in (0.55, 0.78):
            radius = _leg_profile(t) * 0.5 * (half[1] + half[2]) * 1.06
            ring(f, 'hemp', (cx - half[0] + 2 * half[0] * t, lift + half[1] * 0.6, 0.0), radius, 0.0033, axis='x', sides=4, segments=14)


@good('sausage_string', 'butcher', (0.43, 0.036, 0.095), 'a string of six pork sausages lying on the counter in a loose S, tied between links with cord', weight=3.0, triangles=500)
def sausage_string_good(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('sausage', (-0.19, 0.0, -0.04), (0.19, 0.04, 0.04)))
        return
    r = 0.021
    y = r * 0.97
    path = [(-0.19, y, -0.02), (-0.1, y, 0.035), (0.0, y, -0.025), (0.1, y, 0.035), (0.19, y, 0.0)]
    sausage_string(f, path, 6, r, ends=True)


@good('ham_board', 'butcher', (0.52, 0.122, 0.34), 'a cured ham lying on a board beside a boning knife', weight=1.5, aligned=True, triangles=600)
def ham_board(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.52, 0.34)
    if f.detail >= 2:
        massing(f, ('ham', (-0.22, top, -0.12), (0.12, top + 0.1, 0.12)))
        return
    place_coarser(f, 'ham', (-0.06, top, -0.04), length=0.4, anchor='base', **oriented('ham', 'x', 0.15))
    knife(f, (-0.1, top + 0.012, 0.12), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 'boning')


@good('bacon_side', 'butcher', (0.36, 0.05, 0.17), 'a smoked side of bacon lying cut side up, streaks of fat and lean across it and a rind along the front edge', weight=2.0, aligned=True, triangles=1000)
def bacon_side(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('ham', (-0.18, 0.0, -0.085), (0.18, 0.05, 0.085)))
        return
    stripes = (('fat', 0.012), ('ham', 0.022), ('fat', 0.011), ('ham', 0.026), ('fat', 0.012), ('ham', 0.02), ('fat', 0.012), ('ham', 0.02), ('fat', 0.011), ('leather', 0.024))
    total = sum(t for _m, t in stripes)
    z = -total / 2
    for k, (material, thickness) in enumerate(stripes):
        # the lean stands a little higher than the fat between it, and the rind is lower and darker at the edge
        height = 0.05 if material == 'ham' else 0.046 if material == 'fat' else 0.03
        rounded_block(f, material, (0.0, 0.0, z + thickness / 2), (0.18 - 0.004 * (k % 2), height / 2, thickness / 2 + 0.001), roundness=0.2, columns=count(f, 10, 7, 5), rows=count(f, 4, 3, 2), base=0.0)
        z += thickness


@good('meat_board', 'butcher', (0.46, 0.06, 0.32), 'a board of cuts: a rack of ribs, three chops and a kidney with a knob of fat', weight=2.0, aligned=True, triangles=1100)
def meat_board(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.46, 0.32)
    if f.detail >= 2:
        massing(f, ('meat_raw', (-0.2, top, -0.13), (0.2, top + 0.04, 0.13)))
        return
    columns, rows = count(f, 12, 8, 5), count(f, 6, 4, 3)
    # the rack of ribs at the left: lean over the bones
    rounded_block(f, 'meat_raw', (-0.12, 0.0, -0.01), (0.05, 0.014, 0.11), roundness=0.22, columns=columns, rows=rows, base=top)
    rounded_block(f, 'fat', (-0.12, 0.0, -0.1), (0.05, 0.008, 0.012), roundness=0.4, columns=count(f, 10, 6, 4), rows=3, base=top + 0.012)
    for k in range(5):
        x = -0.16 + k * 0.02
        tube(f, 'bone', [np.array([x, top + 0.011, 0.095]), np.array([x, top + 0.0105, 0.15])], 0.0058, count(f, 6, 4, 3))
    # three chops fanned across the middle, each with its bone and a rim of fat
    for x, z, turn in ((0.02, -0.07, 0.2), (0.05, 0.02, -0.15), (0.09, 0.1, 0.35)):
        rounded_block(f, 'meat_raw', (x, 0.0, z), (0.04, 0.0095, 0.03), roundness=0.55, columns=columns, rows=rows, base=top, turn=turn)
        rounded_block(f, 'fat', (x + 0.014 * math.cos(turn), 0.0, z - 0.014 * math.sin(turn)), (0.03, 0.0085, 0.012), roundness=0.5, columns=count(f, 8, 6, 4), rows=3, base=top, turn=turn)
        blob(f, 'bone', (x - 0.02 * math.cos(turn), 0.0, z + 0.02 * math.sin(turn)), (0.008, 0.007, 0.008), columns=count(f, 7, 5, 4), rows=3, base=top + 0.003)
    # a kidney and a lump of fat
    blob(f, 'ham', (0.17, 0.0, -0.08), (0.03, 0.017, 0.022), columns=columns, rows=rows, base=top, stream=Stream('meat_board_kidney'), lump=0.08, turn=0.4)
    blob(f, 'fat', (0.165, 0.0, 0.01), (0.032, 0.018, 0.026), columns=columns, rows=rows, base=top, stream=Stream('meat_board_fat'), lump=0.1, turn=1.0)


@good('hare_pair', 'butcher', (0.39, 0.644, 0.287), 'a pair of hares hung head down by the hind legs from iron hooks on a small counter gallows', weight=1.0, triangles=2600)
def hare_pair(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.08, 0.0, -0.045), (0.08, 0.03, 0.045)), ('oak_mid', (-0.015, 0.03, -0.015), (0.015, 0.62, 0.015)), ('oak_mid', (-0.17, 0.6, -0.014), (0.17, 0.624, 0.014)),
                ('wool_grey', (-0.18, 0.06, -0.07), (-0.01, 0.5, 0.07)), ('wool_grey', (0.01, 0.06, -0.07), (0.18, 0.5, 0.07)))
        return
    hooks = hanger_stand(f, 0.34, 0.636, (-0.1, 0.1), hook_drop=0.05)
    for hook in hooks:
        place_coarser(f, 'hare', (hook[0], hook[1] + 0.03, hook[2]), length=0.5, anchor='top', **oriented('hare', 'y', math.pi / 2))


@good('fowl_board', 'butcher', (0.42, 0.15, 0.27), 'a plucked fowl lying breast up on a board', weight=2.0, aligned=True, triangles=1700)
def fowl_board(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.42, 0.27)
    if f.detail >= 2:
        massing(f, ('egg_cream', (-0.14, top, -0.09), (0.14, top + 0.12, 0.09)))
        return
    place_coarser(f, 'fowl', (0.0, top, 0.0), steps=0, length=0.32, anchor='base', **oriented('fowl', 'x', 0.2))


@good('cleaver', 'butcher', (0.3, 0.026, 0.1), 'a butcher\'s cleaver lying on its side, the blade tip on the surface and the handle raised on its own thickness', weight=1.5, aligned=True, triangles=450)
def cleaver_good(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('steel_bright', (-0.12, 0.0, -0.05), (0.07, 0.014, 0.05)), ('oak_dark', (0.07, 0.0, -0.016), (0.15, 0.022, 0.016)))
        return
    slope = 0.0105 / 0.17
    cleaver(f, (-0.02, 0.0155, -0.05), (1.0, -slope, 0.0), (0.0, 0.0, 1.0), length=0.17, height=0.1, handle=0.13, rise=0.0)


@good('lard_tub', 'butcher', (0.226, 0.21, 0.226), 'a small stave tub of white lard with a wooden paddle standing in it', weight=1.5, circular=True, triangles=900)
def lard_tub(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.1, 0.0, -0.1), (0.1, 0.14, 0.1)), ('fat', (-0.08, 0.14, -0.08), (0.08, 0.16, 0.08)))
        return
    stave_vessel(f, (0.0, 0.0, 0.0), 0.095, 0.108, 0.14, staves=14, hoops=(0.2, 0.75), floor=0.02)
    lathe(f, 'fat', (0.0, 0.112, 0.0), [(0.1, 0.0), (0.085, 0.012), (0.05, 0.026), (0.0, 0.03)], count(f, 20, 12, 6), crease=60.0)
    # the paddle stands in the lard, leaning
    foot = np.array([0.03, 0.125, 0.0])
    head = np.array([0.075, 0.2, 0.0])
    tube(f, 'oak_mid', [foot, (foot + head) / 2, head], [0.008, 0.0085, 0.009], count(f, 6, 4, 3))
    blob(f, 'oak_mid', tuple(head + np.array([0.004, 0.006, 0.0])), (0.011, 0.008, 0.011), columns=count(f, 8, 5, 4), rows=count(f, 5, 3, 2))


@good('roast_tied', 'butcher', (0.25, 0.097, 0.12), 'a rolled joint of beef under a cap of fat, bound with four loops of cord', weight=1.5, triangles=950)
def roast_tied(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('meat_raw', (-0.12, 0.0, -0.055), (0.12, 0.1, 0.055)))
        return
    a, b, d = 0.125, 0.052, 0.055
    name = 'roast_tied'
    stream = Stream(name)
    columns, rows = count(f, 14, 9, 6), count(f, 10, 6, 4)
    spindle(f, 'meat_raw', (0.0, 0.0, 0.0), (a, b, d), columns=columns, rows=rows, flat=0.12, base=0.0, stream=stream, lump=0.04)
    centre_y = b * (1.0 - 2 * 0.12)
    # the fat cap is a strip along the top: the upper part of a slimmer roast standing proud of the meat
    spindle(f, 'fat', (0.0, centre_y + b * 0.4, 0.0), (a * 0.94, b * 0.66, d * 0.6), columns=columns, rows=rows, flat=0.5, stream=Stream(name), lump=0.04)
    if f.detail == 0:
        for x in (-0.075, -0.025, 0.025, 0.075):
            t = math.acos(-x / a)
            reach = math.sin(t) ** 0.55
            points = []
            for angle in np.linspace(-0.2 * math.pi, 1.2 * math.pi, 14):
                y = centre_y + (b * reach + 0.003) * math.sin(angle)
                points.append(np.array([x, max(y, 0.0035), (d * reach + 0.003) * math.cos(angle)]))
            tube(f, 'hemp', points, 0.0032, 4, caps=False)
