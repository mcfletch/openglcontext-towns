"""Smithy goods: horseshoes, tongs, hammers, bar iron, nails, hinges, edged tools, a pot, a padlock and key."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Pose, obox, unit
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import arc, lathe, ring, tube
from openglcontext_towns.heroes.trades.smithy_edged import (
    HINGE_EYE,
    HINGE_LENGTH,
    billhook,
    hand_axe,
    knife,
    pot,
    sickle,
    strap_hinge,
)
from openglcontext_towns.heroes.trades.smithy_tools import IRON, STEEL, flat, hammer, horseshoe, tongs
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


def _slab(f: Frame, material: str, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
    """The coarsest level of a flat good: one box from ``lo`` to ``hi``, its underside left out."""
    f.box(material, np.array(lo), np.eye(3), tuple(np.subtract(hi, lo)), faces='xXYzZ')


@good('horseshoe', 'smithy', (0.132, 0.0165, 0.114), 'a forged horseshoe lying flat with calkins at the heels and four nail holes to a branch', weight=2.5,
      triangles=700)
def horseshoe_good(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, IRON, (-0.066, 0.0, -0.057), (0.066, 0.009, 0.057))
        return
    horseshoe(f, flat((0.0, 0.0082, -0.015)))


@good('tongs', 'smithy', (0.12, 0.031, 0.383), "a pair of smith's tongs with flat jaws, closed, riveted at the pivot", weight=1.5, aligned=True, triangles=900)
def tongs_good(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, IRON, (-0.055, 0.0, -0.19), (0.055, 0.03, 0.19))
        return
    tongs(f, flat((0.0, 0.0155, 0.19)))


@good('hammer', 'smithy', (0.134, 0.033, 0.325), "a cross-peen smith's hammer on an ash handle", weight=1.5, aligned=True, triangles=800)
def hammer_good(f: Frame) -> None:
    hammer(f, flat((0.0, 0.0164, 0.165)))


@good('iron_bars', 'smithy', (0.44, 0.03, 0.082), 'three bars of wrought iron laid side by side', weight=1.5, aligned=True, stack=4, triangles=400)
def iron_bars(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, IRON, (-0.22, 0.0, -0.041), (0.22, 0.03, 0.041))
        return
    stream = Stream('iron_bars')
    for z, length in ((-0.0275, 0.42), (0.0, 0.44), (0.0275, 0.43)):
        shift = stream.uniform(-0.008, 0.008) if length < 0.44 else 0.0
        obox(f, IRON, np.array([shift, 0.015, z]), np.eye(3), np.array([length / 2, 0.015, 0.0135]), bevel=0.0035, grain=0)


@good('nail_keg', 'smithy', (0.186, 0.166, 0.186), 'a small open keg heaped with wrought nails', weight=1.5, circular=True, triangles=1700)
def nail_keg(f: Frame) -> None:
    if f.detail >= 2:
        f.box('oak_mid', np.array([-0.075, 0.0, -0.075]), np.eye(3), (0.15, 0.15, 0.15))
        return
    cask(f, (0.0, 0.075, 0.0), 0.15, 0.081, 0.072, staves=_count(f, 10, 8, 6), hoops=(0.03, 0.068), hoop_width=0.009, iron=IRON, open_top=True,
         rows=_count(f, 4, 3, 2))
    top = 0.15
    heap = [(0.0, 0.0), (0.06, 0.0), (0.058, 0.01), (0.048, 0.022), (0.03, 0.03), (0.0, 0.033)]
    lathe(f, IRON, (0.0, top - 0.032, 0.0), heap, _count(f, 14, 8, 6))
    stream = Stream('nail_keg')

    def height(r: float) -> float:
        return top - 0.032 + float(np.interp(r, [h[0] for h in heap[1:][::-1]], [h[1] for h in heap[1:][::-1]]))

    for _ in range(_count(f, 40, 18, 0)):
        a = stream.uniform(0.0, 2 * math.pi)
        r = 0.052 * math.sqrt(stream.uniform(0.0, 1.0))
        base = np.array([r * math.cos(a), height(r) + 0.001, r * math.sin(a)])
        turn = stream.uniform(0.0, 2 * math.pi)
        lean = unit(np.array([math.cos(turn), stream.uniform(0.1, 0.55), math.sin(turn)]))
        tube(f, IRON, [base, base + lean * stream.uniform(0.022, 0.036)], [0.0016, 0.0004], 3, caps=False)
        if f.detail == 0:
            f.box(IRON, base - lean * 0.0008 - np.array([0.0035, 0.0007, 0.0035]), np.eye(3), (0.007, 0.0014, 0.007))


@good('hinge', 'smithy', (0.3, 0.0265, 0.037), 'a strap hinge: a flat strap tapering to a fishtail with three rivet heads, rolled into an eye and pinned', weight=1.5,
      aligned=True, triangles=800)
def hinge(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, IRON, (-0.1535, 0.0, -0.0185), (0.1465, 0.0265, 0.0185))
        return
    # the strap rests on its eye and its tip touches the table, so its plate slopes down along its length
    plane = 2 * HINGE_EYE + 0.0025
    slope = math.asin((plane - 0.0025) / HINGE_LENGTH)
    tilt = Pose.about((0.0, 0.0, 1.0), -slope, (0.0, 0.0, 0.0))
    lay = flat((0.0, 0.0, 0.0))
    strap_hinge(f, Pose((-HINGE_LENGTH / 2 + HINGE_EYE, plane, 0.0), tilt.rotation @ lay.rotation))


@good('knife', 'smithy', (0.032, 0.028, 0.26), 'a knife with a forged blade and an ash handle riveted through the tang', weight=1.5, aligned=True, triangles=700)
def knife_good(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, STEEL, (-0.013, 0.0, -0.13), (0.013, 0.012, 0.13))
        return
    knife(f, flat((0.0, 0.014, 0.13)))


@good('sickle', 'smithy', (0.255, 0.026, 0.244), 'a sickle: a crescent blade, a tang and a short ash handle', weight=1.5, triangles=800)
def sickle_good(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, STEEL, (-0.128, 0.0, -0.122), (0.128, 0.012, 0.122))
        return
    sickle(f, flat((-0.008, 0.013, 0.0)))


@good('billhook', 'smithy', (0.133, 0.027, 0.345), 'a billhook: a broad blade curving to a hooked tip on a socketed ash handle', weight=1.0, triangles=800)
def billhook_good(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, STEEL, (0.005, 0.009, -0.07), (0.058, 0.016, -0.018))
        _slab(f, STEEL, (-0.07, 0.009, -0.172), (0.04, 0.016, -0.1))
        _slab(f, 'ash_pale', (0.026, 0.0, -0.018), (0.046, 0.025, 0.172))
        return
    billhook(f, flat((-0.045, 0.0125, -0.018)))


@good('kettle', 'smithy', (0.21, 0.23, 0.2), 'a small three-legged iron pot with a bail handle', weight=1.5, circular=True, triangles=900)
def kettle(f: Frame) -> None:
    if f.detail >= 2:
        f.box(IRON, np.array([-0.09, 0.0, -0.09]), np.eye(3), (0.18, 0.19, 0.18))
        return
    pot(f, (0.0, 0.0, 0.0))


@good('padlock', 'smithy', (0.117, 0.084, 0.101), 'a barrel padlock with its key lying beside it', weight=1.0, triangles=900)
def padlock(f: Frame) -> None:
    if f.detail >= 2:
        f.box(IRON, np.array([-0.058, 0.0, -0.02]), np.eye(3), (0.04, 0.05, 0.04))
        f.box(IRON, np.array([0.03, 0.0, -0.055]), np.eye(3), (0.03, 0.006, 0.11), faces='xXYzZ')
        return
    body = [(0.0, 0.0), (0.0195, 0.0), (0.0235, 0.005), (0.0255, 0.012), (0.0255, 0.038), (0.0235, 0.045), (0.0195, 0.05), (0.0, 0.05)]
    lathe(f, IRON, (-0.03, 0.0, 0.0), body, _count(f, 16, 10, 6), materials=[IRON, IRON, 'brass', 'brass', 'brass', IRON, IRON])
    shackle = [(-0.015, 0.045, 0.0), (-0.015, 0.06, 0.0), *[tuple(p) for p in arc((0.0, 0.064, 0.0), 0.015, math.pi, 0.0, _count(f, 10, 6, 3), plane='xy')][1:-1],
               (0.015, 0.06, 0.0), (0.015, 0.045, 0.0)]
    tube(f, IRON, [(-0.03 + x, y, z) for x, y, z in shackle], 0.0048, _count(f, 8, 5, 3), caps=True)
    # the key: a ring bow, a shank and a bit with two wards
    ring(f, IRON, (0.045, 0.004, -0.04), 0.0125, 0.0036, axis='y', sides=_count(f, 6, 4, 3), segments=_count(f, 14, 8, 6))
    tube(f, IRON, [(0.045, 0.004, -0.0275), (0.045, 0.004, 0.04)], 0.0042, _count(f, 8, 5, 3), caps=True)
    f.box(IRON, np.array([0.045, 0.0, 0.026]), np.eye(3), (0.017, 0.008, 0.008))
    f.box(IRON, np.array([0.045, 0.0, 0.038]), np.eye(3), (0.017, 0.008, 0.007))


@good('hand_axe', 'smithy', (0.128, 0.033, 0.388), 'a hand axe: a steel-edged head on a curved ash handle', weight=1.0, aligned=True, triangles=800)
def hand_axe_good(f: Frame) -> None:
    if f.detail >= 2:
        _slab(f, IRON, (-0.045, 0.0, -0.19), (0.05, 0.032, 0.19))
        return
    hand_axe(f, flat((-0.024, 0.0165, 0.19)))
