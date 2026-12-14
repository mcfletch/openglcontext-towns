"""The smithy's wall racks: the tool rack with its tongs, hammers and punches, the frame of finished goods and the rack of bar iron."""
from __future__ import annotations

import math

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Pose, bar, box, disc, furnishing, massing, nail
from openglcontext_towns.heroes.trades.smithy_edged import billhook, hand_axe, pot, sickle, strap_hinge
from openglcontext_towns.heroes.trades.smithy_tools import (
    WORLD,
    coarser,
    hammer,
    horseshoe,
    punch,
    rod,
    swage,
    tongs,
)

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ('smithy_tool_rack', 'smithy_hung_goods', 'smithy_bar_rack')


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


def hook(f: Frame, x: float, y: float, z: float, *, length: float = 0.05, rise: float = 0.035) -> None:
    """A forged hook pinned to a board at the point ``(x, y, z)``: it comes out ``length`` and turns up ``rise`` at the tip."""
    if f.detail >= 2:
        return
    path = [(x, y, z - 0.01), (x, y, z + length * 0.6), (x, y + 0.004, z + length), (x, y + rise * 0.55, z + length + 0.012), (x, y + rise, z + length)]
    rod(f, WORLD, 'iron_forged', path, [0.0058, 0.0055, 0.005, 0.0045, 0.0028], _count(f, 6, 4, 3), smooth=2 if f.detail == 0 else 1)
    nail(f, (x, y, z - 0.011), size=0.014)


def _frame_posts(f: Frame, half: float, height: float, depth: float) -> None:
    """Two oak posts and a top beam holding a back of vertical boards: the wall-backed frame both racks share."""
    for sign in (-1.0, 1.0):
        box(f, 'oak_dark', (sign * half - 0.04, 0.0, -depth / 2), (sign * half + 0.04, height, depth / 2 - 0.02), bevel=0.008, grain=1)
    box(f, 'oak_dark', (-half - 0.05, height - 0.1, -depth / 2), (half + 0.05, height, depth / 2), bevel=0.01, grain=0)
    boards = max(3, int(round(2 * half / 0.2)))
    width = (2 * half - 0.08) / boards
    for k in range(boards):
        x0 = -half + 0.04 + k * width
        box(f, 'oak_weathered', (x0 + 0.002, 0.4, -depth / 2), (x0 + width - 0.002, height - 0.1, -depth / 2 + 0.028), grain=1)


@furnishing('smithy_tool_rack', (1.7, 2.0, 0.2), 'a wall rack of oak posts and boards with five pairs of tongs hung on hooks, hammers standing head-up in a slotted rail, punches in a '
            'drilled rail and two swages on a shelf; its back is on the wall (-z)')
def smithy_tool_rack(f: Frame) -> None:
    half, height, depth = 0.8, 2.0, 0.2
    if f.detail >= 2:
        massing(f, ('oak_dark', (-half - 0.04, 0.0, -0.1), (-half + 0.04, height, 0.08)), ('oak_dark', (half - 0.04, 0.0, -0.1), (half + 0.04, height, 0.08)),
                ('oak_weathered', (-half, 0.4, -0.1), (half, height - 0.1, -0.07)), ('oak_dark', (-half, 1.62, -0.1), (half, 1.9, 0.0)),
                ('oak_dark', (-half, 0.6, -0.1), (half, 1.35, 0.0)))
        return
    small = coarser(f)
    _frame_posts(f, half, height, depth)
    z0 = -depth / 2 + 0.028  # the face of the back boards
    # the tong rail with its hooks, and five pairs hanging from it
    box(f, 'oak_dark', (-half + 0.04, 1.8, z0), (half - 0.04, 1.86, z0 + 0.05), bevel=0.005, grain=0)
    for k, x in enumerate((-0.6, -0.3, 0.0, 0.3, 0.6)):
        hook(f, x, 1.82, z0 + 0.05)
        length = 0.38 if k % 2 == 0 else 0.34
        tongs(small, Pose((x, 1.82 + 0.02 - length, z0 + 0.075)), length, spread=0.03)
    # the hammer rail: a thick board with slots, the hammers standing in it head-up
    y_rail = 1.28
    box(f, 'oak_dark', (-half + 0.04, y_rail - 0.04, z0), (half - 0.04, y_rail, z0 + 0.1), bevel=0.005, grain=0)
    for x in (-0.58, -0.28, 0.02, 0.32, 0.62):
        box(f, 'plain_dark', (x - 0.012, y_rail - 0.0405, z0 + 0.026), (x + 0.012, y_rail + 0.0005, z0 + 0.074), grain=1)
    for k, x in enumerate((-0.58, -0.28, 0.02, 0.32, 0.62)):
        # the head rests on the rail, the handle through the slot below it
        length = 0.33 if k != 1 else 0.28
        hammer(small, Pose((x, y_rail - (length - 0.03 - 0.0245) + 0.0, z0 + 0.05)), length, peen=k != 3)
    # the punch rail: a drilled board with punches and drifts hung through it by their heads
    y_punch = 0.92
    box(f, 'oak_dark', (-half + 0.04, y_punch - 0.04, z0), (half - 0.04, y_punch, z0 + 0.07), bevel=0.005, grain=0)
    for k in range(9):
        x = -0.64 + k * 0.16
        disc(f, 'plain_dark', (x, y_punch + 0.0006, z0 + 0.035), 0.007, 8)
        punch(small, Pose((x, y_punch + 0.0, z0 + 0.035), Pose.about((0.0, 0.0, 1.0), math.pi, (0, 0, 0)).rotation), 0.14 + 0.012 * ((k * 5) % 6))
    # a shelf with two swages
    box(f, 'oak_dark', (-0.5, 0.58, z0), (0.5, 0.62, z0 + 0.17), bevel=0.005, grain=0)
    for x in (-0.28, 0.2):
        swage(small, Pose((x, 0.62 + 0.28, z0 + 0.085), Pose.about((0.0, 0.0, 1.0), math.pi, (0, 0, 0)).rotation), 0.28)
    for sign in (-1.0, 1.0):
        bar(f, 'oak_dark', (sign * 0.44, 0.5, z0 + 0.12), (sign * 0.44, 0.62, z0 + 0.14), 0.04, 0.04, bevel=0.004)


# --- hung goods -----------------------------------------------------------------------------------------------------

@furnishing('smithy_hung_goods', (1.58, 2.0, 0.34), 'a frame of oak posts with a back of slats, hung with finished goods: sickles, billhooks, hand axes, pots, strap hinges and '
            'horseshoes on nails; its back is on the wall (-z)')
def smithy_hung_goods(f: Frame) -> None:
    half, height, depth = 0.74, 2.0, 0.34
    if f.detail >= 2:
        massing(f, ('oak_dark', (-half - 0.04, 0.0, -0.17), (-half + 0.04, height, -0.07)), ('oak_dark', (half - 0.04, 0.0, -0.17), (half + 0.04, height, -0.07)),
                ('oak_weathered', (-half, 0.4, -0.17), (half, 1.9, -0.14)), ('iron_forged', (-0.6, 0.7, -0.14), (0.6, 1.75, -0.02)))
        return
    small = coarser(f)
    _frame_posts(f, half, height, depth)
    z0 = -depth / 2 + 0.028
    flip = Pose.about((0.0, 0.0, 1.0), math.pi, (0.0, 0.0, 0.0)).rotation

    def hung(x: float, y: float) -> None:
        hook(f, x, y, z0 + 0.03)

    # the upper row: three sickles and two billhooks hung by their handles, each through a hole 0.01 below the butt
    for x in (-0.55, -0.3, -0.05):
        hung(x, 1.72)
        sickle(small, Pose((x + 0.12, 1.72 + 0.01 - 0.125, z0 + 0.1), flip))
    for x in (0.26, 0.5):
        hung(x, 1.72)
        billhook(small, Pose((x + 0.081, 1.72 + 0.01 - 0.19, z0 + 0.1), flip))
    # the middle row: two pots on their bails and two hand axes
    for x in (-0.45, 0.0):
        hung(x, 1.3)
        pot(small, (x, 1.3 - 0.227, z0 + 0.1))
    for x in (0.34, 0.58):
        hung(x, 1.3)
        hand_axe(small, Pose((x, 1.3 + 0.01, z0 + 0.1), flip))
    # the lower rows: horseshoes on nails, and two strap hinges laid on the boards with their eyes toward the viewer
    tiny = coarser(f, 2)
    for row, y in enumerate((0.9, 0.5)):
        for k in range(5 if row == 0 else 2):
            x = -0.5 + 0.25 * k + (0.0 if row == 0 else 0.76)
            nail(f, (x, y + 0.06, z0 + 0.012), size=0.018)
            horseshoe(tiny, Pose((x, y, z0 + 0.03), flip), 1.0)
    eyes_out = Pose.about((1.0, 0.0, 0.0), math.pi, (0.0, 0.0, 0.0)).rotation
    for x, y in ((-0.5, 0.72), (-0.05, 0.72)):
        strap_hinge(small, Pose((x, y, z0 + 0.02), eyes_out), thick=0.005)


# --- bar iron -------------------------------------------------------------------------------------------------------

@furnishing('smithy_bar_rack', (0.9, 1.47, 0.503), 'an oak rack with two slotted rails that holds nine bars of stock iron leaning back against the wall (-z), the foot of each bar '
            'on a plank')
def smithy_bar_rack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.45, 0.0, -0.25), (0.45, 0.1, 0.25)), ('iron_forged', (-0.4, 0.1, -0.2), (0.4, 1.4, -0.05)),
                ('oak_dark', (-0.45, 0.0, -0.25), (-0.37, 1.45, -0.17)), ('oak_dark', (0.37, 0.0, -0.25), (0.45, 1.45, -0.17)))
        return
    for sign in (-1.0, 1.0):
        x = sign * 0.41
        box(f, 'oak_dark', (x - 0.04, 0.0, -0.25), (x + 0.04, 0.1, 0.25), bevel=0.006, grain=2)
        bar(f, 'oak_dark', (x, 0.05, 0.22), (x, 1.46, -0.22), 0.07, 0.06, bevel=0.006, up=(1.0, 0.0, 0.0))
    for y in (0.35, 1.05):
        z = -0.22 + (1.46 - y) / 1.41 * 0.44 + 0.04
        box(f, 'oak_mid', (-0.45, y - 0.04, z - 0.03), (0.45, y + 0.04, z + 0.03), bevel=0.005, grain=0)
    box(f, 'oak_mid', (-0.4, 0.1, 0.12), (0.4, 0.16, 0.24), bevel=0.004, grain=0)
    # bars of stock iron leaning in the rack, 0.028 square, 1.4 long
    for k in range(9):
        x = -0.34 + 0.085 * k
        top = (x, 1.4 - 0.03 * (k % 3), -0.17 + 0.0)
        foot = (x, 0.17, 0.14)
        dz = top[2] - foot[2]
        bar(f, 'iron_forged', foot, (x, 0.17 + (top[1] - 0.17), foot[2] + dz), 0.03, 0.03, bevel=0.003, up=(1.0, 0.0, 0.0))
