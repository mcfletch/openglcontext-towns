"""The smithy's props: forge, bellows, anvil, quench trough, tool rack, bench and vice, coal bin, grindstone, hung work, bar iron and the stock chest.

The forge and bellows are in :mod:`~openglcontext_towns.heroes.trades.smithy_hearth`, the anvil, trough and grindstone in
:mod:`~openglcontext_towns.heroes.trades.smithy_floor` and the three wall racks in :mod:`~openglcontext_towns.heroes.trades.smithy_racks`; this module
holds the bench with its vice, the coal bin, the nail barrel and the chest, and lists every piece in :data:`PIECES`.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Pose, bar, box, face, furnishing, massing, nail, plank
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.trades import smithy_floor, smithy_hearth, smithy_racks
from openglcontext_towns.heroes.trades.shapes import blob, lathe, parametric, tube
from openglcontext_towns.heroes.trades.smithy_tools import (
    WORLD,
    coarser,
    file_tool,
    flat,
    hammer,
    horseshoe,
    prism,
    rod,
    tongs,
)
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


# --- bench and vice -------------------------------------------------------------------------------------------------

TOP = 0.88  # the height of the bench top


def _vice(f: Frame, x: float) -> None:
    """A leg vice on the front of the bench at ``x``: two iron jaws, a long leg down to a floor block, a screw and its handle."""
    front = 0.375
    box(f, 'iron_forged', (x - 0.06, 0.74, front - 0.02), (x + 0.06, 0.985, front), bevel=0.003, grain=1)
    box(f, 'iron_forged', (x - 0.06, 0.74, front + 0.02), (x + 0.06, 0.985, front + 0.055), bevel=0.003, grain=1)
    box(f, 'steel_blued', (x - 0.056, 0.76, front + 0.0), (x + 0.056, 0.97, front + 0.02), grain=1)
    # the leg runs from the moving jaw down to a pivot block on the floor
    bar(f, 'iron_forged', (x, 0.75, front + 0.04), (x, 0.06, front + 0.17), 0.04, 0.03, bevel=0.003, up=(1.0, 0.0, 0.0))
    box(f, 'oak_dark', (x - 0.05, 0.0, front + 0.12), (x + 0.05, 0.06, front + 0.24), bevel=0.006, grain=0)
    # the screw through both jaws, and the handle across its end with a knob each side
    steps = _count(f, 8, 5, 3)
    tube(f, 'iron_forged', [(x, 0.87, front - 0.1), (x, 0.87, front + 0.17)], 0.014, steps)
    tube(f, 'iron_forged', [(x - 0.12, 0.87, front + 0.17), (x + 0.12, 0.87, front + 0.17)], 0.008, steps)
    for sign in (-1.0, 1.0):
        blob(f, 'iron_forged', (x + sign * 0.125, 0.87, front + 0.17), (0.016, 0.016, 0.016), columns=_count(f, 8, 6, 4), rows=_count(f, 5, 3, 2))


def _clutter(f: Frame, small: Frame) -> None:
    """What lies on the bench: files fanned out, a hammer, a pair of tongs and a whetstone."""
    for k in range(5):
        yaw = -0.55 + 0.2 * k
        file_tool(small, flat((0.28 + 0.045 * k, TOP + 0.0105, 0.05 + 0.06 * (k % 2)), yaw), 0.2 + 0.015 * (k % 3))
    hammer(small, flat((-0.2, TOP + 0.0165, -0.02), 0.25))
    tongs(small, flat((-0.55, TOP + 0.0155, 0.0), -0.1), 0.34)
    blob(f, 'stone_granite', (0.62, TOP + 0.02, -0.18), (0.09, 0.02, 0.025), columns=_count(f, 10, 6, 4), rows=_count(f, 5, 3, 2), flat=0.2, base=TOP)


@furnishing('smithy_bench', (1.71, 0.985, 0.995), 'a heavy oak workbench 0.88 high with a leg vice at the front left, a lower shelf and a clutter of files, a hammer and tongs on the top; '
            'the front is +z and the back goes against a wall')
def smithy_bench(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.85, 0.7, -0.38), (0.85, TOP, 0.38)), ('oak_dark', (-0.8, 0.0, -0.33), (-0.68, 0.7, 0.33)), ('oak_dark', (0.68, 0.0, -0.33), (0.8, 0.7, 0.33)),
                ('oak_dark', (-0.7, 0.2, -0.3), (0.7, 0.28, 0.3)), ('iron_forged', (-0.8, 0.74, 0.34), (-0.64, 0.985, 0.44)))
        return
    # two planks make the top, dished and worn pale along the front edge where the smith leans
    plank(f, 'oak_mid', -0.85, 0.85, 0.79, TOP, -0.38, 0.0, chamfer=0.01, worn=[(-0.6, 0.0), (0.2, 0.7)], worn_front=False, worn_back=False)
    plank(f, 'oak_mid', -0.85, 0.85, 0.79, TOP, 0.0, 0.38, chamfer=0.01, worn=[(-0.6, 0.0), (0.2, 0.7)], worn_front=True, worn_back=False)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            box(f, 'oak_dark', (sx * 0.74 - 0.06, 0.0, sz * 0.3 - 0.06), (sx * 0.74 + 0.06, 0.79, sz * 0.3 + 0.06), bevel=0.008, grain=1)
    for sz in (-1.0, 1.0):
        box(f, 'oak_dark', (-0.8, 0.68, sz * 0.3 - 0.025), (0.8, 0.79, sz * 0.3 + 0.025), bevel=0.006, grain=0)
        box(f, 'oak_dark', (-0.8, 0.2, sz * 0.3 - 0.025), (0.8, 0.28, sz * 0.3 + 0.025), bevel=0.006, grain=0)
    for sx in (-1.0, 1.0):
        box(f, 'oak_dark', (sx * 0.74 - 0.025, 0.68, -0.3), (sx * 0.74 + 0.025, 0.79, 0.3), bevel=0.006, grain=2)
        box(f, 'oak_dark', (sx * 0.74 - 0.025, 0.2, -0.3), (sx * 0.74 + 0.025, 0.28, 0.3), bevel=0.006, grain=2)
    # a lower shelf of boards, with an iron-bound box on it
    for z0, z1 in ((-0.29, -0.1), (-0.095, 0.095), (0.1, 0.29)):
        box(f, 'oak_weathered', (-0.76, 0.26, z0), (0.76, 0.3, z1), grain=0)
    if f.detail == 0:
        for z in (-0.325, 0.325):
            for x in (-0.55, -0.2, 0.2, 0.55):
                nail(f, (x, 0.735, z + math.copysign(0.026, z)), size=0.016)
    _vice(f, -0.72)
    _clutter(f, coarser(f))


# --- coal bin -------------------------------------------------------------------------------------------------------

@furnishing('smithy_coal_bin', (1.1, 1.16, 0.9), 'a timber coal bin with a back and sides 0.95 high, a low slatted front and coal heaped above it, a shovel leaning on one side; '
            'the back goes against a wall (-z) and the open front is +z')
def smithy_coal_bin(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.55, 0.0, -0.4), (0.55, 0.5, 0.4)), ('coal', (-0.5, 0.5, -0.38), (0.5, 0.9, 0.2)), ('oak_dark', (-0.55, 0.5, -0.4), (0.55, 0.95, -0.34)))
        return
    stream = Stream('smithy_coal_bin')
    # corner posts, the back and side boards, the low front boards slid between grooved posts
    for sx in (-1.0, 1.0):
        for z, h in ((-0.37, 0.95), (0.37, 0.95)):
            box(f, 'oak_dark', (sx * 0.5 - 0.05, 0.0, z - 0.04), (sx * 0.5 + 0.05, h, z + 0.04), bevel=0.006, grain=1)
    box(f, 'oak_weathered', (-0.55, 0.0, -0.4), (0.55, 0.06, 0.4), grain=0)
    for k in range(5):
        y0 = 0.06 + k * 0.178
        box(f, 'oak_weathered', (-0.45, y0, -0.4), (0.45, y0 + 0.17, -0.35), bevel=0.004, grain=0)
        for sx in (-1.0, 1.0):
            box(f, 'oak_weathered', (sx * 0.5 - 0.025, y0, -0.33), (sx * 0.5 + 0.025, y0 + 0.17, 0.33), bevel=0.004, grain=2)
    for k in range(3):
        y0 = 0.06 + k * 0.17
        box(f, 'oak_weathered', (-0.45, y0, 0.35), (0.45, y0 + 0.16, 0.4), bevel=0.004, grain=0)
    # the heap, lumpy and higher at the back, with lumps spilled over the front boards and on the floor
    blob(f, 'coal', (0.0, 0.5, -0.1), (0.46, 0.42, 0.3), columns=_count(f, 16, 10, 6), rows=_count(f, 8, 5, 3), flat=0.45, base=0.12, stream=stream.child('heap'), lump=0.1)
    if f.detail == 0:
        for k, (x, z, r) in enumerate(((-0.25, 0.3, 0.05), (0.1, 0.33, 0.06), (0.32, 0.28, 0.045), (-0.05, 0.44, 0.04), (0.2, 0.46, 0.035), (-0.38, 0.45, 0.03))):
            y = 0.45 if z < 0.4 and k < 3 else 0.0
            blob(f, 'coal', (x, y + r * 0.7, z), (r * 1.2, r * 0.8, r), columns=8, rows=4, stream=stream.child(k), lump=0.2, base=y, turn=k)
    _shovel(f, 0.32, 0.4, 0.3)


def _shovel(f: Frame, x: float, y: float, z: float) -> None:
    """A coal shovel with its blade at ``(x, y, z)`` in the heap, leaning back: a broad iron blade, an ash shaft and a D grip."""
    lean = Pose.about((1.0, 0.0, 0.0), -0.3, (x, y, z))
    pose = Pose(lean.origin, lean.rotation)
    prism(f, pose, 'iron_forged', [(-0.1, 0.0), (0.1, 0.0), (0.12, 0.2), (0.05, 0.3), (-0.05, 0.3), (-0.12, 0.2)], -0.004, 0.004, chamfer=0.003)
    rod(f, pose, 'ash_pale', [(0.0, 0.28, 0.0), (0.0, 0.72, 0.0)], 0.014, _count(f, 8, 5, 3))
    rod(f, pose, 'ash_pale', [(-0.07, 0.72, 0.0), (0.0, 0.78, 0.0), (0.07, 0.72, 0.0), (0.07, 0.64, 0.0)], 0.011, _count(f, 8, 5, 3), smooth=2)


# --- nail barrel ----------------------------------------------------------------------------------------------------

@furnishing('smithy_nail_barrel', (0.62, 0.82, 0.62), 'an open barrel 0.8 high half full of nails with three horseshoes hung on its rim; free-standing')
def smithy_nail_barrel(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.28, 0.0, -0.28), (0.28, 0.8, 0.28)))
        return
    cask(f, (0.0, 0.4, 0.0), 0.8, 0.3, 0.26, staves=_count(f, 16, 10, 6), hoops=(0.07, 0.2), hoop_width=0.04, iron='iron_forged', open_top=True, rows=_count(f, 6, 4, 2))
    lathe(f, 'iron_forged', (0.0, 0.66, 0.0), [(0.0, 0.0), (0.235, 0.0), (0.225, 0.03), (0.14, 0.075), (0.0, 0.09)], _count(f, 16, 10, 6))
    small = coarser(f, 2)
    flip = Pose.about((0.0, 0.0, 1.0), math.pi, (0.0, 0.0, 0.0)).rotation
    for a in (math.radians(50), math.radians(95), math.radians(140)):
        r = 0.2685
        turn = Pose.about((0.0, 1.0, 0.0), math.pi / 2 - a, (0.0, 0.0, 0.0)).rotation
        # the shoe hangs from the rim by its toe, flat against the staves
        horseshoe(small, Pose((r * math.cos(a), 0.74, r * math.sin(a)), turn @ flip), 1.0)


# --- chest ----------------------------------------------------------------------------------------------------------

@furnishing('smithy_chest', (1.06, 0.625, 0.55), 'an iron-bound oak chest for tools and small stock with a barrel-vaulted lid, straps over the lid and a hasp at the front (+z)')
def smithy_chest(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.47, 0.0, -0.25), (0.47, 0.62, 0.25)))
        return
    w, d, body, rise = 0.95, 0.52, 0.4, 0.22
    for sx in (-1.0, 1.0):
        box(f, 'oak_dark', (sx * (w / 2 - 0.035) - 0.035, 0.0, -d / 2), (sx * (w / 2 - 0.035) + 0.035, body, d / 2), bevel=0.006, grain=1)
    box(f, 'oak_mid', (-w / 2 + 0.07, 0.0, d / 2 - 0.03), (w / 2 - 0.07, body, d / 2), bevel=0.004, grain=0)
    box(f, 'oak_mid', (-w / 2 + 0.07, 0.0, -d / 2), (w / 2 - 0.07, body, -d / 2 + 0.03), bevel=0.004, grain=0)
    box(f, 'oak_weathered', (-w / 2 + 0.07, 0.0, -d / 2 + 0.03), (w / 2 - 0.07, 0.04, d / 2 - 0.03), grain=0)

    def lid(u: float, v: float) -> np.ndarray:
        a = math.pi * u
        return np.array([-w / 2 + w * v, body + rise * math.sin(a), (d / 2) * math.cos(a)])

    parametric(f, 'oak_mid', lid, _count(f, 14, 8, 4), 1, closed=False, want=lambda c, n: np.array([0.0, c[1] - body + 0.01, c[2]]))
    for x, sign in ((-w / 2, -1.0), (w / 2, 1.0)):
        end = [np.array([x, body + rise * math.sin(math.pi * k / 14), (d / 2) * math.cos(math.pi * k / 14)]) for k in range(15)]
        face(f, 'oak_dark', end, np.array([sign, 0.0, 0.0]), u_axis=(0.0, 0.0, 1.0), v_up=(0.0, 1.0, 0.0))
    # iron straps over the corners, over the lid and a hasp
    for x in (-0.3, 0.3):
        box(f, 'iron_forged', (x - 0.03, 0.0, d / 2), (x + 0.03, body, d / 2 + 0.008), bevel=0.002, grain=1)
        rod(f, WORLD, 'iron_forged', [(x, body, d / 2 + 0.004), (x, body + rise * 0.7, d / 2 * 0.72), (x, body + rise, 0.0), (x, body + rise * 0.7, -d / 2 * 0.72),
                                      (x, body, -d / 2 - 0.004)], 0.03, _count(f, 6, 4, 3), squash=0.18, smooth=2)
    box(f, 'iron_forged', (-0.04, body - 0.1, d / 2 + 0.002), (0.04, body + 0.02, d / 2 + 0.012), bevel=0.002, grain=1)
    box(f, 'brass', (-0.012, body - 0.05, d / 2 + 0.012), (0.012, body - 0.02, d / 2 + 0.02))
    for x, sign in ((-w / 2, -1.0), (w / 2, 1.0)):
        tube(f, 'iron_forged', [(x + sign * 0.01, 0.28, -0.05), (x + sign * 0.05, 0.28, -0.05), (x + sign * 0.05, 0.28, 0.05), (x + sign * 0.01, 0.28, 0.05)], 0.008, 4)


PIECES: tuple[str, ...] = (*smithy_hearth.PIECES, *smithy_floor.PIECES, *smithy_racks.PIECES, 'smithy_bench', 'smithy_coal_bin', 'smithy_nail_barrel', 'smithy_chest')
