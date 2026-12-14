"""The butcher's wall racks and heavy furniture: the knife rack, the joint rack, the work bench with its steelyard and the salting trough."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, face, furnishing, massing, nail, plank
from openglcontext_towns.heroes.trades.butcher_tools import (
    blade,
    cleaver,
    count,
    knife,
    oriented,
    place_coarser,
    rounded_block,
    s_hook,
    sausage_string,
    taper,
)
from openglcontext_towns.heroes.trades.shapes import lathe, parametric, ring, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = ('butcher_knife_rack', 'butcher_bench', 'butcher_salting_trough', 'butcher_joint_rack')


# ---------------------------------------------------------------------------------------------------------------------------------------
# knife rack
# ---------------------------------------------------------------------------------------------------------------------------------------

def _peg(f: Frame, x: float, y: float, z0: float, length: float) -> None:
    """An iron peg standing out of a board at ``z0`` toward +z, its end swollen into a head."""
    tube(f, 'iron_forged', [np.array([x, y, z0]), np.array([x, y, z0 + length * 0.75]), np.array([x, y, z0 + length])], [0.0055, 0.0048, 0.0075], count(f, 6, 4, 3))


def _bone_saw(f: Frame, z: float) -> None:
    """A frame saw lying on two pegs: a toothed blade under a wooden-posted frame, with a handle at its left end."""
    y = 0.122
    left, right = -0.22, 0.22
    plate = [(left, y), (right, y), (right, y + 0.028), (left, y + 0.028)]
    blade(f, 'steel_bright', (0.0, 0.0, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), plate, 0.0016)
    if f.detail == 0:
        teeth = 22
        for k in range(teeth):
            x0 = left + (right - left) * k / teeth
            x1 = left + (right - left) * (k + 1) / teeth
            face(f, 'steel_bright', [np.array([x0, y, z]), np.array([x1, y, z]), np.array([x1, y - 0.011, z])], np.array([0.0, 0.0, 1.0]))
    for x in (left + 0.006, right - 0.006):
        tube(f, 'oak_dark', [np.array([x, y + 0.002, z]), np.array([x, y + 0.095, z])], 0.0095, count(f, 6, 4, 3))
    tube(f, 'iron_forged', [np.array([left, y + 0.095, z]), np.array([right, y + 0.095, z])], 0.0045, 4)
    tube(f, 'oak_dark', [np.array([left - 0.005, y + 0.015, z]), np.array([left - 0.135, y + 0.015, z])], [0.0155, 0.0145], count(f, 7, 5, 3))
    if f.detail == 0:
        tube(f, 'hemp', [np.array([left + 0.006, y + 0.07, z - 0.003]), np.array([right - 0.006, y + 0.07, z - 0.003])], 0.0016, 3, caps=False)


@furnishing('butcher_knife_rack', (1.02, 0.62, 0.12), 'a wall rack: an oak board with a rail of iron pegs from which a butcher\'s knife, a boning knife, a skinning knife, two cleavers, '
            'a sharpening steel and a mallet hang, a bone saw lying on two pegs below; the back is at -z against the wall and the origin is at the lower edge')
def knife_rack(f: Frame) -> None:
    w, h = 0.5, 0.62
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-w, 0.0, -0.065), (w, h, -0.035)), ('oak_dark', (-w, 0.5, -0.035), (w, 0.545, -0.003)), ('steel_bright', (-0.46, 0.22, 0.015), (0.2, 0.42, 0.03)),
                ('steel_bright', (-0.34, 0.12, 0.015), (0.22, 0.21, 0.03)))
        return
    box(f, 'oak_weathered', (-w, 0.0, -0.06), (w, h, -0.035), bevel=0.004, grain=0)
    for y in (h - 0.02, 0.02):
        box(f, 'oak_dark', (-w - 0.01, y - 0.02, -0.066), (w + 0.01, y + 0.02, -0.03), bevel=0.004, grain=0)
    box(f, 'oak_dark', (-w + 0.005, 0.5, -0.035), (w - 0.005, 0.545, -0.003), bevel=0.004, grain=0)
    plane = 0.026
    for x in (-0.405, -0.285, -0.165, -0.04, 0.1, 0.24, 0.39):
        _peg(f, x, 0.522, -0.003, 0.06)
    # knives hang by the end of the handle, blade down; the handle is 0.115 long and its end holds the peg
    for x, kind in ((-0.405, 'butcher'), (-0.285, 'boning'), (-0.165, 'skinning')):
        knife(f, (x - 0.012, 0.42, plane), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), kind)
    # cleavers hang from the hole at the end of the handle, blade down
    for x in (-0.04, 0.1):
        cleaver(f, (x - 0.08, 0.388, plane), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), length=0.17, height=0.095, handle=0.13, rise=0.0)
    # the sharpening steel: a grip with a brass guard and a long blued rod
    sx = 0.24
    tube(f, 'oak_dark', [np.array([sx, 0.518, plane]), np.array([sx, 0.415, plane])], [0.0125, 0.0135], count(f, 7, 5, 3))
    tube(f, 'brass', [np.array([sx, 0.416, plane]), np.array([sx, 0.408, plane])], 0.0185, count(f, 9, 6, 4))
    tube(f, 'steel_blued', [np.array([sx, 0.408, plane]), np.array([sx, 0.13, plane])], [0.0075, 0.0055], count(f, 7, 5, 3))
    # the mallet: a banded head on a long handle
    mx = 0.39
    tube(f, 'oak_mid', [np.array([mx, 0.52, plane]), np.array([mx, 0.2, plane])], 0.0125, count(f, 7, 5, 3))
    box(f, 'oak_mid', (mx - 0.05, 0.14, plane - 0.03), (mx + 0.05, 0.215, plane + 0.03), bevel=0.006, grain=0)
    for x in (mx - 0.045, mx + 0.033):
        box(f, 'iron_forged', (x, 0.138, plane - 0.032), (x + 0.012, 0.217, plane + 0.032), bevel=0.002, grain=1)
    _bone_saw(f, plane)
    for x in (-0.17, 0.17):
        _peg(f, x, 0.112, -0.003, 0.045)


# ---------------------------------------------------------------------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------------------------------------------------------------------

BENCH_TOP = 0.88


def _steelyard(f: Frame, hook: np.ndarray) -> None:
    """A steelyard hung from ``hook`` by its fulcrum: a short arm ending in a meat hook and a long graduated arm with a sliding brass poise."""
    pivot = hook + np.array([0.0, -0.05, 0.0])
    tilt = 0.05
    long_end = pivot + np.array([-0.46 * math.cos(tilt), 0.46 * math.sin(tilt), 0.0])
    short_end = pivot + np.array([0.1 * math.cos(tilt), -0.1 * math.sin(tilt), 0.0])
    tube(f, 'iron_forged', [short_end, pivot, long_end], [0.0085, 0.0095, 0.0055], count(f, 6, 4, 3), squash=1.0)
    ring(f, 'iron_forged', pivot + np.array([0.0, 0.026, 0.0]), 0.02, 0.003, axis='z', sides=4, segments=count(f, 10, 6, 4))
    if f.detail >= 2:
        return
    # graduations: small brass studs along the long arm
    if f.detail == 0:
        for k in range(1, 9):
            p = pivot + (long_end - pivot) * (k / 9.5)
            box(f, 'brass', p + np.array([-0.0015, 0.006, -0.005]), p + np.array([0.0015, 0.0105, 0.005]), grain=1)
    poise_at = pivot + (long_end - pivot) * 0.55
    lathe(f, 'brass', poise_at + np.array([0.0, -0.075, 0.0]), [(0.0, 0.0), (0.02, 0.0), (0.026, 0.02), (0.02, 0.05), (0.01, 0.065), (0.008, 0.075), (0.0, 0.075)], count(f, 12, 8, 5), crease=50.0)
    tube(f, 'iron_forged', [poise_at + np.array([0.0, -0.003, 0.0]), poise_at + np.array([0.0, 0.009, 0.0])], 0.0035, 4)
    # the meat hook on a short chain
    hook_top = short_end + np.array([0.0, -0.012, 0.0])
    path = [hook_top, hook_top + np.array([0.0, -0.06, 0.0])]
    arc_points = [hook_top + np.array([0.0, -0.06 - 0.022 * math.sin(t), 0.022 * (1 - math.cos(t))]) for t in np.linspace(0.0, 3.6, count(f, 8, 5, 3))]
    tube(f, 'iron_forged', path + arc_points[1:], 0.0035, count(f, 5, 4, 3), caps=True)


@furnishing('butcher_bench', (1.5, 1.52, 0.78), 'a heavy plank work bench 0.88 m high with a lower shelf and a cleaver stuck in its top; a post at the back right carries an arm over '
            'the bench with a steelyard hanging from an iron ring; stands free, front toward +z')
def bench(f: Frame) -> None:
    w, d = 0.75, 0.39
    top = BENCH_TOP
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w, top - 0.07, -d), (w, top, d)), ('oak_dark', (-0.7, 0.0, -0.33), (-0.58, top - 0.07, -0.21)), ('oak_dark', (0.58, 0.0, 0.21), (0.7, top - 0.07, 0.33)),
                ('oak_dark', (-0.7, 0.0, 0.21), (-0.58, top - 0.07, 0.33)), ('oak_dark', (0.58, 0.0, -0.33), (0.7, top - 0.07, -0.21)),
                ('oak_dark', (0.6, top, -0.34), (0.7, 1.5, -0.24)), ('oak_dark', (0.6, 1.45, -0.34), (0.7, 1.5, 0.2)), ('steel_bright', (0.2, 1.3, 0.14), (0.7, 1.38, 0.18)))
        return
    # the top: three thick planks along x, worn pale along the front edge where the butcher leans
    worn = [(-0.5, -0.1), (0.2, 0.5)]
    for k, (z0, z1) in enumerate(((-d, -0.13), (-0.13, 0.13), (0.13, d))):
        plank(f, 'oak_mid' if k != 1 else 'oak_red', -w, w, top - 0.075, top, z0 + 0.002, z1 - 0.002, cup=0.0025, chamfer=0.008, worn=worn if k == 2 else (), worn_back=k == 0)
    # legs and the frame under the top
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_dark', (sx * 0.65 - 0.06, 0.0, sz * 0.28 - 0.06), (sx * 0.65 + 0.06, top - 0.075, sz * 0.28 + 0.06), bevel=0.007, grain=1)
        box(f, 'oak_dark', (sx * 0.65 - 0.035, 0.2, -0.28), (sx * 0.65 + 0.035, 0.27, 0.28), bevel=0.005, grain=2)
    for sz in (-1, 1):
        box(f, 'oak_dark', (-0.65, top - 0.17, sz * 0.28 - 0.03), (0.65, top - 0.075, sz * 0.28 + 0.03), bevel=0.005, grain=0)
        box(f, 'oak_dark', (-0.65, 0.2, sz * 0.28 - 0.03), (0.65, 0.27, sz * 0.28 + 0.03), bevel=0.005, grain=0)
    for k in range(3):
        z0 = -0.29 + k * 0.2
        box(f, 'oak_weathered', (-0.66, 0.27, z0), (0.66, 0.295, z0 + 0.19), bevel=0.003, grain=0)
    # the gallows post at the back right, its arm braced, and the iron ring the steelyard hangs from
    px, pz = 0.65, -0.28
    box(f, 'oak_dark', (px - 0.045, top - 0.075, pz - 0.045), (px + 0.045, 1.52, pz + 0.045), bevel=0.006, grain=1)
    box(f, 'oak_dark', (px - 0.04, 1.44, pz - 0.04), (px + 0.04, 1.52, 0.18), bevel=0.006, grain=2)
    bar(f, 'oak_dark', (px, 1.1, pz + 0.045), (px, 1.44, pz + 0.38), 0.045, 0.06, bevel=0.004, up=(1.0, 0.0, 0.0))
    nail(f, (px, 1.5, pz + 0.046), size=0.02)
    ring(f, 'iron_forged', (px, 1.405, 0.15), 0.025, 0.0035, axis='x', sides=4, segments=count(f, 12, 7, 5))
    _steelyard(f, np.array([px, 1.365, 0.15]))
    cleaver(f, (-0.4, top - 0.025, 0.12), (math.cos(0.3), 0.0, math.sin(0.3)), (0.0, 1.0, 0.0), rise=0.5)


# ---------------------------------------------------------------------------------------------------------------------------------------
# salting trough
# ---------------------------------------------------------------------------------------------------------------------------------------

def _salt(f: Frame, x0: float, x1: float, z0: float, z1: float, level: float) -> None:
    """A heap of coarse salt filling the trough from ``x0`` to ``x1`` and ``z0`` to ``z1`` at about ``level``, drifted into low mounds."""
    stream = Stream('butcher_trough_salt')
    waves = [(stream.uniform(3.0, 7.0), stream.uniform(3.0, 7.0), stream.uniform(0.0, 6.28), stream.uniform(0.0, 6.28)) for _ in range(3)]

    def shape(u: float, v: float) -> np.ndarray:
        x, z = x0 + (x1 - x0) * u, z0 + (z1 - z0) * v
        edge = min(u, 1 - u, v * 1.4, (1 - v) * 1.4)
        bump = sum(math.sin(a * u + p) * math.sin(b * v + q) for a, b, p, q in waves) * 0.006
        return np.array([x, level + (bump + 0.012) * min(1.0, edge * 6.0), z])

    parametric(f, 'flour', shape, count(f, 24, 12, 4), count(f, 6, 4, 1), closed=False, want=lambda c, n: np.array([0.0, 1.0, 0.0]), mapping='top')


@furnishing('butcher_salting_trough', (1.4, 0.95, 0.6), 'a planked trough 0.8 m high on four legs, a bed of salt in it with two sides of pork lying in it under a boarded weight; a drain '
            'hole and wooden spout at the left end; stands free, long side toward +z')
def salting_trough(f: Frame) -> None:
    w, d = 0.65, 0.29
    rim, floor_y = 0.8, 0.56
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-w, floor_y, -d), (w, rim, d)), ('oak_dark', (-0.6, 0.0, -0.26), (-0.5, floor_y, -0.16)), ('oak_dark', (0.5, 0.0, 0.16), (0.6, floor_y, 0.26)),
                ('oak_dark', (-0.6, 0.0, 0.16), (-0.5, floor_y, 0.26)), ('oak_dark', (0.5, 0.0, -0.26), (0.6, floor_y, -0.16)), ('flour', (-0.6, rim - 0.05, -0.24), (0.6, rim - 0.04, 0.24)),
                ('oak_dark', (-0.75, 0.55, -0.04), (-0.65, 0.62, 0.04)))
        return
    t = 0.032
    # the shell: floor, two long boards each side and the end boards
    box(f, 'oak_weathered', (-w, floor_y, -d), (w, floor_y + t, d), bevel=0.004, grain=0)
    for z0, z1 in ((-d, -d + t), (d - t, d)):
        box(f, 'oak_weathered', (-w, floor_y + t, z0), (w, floor_y + t + 0.12, z1), bevel=0.004, grain=0)
        box(f, 'oak_mid', (-w, floor_y + t + 0.12, z0), (w, rim, z1), bevel=0.004, grain=0)
    for x0, x1 in ((-w, -w + t), (w - t, w)):
        box(f, 'oak_weathered', (x0, floor_y + t, -d + t), (x1, rim, d - t), bevel=0.004, grain=1)
    # iron straps round both ends hold the boards together
    for sx in (-1, 1):
        x = sx * (w - 0.1)
        box(f, 'iron_forged', (x - 0.02, floor_y - 0.006, -d - 0.006), (x + 0.02, rim, -d), bevel=0.002, grain=1)
        box(f, 'iron_forged', (x - 0.02, floor_y - 0.006, d), (x + 0.02, rim, d + 0.006), bevel=0.002, grain=1)
        box(f, 'iron_forged', (x - 0.02, floor_y - 0.006, -d - 0.006), (x + 0.02, floor_y, d + 0.006), bevel=0.002, grain=2)
        for z in (-d - 0.007, d + 0.007):
            nail(f, (x, rim - 0.05, z), size=0.014)
            nail(f, (x, floor_y + 0.06, z), size=0.014)
    # legs and the bearers they carry the trough on
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_dark', (sx * 0.52 - 0.045, 0.0, sz * 0.2 - 0.045), (sx * 0.52 + 0.045, floor_y, sz * 0.2 + 0.045), bevel=0.006, grain=1)
        box(f, 'oak_dark', (sx * 0.52 - 0.04, floor_y - 0.07, -0.25), (sx * 0.52 + 0.04, floor_y, 0.25), bevel=0.004, grain=2)
        box(f, 'oak_dark', (sx * 0.52 - 0.03, 0.18, -0.2), (sx * 0.52 + 0.03, 0.24, 0.2), bevel=0.004, grain=2)
    box(f, 'oak_dark', (-0.52, 0.18, -0.03), (0.52, 0.24, 0.03), bevel=0.004, grain=0)
    # the drain at the left end: a spout through the end board and a dark hole in the floor
    box(f, 'plain_dark', (-w + t, floor_y + t, -0.025), (-w + t + 0.04, floor_y + t + 0.002, 0.025), grain=0)
    box(f, 'oak_dark', (-w - 0.1, floor_y + 0.012, -0.03), (-w, floor_y + 0.06, 0.03), bevel=0.004, grain=0)
    # salt and the meat in it
    salt = rim - 0.075
    _salt(f, -w + t, w - t, -d + t, d - t, salt)
    for x, turn, length in ((-0.27, 0.08, 0.3), (0.3, -0.1, 0.27)):
        rounded_block(f, 'fat', (x, salt + 0.02, 0.0), (length, 0.034, 0.13), roundness=0.22, columns=count(f, 14, 8, 4), rows=count(f, 7, 4, 2), turn=turn, base=salt - 0.012)
        rounded_block(f, 'meat_raw', (x, salt + 0.047, 0.0), (length - 0.012, 0.022, 0.108), roundness=0.2, columns=count(f, 14, 8, 4), rows=count(f, 6, 4, 2), turn=turn)
    # a boarded weight on the nearer side: a board and a stone
    box(f, 'oak_mid', (0.03, salt + 0.09, -0.15), (0.58, salt + 0.108, 0.15), bevel=0.004, grain=0)
    rounded_block(f, 'stone_granite', (0.3, salt + 0.108, 0.0), (0.1, 0.06, 0.09), roundness=0.3, columns=count(f, 12, 8, 4), rows=count(f, 7, 4, 2), base=salt + 0.108, turn=0.2)


# ---------------------------------------------------------------------------------------------------------------------------------------
# joint rack
# ---------------------------------------------------------------------------------------------------------------------------------------

POLE_Y = 0.62


def _leg_hanging(f: Frame, x: float, z: float, top: float, stream: Stream) -> None:
    """A leg of mutton hung by a cord from ``top`` with its shank bone down: a fat meaty end tapering to the knuckle."""
    cord = 0.08
    tube(f, 'hemp', [np.array([x, top + 0.005, z]), np.array([x, top - cord, z])], 0.0045, 3, caps=False)
    length = 0.34
    mid = top - cord - length / 2 + 0.02

    def profile(t: float) -> float:
        # t runs from the shank end (0) to the haunch (1)
        return (math.sin(math.pi * min(max(t, 0.0), 1.0)) ** 0.5) * (0.28 + 0.72 * min(1.0, t * 1.4) ** 1.2)

    taper(f, 'meat_raw', (x, mid, z), (length / 2, 0.065, 0.055), profile, columns=count(f, 10, 7, 4), rows=count(f, 10, 6, 3), stream=stream, lump=0.05, turn=0.0)


def _bacon_flitch(f: Frame, x: float, z: float, top: float) -> None:
    """A smoked side of bacon hung from a cord at ``top``: a rind back, a fat edge and streaked meat, standing on its edge."""
    tube(f, 'hemp', [np.array([x, top + 0.005, z]), np.array([x, top - 0.06, z])], 0.0045, 3, caps=False)
    rounded_block(f, 'rind', (x, top - 0.06 - 0.2, z), (0.12, 0.2, 0.014), roundness=0.3, columns=count(f, 12, 8, 4), rows=count(f, 8, 4, 2))
    rounded_block(f, 'fat', (x, top - 0.06 - 0.205, z + 0.012), (0.115, 0.192, 0.011), roundness=0.3, columns=count(f, 12, 8, 4), rows=count(f, 8, 4, 2))
    rounded_block(f, 'ham', (x, top - 0.06 - 0.21, z + 0.021), (0.095, 0.17, 0.009), roundness=0.3, columns=count(f, 12, 8, 4), rows=count(f, 8, 4, 2))


@furnishing('butcher_joint_rack', (1.26, 0.75, 0.225), 'a wall rack of two oak boards with a round pole on iron brackets, hung with two hams, a leg of mutton, a side of bacon and a string of '
            'sausages from S-hooks; the back is at -z against the wall and the origin is under the lowest hanging joint, 0.75 m under the top of the board')
def joint_rack(f: Frame) -> None:
    w = 0.62
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-w, 0.44, -0.15), (w, 0.74, -0.12)), ('oak_dark', (-w, 0.6, -0.12), (w, 0.64, 0.02)), ('ham', (-0.7, 0.0, -0.1), (-0.3, 0.5, 0.0)),
                ('meat_raw', (0.1, 0.2, -0.08), (0.5, 0.5, 0.04)))
        return
    board_z = -0.15
    box(f, 'oak_weathered', (-w, POLE_Y - 0.18, board_z), (w, POLE_Y + 0.12, board_z + 0.03), bevel=0.004, grain=0)
    box(f, 'oak_dark', (-w - 0.01, POLE_Y - 0.185, board_z - 0.005), (w + 0.01, POLE_Y - 0.145, board_z + 0.04), bevel=0.004, grain=0)
    box(f, 'oak_dark', (-w - 0.01, POLE_Y + 0.085, board_z - 0.005), (w + 0.01, POLE_Y + 0.125, board_z + 0.04), bevel=0.004, grain=0)
    pole_z = -0.02
    for sx in (-1, 1):
        x = sx * (w - 0.04)
        bar(f, 'iron_forged', (x, POLE_Y - 0.01, board_z + 0.03), (x, POLE_Y - 0.01, pole_z), 0.025, 0.01, bevel=0.0015, up=(1.0, 0.0, 0.0))
        box(f, 'iron_forged', (x - 0.013, POLE_Y - 0.02, board_z + 0.03), (x + 0.013, POLE_Y + 0.02, board_z + 0.036), bevel=0.0015, grain=1)
        nail(f, (x, POLE_Y + 0.008, board_z + 0.04), size=0.013)
    tube(f, 'oak_weathered', [np.array([-w + 0.02, POLE_Y, pole_z]), np.array([w - 0.02, POLE_Y, pole_z])], 0.03, count(f, 10, 6, 4))
    stream = Stream('butcher_joint_rack')
    hooks = ((-0.48, 'ham'), (-0.2, 'leg'), (0.08, 'ham'), (0.34, 'flitch'))
    for x, load in hooks:
        hang = s_hook(f, (x, POLE_Y, pole_z), 0.1)
        if load == 'ham':
            tube(f, 'hemp', [np.array([hang[0], hang[1] + 0.01, hang[2]]), np.array([hang[0], hang[1] - 0.1, hang[2]])], 0.0045, 3, caps=False)
            place_coarser(f, 'ham', (hang[0], hang[1] - 0.1 + 0.03, hang[2]), length=0.4, anchor='top', **oriented('ham', 'y'))
        elif load == 'leg':
            _leg_hanging(f, hang[0], hang[2], hang[1] + 0.02, stream)
        else:
            _bacon_flitch(f, hang[0], hang[2], hang[1] + 0.02)
    sausage_string(f, [(0.5, POLE_Y - 0.03, pole_z), (0.54, POLE_Y - 0.22, pole_z), (0.6, POLE_Y - 0.03, pole_z)], 4, 0.024)
