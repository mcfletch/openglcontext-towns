"""The potter's props: kick wheel, kiln, shelves, drying rack and boards, clay bin, wedging table and glaze tub."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, extrude, furnishing, massing, plank, revolve
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.trades.potter_parts import curve, thrown
from openglcontext_towns.heroes.trades.potter_props_parts import bevel, draped_cloth, greenware
from openglcontext_towns.heroes.trades.shapes import arc, blob, lathe, profile_arc, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'SHELVES']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = (
    'potter_kick_wheel', 'potter_kiln', 'potter_shelves', 'potter_drying_rack', 'potter_drying_boards', 'potter_clay_bin',
    'potter_wedging_table', 'potter_glaze_tub',
)

#: The shelf boards of each piece that has them: name to ``(y, x0, z0, x1, z1)``, the height of the board's top and its rectangle, in the piece's frame.
SHELVES: dict[str, list[tuple[float, float, float, float, float]]] = {
    'potter_shelves': [(0.4, -0.78, -0.17, 0.78, 0.2), (0.84, -0.78, -0.17, 0.78, 0.2), (1.28, -0.78, -0.17, 0.78, 0.2), (1.72, -0.78, -0.17, 0.78, 0.2)],
    'potter_drying_rack': [(0.32, -0.66, -0.26, 0.66, 0.26), (0.7, -0.66, -0.26, 0.66, 0.26), (1.08, -0.66, -0.26, 0.66, 0.26), (1.46, -0.66, -0.26, 0.66, 0.26)],
}


# --- the wheel ---------------------------------------------------------------------------------------------------------


@furnishing('potter_kick_wheel', (0.89, 1.03, 1.15), 'a timber kick wheel: a stone flywheel at the bottom on a shaft that turns a wheel head inside a splash pan, a seat at the front, a half-thrown pot on the head; the potter sits on the +z side')
def potter_kick_wheel(f: Frame) -> None:
    bev = bevel(f)
    fx, fz = 0.4, 0.38
    head_y = 0.8
    centre = (0.0, 0.0, -0.1)
    if f.detail >= 2:
        massing(f, ('oak_mid', (-fx, 0.0, -fz - 0.1), (fx, 0.72, fz - 0.1)), ('oak_mid', (-0.22, 0.0, 0.3), (0.22, 0.5, 0.72)))
        lathe(f, 'oak_dark', centre, [(0.31, 0.72), (0.31, 0.83), (0.0, 0.83)], 6)
        return
    ox, oz = centre[0], centre[2]
    # a frame of sills, posts and top rails, with a plank deck the splash pan sits in
    for sx in (-1, 1):
        box(f, 'oak_dark', (ox + sx * fx - 0.045, 0.0, oz - fz - 0.05), (ox + sx * fx + 0.045, 0.08, oz + fz + 0.05), bevel=bev, grain=2)
        for sz in (-1, 1):
            box(f, 'oak_mid', (ox + sx * fx - 0.035, 0.08, oz + sz * fz - 0.035), (ox + sx * fx + 0.035, 0.7, oz + sz * fz + 0.035), bevel=bev, grain=1)
        box(f, 'oak_mid', (ox + sx * fx - 0.035, 0.62, oz - fz), (ox + sx * fx + 0.035, 0.7, oz + fz), bevel=bev, grain=2)
    for sz in (-1, 1):
        box(f, 'oak_dark', (ox - fx, 0.0, oz + sz * fz - 0.04), (ox + fx, 0.07, oz + sz * fz + 0.04), bevel=bev, grain=0)
        box(f, 'oak_mid', (ox - fx, 0.62, oz + sz * fz - 0.035), (ox + fx, 0.7, oz + sz * fz + 0.035), bevel=bev, grain=0)
    box(f, 'oak_weathered', (ox - fx, 0.7, oz - fz), (ox - 0.34, 0.725, oz + fz), bevel=bev, grain=2)
    box(f, 'oak_weathered', (ox + 0.34, 0.7, oz - fz), (ox + fx, 0.725, oz + fz), bevel=bev, grain=2)
    box(f, 'oak_weathered', (ox - 0.34, 0.7, oz - fz), (ox + 0.34, 0.725, oz - 0.32), bevel=bev, grain=0)
    box(f, 'oak_weathered', (ox - 0.34, 0.7, oz + 0.32), (ox + 0.34, 0.725, oz + fz), bevel=bev, grain=0)
    # diagonal braces in the end frames
    for sx in (-1, 1):
        bar(f, 'oak_mid', (ox + sx * fx, 0.1, oz - fz + 0.04), (ox + sx * fx, 0.6, oz - 0.1), 0.04, 0.03, bevel=bev)
    # the stone flywheel on the shaft, and the shaft to the wheel head
    sides = 28 if f.detail == 0 else 16
    lathe(f, 'stone_warm', (ox, 0.1, oz), [(0.0, 0.0), (0.34, 0.0), (0.36, 0.015), (0.37, 0.045), (0.36, 0.075), (0.3, 0.085), (0.1, 0.09), (0.0, 0.09)], sides)
    lathe(f, 'oak_dark', (ox, 0.02, oz), [(0.03, 0.0), (0.03, 0.1), (0.04, 0.12), (0.03, 0.14), (0.026, head_y - 0.02), (0.0, head_y - 0.02)], 8 if f.detail == 0 else 5)
    box(f, 'iron_forged', (ox - 0.06, 0.0, oz - 0.06), (ox + 0.06, 0.03, oz + 0.06), bevel=0.003 if f.detail == 0 else 0.0, grain=0)
    # the splash pan, a wooden tub round the head with a collar in the middle
    pan = [(0.15, 0.0), (0.31, 0.0), (0.31, 0.11), (0.294, 0.11), (0.294, 0.025), (0.17, 0.025), (0.17, 0.085), (0.155, 0.085), (0.155, 0.0)]
    lathe(f, 'oak_weathered', (ox, 0.725, oz), pan, sides)
    # the wheel head, and a pot half-thrown on it: a tall wall drawn up, the mouth still wide
    lathe(f, 'terracotta', (ox, head_y, oz), [(0.0, 0.0), (0.145, 0.0), (0.15, 0.02), (0.14, 0.032), (0.0, 0.032)], sides)
    outline = curve([(0.055, 0.0), (0.085, 0.03), (0.082, 0.09), (0.06, 0.15), (0.048, 0.19)], 2 if f.detail == 0 else 1)
    thrown(f, (ox, head_y + 0.03, oz), outline, 'clay_wet', 'clay_wet', wall=0.012, depth=0.07, columns=16 if f.detail == 0 else 8)
    # the seat: a plank on two legs bolted to the frame, with a worn dip
    plank(f, 'oak_mid', -0.24, 0.24, 0.46, 0.5, oz + fz + 0.02, oz + fz + 0.34, cup=0.004, worn=[(-0.1, 0.1)])
    for sx in (-1, 1):
        box(f, 'oak_mid', (sx * 0.2 - 0.03, 0.0, oz + fz + 0.1), (sx * 0.2 + 0.03, 0.46, oz + fz + 0.16), bevel=bev, grain=1)
        bar(f, 'oak_mid', (sx * 0.2, 0.38, oz + fz + 0.13), (sx * fx * 0.9, 0.5, oz + fz - 0.02), 0.04, 0.03, bevel=bev)
    # a sponge, a wire and a rib on the rim of the pan
    blob(f, 'cloth_undyed_wool', (ox + 0.26, 0.84, oz + 0.12), (0.035, 0.022, 0.03), columns=8, rows=4, stream=Stream('sponge'), lump=0.2, base=0.835)
    tube(f, 'steel_bright', [np.array([ox - 0.3, 0.84, oz + 0.14]), np.array([ox - 0.2, 0.835, oz + 0.2])], 0.002, 3)


# --- the kiln ------------------------------------------------------------------------------------------------------------


@furnishing('potter_kiln', (1.83, 1.94, 2.04), 'a domed brick kiln bound with iron hoops, with a stoking mouth and a loading door in a front porch showing stacked pots, a spy hole in the dome and a flue stack on top; stands free or backs onto a wall (-z)')
def potter_kiln(f: Frame) -> None:
    bev = bevel(f)
    cz = -0.1
    dome = [(0.86, 0.0), (0.86, 0.5), *profile_arc(0.86, 0.95, 0.0, math.radians(79), 8 if f.detail == 0 else 4, y0=0.5)[1:]]
    sides = 28 if f.detail == 0 else 14
    if f.detail >= 2:
        lathe(f, 'brick_oven', (0.0, 0.0, cz), [(0.86, 0.0), (0.86, 0.5), (0.6, 1.1), (0.17, 1.43), (0.0, 1.43)], 8)
        massing(f, ('brick_oven', (-0.5, 0.0, 0.45), (0.5, 1.15, 1.0)), ('brick_sooted', (-0.17, 1.4, cz - 0.17), (0.17, 1.95, cz + 0.17)))
        return
    lathe(f, 'brick_oven', (0.0, 0.0, cz), dome, sides)
    # the flue: a brick stack with a rim, set in the crown
    top_y = dome[-1][1]
    r_top = dome[-1][0]
    lathe(f, 'brick_sooted', (0.0, top_y - 0.04, cz), [(r_top + 0.03, 0.0), (r_top + 0.03, 0.04), (0.17, 0.18), (0.15, 0.5), (0.18, 0.52), (0.18, 0.55), (0.12, 0.55), (0.12, 0.45)], 12 if f.detail == 0 else 7)
    # iron hoops binding the dome
    for y, r in ((0.12, 0.865), (0.44, 0.868)):
        lathe(f, 'iron_forged', (0.0, y, cz), [(r, 0.0), (r + 0.016, 0.0), (r + 0.016, 0.045), (r, 0.045)], sides)
    # the porch: a brick block against the dome's front with a stoking mouth below and a loading door above
    pz0, pz1 = 0.45, 1.0
    for sx in (-1, 1):
        lo, hi = sorted((sx * 0.5, sx * 0.28))
        box(f, 'brick_oven', (lo, 0.0, pz0), (hi, 1.12, pz1), bevel=bev, grain=1)
        lo, hi = sorted((sx * 0.28, sx * 0.2))
        box(f, 'brick_oven', (lo, 0.0, pz0), (hi, 0.52, pz1), bevel=bev, grain=1)
    box(f, 'brick_oven', (-0.28, 0.38, pz0), (0.28, 0.5, pz1), bevel=bev, grain=0)
    box(f, 'brick_oven', (-0.5, 1.0, pz0), (0.5, 1.12, pz1), bevel=bev, grain=0)
    box(f, 'brick_sooted', (-0.56, 1.12, pz0), (0.56, 1.18, pz1 + 0.06), bevel=bev, grain=0)
    bar(f, 'iron_forged', (-0.34, 0.52, pz1 + 0.004), (0.34, 0.52, pz1 + 0.004), 0.05, 0.03, bevel=0.003 if f.detail == 0 else 0.0)
    bar(f, 'iron_forged', (-0.34, 0.99, pz1 + 0.004), (0.34, 0.99, pz1 + 0.004), 0.06, 0.03, bevel=0.003 if f.detail == 0 else 0.0)
    # inside the stoking mouth: a bed of embers; inside the door: shelves of stone slabs on posts, with pots on them
    box(f, 'soot', (-0.2, 0.0, pz0), (0.2, 0.38, pz0 + 0.03), grain=0)
    box(f, 'coal', (-0.2, 0.0, pz0 + 0.03), (0.2, 0.05, pz1), grain=0)
    stream = Stream('potter_kiln')
    for k in range(5 if f.detail == 0 else 2):
        blob(f, 'embers' if k % 2 == 0 else 'coal', (-0.14 + 0.07 * k, 0.06, 0.75 + 0.06 * math.sin(k * 2.0)), (0.04, 0.022, 0.035), columns=6, rows=3,
             stream=stream.child(k), lump=0.2, base=0.045)
    box(f, 'soot', (-0.28, 0.5, pz0), (0.28, 1.0, pz0 + 0.03), grain=0)
    for tier in (0.58, 0.8):
        box(f, 'stone_warm', (-0.26, tier - 0.025, pz0 + 0.03), (0.26, tier, pz1 - 0.04), bevel=0.0, grain=0)
        for x in (-0.22, 0.22):
            box(f, 'stone_dark', (x - 0.02, tier - 0.1 if tier > 0.7 else 0.5, pz1 - 0.1), (x + 0.02, tier - 0.025, pz1 - 0.06), grain=1)
    for k, (x, kind) in enumerate(((-0.14, 'jar'), (0.14, 'pot'), (-0.14, 'cup'), (0.14, 'bowl'))):
        tier = 0.58 if k < 2 else 0.8
        greenware(f, (x, tier, 0.78), kind, scale=0.95, material='terracotta')
    # the spy hole, a brick boss on the dome with a dark eye
    normal = np.array([0.77, 0.64, 0.0])
    surface = np.array([0.66, 1.11, cz])
    revolve(f, 'brick_sooted', surface - normal * 0.03, [(0.075, 0.0), (0.075, 0.06), (0.03, 0.06), (0.03, 0.03)], 8, axis=normal)
    revolve(f, 'soot', surface + normal * 0.028, [(0.03, 0.0), (0.0, 0.0)], 8, axis=normal)
    # a stack of split wood against the dome
    for k in range(3):
        box(f, 'oak_weathered', (-0.95, k * 0.13, 0.55), (-0.62, 0.12 + k * 0.13, 0.99), bevel=bev, grain=2)


# --- shelves and racks ---------------------------------------------------------------------------------------------------


@furnishing('potter_shelves', (1.74, 1.95, 0.45), 'a wall unit of four deep shelves for glazed ware with scalloped side boards and a rail of pegs along the top; the back is at the wall, the shelf boards are listed in SHELVES')
def potter_shelves(f: Frame) -> None:
    bev = bevel(f)
    hx, back, front = 0.84, -0.2, 0.22
    if f.detail >= 2:
        massing(f, ('oak_mid', (-hx, 0.0, back), (-hx + 0.025, 1.95, front)), ('oak_mid', (hx - 0.025, 0.0, back), (hx, 1.95, front)))
        for y, x0, z0, x1, z1 in SHELVES['potter_shelves']:
            massing(f, ('oak_weathered', (x0, y - 0.04, z0), (x1, y, z1)))
        massing(f, ('oak_weathered', (-hx, 0.0, back), (hx, 1.95, back + 0.03)))
        return
    # side boards of a scalloped profile, drawn in (z, y) and extruded along x
    side = [(back, 0.0), (front, 0.0), (front, 0.08), (front - 0.07, 0.16), (front - 0.07, 1.82), (front, 1.9), (front, 1.95), (back, 1.95)]
    if f.detail >= 1:
        side = [(back, 0.0), (front, 0.0), (front, 1.95), (back, 1.95)]
    for sx in (-1, 1):
        x = sx * hx
        extrude(f, 'oak_mid', side, (x - 0.025 if sx > 0 else x, 0.0, 0.0), (0, 0, 1), (0, 1, 0), (0.025, 0, 0))
    for k in range(7 if f.detail == 0 else 4):
        box(f, 'oak_weathered' if k % 2 else 'oak_mid', (-hx + k * (2 * hx) / (7 if f.detail == 0 else 4) + 0.001, 0.0, back), (-hx + (k + 1) * (2 * hx) / (7 if f.detail == 0 else 4) - 0.001, 1.95, back + 0.02), bevel=0.002 if f.detail == 0 else 0.0, grain=1)
    for y, x0, z0, x1, z1 in SHELVES['potter_shelves']:
        plank(f, 'oak_weathered', x0 - 0.02, x1 + 0.02, y - 0.04, y, z0 + 0.0, z1 + 0.0, cup=0.002, chamfer=0.01, worn=[(-0.5, -0.2), (0.3, 0.6)])
        box(f, 'oak_dark', (x0 - 0.02, y, z1 - 0.014), (x1 + 0.02, y + 0.025, z1 + 0.002), bevel=bev, grain=0)
    # the peg rail along the top for jugs and mugs on their handles
    box(f, 'oak_dark', (-hx, 1.78, front - 0.12), (hx, 1.84, front - 0.07), bevel=bev, grain=0)
    box(f, 'oak_dark', (-hx - 0.03, 1.9, back - 0.0), (hx + 0.03, 1.95, front + 0.03), bevel=bev, grain=0)
    for k in range(9 if f.detail == 0 else 5):
        x = -0.7 + k * 1.4 / (8 if f.detail == 0 else 4)
        bar(f, 'oak_weathered', (x, 1.81, back + 0.02), (x, 1.81, back + 0.12), 0.022, 0.022)


@furnishing('potter_drying_rack', (1.47, 1.85, 0.63), 'a freestanding rack of four slatted tiers on four posts, open on both long sides, for leaving thrown pots to dry; the tier boards are listed in SHELVES')
def potter_drying_rack(f: Frame) -> None:
    bev = bevel(f)
    hx, hz, height = 0.7, 0.28, 1.85
    if f.detail >= 2:
        for sx in (-1, 1):
            massing(f, ('oak_mid', (sx * hx - 0.035, 0.0, -hz - 0.035), (sx * hx + 0.035, height, hz + 0.035)))
        for y, x0, z0, x1, z1 in SHELVES['potter_drying_rack']:
            massing(f, ('oak_weathered', (x0, y - 0.05, z0), (x1, y, z1)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_mid', (sx * hx - 0.035, 0.0, sz * hz - 0.035), (sx * hx + 0.035, height, sz * hz + 0.035), bevel=bev, grain=1)
        # cross rails of each end frame, and a diagonal brace
        for y in (0.2, 0.58, 0.96, 1.34, 1.72):
            box(f, 'oak_dark', (sx * hx - 0.025, y - 0.03, -hz), (sx * hx + 0.025, y + 0.03, hz), bevel=bev, grain=2)
        bar(f, 'oak_mid', (sx * hx, 0.05, -hz), (sx * hx, 0.55, hz), 0.035, 0.025, bevel=bev)
    # each tier is a run of slats laid along x on the end rails
    for y, x0, z0, x1, z1 in SHELVES['potter_drying_rack']:
        count = 9 if f.detail == 0 else 5
        width = (z1 - z0) / count
        for k in range(count):
            box(f, 'oak_weathered' if k % 3 else 'oak_mid', (x0 - 0.04, y - 0.025, z0 + k * width + 0.004), (x1 + 0.04, y, z0 + (k + 1) * width - 0.004), bevel=bev, grain=0)
    for sz in (-1, 1):
        box(f, 'oak_dark', (-hx, 1.72, sz * hz - 0.02), (hx, 1.78, sz * hz + 0.02), bevel=bev, grain=0)
    # greenware left on the lowest tier
    stream = Stream('potter_drying_rack')
    kinds = ('jar', 'jug', 'bowl', 'pot', 'cup')
    for k in range(6 if f.detail == 0 else 3):
        x = -0.5 + 0.2 * k
        greenware(f, (x, SHELVES['potter_drying_rack'][0][0], -0.1 + 0.2 * (k % 2) + stream.uniform(-0.03, 0.03)), kinds[k % 5], scale=0.85)


@furnishing('potter_drying_boards', (1.39, 1.56, 0.76), 'a trolley on four wheels with two end frames and five long ware boards slid into grooves, each carrying unfired pots; a push rail at the +z side')
def potter_drying_boards(f: Frame) -> None:
    bev = bevel(f)
    hx, hz = 0.62, 0.26
    tiers = [0.34, 0.6, 0.86, 1.12, 1.38]
    if f.detail >= 2:
        massing(f, ('oak_mid', (-hx, 0.1, -hz), (hx, 1.5, hz)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_mid', (sx * hx - 0.03, 0.12, sz * hz - 0.03), (sx * hx + 0.03, 1.52, sz * hz + 0.03), bevel=bev, grain=1)
        box(f, 'oak_dark', (sx * hx - 0.04, 0.12, -hz - 0.04), (sx * hx + 0.04, 0.18, hz + 0.04), bevel=bev, grain=2)
        for y in tiers:
            box(f, 'oak_dark', (sx * hx - 0.025, y - 0.045, -hz + 0.02), (sx * hx + 0.025, y - 0.02, hz - 0.02), bevel=bev, grain=2)
    for sz in (-1, 1):
        box(f, 'oak_dark', (-hx, 0.12, sz * hz - 0.03), (hx, 0.17, sz * hz + 0.03), bevel=bev, grain=0)
    box(f, 'oak_mid', (-hx - 0.03, 1.5, hz - 0.03), (hx + 0.03, 1.56, hz + 0.03), bevel=bev, grain=0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            _wheel(f, (sx * (hx + 0.05), 0.0, sz * hz), 0.12)
    stream = Stream('potter_drying_boards')
    kinds = ('jar', 'jug', 'bowl', 'pot', 'cup')
    for index, y in enumerate(tiers):
        box(f, 'oak_weathered' if index % 2 else 'oak_mid', (-hx - 0.02, y - 0.02, -hz + 0.04), (hx + 0.02, y, hz - 0.04), bevel=bev, grain=0)
        if f.detail >= 1 and index % 2:
            continue
        for k in range(3):
            x = -0.4 + 0.4 * k + stream.uniform(-0.02, 0.02)
            greenware(f, (x, y, stream.uniform(-0.04, 0.04)), kinds[(index + k) % 5], scale=0.8 + 0.1 * ((index * 3 + k) % 3))


def _wheel(f: Frame, centre: tuple[float, float, float], radius: float) -> None:
    """A wooden cartwheel standing on the floor with its axle along x at ``centre`` (the floor point under its middle)."""
    x, _y, z = centre
    revolve(f, 'oak_dark', (x - 0.025, radius, z), [(0.0, 0.0), (radius * 0.96, 0.0), (radius, 0.01), (radius, 0.04), (radius * 0.96, 0.05), (0.0, 0.05)], 12 if f.detail == 0 else 8, axis=(1.0, 0.0, 0.0))
    revolve(f, 'iron_forged', (x - 0.027, radius, z), [(radius * 0.97, 0.0), (radius * 1.01, 0.0), (radius * 1.01, 0.054), (radius * 0.97, 0.054)], 12 if f.detail == 0 else 8, axis=(1.0, 0.0, 0.0))


# --- clay and glaze -----------------------------------------------------------------------------------------------------


@furnishing('potter_clay_bin', (1.0, 0.69, 0.68), 'a plank bin of wet clay with a cut face and a damp burlap cloth over half of it, a wire cutter with two toggles hanging at the side; stands free')
def potter_clay_bin(f: Frame) -> None:
    bev = bevel(f)
    hx, hz, h = 0.46, 0.3, 0.55
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-hx, 0.0, -hz), (hx, h, hz)), ('clay_wet', (-hx + 0.03, h - 0.02, -hz + 0.03), (hx - 0.03, h + 0.15, hz - 0.03)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_dark', (sx * hx - 0.04, 0.0, sz * hz - 0.04), (sx * hx + 0.04, h + 0.03, sz * hz + 0.04), bevel=bev, grain=1)
    count = 4 if f.detail == 0 else 3
    board = (h - 0.06) / count
    for k in range(count):
        y = 0.04 + k * board
        wood = 'oak_weathered' if k % 2 else 'oak_mid'
        box(f, wood, (-hx + 0.04, y, hz - 0.02), (hx - 0.04, y + board - 0.006, hz + 0.01), bevel=bev, grain=0)
        box(f, wood, (-hx + 0.04, y, -hz - 0.01), (hx - 0.04, y + board - 0.006, -hz + 0.02), bevel=bev, grain=0)
        box(f, wood, (-hx - 0.01, y, -hz + 0.04), (-hx + 0.02, y + board - 0.006, hz - 0.04), bevel=bev, grain=2)
        box(f, wood, (hx - 0.02, y, -hz + 0.04), (hx + 0.01, y + board - 0.006, hz - 0.04), bevel=bev, grain=2)
    box(f, 'oak_dark', (-hx + 0.04, 0.0, -hz + 0.04), (hx - 0.04, 0.04, hz - 0.04), grain=0)
    # the clay: a lumpy mass heaped above the rim on the right, with a flat cut face; a burlap cloth over the left half
    stream = Stream('potter_clay_bin')
    blob(f, 'clay_wet', (0.2, h - 0.04, 0.0), (0.22, 0.12, 0.2), columns=14 if f.detail == 0 else 8, rows=7 if f.detail == 0 else 4, stream=stream, lump=0.1, base=h - 0.1)
    draped_cloth(f, 'burlap', (-0.42, h + 0.0, -0.2), (-0.02, h + 0.09, 0.2), sag=0.05, fall=0.14)
    # the wire cutter on a nail at the front: a loop of wire between two turned toggles
    toggle_y = h * 0.72
    for dx in (-0.06, 0.06):
        lathe(f, 'oak_mid', (hx - 0.12 + dx, toggle_y - 0.04, hz + 0.02), [(0.0, 0.0), (0.012, 0.0), (0.014, 0.02), (0.012, 0.08), (0.0, 0.082)], 6 if f.detail == 0 else 4)
    if f.detail == 0:
        wire = arc((hx - 0.12, toggle_y + 0.03, hz + 0.02), 0.06, 0.0, math.pi, 8, plane='xy')
        tube(f, 'steel_bright', wire, 0.0014, 3, caps=False)


@furnishing('potter_wedging_table', (1.2, 0.97, 0.66), 'a stone-topped table at working height for wedging clay, with a lump of clay, a cut-through block, a wire and two clay balls on it, oak trestle legs and a stretcher')
def potter_wedging_table(f: Frame) -> None:
    bev = bevel(f)
    hx, hz, top = 0.6, 0.33, 0.84
    if f.detail >= 2:
        massing(f, ('stone_grey', (-hx, top - 0.07, -hz), (hx, top, hz)), ('oak_mid', (-hx + 0.05, 0.0, -hz + 0.05), (hx - 0.05, top - 0.07, hz - 0.05)),
                ('clay_wet', (-0.3, top, -0.1), (0.1, top + 0.12, 0.15)))
        return
    box(f, 'stone_grey', (-hx, top - 0.07, -hz), (hx, top, hz), bevel=0.006 if f.detail == 0 else 0.0, grain=0)
    box(f, 'oak_dark', (-hx + 0.03, top - 0.12, -hz + 0.03), (hx - 0.03, top - 0.07, hz - 0.03), bevel=bev, grain=0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_mid', (sx * (hx - 0.08) - 0.045, 0.0, sz * (hz - 0.07) - 0.045), (sx * (hx - 0.08) + 0.045, top - 0.12, sz * (hz - 0.07) + 0.045), bevel=bev, grain=1)
        box(f, 'oak_dark', (sx * (hx - 0.08) - 0.025, 0.22, -hz + 0.07), (sx * (hx - 0.08) + 0.025, 0.28, hz - 0.07), bevel=bev, grain=2)
    box(f, 'oak_dark', (-hx + 0.08, 0.22, -0.025), (hx - 0.08, 0.28, 0.025), bevel=bev, grain=0)
    # the clay on the slab: a big lump, a block cut through with a wire, two balls
    stream = Stream('potter_wedging_table')
    blob(f, 'clay_wet', (-0.3, top, 0.02), (0.15, 0.085, 0.12), columns=12 if f.detail == 0 else 7, rows=6 if f.detail == 0 else 4, stream=stream, lump=0.08, flat=0.2, base=top)
    box(f, 'clay_wet', (0.02, top, -0.12), (0.2, top + 0.1, 0.1), bevel=0.01 if f.detail == 0 else 0.0, grain=1)
    box(f, 'clay_green', (0.2, top, -0.11), (0.38, top + 0.09, 0.1), bevel=0.01 if f.detail == 0 else 0.0, grain=1)
    for x, z in ((0.3, 0.2), (0.12, 0.22)):
        blob(f, 'clay_wet', (x, top, z), (0.04, 0.04, 0.04), columns=8 if f.detail == 0 else 5, rows=4 if f.detail == 0 else 3, base=top, stream=stream.child(x), lump=0.05)
    if f.detail == 0:
        tube(f, 'steel_bright', [np.array([0.0, top + 0.012, 0.15]), np.array([0.1, top + 0.01, 0.26]), np.array([0.22, top + 0.012, 0.2])], 0.0016, 3)
        for p in ((0.0, 0.15), (0.22, 0.2)):
            lathe(f, 'oak_mid', (p[0], top, p[1]), [(0.0, 0.0), (0.011, 0.0), (0.012, 0.05), (0.0, 0.052)], 6)


@furnishing('potter_glaze_tub', (1.12, 0.77, 0.65), 'two open barrels of glaze, one white and one green, with a plank across the white one holding a ladle and iron dipping tongs, a drip board leaning on the barrels, and splashes of glaze on the staves; stands free')
def potter_glaze_tub(f: Frame) -> None:
    bev = bevel(f)
    if f.detail >= 2:
        lathe(f, 'oak_mid', (-0.28, 0.0, 0.0), [(0.26, 0.0), (0.29, 0.3), (0.26, 0.6), (0.0, 0.6)], 6)
        lathe(f, 'oak_mid', (0.3, 0.0, 0.1), [(0.2, 0.0), (0.23, 0.25), (0.2, 0.5), (0.0, 0.5)], 6)
        massing(f, ('oak_weathered', (-0.5, 0.6, -0.05), (-0.06, 0.66, 0.05)))
        return
    big = np.array([-0.28, 0.3, 0.0])
    small = np.array([0.3, 0.25, 0.1])
    cask(f, big, 0.6, 0.29, 0.26, open_top=True, staves=12)
    cask(f, small, 0.5, 0.23, 0.2, open_top=True, staves=10)
    for centre, length, r, material in ((big, 0.6, 0.255, 'glaze_white'), (small, 0.5, 0.195, 'glaze_green')):
        lathe(f, material, (centre[0], centre[1] + length / 2 - 0.1, centre[2]), [(r, 0.0), (0.0, -0.004)], 14 if f.detail == 0 else 8)
    # splashes of glaze run down the staves
    if f.detail == 0:
        for a, material in ((0.3, 'glaze_white'), (2.2, 'glaze_white'), (4.4, 'glaze_white'), (1.0, 'glaze_green'), (3.6, 'glaze_green')):
            c, r, top = (big, 0.265, 0.6) if material == 'glaze_white' else (small, 0.205, 0.5)
            pts = [c + np.array([r * math.cos(a), top / 2 - 0.02 - 0.09 * s, r * math.sin(a)]) for s in (0.0, 0.5, 1.0, 1.4)]
            tube(f, material, pts, [0.01, 0.014, 0.011, 0.016], 4, caps=True)
    # the plank across the white barrel, with a ladle and tongs on it
    plank(f, 'oak_weathered', -0.58, 0.04, 0.6, 0.64, -0.06, 0.06, cup=0.002, worn=[(-0.4, -0.1)])
    bowl_at = np.array([-0.4, 0.64, 0.0])
    lathe(f, 'copper', bowl_at, [(0.015, 0.0), (0.04, 0.012), (0.05, 0.03), (0.046, 0.032), (0.036, 0.016), (0.0, 0.006)], 10 if f.detail == 0 else 6)
    tube(f, 'oak_mid', [bowl_at + (0.04, 0.03, 0.0), bowl_at + (0.2, 0.05, 0.0), bowl_at + (0.34, 0.03, 0.0)], 0.011, 5 if f.detail == 0 else 4)
    for dz in (-0.015, 0.015):
        bar(f, 'iron_forged', (-0.2, 0.645, dz), (0.02, 0.645, dz), 0.012, 0.01, bevel=bev)
    # a drip board leaning on the barrels
    bar(f, 'oak_weathered', (0.0, 0.03, -0.3), (0.06, 0.74, -0.2), 0.4, 0.025, up=(0.0, 0.0, 1.0), bevel=bev)

