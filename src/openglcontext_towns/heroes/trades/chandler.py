"""The chandler's props: tallow vat, dipping frame, wax blocks, candle racks, shelves and the rope and soap stock."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, furnishing, massing, plank
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.trades.chandler_parts import dip, hanging_dips, rope_coil, soap_pile
from openglcontext_towns.heroes.trades.shapes import arc, blob, lathe, ring, smooth_path, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'SHELVES']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = (
    'chandler_tallow_vat', 'chandler_dipping_frame', 'chandler_wax_blocks', 'chandler_candle_rack', 'chandler_wall_rack',
    'chandler_shelves', 'chandler_stock',
)

#: The shelf boards of each piece that has them: name to ``(y, x0, z0, x1, z1)``, the height of the board's top and its rectangle, in the piece's frame.
SHELVES: dict[str, list[tuple[float, float, float, float, float]]] = {
    'chandler_shelves': [(0.43, -0.7, -0.16, 0.7, 0.18), (0.83, -0.7, -0.16, 0.7, 0.18), (1.23, -0.7, -0.16, 0.7, 0.18), (1.63, -0.7, -0.16, 0.7, 0.18)],
}


def _plain_wall_board(f: Frame, x0: float, x1: float, y0: float, y1: float, z: float, *, planks: int, material: str = 'oak_weathered') -> None:
    """A back of upright planks from ``x0`` to ``x1`` and ``y0`` to ``y1``, ``planks`` boards wide, the face at ``z`` and 0.02 deep."""
    width = (x1 - x0) / planks
    for k in range(planks):
        shade = ('oak_weathered', 'oak_mid')[k % 2] if material == 'oak_weathered' else material
        box(f, shade, (x0 + k * width + 0.001, y0, z - 0.02), (x0 + (k + 1) * width - 0.001, y1, z), bevel=0.002, grain=1)


# --- the vat ------------------------------------------------------------------------------------------


@furnishing('chandler_tallow_vat', (0.99, 1.21, 0.85), 'a copper vat of melted tallow on a brick plinth with a firebox under it, a long ladle over the rim and an iron paddle; stands free, the firebox faces +z')
def chandler_tallow_vat(f: Frame) -> None:
    top, front = 0.42, 0.38
    if f.detail >= 2:
        massing(f, ('brick_oven', (-0.42, 0.0, -0.38), (0.42, top, front)), ('oak_dark', (0.3, 0.0, 0.3), (0.4, 0.8, 0.42)))
        lathe(f, 'copper', (0.0, top, 0.0), [(0.3, 0.0), (0.4, 0.3), (0.38, 0.51), (0.0, 0.51)], 8)
        return
    # the plinth: three brick walls and a slab, open at the front onto a bed of embers and ash
    wall = 0.13
    box(f, 'brick_sooted', (-0.42, 0.0, -0.38), (-0.42 + wall, top - 0.08, front), bevel=0.004, grain=1)
    box(f, 'brick_sooted', (0.42 - wall, 0.0, -0.38), (0.42, top - 0.08, front), bevel=0.004, grain=1)
    box(f, 'brick_sooted', (-0.42 + wall, 0.0, -0.38), (0.42 - wall, top - 0.08, -0.38 + wall), bevel=0.004, grain=1)
    box(f, 'brick_oven', (-0.44, top - 0.08, -0.4), (0.44, top, front + 0.02), bevel=0.006, grain=0)
    bar(f, 'iron_forged', (-0.3, top - 0.1, front + 0.004), (0.3, top - 0.1, front + 0.004), 0.05, 0.03, bevel=0.003)
    box(f, 'coal', (-0.29, 0.0, -0.25), (0.29, 0.035, front - 0.01), grain=0)
    box(f, 'ash_pale', (-0.2, 0.035, 0.12), (0.12, 0.038, 0.33), grain=0)
    stream = Stream('chandler_tallow_vat')
    for k in range(7 if f.detail == 0 else 3):
        x = -0.2 + 0.07 * k + stream.uniform(-0.01, 0.01)
        blob(f, 'embers' if k % 2 == 0 else 'coal', (x, 0.05, -0.08 + 0.1 * math.sin(k * 1.7)), (0.045, 0.025, 0.04), columns=6, rows=3,
             stream=stream.child(k), lump=0.2, base=0.03)
    # the vat: a rolled rim, a belly drawn in toward the foot, tallow below the lip
    sides = 28 if f.detail == 0 else 14
    outer = [(0.27, 0.0), (0.32, 0.03), (0.385, 0.12), (0.405, 0.27), (0.385, 0.42), (0.36, 0.495), (0.375, 0.505), (0.372, 0.515), (0.355, 0.512)]
    inner = [(0.348, 0.5), (0.35, 0.46)]
    lathe(f, 'copper', (0.0, top, 0.0), [*outer, *inner], sides)
    lathe(f, 'tallow', (0.0, top, 0.0), [(0.352, 0.455), (0.2, 0.452), (0.0, 0.45)], sides)
    for y in (0.07, 0.34):
        r = 0.39 if y < 0.2 else 0.401
        lathe(f, 'iron_forged', (0.0, top + y, 0.0), [(r + 0.002, 0.0), (r + 0.012, 0.0), (r + 0.012, 0.026), (r + 0.002, 0.026)], sides)
    if f.detail == 0:
        for sign in (-1, 1):
            ring(f, 'iron_forged', (sign * 0.425, top + 0.4, 0.0), 0.04, 0.007, axis='x', sides=5, segments=12)
            box(f, 'iron_forged', (sign * 0.395 - 0.01, top + 0.37, -0.02), (sign * 0.42 + 0.01, top + 0.43, 0.02), grain=0)
        blob(f, 'tallow', (0.1, top + 0.455, -0.1), (0.07, 0.006, 0.05), columns=8, rows=3, stream=stream.child('skin'), lump=0.15)
    # the ladle: a copper bowl in the tallow, its iron handle resting over the rim toward the front
    bowl_at = np.array([0.12, top + 0.44, 0.1])
    lathe(f, 'copper', bowl_at, [(0.02, 0.0), (0.05, 0.012), (0.06, 0.03), (0.055, 0.032), (0.045, 0.014), (0.0, 0.006)], 10 if f.detail == 0 else 6)
    handle = smooth_path([bowl_at + (0.04, 0.03, 0.02), np.array([0.26, top + 0.52, 0.27]), np.array([0.36, top + 0.7, 0.4]), np.array([0.4, top + 0.78, 0.43])], 3)
    tube(f, 'iron_forged', handle[:-3], 0.0085, 5 if f.detail == 0 else 4)
    tube(f, 'oak_mid', handle[-4:], 0.014, 5 if f.detail == 0 else 4)
    # an iron paddle leaning on the left corner of the plinth
    bar(f, 'oak_mid', (-0.4, top + 0.0, 0.36), (-0.5, top + 0.62, 0.3), 0.03, 0.03)
    box(f, 'oak_mid', (-0.55, top + 0.58, 0.26), (-0.45, top + 0.76, 0.3), bevel=0.003, grain=1)


# --- the dipping frame ---------------------------------------------------------------------------------

#: How far along the dipping each rod of the frame is: the radius of its candles, from a bare wick to a finished candle.
STAGES = (0.0012, 0.004, 0.0068, 0.0092, 0.0112, 0.0128)


@furnishing('chandler_dipping_frame', (1.38, 2.01, 0.98), 'a tall timber gantry with five dipping rods across it, each hung with wicks and candles at a later stage of dipping than the one before, and a drip tray below; stands free')
def chandler_dipping_frame(f: Frame) -> None:
    px, pz, height = 0.62, 0.42, 2.0
    rail_y, rod_len = 1.6, 0.34
    if f.detail >= 2:
        for sx in (-1, 1):
            for sz in (-1, 1):
                massing(f, ('oak_mid', (sx * px - 0.04, 0.0, sz * pz - 0.04), (sx * px + 0.04, height, sz * pz + 0.04)))
        massing(f, ('oak_mid', (-px - 0.04, height - 0.08, -pz), (px + 0.04, height, pz)), ('tallow', (-0.5, rail_y - rod_len, -0.32), (0.5, rail_y, 0.32)))
        return
    bev = 0.004 if f.detail == 0 else 0.0
    # sills, posts and top plates joined in a rectangle; the posts are pegged through the plates
    for sx in (-1, 1):
        box(f, 'oak_dark', (sx * px - 0.05, 0.0, -pz - 0.07), (sx * px + 0.05, 0.09, pz + 0.07), bevel=bev, grain=2)
        box(f, 'oak_mid', (sx * px - 0.04, height - 0.09, -pz - 0.04), (sx * px + 0.04, height, pz + 0.04), bevel=bev, grain=2)
    for sz in (-1, 1):
        box(f, 'oak_dark', (-px - 0.07, 0.0, sz * pz - 0.045), (px + 0.07, 0.085, sz * pz + 0.045), bevel=bev, grain=0)
        box(f, 'oak_mid', (-px - 0.07, height - 0.08, sz * pz - 0.04), (px + 0.07, height, sz * pz + 0.04), bevel=bev, grain=0)
        for sx in (-1, 1):
            box(f, 'oak_mid', (sx * px - 0.04, 0.085, sz * pz - 0.04), (sx * px + 0.04, height - 0.09, sz * pz + 0.04), bevel=bev, grain=1)
            if f.detail == 0:
                box(f, 'oak_weathered', (sx * px - 0.009, height - 0.085, sz * pz - 0.009), (sx * px + 0.009, height + 0.012, sz * pz + 0.009), grain=1)
            # a diagonal brace from each post into the top plate
            bar(f, 'oak_mid', (sx * px, height - 0.5, sz * pz - sz * 0.04), (sx * (px - 0.3), height - 0.08, sz * pz - sz * 0.04), 0.045, 0.035, bevel=bev)
    # the rod rails: a bar along each side at the working height, notched at every rod
    for sx in (-1, 1):
        box(f, 'oak_dark', (sx * (px - 0.1) - 0.03, rail_y - 0.06, -pz), (sx * (px - 0.1) + 0.03, rail_y, pz), bevel=bev, grain=2)
    # five dipping rods, each at a later stage than the last
    rods = [-0.3, -0.18, -0.06, 0.06, 0.18, 0.3]
    for index, z in enumerate(rods):
        tube(f, 'oak_mid', [np.array([-px - 0.04, rail_y + 0.014, z]), np.array([px + 0.04, rail_y + 0.014, z])], 0.014, 6 if f.detail == 0 else 4)
        for x in (-0.45, -0.15, 0.15, 0.45):
            hanging_dips(f, (x, rail_y + 0.014, z), 2, rod_len - 0.014, STAGES[min(index, len(STAGES) - 1)], spread=0.05)
    # the drip tray: a boarded tub on cleats between the sills, with a skin of tallow
    for sx in (-1, 1):
        box(f, 'oak_dark', (sx * (px - 0.04) - 0.02 * sx - 0.03, 0.88, -0.36), (sx * (px - 0.04) - 0.02 * sx + 0.03, 0.93, 0.36), bevel=bev, grain=2)
    box(f, 'oak_weathered', (-0.54, 0.93, -0.38), (0.54, 0.955, 0.38), bevel=bev, grain=0)
    box(f, 'oak_weathered', (-0.54, 0.955, -0.38), (0.54, 1.0, -0.355), grain=0)
    box(f, 'oak_weathered', (-0.54, 0.955, 0.355), (0.54, 1.0, 0.38), grain=0)
    box(f, 'oak_weathered', (-0.54, 0.955, -0.355), (-0.515, 1.0, 0.355), grain=2)
    box(f, 'oak_weathered', (0.515, 0.955, -0.355), (0.54, 1.0, 0.355), grain=2)
    box(f, 'candle_wax_old', (-0.515, 0.955, -0.355), (0.515, 0.97, 0.355), grain=0)
    # a bench of cross-ties at mid height, as a footrest and a stiffener
    for sz in (-1, 1):
        bar(f, 'oak_mid', (-px, 0.8, sz * pz), (px, 0.8, sz * pz), 0.05, 0.04, bevel=bev)


# --- wax blocks -----------------------------------------------------------------------------------------


def _cake(f: Frame, x: float, y: float, z: float, radius: float, height: float, material: str = 'beeswax') -> None:
    """A round cake of wax with a dished top and a ridge round its edge, base centre at ``(x, y, z)``."""
    if f.detail >= 2:
        lathe(f, material, (x, y, z), [(radius, 0.0), (radius, height), (0.0, height)], 5)
        return
    sides = 10 if f.detail == 0 else 7
    profile = [(radius * 0.96, 0.0), (radius, height * 0.3), (radius * 0.99, height * 0.9), (radius * 0.84, height), (0.0, height * 0.9)]
    lathe(f, material, (x, y, z), profile, sides)


@furnishing('chandler_wax_blocks', (1.0, 0.55, 0.82), 'a timber pallet stacked with round cakes of beeswax and square blocks of tallow, some cakes cut into; stands free')
def chandler_wax_blocks(f: Frame) -> None:
    bev = 0.003 if f.detail == 0 else 0.0
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.5, 0.0, -0.4), (0.5, 0.1, 0.4)), ('beeswax', (-0.46, 0.1, -0.38), (-0.0, 0.36, 0.38)), ('tallow', (0.03, 0.1, -0.36), (0.47, 0.55, 0.36)))
        return
    for z in (-0.34, 0.0, 0.34):
        box(f, 'oak_dark', (-0.5, 0.0, z - 0.04), (0.5, 0.07, z + 0.04), bevel=bev, grain=0)
    boards = 7 if f.detail == 0 else 4
    width = 1.0 / boards
    for k in range(boards):
        box(f, 'oak_weathered' if k % 3 else 'oak_mid', (-0.5 + k * width + 0.004, 0.07, -0.41), (-0.5 + (k + 1) * width - 0.004, 0.1, 0.41), bevel=bev, grain=2)
    # beeswax cakes in stacks of three to five on the left half
    stacks = [(-0.34, -0.26, 4), (-0.1, -0.26, 3), (-0.34, 0.0, 5), (-0.1, 0.0, 4), (-0.34, 0.26, 3), (-0.1, 0.26, 4)]
    for x, z, count in stacks:
        for level in range(count):
            _cake(f, x, 0.1 + level * 0.052, z, 0.115, 0.05)
    # tallow blocks on the right half, laid in courses with alternate courses turned across
    stream = Stream('chandler_wax_blocks')
    for course in range(4):
        y = 0.1 + course * 0.112
        wax = ('candle_wax_old', 'tallow', 'fat', 'candle_wax_old')[course]
        for k in range(3):
            z = -0.27 + 0.27 * k
            for j in range(2):
                x = 0.14 + 0.23 * j + (0.012 if course % 2 else -0.012) + stream.uniform(-0.004, 0.004)
                box(f, wax, (x - 0.108, y, z - 0.12), (x + 0.108, y + 0.11, z + 0.12), bevel=bev, grain=0)


# --- racks -------------------------------------------------------------------------------------------------


@furnishing('chandler_candle_rack', (1.2, 1.85, 0.82), 'a freestanding timber rack with two rails of pegs on each face, strings of dipped candles and tied bundles hanging from the pegs')
def chandler_candle_rack(f: Frame) -> None:
    hx, hz, height = 0.55, 0.26, 1.85
    bev = 0.004 if f.detail == 0 else 0.0
    if f.detail >= 2:
        for sx in (-1, 1):
            massing(f, ('oak_mid', (sx * hx - 0.04, 0.0, -hz - 0.05), (sx * hx + 0.04, height, hz + 0.05)))
        massing(f, ('oak_mid', (-hx, 1.2, -hz - 0.01), (hx, 1.75, hz + 0.01)), ('tallow', (-hx + 0.05, 0.9, -hz - 0.06), (hx - 0.05, 1.75, hz + 0.06)))
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, 'oak_mid', (sx * hx - 0.035, 0.0, sz * hz - 0.035), (sx * hx + 0.035, height, sz * hz + 0.035), bevel=bev, grain=1)
        box(f, 'oak_dark', (sx * hx - 0.05, 0.0, -hz - 0.1), (sx * hx + 0.05, 0.08, hz + 0.1), bevel=bev, grain=2)
        box(f, 'oak_mid', (sx * hx - 0.03, 0.9, -hz), (sx * hx + 0.03, 0.96, hz), bevel=bev, grain=2)
        box(f, 'oak_mid', (sx * hx - 0.03, height - 0.07, -hz), (sx * hx + 0.03, height - 0.01, hz), bevel=bev, grain=2)
        bar(f, 'oak_mid', (sx * hx, 0.12, -hz - 0.03), (sx * hx, 0.62, hz + 0.03), 0.04, 0.03)
    rails = [(1.62, 0.17), (1.25, 0.17)]
    for sz in (-1, 1):
        for y, _ in rails:
            box(f, 'oak_dark', (-hx, y - 0.03, sz * hz - 0.025), (hx, y + 0.03, sz * hz + 0.025), bevel=bev, grain=0)
    box(f, 'oak_dark', (-hx, 0.9, -hz - 0.02), (hx, 0.96, hz + 0.02), bevel=bev, grain=0)
    # pegs lie along z on both faces; strings hang from the pegs of the front and back rails
    peg_xs = [-0.44 + 0.147 * k for k in range(7)] if f.detail == 0 else [-0.44 + 0.293 * k for k in range(4)]
    for sz in (-1, 1):
        for y, _ in rails:
            for x in peg_xs:
                bar(f, 'oak_weathered', (x, y, sz * (hz + 0.025)), (x, y, sz * (hz + 0.15)), 0.024, 0.024)
    stream = Stream('chandler_candle_rack')
    for sz in (-1, 1):
        for row, (y, _) in enumerate(rails):
            for index, x in enumerate(peg_xs):
                if stream.uniform(0.0, 1.0) < 0.3:
                    continue
                z = sz * (hz + 0.1)
                if row == 0 and index % 4 == 1:
                    _bundle(f, (x, y + 0.012, z), 0.26, stream.child(sz, row, index))
                else:
                    length = 0.3 if row == 0 else 0.26
                    hanging_dips(f, (x, y + 0.012, z), 2, length, 0.0128, spread=0.05, loop=index % 2 == 0)


def _bundle(f: Frame, peg: tuple[float, float, float] | np.ndarray, length: float, stream: Stream) -> None:
    """Six dipped candles tied with cord about a hanging loop, the loop over a peg that runs along z."""
    p = np.asarray(peg, dtype='f8')
    count = 6
    for k in range(count):
        a = 2 * math.pi * k / count
        dip(f, p + np.array([0.021 * math.cos(a), -0.05, 0.021 * math.sin(a)]), length * (0.94 + 0.06 * stream.uniform(0.0, 1.0)), 0.0105, columns=6)
    if f.detail >= 2:
        return
    tie = arc(p + np.array([0.0, -0.09, 0.0]), 0.03, 0.0, 2 * math.pi * (1 - 1 / 9), 8, plane='xz')
    tube(f, 'hemp', tie, 0.0035, 4 if f.detail == 0 else 3, closed=True)
    if f.detail == 0:
        loop = [p + np.array([0.0, -0.0, -0.012]), p + np.array([0.0, 0.012, 0.0]), p + np.array([0.0, 0.0, 0.012]), p + np.array([0.0, -0.09, 0.0])]
        tube(f, 'hemp', loop, 0.0025, 3, caps=False)


@furnishing('chandler_wall_rack', (1.34, 1.0, 0.17), 'a plank board with two rails of pegs, hung with strings of dipped candles and tied bundles; the back is at the wall, the origin is at the board\'s lower edge, +z away from the wall')
def chandler_wall_rack(f: Frame) -> None:
    bev = 0.003 if f.detail == 0 else 0.0
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.65, 0.0, -0.02), (0.65, 1.0, 0.03)), ('tallow', (-0.6, 0.15, 0.03), (0.6, 0.95, 0.2)))
        return
    _plain_wall_board(f, -0.65, 0.65, 0.0, 1.0, 0.0, planks=5 if f.detail == 0 else 3)
    box(f, 'oak_dark', (-0.67, 0.96, -0.03), (0.67, 1.0, 0.035), bevel=bev, grain=0)
    box(f, 'oak_dark', (-0.67, 0.0, -0.03), (0.67, 0.04, 0.035), bevel=bev, grain=0)
    stream = Stream('chandler_wall_rack')
    for ry, row in ((0.84, 0), (0.46, 1)):
        box(f, 'oak_dark', (-0.62, ry - 0.035, 0.0), (0.62, ry + 0.035, 0.03), bevel=bev, grain=0)
        xs = [-0.55 + 0.11 * k for k in range(11)] if f.detail == 0 else [-0.55 + 0.22 * k for k in range(6)]
        for index, x in enumerate(xs):
            bar(f, 'oak_weathered', (x, ry, 0.03), (x, ry, 0.14), 0.024, 0.024)
            if (index * 7 + row * 3) % 5 == 4:
                continue
            if row == 0 and index % 5 == 2:
                _bundle(f, (x, ry + 0.012, 0.09), 0.3, stream.child(index))
            else:
                hanging_dips(f, (x, ry + 0.012, 0.09), 2, 0.3 if row == 0 else 0.26, 0.0128, spread=0.05, loop=index % 2 == 0)


# --- shelves -------------------------------------------------------------------------------------------------


@furnishing('chandler_shelves', (1.58, 1.94, 0.43), 'a wall unit with a low cupboard and four open shelves for candles and lamps, a lip along each shelf; the back is at the wall, the shelf boards are listed in SHELVES')
def chandler_shelves(f: Frame) -> None:
    hx, back, front = 0.76, -0.2, 0.2
    if f.detail >= 2:
        massing(f, ('oak_mid', (-hx, 0.0, back), (hx, 0.42, front + 0.02)), ('oak_mid', (-hx, 0.42, back), (-hx + 0.05, 1.9, front)), ('oak_mid', (hx - 0.05, 0.42, back), (hx, 1.9, front)),
                ('oak_weathered', (-hx, 0.42, back), (hx, 1.9, back + 0.03)), ('oak_dark', (-hx, 1.88, back), (hx, 1.95, front + 0.03)))
        return
    bev = 0.004 if f.detail == 0 else 0.0
    # the cupboard: carcase, two panelled doors on iron strap hinges, a plinth
    box(f, 'oak_dark', (-hx, 0.0, back + 0.02), (hx, 0.05, front - 0.02), bevel=bev, grain=0)
    box(f, 'oak_mid', (-hx, 0.05, back), (hx, 0.4, back + 0.025), bevel=bev, grain=1)
    box(f, 'oak_mid', (-hx, 0.05, back), (-hx + 0.05, 1.9, front - 0.02), bevel=bev, grain=1)
    box(f, 'oak_mid', (hx - 0.05, 0.05, back), (hx, 1.9, front - 0.02), bevel=bev, grain=1)
    for k, x0 in enumerate((-hx + 0.027, 0.005)):
        box(f, 'door_oak', (x0 + 0.004, 0.065, front - 0.045), (x0 + hx - 0.031, 0.385, front - 0.015), bevel=bev, grain=1)
        side = -1 if k == 0 else 1
        hinge_x = x0 + 0.004 if side < 0 else x0 + hx - 0.031
        for y in (0.11, 0.33):
            bar(f, 'iron_forged', (hinge_x, y, front - 0.012), (hinge_x + (0.17 if side < 0 else -0.17), y, front - 0.012), 0.026, 0.008, bevel=0.0015)
        if f.detail == 0:
            ring(f, 'iron_forged', (-0.03 if side < 0 else 0.03, 0.22, front - 0.006), 0.016, 0.0035, axis='z', sides=4, segments=8)
    # the shelves: dished boards, worn at the front edge, with a low lip so a lamp does not walk off
    for y, x0, z0, x1, z1 in SHELVES['chandler_shelves']:
        plank(f, 'oak_weathered', x0 - 0.03, x1 + 0.03, y - 0.03, y, z0, z1 + 0.01, cup=0.002, chamfer=0.01, worn=[(-0.4, -0.1), (0.2, 0.5)])
        box(f, 'oak_dark', (x0 - 0.03, y, z1 - 0.016), (x1 + 0.03, y + 0.03, z1 + 0.004), bevel=bev, grain=0)
    # the back of planks, a cornice and a pierced name board along the top
    _plain_wall_board(f, -hx, hx, 0.42, 1.9, back + 0.025, planks=8 if f.detail == 0 else 4)
    box(f, 'oak_dark', (-hx - 0.03, 1.88, back), (hx + 0.03, 1.94, front + 0.03), bevel=bev, grain=0)
    box(f, 'oak_mid', (-hx - 0.015, 1.84, back), (hx + 0.015, 1.88, front + 0.015), bevel=bev, grain=0)
    if f.detail == 0:
        for y, *_ in SHELVES['chandler_shelves'][:3]:
            for sx in (-1, 1):
                box(f, 'oak_dark', (sx * 0.4 - 0.02, y - 0.1, front - 0.02), (sx * 0.4 + 0.02, y - 0.03, front), bevel=0.002, grain=1)


# --- rope, soap and tallow stock -------------------------------------------------------------------------------


@furnishing('chandler_stock', (1.54, 1.96, 0.92), 'a peg board hung with coils of rope, a trestle board of stacked soap bars and an open barrel of tallow; the back is at the wall, +z is the front')
def chandler_stock(f: Frame) -> None:
    bev = 0.003 if f.detail == 0 else 0.0
    wall_z = -0.4
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.75, 1.0, wall_z - 0.02), (0.75, 1.95, wall_z)), ('hemp', (-0.68, 1.35, wall_z), (-0.1, 1.85, wall_z + 0.15)),
                ('oak_mid', (-0.72, 0.0, -0.3), (0.0, 0.8, 0.2)), ('soap', (-0.5, 0.8, -0.1), (-0.3, 0.95, 0.0)))
        lathe(f, 'oak_mid', (0.45, 0.0, -0.08), [(0.26, 0.0), (0.31, 0.35), (0.27, 0.7), (0.0, 0.7)], 6)
        return
    _plain_wall_board(f, -0.75, 0.75, 1.0, 1.95, wall_z, planks=6 if f.detail == 0 else 3)
    box(f, 'oak_dark', (-0.77, 1.9, wall_z - 0.03), (0.77, 1.96, wall_z + 0.04), bevel=bev, grain=0)
    box(f, 'oak_dark', (-0.77, 1.0, wall_z - 0.03), (0.77, 1.05, wall_z + 0.04), bevel=bev, grain=0)
    # rope on three pegs: each coil hangs as two loops bound with a turn of cord
    peg_y = 1.8
    for x, major in ((-0.52, 0.2), (-0.18, 0.17), (0.2, 0.15)):
        bar(f, 'oak_mid', (x, peg_y, wall_z), (x, peg_y, wall_z + 0.2), 0.034, 0.034)
        for loop in range(2 if f.detail == 0 else 1):
            ring(f, 'hemp', (x, peg_y - major + 0.015 - 0.004 * loop, wall_z + 0.05 + 0.028 * loop), major - loop * 0.01, 0.0135, axis='z', sides=5 if f.detail == 0 else 4,
                 segments=14 if f.detail == 0 else 8)
        if f.detail == 0:
            ring(f, 'hemp', (x, peg_y - major * 1.0 + 0.03, wall_z + 0.09), 0.026, 0.004, axis='z', sides=3, segments=8)
    # the trestle board with its soap
    for sx in (-1, 1):
        x = -0.36 + sx * 0.28
        for dz in (-0.17, 0.12):
            bar(f, 'oak_dark', (x, 0.0, dz), (x - sx * 0.05, 0.72, dz + (0.02 if dz < 0 else -0.02)), 0.05, 0.05, bevel=0.003 if f.detail == 0 else 0.0)
    if f.detail == 0:
        for dz in (-0.17, 0.12):
            bar(f, 'oak_dark', (-0.62, 0.3, dz), (-0.1, 0.3, dz), 0.04, 0.04)
    plank(f, 'oak_weathered', -0.74, 0.0, 0.72, 0.78, -0.26, 0.24, cup=0.002, worn=[(-0.5, -0.3)])
    soap_pile(f, (-0.55, 0.78, 0.0), 3)
    soap_pile(f, (-0.3, 0.78, -0.02), 2)
    box(f, 'soap', (-0.2, 0.78, -0.12), (-0.07, 0.8, 0.1), bevel=bev, grain=0)
    if f.detail == 0:
        rope_coil(f, (-0.2, 0.0, 0.3), 0.19, 0.07, 3.2, 0.0135, rise=0.03, end=0.12)
    # the tallow barrel
    centre = np.array([0.45, 0.35, -0.08])
    cask(f, centre, 0.7, 0.31, 0.27, open_top=True, staves=12)
    disc(f, 'tallow', (centre[0], 0.35 + 0.35 - 0.07, centre[2]), 0.255, 12 if f.detail == 0 else 8)
