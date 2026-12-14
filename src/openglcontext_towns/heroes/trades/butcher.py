"""The butcher's props: chopping block, hook rail, slab counter, scales, tub, knife rack, bench, salting trough and joint rack."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, furnishing, massing, nail, obox
from openglcontext_towns.heroes.trades import butcher_fittings
from openglcontext_towns.heroes.trades.butcher_tools import (
    blade,
    cleaver,
    count,
    oriented,
    place_coarser,
    ring_strap,
    s_hook,
    sausage_string,
    stave_vessel,
)
from openglcontext_towns.heroes.trades.shapes import blob, lathe, parametric, ring, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'RAIL_HOOKS', 'BLOCK_TOP']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = ('butcher_chopping_block', 'butcher_hook_rail', 'butcher_slab_counter', 'butcher_scales', 'butcher_tub', *butcher_fittings.PIECES)

#: The height of the chopping block's working face, in metres.
BLOCK_TOP = 0.8

#: The hooks of the hook rail: ``(x, z, what hangs from it)``.
RAIL_HOOKS: tuple[tuple[float, float, str], ...] = (
    (-0.4, 0.1, 'pig_carcass'), (-0.14, -0.1, 'sheep_carcass'), (0.04, 0.1, 'ham'), (0.4, 0.1, 'hare'), (0.62, 0.1, 'hare'),
    (0.62, -0.1, ''), (0.8, -0.1, ''), (-0.72, 0.1, ''),
)


# ---------------------------------------------------------------------------------------------------------------------------------------
# chopping block
# ---------------------------------------------------------------------------------------------------------------------------------------

def _block_top(f: Frame, radius: float, y: float) -> None:
    """The end-grain face of the block: growth rings in two woods, dished toward the middle by years of the cleaver, with cracks and scars."""
    stream = Stream('butcher_block_top')
    rings = count(f, 9, 5, 1)
    edges = np.linspace(0.0, radius, rings + 1) if rings > 1 else np.array([0.0, radius])
    dish = 0.011
    columns = count(f, 28, 16, 8)

    def height(r: float) -> float:
        return y - dish * (1.0 - (r / radius) ** 2)

    for k in range(rings):
        r0, r1 = float(edges[k]), float(edges[k + 1])
        wood = 'oak_weathered' if k in (1, 4, 5, 7) else 'oak_mid'

        def shape(u: float, v: float, r0: float = r0, r1: float = r1) -> np.ndarray:
            r = r0 + (r1 - r0) * v
            a = 2 * math.pi * u
            return np.array([r * math.cos(a), height(r), r * math.sin(a)])

        parametric(f, wood, shape, columns, 1, want=lambda c, n: np.array([0.0, 1.0, 0.0]), mapping='top')
    if f.detail >= 2:
        return
    # radial checks: dark splits running from the rim toward the middle
    for _ in range(count(f, 5, 3, 0)):
        a = stream.uniform(0.0, 2 * math.pi)
        reach = stream.uniform(0.35, 0.8) * radius
        points = [np.array([r * math.cos(a + 0.05 * r * 3), height(r) + 0.0008, r * math.sin(a + 0.05 * r * 3)]) for r in np.linspace(radius * 0.99, radius - reach, 5)]
        tube(f, 'plain_dark', points, 0.0022, 3, squash=0.4, caps=False)
    # cleaver scars: shallow dark cuts, mostly crosswise, and a few pale scrapes
    for k in range(count(f, 9, 5, 0)):
        a = stream.uniform(0.0, 2 * math.pi)
        r = stream.uniform(0.02, radius * 0.75)
        direction = stream.uniform(-0.5, 0.5) + 1.2
        half = stream.uniform(0.04, 0.09)
        c = np.array([r * math.cos(a), 0.0, r * math.sin(a)])
        d = np.array([math.cos(direction), 0.0, math.sin(direction)])
        pts = []
        for s in np.linspace(-half, half, 4):
            p = c + d * s
            pts.append(np.array([p[0], height(math.hypot(p[0], p[2])) + 0.0007, p[2]]))
        tube(f, 'oak_dark' if k % 3 else 'oak_weathered', pts, 0.0026, 3, squash=0.4, caps=False)


@furnishing('butcher_chopping_block', (0.69, 0.92, 0.69), 'a heavy iron-bound block of oak on its own trunk, roots flaring on the floor, the dished face scarred by the cleaver '
            'that is stuck in it; stands free and needs 0.7 m of room round it')
def chopping_block(f: Frame) -> None:
    top = BLOCK_TOP
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.3, 0.0, -0.3), (0.3, 0.6, 0.3)), ('oak_mid', (-0.255, 0.6, -0.255), (0.255, top, 0.255)), ('steel_bright', (0.03, top - 0.03, -0.02), (0.2, top + 0.08, 0.0)))
        return
    columns = count(f, 28, 16, 8)
    trunk = [(0.0, 0.0), (0.27, 0.0), (0.286, 0.03), (0.25, 0.14), (0.236, 0.3), (0.241, 0.46), (0.256, 0.6)]
    working = [(0.264, 0.62), (0.267, 0.7), (0.262, top - 0.014), (0.254, top)]
    lathe(f, 'oak_dark', (0.0, 0.0, 0.0), trunk + [(0.262, 0.605)] + working, columns,
          materials=['oak_dark'] * 7 + ['oak_mid'] * 4, crease=48.0)
    # roots flare over the floor
    roots = count(f, 6, 4, 0)
    stream = Stream('butcher_block_roots')
    for k in range(roots):
        a = 2 * math.pi * (k + stream.uniform(-0.2, 0.2)) / roots
        blob(f, 'oak_dark', (0.245 * math.cos(a), 0.05, 0.245 * math.sin(a)), (0.115, 0.06, 0.06), columns=count(f, 10, 6, 4), rows=count(f, 6, 4, 2), stream=stream.child(k), lump=0.08,
             turn=-a, flat=0.45, base=0.0)
    for y0, y1 in ((0.63, 0.67), (top - 0.1, top - 0.06)):
        ring_strap(f, (0.0, 0.0, 0.0), 0.2665 if y0 > 0.7 else 0.262, y0, y1, columns=columns)
    _block_top(f, 0.254, top)
    # the cleaver, its edge sunk in the wood and its handle lifted off to one side
    cleaver(f, (0.02, top - 0.032, 0.03), (math.cos(0.5), 0.0, math.sin(0.5)), (0.0, 1.0, 0.0), rise=0.42)


# ---------------------------------------------------------------------------------------------------------------------------------------
# hook rail
# ---------------------------------------------------------------------------------------------------------------------------------------

#: The height of the rails' axis above the floor.
RAIL_Y = 1.96


def _rail_frame(f: Frame) -> None:
    """The two posts, the tie-beam, the two poles the hooks run on, the foot sills and the braces of the hook rail."""
    post_x = 0.78
    bevel = 0.008
    for sx in (-1, 1):
        box(f, 'oak_dark', (sx * post_x - 0.055, 0.0, -0.055), (sx * post_x + 0.055, 2.1, 0.055), bevel=bevel, grain=1)
        box(f, 'oak_dark', (sx * post_x - 0.05, 0.0, -0.4), (sx * post_x + 0.05, 0.09, 0.4), bevel=bevel, grain=2)
        for sz in (-1, 1):
            bar(f, 'oak_dark', (sx * post_x, 0.1, sz * 0.045), (sx * post_x, 0.5, sz * 0.36), 0.05, 0.045, bevel=0.004, up=(1.0, 0.0, 0.0))
        # a knee brace from each post up into the beam, inward
        bar(f, 'oak_dark', (sx * (post_x - 0.045), 1.72, 0.0), (sx * (post_x - 0.36), 2.1, 0.0), 0.05, 0.075, bevel=0.004, up=(0.0, 0.0, 1.0))
        for y in (1.99, 1.93):
            nail(f, (sx * post_x, y, 0.062), size=0.02)
    # the tie-beam stands over the posts, its ends through them; pegs hold it
    box(f, 'oak_mid', (-0.9, 2.1, -0.07), (0.9, 2.2, 0.07), bevel=0.01, grain=0)
    # a low tie between the posts keeps them upright
    box(f, 'oak_dark', (-post_x, 0.17, -0.035), (post_x, 0.25, 0.035), bevel=0.006, grain=0)
    for z in (-0.1, 0.1):
        tube(f, 'oak_weathered', [np.array([-post_x, RAIL_Y, z]), np.array([post_x, RAIL_Y, z])], 0.03, count(f, 10, 6, 4))
    for sx in (-1, 1):
        for z in (-0.1, 0.1):
            bar(f, 'iron_forged', (sx * (post_x - 0.058), RAIL_Y - 0.01, z), (sx * (post_x - 0.058), 2.1, z), 0.02, 0.01, bevel=0.0015, up=(1.0, 0.0, 0.0))


def _hung(f: Frame, name: str, x: float, y: float, z: float) -> None:
    """The thing named at the hook ``(x, y, z)``: ``y`` is where the hook carries it."""
    if name == 'pig_carcass':
        place_coarser(f, name, (x, y + 0.03, z), length=1.1, anchor='top', **oriented(name, 'y'))
    elif name == 'sheep_carcass':
        place_coarser(f, name, (x, y + 0.03, z), length=0.85, anchor='top', **oriented(name, 'y'))
    elif name == 'ham':
        cord = 0.17
        tube(f, 'hemp', [np.array([x, y + 0.01, z]), np.array([x, y - cord, z])], 0.0045, 3, caps=False)
        place_coarser(f, name, (x, y - cord + 0.03, z), length=0.4, anchor='top', **oriented(name, 'y'))
    elif name == 'hare':
        place_coarser(f, name, (x, y + 0.03, z), length=0.5, anchor='top', **oriented(name, 'y', math.pi / 2))


@furnishing('butcher_hook_rail', (1.8, 2.2, 0.83), 'a free-standing timber frame of two posts and a tie-beam, 1.8 m wide, with two poles under the beam carrying iron S-hooks: '
            'a pig and a sheep carcass, a ham, a pair of hares and two strings of sausages hang from them; no wall needed')
def hook_rail(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.835, 0.0, -0.055), (-0.725, 2.1, 0.055)), ('oak_dark', (0.725, 0.0, -0.055), (0.835, 2.1, 0.055)),
                ('oak_mid', (-0.9, 2.1, -0.07), (0.9, 2.2, 0.07)), ('oak_dark', (-0.83, 0.0, -0.4), (0.83, 0.09, 0.4)),
                ('meat_raw', (-0.68, 0.7, -0.2), (-0.12, 1.8, 0.4)), ('meat_raw', (-0.3, 0.95, -0.25), (0.0, 1.8, -0.0)))
        return
    _rail_frame(f)
    for x, z, load in RAIL_HOOKS:
        hang = s_hook(f, (x, RAIL_Y, z), 0.13)
        _hung(f, load, hang[0], hang[1], hang[2])
    sausage_string(f, [(-0.76, RAIL_Y - 0.035, -0.1), (-0.66, RAIL_Y - 0.26, -0.1), (-0.55, RAIL_Y - 0.28, -0.1), (-0.44, RAIL_Y - 0.035, -0.1)], 5, 0.026)
    sausage_string(f, [(0.14, RAIL_Y - 0.035, -0.1), (0.24, RAIL_Y - 0.3, -0.1), (0.34, RAIL_Y - 0.33, -0.1), (0.46, RAIL_Y - 0.035, -0.1)], 5, 0.026)


# ---------------------------------------------------------------------------------------------------------------------------------------
# slab counter
# ---------------------------------------------------------------------------------------------------------------------------------------

@furnishing('butcher_slab_counter', (1.8, 0.935, 0.8), 'a counter with a stone slab top 0.91 m high: a raised rim on the back and sides, a drain groove round the field running to '
            'a spout in the front edge, a drawer below and a plank shelf under it; the customer stands on the +z side')
def slab_counter(f: Frame) -> None:
    w, d = 0.9, 0.375
    if f.detail >= 2:
        massing(f, ('stone_grey', (-w, 0.84, -d), (w, 0.93, d)), ('oak_dark', (-0.87, 0.0, -0.345), (-0.77, 0.84, 0.345)), ('oak_dark', (0.77, 0.0, -0.345), (0.87, 0.84, 0.345)),
                ('oak_mid', (-0.87, 0.2, -0.345), (0.87, 0.26, 0.345)), ('oak_dark', (-0.87, 0.74, 0.29), (0.87, 0.84, 0.345)))
        return
    bevel = 0.004
    # the stone: a base slab, the field raised a little within it, the rim round three sides and the front lip split for the spout
    box(f, 'stone_grey', (-w, 0.84, -d), (w, 0.895, d), bevel=0.005, grain=0)
    box(f, 'stone_warm', (-w + 0.09, 0.895, -d + 0.09), (w - 0.09, 0.912, d - 0.09), bevel=0.002, grain=0)
    box(f, 'stone_grey', (-w, 0.895, -d), (w, 0.935, -d + 0.05), bevel=bevel, grain=0)
    box(f, 'stone_grey', (-w, 0.895, -d + 0.05), (-w + 0.05, 0.935, d), bevel=bevel, grain=2)
    box(f, 'stone_grey', (w - 0.05, 0.895, -d + 0.05), (w, 0.935, d), bevel=bevel, grain=2)
    box(f, 'stone_grey', (-w + 0.05, 0.895, d - 0.05), (-0.05, 0.915, d), bevel=bevel, grain=0)
    box(f, 'stone_grey', (0.05, 0.895, d - 0.05), (w - 0.05, 0.915, d), bevel=bevel, grain=0)
    # the groove's floor is dark and wet, and the spout carries it over the front edge
    box(f, 'stone_dark', (-w + 0.05, 0.8955, d - 0.09), (w - 0.05, 0.897, d - 0.05), grain=0)
    box(f, 'stone_dark', (-0.05, 0.8955, d - 0.05), (0.05, 0.897, d + 0.045), grain=2)
    box(f, 'stone_grey', (-0.065, 0.86, d), (0.065, 0.895, d + 0.05), bevel=0.003, grain=2)
    # the timber below: six legs, an apron with drawers, a shelf
    leg = 0.09
    xs = (-0.82, 0.0, 0.82)
    for x in xs:
        for z in (-0.3, 0.3):
            box(f, 'oak_dark', (x - leg / 2, 0.0, z - leg / 2), (x + leg / 2, 0.84, z + leg / 2), bevel=0.006, grain=1)
    box(f, 'oak_dark', (-0.87, 0.74, 0.255), (0.87, 0.84, 0.345), bevel=bevel, grain=0)
    box(f, 'oak_dark', (-0.87, 0.74, -0.345), (0.87, 0.84, -0.255), bevel=bevel, grain=0)
    for x in (-0.82, 0.82):
        box(f, 'oak_dark', (x - 0.035, 0.74, -0.3), (x + 0.035, 0.84, 0.3), bevel=bevel, grain=2)
    for lo, hi in ((-0.78, -0.04), (0.04, 0.78)):
        box(f, 'oak_mid', (lo, 0.755, 0.343), (hi, 0.825, 0.358), bevel=0.004, grain=0)
        ringed = (lo + hi) / 2
        ring(f, 'iron_forged', (ringed, 0.79, 0.37), 0.016, 0.0028, axis='z', sides=4, segments=count(f, 10, 6, 4))
        nail(f, (ringed, 0.79, 0.362), size=0.016)
    # the shelf of three boards and the rails that carry it
    for z in (-0.3, 0.3):
        box(f, 'oak_dark', (-0.87, 0.2, z - 0.03), (0.87, 0.26, z + 0.03), bevel=bevel, grain=0)
    for k in range(3):
        z0 = -0.34 + k * 0.23
        box(f, 'oak_mid', (-0.86, 0.255, z0), (0.86, 0.285, z0 + 0.22), bevel=0.003, grain=0)
    # the back is closed by a plank panel so the cuts are not seen from behind
    for k in range(4):
        x0 = -0.78 + k * 0.39
        box(f, 'oak_weathered', (x0 + 0.005, 0.285, -0.315), (x0 + 0.385, 0.74, -0.3), grain=1)


# ---------------------------------------------------------------------------------------------------------------------------------------
# scales
# ---------------------------------------------------------------------------------------------------------------------------------------

def _pan(f: Frame, centre: np.ndarray, radius: float) -> None:
    """A shallow brass pan with its rim at the top, its floor centred on ``centre``."""
    profile = [(0.0, 0.0), (radius * 0.62, 0.0), (radius * 0.96, 0.014), (radius, 0.017), (radius * 0.97, 0.0175), (radius * 0.6, 0.004), (0.0, 0.004)]
    lathe(f, 'brass', centre, profile, count(f, 18, 10, 6), crease=35.0)


def _weight(f: Frame, centre: np.ndarray, radius: float, height: float) -> None:
    """A turned brass weight with a button on top."""
    lathe(f, 'brass', centre, [(0.0, 0.0), (radius, 0.0), (radius * 0.95, height * 0.7), (radius * 0.55, height * 0.8), (radius * 0.3, height * 0.85),
                               (radius * 0.28, height), (0.0, height)], count(f, 10, 6, 4), crease=50.0)


@furnishing('butcher_scales', (0.49, 0.37, 0.16), 'a beam balance on a turned foot, small enough for a counter: two brass pans on cords, a joint in one and a stack of '
            'brass weights in the other; the origin is under the column, the beam runs along x')
def scales(f: Frame) -> None:
    beam_y, half, tilt = 0.345, 0.17, 0.085
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.07, 0.0, -0.07), (0.07, 0.04, 0.07)), ('brass', (-0.012, 0.04, -0.012), (0.012, 0.4, 0.012)), ('iron_forged', (-0.17, 0.33, -0.004), (0.17, 0.36, 0.004)),
                ('brass', (-0.245, 0.13, -0.07), (-0.1, 0.16, 0.07)), ('brass', (0.1, 0.15, -0.07), (0.245, 0.18, 0.07)))
        return
    lathe(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.075, 0.0), (0.078, 0.01), (0.062, 0.022), (0.04, 0.034), (0.026, 0.045), (0.0, 0.045)], count(f, 20, 12, 6), crease=35.0)
    lathe(f, 'brass', (0.0, 0.04, 0.0), [(0.0, 0.0), (0.021, 0.0), (0.014, 0.02), (0.013, 0.12), (0.019, 0.135), (0.012, 0.15), (0.012, 0.25), (0.02, 0.27), (0.016, 0.3),
                                         (0.022, 0.31), (0.0, 0.31)], count(f, 14, 8, 5), crease=55.0)
    # the beam: a lens of iron, heavier toward the meat's side
    sa, ca = math.sin(tilt), math.cos(tilt)
    outline = [(-half - 0.012, 0.0), (-half * 0.6, 0.012), (0.0, 0.017), (half * 0.6, 0.012), (half + 0.012, 0.0), (half * 0.6, -0.005), (0.0, -0.008), (-half * 0.6, -0.005)]
    turned_outline = [(s * ca - t * sa, s * sa + t * ca) for s, t in outline]
    blade(f, 'iron_forged', (0.0, beam_y, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), turned_outline, 0.01)
    # a pointer rises from the pivot and a collar holds it
    ring(f, 'brass', (0.0, beam_y, 0.0), 0.012, 0.0045, axis='z', sides=count(f, 6, 5, 4), segments=count(f, 10, 6, 4))
    ends = []
    for sign in (-1, 1):
        end = np.array([sign * (half + 0.004) * ca, beam_y + sign * (half + 0.004) * sa, 0.0])
        ends.append(end)
        ring(f, 'iron_forged', end - np.array([0.0, 0.009, 0.0]), 0.0075, 0.0022, axis='z', sides=4, segments=count(f, 8, 6, 4))
    drop = 0.2
    for end in ends:
        pan = end + np.array([0.0, -drop, 0.0])
        _pan(f, pan, 0.07)
        for k in range(3):
            a = 2 * math.pi * k / 3 + math.pi / 2
            rim = pan + np.array([0.068 * math.cos(a), 0.0165, 0.068 * math.sin(a)])
            tube(f, 'iron_forged', [end - np.array([0.0, 0.0165, 0.0]), rim], 0.0014, 3, caps=False)
    # the joint on the left pan (the side the beam dips toward), the weights on the right
    left = ends[0] + np.array([0.0, -drop + 0.004, 0.0])
    blob(f, 'meat_raw', (left[0], left[1] + 0.03, left[2]), (0.04, 0.026, 0.03), columns=count(f, 9, 6, 4), rows=count(f, 6, 4, 2), stream=Stream('butcher_scales_joint'), lump=0.08, flat=0.25,
         base=left[1] + 0.004)
    if f.detail < 2:
        blob(f, 'fat', (left[0] - 0.005, left[1] + 0.05, left[2] + 0.005), (0.028, 0.012, 0.022), columns=count(f, 8, 5, 4), rows=count(f, 4, 3, 2), stream=Stream('butcher_scales_fat'), lump=0.06)
    right = ends[1] + np.array([0.0, -drop + 0.004, 0.0])
    for (dx, dz), (radius, height) in zip(((-0.02, 0.0), (0.024, 0.012), (0.0, -0.026)), ((0.032, 0.036), (0.025, 0.03), (0.019, 0.026)), strict=True):
        _weight(f, right + np.array([dx, 0.0, dz]), radius, height)


# ---------------------------------------------------------------------------------------------------------------------------------------
# tub
# ---------------------------------------------------------------------------------------------------------------------------------------

def _lid(f: Frame, base: np.ndarray, radius: float, lean: float) -> None:
    """A round lid of three planks with a batten across the back, standing on its lower edge and leaning toward -z by ``lean`` radians from upright."""
    thickness = 0.026
    # the lid's plane: ``across`` along x, ``slope`` up the lid (toward -z), ``normal`` out of its face (toward +z and up)
    across = np.array([1.0, 0.0, 0.0])
    slope = np.array([0.0, math.cos(lean), -math.sin(lean)])
    normal = np.array([0.0, math.sin(lean), math.cos(lean)])
    centre = base + slope * radius + normal * thickness / 2
    columns = count(f, 28, 16, 8)

    def face_shape(sign: float) -> Callable[[float, float], np.ndarray]:
        def shape(u: float, v: float) -> np.ndarray:
            a = 2 * math.pi * u
            r = radius * v
            return centre + normal * (sign * thickness / 2) + across * r * math.cos(a) + slope * r * math.sin(a)
        return shape

    def outward(sign: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda _centroid, _normal: normal * sign

    for sign in (1.0, -1.0):
        parametric(f, 'oak_weathered', face_shape(sign), columns, 2 if f.detail == 0 else 1, want=outward(sign))

    def edge(u: float, v: float) -> np.ndarray:
        a = 2 * math.pi * u
        return centre + normal * (v - 0.5) * thickness + (across * math.cos(a) + slope * math.sin(a)) * radius

    parametric(f, 'oak_dark', edge, columns, 1, want=lambda c, n: c - centre)
    if f.detail >= 1:
        return
    for offset in (-0.1, 0.1):
        half = math.sqrt(radius ** 2 - offset ** 2)
        a = centre + normal * (thickness / 2 + 0.0008) + across * offset
        tube(f, 'plain_dark', [a - slope * half, a + slope * half], 0.0022, 3, caps=False, squash=0.4)
    axes = np.stack([across, slope, normal])
    obox(f, 'oak_dark', centre + normal * (thickness / 2 + 0.011) + slope * radius * 0.05, axes, (radius * 0.92, 0.03, 0.011), bevel=0.003, grain=0)


@furnishing('butcher_tub', (0.64, 0.56, 0.79), 'a stave tub with iron hoops and two raised ears, a brine of offal in it, its plank lid leaning against the front (+z) side; stands on the floor')
def tub(f: Frame) -> None:
    centre_z = -0.09
    height = 0.46
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.28, 0.0, centre_z - 0.28), (0.28, height, centre_z + 0.28)), ('oak_weathered', (-0.29, 0.0, 0.42), (0.29, 0.4, 0.46)))
        return
    base = np.array([0.0, 0.0, centre_z])
    stave_vessel(f, base, 0.255, 0.3, height, staves=18, hoops=(0.14, 0.62), ears=0.1)
    # the brine, with offal standing in it
    level = height - 0.07
    disc(f, 'stew', base + np.array([0.0, level, 0.0]), 0.28, count(f, 18, 10, 6))
    stream = Stream('butcher_tub')
    for k in range(count(f, 6, 3, 0)):
        a = stream.uniform(0.0, 2 * math.pi)
        r = stream.uniform(0.0, 0.2)
        blob(f, 'meat_raw' if k % 3 else 'fat', (r * math.cos(a), level + 0.012, centre_z + r * math.sin(a)), (0.05, 0.025, 0.04), columns=count(f, 8, 6, 4), rows=count(f, 5, 4, 2),
             stream=stream.child(k), lump=0.16, turn=a, flat=0.2, base=level - 0.005)
    # rope handles run through the ears, hanging a little slack
    for sign in (-1, 1):
        x = sign * 0.285
        tube(f, 'hemp', [np.array([x, height + 0.08, centre_z - 0.03]), np.array([x + sign * 0.03, height + 0.05, centre_z]), np.array([x, height + 0.08, centre_z + 0.03])], 0.006, 4, caps=False)
    lean = math.radians(18.0)
    foot_z = centre_z + 0.3 + height * math.tan(lean) + 0.02
    _lid(f, np.array([0.0, 0.0, foot_z]), 0.27, lean)
