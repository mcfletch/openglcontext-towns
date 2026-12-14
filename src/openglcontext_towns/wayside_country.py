"""Wayside pieces of open country: old road, charcoal burning, a fox's den, a hide, a hut, a swing, ruts, a signpost, a stile and a barn."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import prism
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside_kit import (
    Placement,
    block,
    board,
    disc,
    drape,
    fine,
    lod,
    loft,
    lump,
    near,
    path_tube,
    ring_points,
    ring_tube,
    timber,
    tube,
    wheel,
)
from openglcontext_towns.wayside_registry import wayside

BONE = 'bone_weathered'


@wayside('paved_road_fragment', radius=6.8, siting='roadside', triangles=1400,
         reason='Twelve metres of the empire\'s paved road survive on the hillside, tilted and heaved by roots, with the grass coming up between the flags.')
def paved_road_fragment(frame: Frame, stream: Stream) -> None:
    """A strip of old flagstones 12 m by 3.4 m between kerbstones, tilted and settled at one end, some flags missing, with grass in the joints."""
    s = stream.child('road')
    length, width = 12.0, 3.4
    slope_x, slope_z = s.uniform(-0.03, 0.03), s.uniform(0.02, 0.05)
    sink = s.uniform(0.15, 0.25)

    def level(x: float, z: float) -> float:
        return 0.1 + slope_x * x + slope_z * z - sink * max(0.0, (x - 1.0) / 5.0) ** 1.5

    if not near(frame):
        block(frame, 'flagstone', (0.0, level(0.0, 0.0) - 0.12, 0.0), (length, 0.16, width), standing=True)
        for side in (-1, 1):
            block(frame, 'stone_dark', (0.0, level(0.0, side * 1.8) - 0.1, side * 1.8), (length, 0.28, 0.3), standing=True)
        return
    cols, rows = 13, 4
    for row in range(rows):
        for col in range(cols):
            sk = s.child('flag', row, col)
            x = -length / 2 + (col + 0.5) * length / cols
            z = -width / 2 + 0.2 + (row + 0.5) * (width - 0.4) / rows
            if sk.chance(0.02 + 0.14 * (abs(x) / (length / 2)) ** 2):
                continue
            block(frame, 'flagstone', (x, level(x, z) - 0.1 + sk.uniform(-0.02, 0.03), z), (length / cols - 0.02, 0.16, (width - 0.4) / rows - 0.02),
                  yaw=sk.uniform(-0.03, 0.03), pitch=slope_z * 0.6 + sk.uniform(-0.04, 0.04), roll=sk.uniform(-0.04, 0.04) + slope_x * 0.6,
                  standing=True)
    for side in (-1, 1):
        for k in range(12):
            sk = s.child('kerb', side, k)
            if sk.chance(0.08):
                continue
            x = -length / 2 + (k + 0.5)
            block(frame, 'stone_dark', (x, level(x, side * 1.8) - 0.12, side * 1.8), (1.0, 0.34, 0.3), yaw=sk.uniform(-0.03, 0.03),
                  roll=sk.uniform(-0.05, 0.05), standing=True)
    for k in range(24 if fine(frame) else 10):
        sk = s.child('grass', k)
        x = sk.uniform(-length / 2, length / 2)
        z = sk.uniform(-width / 2, width / 2)
        lump(frame, sk.choice(('leaf_light', 'leaf', 'flower_yellow')), (x, level(x, z) + 0.03, z), sk.uniform(0.12, 0.25))
    for k in range(6):
        sk = s.child('turf', k)
        x = -length / 2 + 0.6 + 2.2 * k
        lump(frame, 'grass', (x, level(x, 0.0) - 0.1, sk.choice((-1, 1)) * sk.uniform(2.0, 2.4)), sk.uniform(0.5, 0.8), 0.3)


@wayside('charcoal_clamp', radius=5.9, siting='edge-of-wood', triangles=1700,
         reason='The charcoal burner works the coppice at the edge of the wood and lives in his turf hut beside the clamp until the burn is done.')
def charcoal_clamp(frame: Frame, stream: Stream) -> None:
    """A domed earth clamp 4.5 m across with a turf chimney, a conical hut of poles and turf beside it, stacked billets, sacks and a rake."""
    s = stream.child('clamp')
    cx, cz = -1.6, 0.0
    profile = ((0.0, 2.3), (0.5, 2.1), (1.0, 1.55), (1.35, 0.85), (1.55, 0.3))
    loft(frame, 'dirt_dark', [ring_points((cx, y, cz), r, r, lod(frame, 11, 9, 7), stream=s.child('ring', k), wobble=0.04) for k, (y, r) in enumerate(profile)])
    prism(frame, 'grass', (cx, 1.5, cz), 0.38, 0.4, sides=lod(frame, 8, 6, 5), radius_top=0.28)
    prism(frame, 'plain_dark', (cx, 1.9, cz), 0.2, 0.0, sides=lod(frame, 8, 6, 5))
    if near(frame):
        for k in range(7):
            sk = s.child('turf', k)
            a = sk.uniform(0.0, 2.0 * math.pi)
            y = sk.choice((0.4, 0.9))
            r = (2.1 if y < 0.5 else 1.5) * 0.93
            lump(frame, 'grass', (cx + math.cos(a) * r, y + 0.05, cz + math.sin(a) * r), 0.5, 0.4)
        for k in range(5):
            a = 2.0 * math.pi * k / 5
            lump(frame, 'plain_dark', (cx + math.cos(a) * 2.45, 0.05, cz + math.sin(a) * 2.45), 0.45, 0.35)
    # the burner's hut
    hx, hz = 3.0, 0.6
    prism(frame, 'grass', (hx, 0.0, hz), 1.35, 1.9, sides=lod(frame, 9, 7, 6), radius_top=0.1, cap=False)
    for k in range(lod(frame, 9, 7, 0)):
        a = 2.0 * math.pi * k / 9
        tube(frame, 'oak_weathered', (hx + math.cos(a) * 1.4, 0.0, hz + math.sin(a) * 1.4), (hx + 0.04, 2.25, hz), 0.045, 0.03, sides=5, caps=False)
    if near(frame):
        block(frame, 'opening_dark', (hx, 0.0, hz + 1.12), (0.7, 1.05, 0.2), standing=True)
        for side in (-1, 1):
            timber(frame, 'oak_dark', (hx + side * 0.4, 0.0, hz + 1.2), (hx + side * 0.35, 1.2, hz + 1.1), 0.1, 0.1)
        timber(frame, 'oak_dark', (hx - 0.4, 1.1, hz + 1.17), (hx + 0.4, 1.1, hz + 1.17), 0.1, 0.1)
        for k in range(3):
            lump(frame, 'sack', (hx + 1.7 + 0.35 * k, 0.0, hz + 1.1 - 0.3 * k), 0.28, 0.9)
        rake = Placement((hx - 1.3, 0.0, hz + 1.0), yaw=0.6)
        rake.tube(frame, 'oak_weathered', (0.0, 0.0, 0.0), (0.05, 1.7, -0.5), 0.022, sides=5)
        rake.block(frame, 'oak_weathered', (0.05, 1.7, -0.5), (0.5, 0.04, 0.05))
        for k in range(5):
            rake.tube(frame, 'iron', (-0.2 + 0.1 * k, 1.68, -0.5), (-0.2 + 0.1 * k, 1.5, -0.53), 0.01, 0.004, sides=3, caps=False)
    # billets stacked beside the clamp
    for row in range(3):
        for k in range(lod(frame, 5 - row, 4 - row, 1)):
            y = 0.1 + 0.2 * row
            tube(frame, 'oak_weathered', (-0.4 + 0.22 * k + 0.11 * row, y, 3.1), (-0.4 + 0.22 * k + 0.11 * row, y, 4.3), 0.09, sides=6)
    for k in range(5):
        sk = s.child('char', k)
        lump(frame, 'plain_dark', (sk.uniform(-1.0, 1.0) - 0.3, 0.0, -3.7 + sk.uniform(-0.5, 0.5)), sk.uniform(0.25, 0.4), 0.5)
    disc(frame, 'plain_dark', (cx, 0.012, cz), 3.3, sides=11, stream=s.child('soot'), wobble=0.08)


@wayside('fox_den', radius=2.8, siting='edge-of-wood', triangles=1500,
         reason='A fox has taken the grey bank where the coppice ends, and the village geese have not been the same since.')
def fox_den(frame: Frame, stream: Stream) -> None:
    """A turf bank 3.6 m wide with a den hole between its roots, a rim of loosened earth, and bones and feathers lying at the mouth."""
    s = stream.child('fox')
    cz = -0.5
    profile = ((0.0, 1.9), (0.35, 1.75), (0.7, 1.4), (1.0, 0.85), (1.15, 0.3))
    loft(frame, 'dirt_dark', [ring_points((0.0, y, cz), r, r * 0.9, 10, stream=s.child('r', k), wobble=0.03) for k, (y, r) in enumerate(profile)])
    def surface(y: float) -> float:
        """The bank's z at the middle of its front at height ``y``."""
        for (y0, r0), (y1, r1) in zip(profile, profile[1:]):
            if y0 <= y <= y1:
                return cz + (r0 + (r1 - r0) * (y - y0) / (y1 - y0)) * 0.9 * 0.951
        return cz

    front = surface(0.32)
    hole = [(0.3 * math.cos(t), 0.32 + 0.26 * math.sin(t), surface(0.32 + 0.26 * math.sin(t)) + 0.03)
            for t in (2.0 * math.pi * k / 9 for k in range(9))]
    frame.polygon('opening_dark', hole)
    if near(frame):
        for k in range(6):
            a = math.pi * (0.1 + 0.8 * k / 5)
            lump(frame, 'dirt_dark', (0.38 * math.cos(a) * 1.1, 0.32 + 0.3 * math.sin(a) * 0.5, front + 0.12), 0.12, 0.7)
    for side in (-1, 1):
        for off in (0.0, 0.35):
            x0 = side * (0.55 + off)
            path_tube(frame, 'oak_weathered', [(x0 * 0.7, 1.05, cz + 0.1), (x0 * 0.9, 0.85, surface(0.85) + 0.03), (x0 * 1.05, 0.5, surface(0.5) + 0.04),
                                               (x0 * 0.95, 0.1, surface(0.1) + 0.05)], 0.055, 0.025, sides=5)
    if near(frame):
        for k in range(8 if fine(frame) else 4):
            sk = s.child('bone', k)
            x, z = sk.uniform(-0.9, 0.9), front + 0.2 + sk.uniform(0.0, 0.9)
            a = sk.uniform(0.0, 3.14)
            tube(frame, BONE, (x, 0.03, z), (x + math.cos(a) * 0.22, 0.03, z + math.sin(a) * 0.22), 0.014, sides=4)
            lump(frame, BONE, (x, 0.03, z), 0.022)
        lump(frame, BONE, (0.5, 0.05, front + 0.45), 0.05, 0.8)
        for k in range(10):
            sk = s.child('feather', k)
            x, z = sk.uniform(-1.2, 1.2), front + 0.1 + sk.uniform(0.0, 1.4)
            a = sk.uniform(0.0, 3.14)
            dx, dz = math.cos(a) * 0.09, math.sin(a) * 0.09
            nx, nz = -dz * 0.3, dx * 0.3
            frame.quad(sk.choice(('cloth_linen', 'cloth_russet')), (x - dx - nx, 0.02, z - dz - nz), (x + dx - nx, 0.02, z + dz - nz),
                       (x + dx + nx, 0.02, z + dz + nz), (x - dx + nx, 0.02, z - dz + nz), cell=10.0)
        for k in range(5):
            sk = s.child('turf', k)
            a = sk.uniform(0, 2 * math.pi)
            lump(frame, 'grass', (math.cos(a) * 0.9, 1.0 - 0.1, cz + math.sin(a) * 0.9 * 0.5), 0.5, 0.3)
        for k in range(8):
            sk = s.child('fern', k)
            a = math.pi * (0.1 + 0.8 * k / 7)
            lump(frame, sk.choice(('leaf', 'leaf_dark', 'leaf_light')), (math.cos(a) * 1.9, 0.15, cz + math.sin(a) * 1.3 + 0.2), 0.3)


@wayside('hunters_hide', radius=2.1, siting='edge-of-wood', triangles=900,
         reason='The village hunter watches the deer track from a hide at the edge of the wood, and has not used it since the wyverns took the high fields.')
def hunters_hide(frame: Frame, stream: Stream) -> None:
    """A plank platform 2.2 m up on four posts with braces, a ladder, boarded sides, a brush screen with a slit in front and a roof of brush."""
    s = stream.child('hide')
    for x in (-0.8, 0.8):
        for z in (-0.7, 0.7):
            timber(frame, 'oak_dark', (x, -0.15, z), (x, 3.0, z), 0.14, 0.14)
    for z in (-0.7, 0.7):
        timber(frame, 'oak_weathered', (-0.8, 0.5, z), (0.8, 1.9, z), 0.07, 0.05)
    for x in (-0.8, 0.8):
        timber(frame, 'oak_weathered', (x, 0.5, -0.7), (x, 1.9, 0.7), 0.07, 0.05)
    for k in range(7):
        block(frame, 'oak_weathered', (-0.84 + 0.28 * k, 2.17, 0.0), (0.26, 0.06, 1.7), long_axis=2, faces='xXYzZ' if fine(frame) else 'Y')
    for z in (-0.78,):
        block(frame, 'oak_weathered', (0.0, 2.2, z), (1.8, 0.7, 0.05), standing=True)
    for x in (-0.88, 0.88):
        block(frame, 'oak_weathered', (x, 2.2, 0.0), (0.05, 0.7, 1.6), standing=True)
    block(frame, 'hedge', (0.0, 2.2, 0.74), (1.8, 0.4, 0.18), standing=True)
    block(frame, 'hedge', (0.0, 2.8, 0.74), (1.8, 0.2, 0.18), standing=True)
    block(frame, 'hedge', (0.0, 2.98, 0.0), (2.1, 0.12, 1.9), pitch=0.12, faces='xXYzZ')
    # the ladder against the near side
    for x in (-0.28, 0.28):
        timber(frame, 'oak_dark', (x, 0.0, 1.55), (x, 2.3, 0.85), 0.07, 0.05, normal=(0, 0, 1))
    for k in range(lod(frame, 8, 6, 3)):
        t = (k + 0.5) / lod(frame, 8, 6, 3)
        timber(frame, 'oak_mid', (-0.28, 2.3 * t, 1.55 - 0.7 * t), (0.28, 2.3 * t, 1.55 - 0.7 * t), 0.045, 0.045)
    if near(frame):
        for k in range(9):
            sk = s.child('bundle', k)
            a = sk.uniform(0.0, 2.0 * math.pi)
            x, z = 1.15 * math.cos(a), 1.0 * math.sin(a)
            for j in range(3):
                tube(frame, 'oak_weathered', (x + 0.05 * j, 0.0, z), (x + 0.05 * j + sk.uniform(-0.05, 0.05), 1.2 + 0.2 * sk.uniform(), z + sk.uniform(-0.05, 0.05)),
                     0.03, 0.015, sides=4, caps=False)
        for k in range(16):
            sk = s.child('brush', k)
            lump(frame, sk.choice(('leaf', 'leaf_dark', 'leaf_light')), (sk.uniform(-1.0, 1.0), 3.12 + sk.uniform(0.0, 0.1), sk.uniform(-0.8, 0.8)),
                 sk.uniform(0.3, 0.45))
        for k in range(5):
            lump(frame, 'leaf_dark', (-0.8 + 0.4 * k, 2.85 + 0.05 * (k % 2), 0.9), 0.25)
        for k in range(4):
            lump(frame, 'leaf_light', (-1.3 + 0.8 * k, 0.1, 1.2), 0.22)
        for side in (-1, 1):
            lump(frame, 'leaf_dark', (side * 1.0, 2.9, 0.0), 0.3)
        drape(frame, 'cloth_russet', (0.4, 2.85, 0.65), (0.8, 2.85, 0.65), 0.35, s, columns=2, rows=2)


@wayside('shepherds_hut', radius=5.2, siting='field', triangles=2200,
         reason='The shepherd lives in his hut up on the high pasture through lambing, and moves it and its hurdles with the grazing.')
def shepherds_hut(frame: Frame, stream: Stream) -> None:
    """A wheeled hut 3.6 m long and 2 m wide with a curved roof, a stove pipe, a window, an open half-door with steps, and a pen of hurdles."""
    s = stream.child('hut')
    half_l = 1.8
    sides = 9
    arc = [(math.cos(math.pi * (1 - k / (sides - 1))) * 1.12, 1.95 + 0.72 * math.sin(math.pi * k / (sides - 1))) for k in range(sides)]
    for j in range(sides - 1):
        (xa, ya), (xb, yb) = arc[j], arc[j + 1]
        frame.quad('roof_slate', (xb, yb, -half_l - 0.25), (xa, ya, -half_l - 0.25), (xa, ya, half_l + 0.25), (xb, yb, half_l + 0.25), cell=10.0)
        if fine(frame):
            frame.quad('oak_dark', (xa, ya - 0.05, -half_l - 0.25), (xb, yb - 0.05, -half_l - 0.25), (xb, yb - 0.05, half_l + 0.25),
                       (xa, ya - 0.05, half_l + 0.25), cell=10.0)
    block(frame, 'oak_dark', (0.0, 0.52, 0.0), (2.0, 0.12, 3.6), standing=True)
    for side in (-1, 1):
        block(frame, 'oak_weathered', (side * 0.97, 0.64, 0.0), (0.06, 1.34, 3.6), standing=True, long_axis=2)
        timber(frame, 'oak_dark', (side * 0.85, 0.42, -half_l - 0.1), (side * 0.85, 0.42, half_l + 0.1), 0.12, 0.14)
    block(frame, 'oak_weathered', (0.0, 0.64, -half_l + 0.03), (1.9, 1.34, 0.06), standing=True, long_axis=0)
    for side in (-1, 1):
        block(frame, 'oak_weathered', (side * 0.72, 0.64, half_l - 0.03), (0.5, 1.34, 0.06), standing=True, long_axis=1)
    block(frame, 'oak_weathered', (0.0, 1.62, half_l - 0.03), (0.95, 0.36, 0.06), standing=True, long_axis=0)
    for z in (-half_l + 0.03, half_l - 0.03):
        outline = [(-1.0, 1.98)] + [(x * 0.98, y) for x, y in arc[1:-1]] + [(1.0, 1.98)]
        pts = [(x, y, z) for x, y in outline]
        pts = pts[::-1] if z < 0 else pts
        frame.polygon('oak_weathered', pts[::-1] if z > 0 else pts)
    # the half door standing open
    hinge = Placement((0.45, 0.64, half_l + 0.01), yaw=-1.15)
    hinge.block(frame, 'door_oak', (-0.22, 0.5, 0.0), (0.44, 1.0, 0.05))
    block(frame, 'opening_dark', (0.0, 0.64, half_l - 0.05), (0.9, 1.0, 0.04), faces='Z')
    if near(frame):
        block(frame, 'opening_dark', (1.0, 1.35, 0.2), (0.03, 0.42, 0.5), faces='X')
        for dz in (-0.28, 0.28):
            block(frame, 'trim_white', (1.0, 1.35, 0.2 + dz), (0.05, 0.5, 0.05))
        for dy in (-0.24, 0.24):
            block(frame, 'trim_white', (1.0, 1.35 + dy, 0.2), (0.05, 0.05, 0.6))
        tube(frame, 'iron', (0.55, 2.35, -1.2), (0.55, 3.35, -1.2), 0.065, sides=6)
        tube(frame, 'iron', (0.55, 3.3, -1.2), (0.55, 3.5, -1.2), 0.13, 0.04, sides=6)
        for side in (-1, 1):
            timber(frame, 'oak_dark', (side * 0.45, 0.0, half_l + 1.1), (side * 0.45, 0.58, half_l + 0.12), 0.07, 0.05)
        for k in range(3):
            block(frame, 'oak_mid', (0.0, 0.18 * (k + 1) * 1.0, half_l + 0.75 - 0.3 * k), (0.9, 0.05, 0.26))
        prism(frame, 'oak_dark', (-1.6, 0.0, -0.6), 0.3, 0.6, sides=9, radius_top=0.27)
        prism(frame, 'iron', (-1.6, 0.15, -0.6), 0.31, 0.03, sides=9, cap=False)
    # wheels, axles and drawbar
    for side in (-1, 1):
        wheel(frame, 'oak_dark', 'iron', (side * 1.12, 0.55, -0.85), 0.55, (side, 0, 0), spokes=8, width=0.09)
        wheel(frame, 'oak_dark', 'iron', (side * 1.12, 0.38, 1.0), 0.38, (side, 0, 0), spokes=6, width=0.07)
    tube(frame, 'iron', (-1.2, 0.55, -0.85), (1.2, 0.55, -0.85), 0.04, sides=5)
    tube(frame, 'iron', (-1.2, 0.38, 1.0), (1.2, 0.38, 1.0), 0.035, sides=5)
    timber(frame, 'oak_dark', (0.0, 0.45, -half_l), (0.0, 0.2, -half_l - 1.4), 0.12, 0.1)
    # the hurdle pen to one side
    for k, (x, z, yaw) in enumerate(((3.4, -0.6, 0.0), (3.4, 2.0, 0.0), (4.6, 0.7, math.pi / 2), (2.2, 2.8, math.pi / 2 + 0.1))):
        _hurdle(frame, Placement((x, 0.0, z), yaw=yaw + s.child('h', k).uniform(-0.05, 0.05)))
    if near(frame):
        for k in range(5):
            sk = s.child('dung', k)
            lump(frame, 'manure', (sk.uniform(2.7, 4.2), 0.0, sk.uniform(0.0, 1.8)), 0.07, 0.6)
        lump(frame, 'hay', (3.5, 0.0, 0.8), 0.4, 0.6)
        lump(frame, 'hay', (3.0, 0.0, 1.2), 0.25, 0.6)


def _hurdle(frame: Frame, place: Placement) -> None:
    """A sheep hurdle 2.4 m long: two uprights, four rails and a diagonal brace, in a frame of its own."""
    for x in (-1.1, 1.1):
        place.tube(frame, 'oak_weathered', (x, 0.0, 0.0), (x, 1.0, 0.0), 0.04, sides=5, caps=False)
    for y in (0.2, 0.45, 0.7, 0.95):
        place.block(frame, 'oak_weathered', (0.0, y, 0.0), (2.3, 0.045, 0.04))
    place.tube(frame, 'oak_weathered', (-1.1, 0.2, 0.03), (1.1, 0.95, 0.03), 0.02, sides=4, caps=False)
    place.tube(frame, 'oak_weathered', (0.0, 0.0, 0.0), (0.0, 0.95, 0.0), 0.025, sides=4, caps=False)


@wayside('swing', radius=3.2, siting='village', triangles=600,
         reason='The tavern-keeper\'s children swing between two posts at the end of the green, and the bare earth under the seat is the only worn ground in the yard.')
def swing(frame: Frame, stream: Stream) -> None:
    """A swing on a bar between two crossed-leg posts 3 m high, rope and a plank seat, with a cut oak stub to climb on, a hoop and bare earth."""
    s = stream.child('swing')
    for x in (-1.4, 1.4):
        for z in (-0.75, 0.75):
            timber(frame, 'oak_dark', (x, -0.1, z), (x, 3.0, 0.0), 0.13, 0.13)
    timber(frame, 'oak_dark', (-1.6, 3.0, 0.0), (1.6, 3.0, 0.0), 0.14, 0.14)
    swing_angle = s.uniform(0.12, 0.3)
    seat = (0.0, 3.0 - 2.4 * math.cos(swing_angle), 2.4 * math.sin(swing_angle))
    for x in (-0.32, 0.32):
        path_tube(frame, 'rope', [(x, 2.95, 0.0), (x, seat[1] + 0.04, seat[2])], 0.016, sides=4)
        lump(frame, 'rope', (x, 2.92, 0.0), 0.04)
    block(frame, 'oak_weathered', seat, (0.8, 0.05, 0.24), pitch=-swing_angle, long_axis=0)
    prism(frame, 'oak_weathered', (2.3, -0.05, 0.8), 0.48, 0.8, sides=lod(frame, 9, 7, 5), radius_top=0.42)
    prism(frame, 'oak_mid', (2.3, 0.75, 0.8), 0.42, 0.0, sides=lod(frame, 9, 7, 5))
    if near(frame):
        for k in range(5):
            a = 2.0 * math.pi * k / 5 + 0.3
            block(frame, 'oak_weathered', (2.3 + math.cos(a) * 0.5, -0.05, 0.8 + math.sin(a) * 0.5), (0.28, 0.2, 0.12), yaw=-a, roll=0.5,
                  standing=True)
        ring_tube(frame, 'oak_mid', (1.85, 0.45, 1.5), (0.3, 0.2, 1.0), 0.4, 0.018, segments=12, sides=4)
        for k in range(10):
            sk = s.child('tuft', k)
            a = sk.uniform(0, 2 * math.pi)
            d = sk.uniform(1.8, 2.6)
            lump(frame, sk.choice(('leaf_light', 'leaf', 'flower_yellow', 'flower_white')), (math.cos(a) * d, 0.1, math.sin(a) * d), sk.uniform(0.15, 0.25))
    disc(frame, 'dirt_dark', (0.0, 0.012, 0.5), 1.5, sides=10, rx=1.1, stream=s.child('bare'), wobble=0.1)


@wayside('rut_puddles', radius=4.0, siting='gate', triangles=900,
         reason='Carts have turned in and out of the gate every market day for a year, and the clay holds the rain in the ruts.')
def rut_puddles(frame: Frame, stream: Stream) -> None:
    """A patch of mud 7 m long with four ridges of heaped earth marking two cart ruts, two puddles in the ruts, a stray plank, stones and straw."""
    s = stream.child('ruts')
    disc(frame, 'mud', (0.0, 0.014, 0.0), 2.1, sides=14, rx=3.6, stream=s.child('edge'), wobble=0.06)
    segments = lod(frame, 14, 10, 5)
    for k, z in enumerate((-1.0, -0.5, 0.5, 1.0)):
        xs = [float(v) for v in np.linspace(-3.2, 3.2, segments + 1)]
        edge = []
        for i, x in enumerate(xs):
            sk = s.child('ridge', k, i)
            fade = max(0.2, 1.0 - (abs(x) / 3.2) ** 3)
            edge.append((x, z + sk.uniform(-0.05, 0.05), 0.11 * fade * sk.uniform(0.8, 1.2)))
        for a, b in zip(edge, edge[1:]):
            for c0, c1 in ((-0.17, 0.0), (0.0, 0.17)):
                h0 = 0.0 if c0 < 0 else a[2]
                h1 = a[2] if c0 < 0 else 0.0
                g0 = 0.0 if c0 < 0 else b[2]
                g1 = b[2] if c0 < 0 else 0.0
                frame.quad('yard_mud', (b[0], g0 + 0.014, b[1] + c0), (a[0], h0 + 0.014, a[1] + c0), (a[0], h1 + 0.014, a[1] + c1),
                           (b[0], g1 + 0.014, b[1] + c1), cell=10.0)
    for x, z in ((-1.2, -0.75), (1.4, 0.75)):
        disc(frame, 'puddle', (x, 0.04, z), 0.17, sides=8, rx=0.7, stream=s.child('puddle', x), wobble=0.12)
    if near(frame):
        block(frame, 'oak_weathered', (2.3, 0.02, 0.1), (1.3, 0.04, 0.22), yaw=0.35, standing=True, long_axis=0)
        for k in range(9):
            sk = s.child('stone', k)
            block(frame, 'stone_rubble', (sk.uniform(-3.0, 3.0), 0.0, sk.uniform(-1.6, 1.6)), (0.14, 0.08, 0.1), yaw=sk.uniform(0, 3), standing=True)
        for k in range(6):
            sk = s.child('straw', k)
            lump(frame, 'hay', (sk.uniform(-2.8, 2.8), 0.02, sk.uniform(-1.5, 1.5)), sk.uniform(0.12, 0.2), 0.3)
        for k in range(6):
            sk = s.child('hoof', k)
            x = sk.uniform(-2.0, 2.0)
            for dz in (-0.05, 0.05):
                block(frame, 'plain_dark', (x + 0.03 * k, 0.02, 0.0 + dz * 3), (0.1, 0.01, 0.08), yaw=sk.uniform(-0.2, 0.2))


@wayside('signpost', radius=1.5, siting='crossroads', triangles=500,
         reason='Three roads meet at the crossroads, and the signpost points to the hill and the tavern, the next village and the mill.')
def signpost(frame: Frame, stream: Stream) -> None:
    """A weathered timber post 2.8 m high with three pointed arm boards, iron straps, a pointed cap and packing stones round its foot."""
    s = stream.child('sign')
    block(frame, 'oak_dark', (0.0, -0.15, 0.0), (0.17, 3.0, 0.17), roll=s.uniform(-0.02, 0.02), standing=True, long_axis=1)
    prism(frame, 'oak_dark', (0.0, 2.8, 0.0), 0.13, 0.14, sides=4, radius_top=0.01, cap=False)
    for k, (y, yaw) in enumerate(((2.5, 0.35), (2.17, math.pi + 0.2), (1.84, -math.pi / 2 + 0.3))):
        sk = s.child('arm', k)
        yaw += sk.uniform(-0.15, 0.15)
        reach = 0.68 + sk.uniform(0.0, 0.12)
        direction = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
        board(frame, 'sign_board', (direction[0] * reach, y, direction[2] * reach), 1.15, 0.2, 0.04, yaw=yaw, pointed=True)
        if near(frame):
            place = Placement((0.0, y, 0.0), yaw=yaw)
            for side in (-1, 1):
                for j in range(3):
                    if sk.child('mark', side, j).chance(0.85):
                        place.block(frame, 'plain_dark', (0.3 + 0.24 * j, 0.0, side * 0.026), (0.14, 0.05, 0.012))
            for x in (0.15,):
                place.block(frame, 'iron', (x, 0.0, 0.0), (0.04, 0.22, 0.12))
    for k in range(5):
        a = 0.4 + 2.0 * math.pi * k / 5
        block(frame, 'stone_rubble', (math.cos(a) * 0.4, -0.05, math.sin(a) * 0.4), (0.38, 0.28, 0.3), yaw=a, roll=s.child('p', k).uniform(-0.2, 0.2),
              standing=True)
    lump(frame, 'dirt_dark', (0.0, -0.1, 0.0), 0.5, 0.3)
    if near(frame):
        for k in range(4):
            lump(frame, ('leaf_light', 'flower_white', 'leaf', 'flower_yellow')[k], (0.7 * math.cos(1.6 * k + 0.5), 0.1, 0.7 * math.sin(1.6 * k + 0.5)), 0.2)


@wayside('boundary_hedgerow_gap', radius=4.7, siting='field', triangles=800,
         reason='The parish boundary runs along this hedge, and the stile lets walkers cross to the church path without a gate left open for the sheep.')
def boundary_hedgerow_gap(frame: Frame, stream: Stream) -> None:
    """A hedge 7 m long with a gap, a timber stile of two posts, a rail and steps up and down on either side, and berries in the hedge."""
    s = stream.child('hedge')
    for side in (-1, 1):
        cx = side * 2.35
        block(frame, 'hedge_core', (cx, -0.1, 0.0), (3.1, 1.5, 1.0), standing=True)
        for k in range(lod(frame, 11, 8, 0)):
            sk = s.child('top', side, k)
            lump(frame, sk.choice(('leaf', 'leaf_dark', 'leaf_light')), (cx + (k / 10 - 0.5) * 3.0 + sk.uniform(-0.15, 0.15), 1.5 + sk.uniform(0.0, 0.25),
                                                                       sk.uniform(-0.25, 0.25)), sk.uniform(0.45, 0.6))
        if near(frame):
            for k in range(12):
                sk = s.child('face', side, k)
                lump(frame, sk.choice(('leaf', 'leaf_dark', 'leaf_light')), (cx + (k / 11 - 0.5) * 2.9, 0.4 + sk.uniform(0.0, 0.9), (1 if k % 2 else -1) * 0.5), sk.uniform(0.32, 0.46))
            for k in range(4):
                sk = s.child('berry', side, k)
                lump(frame, sk.choice(('flower_red', 'flower_white', 'flower_yellow')), (cx + sk.uniform(-1.4, 1.4), sk.uniform(0.9, 1.7), sk.choice((-1, 1)) * 0.55), 0.1)
    for x in (-0.55, 0.55):
        timber(frame, 'oak_dark', (x, -0.15, 0.0), (x, 1.4, 0.0), 0.14, 0.14)
    timber(frame, 'oak_dark', (-0.6, 0.95, 0.0), (0.6, 0.95, 0.0), 0.12, 0.1)
    timber(frame, 'oak_weathered', (-0.5, 0.35, 0.0), (0.5, 0.35, 0.0), 0.1, 0.08)
    for side in (-1, 1):
        block(frame, 'oak_weathered', (0.0, 0.34, side * 0.38), (1.0, 0.07, 0.3), standing=False, long_axis=0)
        block(frame, 'oak_weathered', (0.0, 0.66, side * 0.24), (1.0, 0.07, 0.26), long_axis=0)
        timber(frame, 'oak_weathered', (-0.45, 0.0, side * 0.42), (-0.45, 0.3, side * 0.42), 0.08, 0.08)
        timber(frame, 'oak_weathered', (0.45, 0.0, side * 0.42), (0.45, 0.3, side * 0.42), 0.08, 0.08)
    disc(frame, 'dirt_dark', (0.0, 0.012, 0.0), 1.6, sides=10, rx=0.9, stream=s.child('path'), wobble=0.08)
    if near(frame):
        for k in range(6):
            sk = s.child('grass', k)
            lump(frame, 'leaf_light', (sk.uniform(-1.6, 1.6), 0.1, sk.choice((-1, 1)) * sk.uniform(0.9, 1.6)), 0.2)


@wayside('leaning_barn_ruin', radius=3.7, siting='field', triangles=800,
         reason='The field barn fell in the first winter after the wyverns, when nobody was left to mend its roof, and the farmers have been taking its boards for fuel.')
def leaning_barn_ruin(frame: Frame, stream: Stream) -> None:
    """Two timber frames of a field barn, one upright and one leaning, on stone footings with a corner of wall, and the fallen roof boards and rafters."""
    s = stream.child('barn')
    half_w, wall, ridge = 2.3, 2.4, 4.1
    for z, place in ((-1.5, Placement((0.0, 0.0, -1.5))), (1.5, Placement((0.0, 0.0, 1.5), pitch=s.uniform(0.28, 0.4), roll=0.04, yaw=0.05))):
        pt = place.point
        for x in (-half_w, half_w):
            timber(frame, 'oak_dark', pt((x, -0.2, 0.0)), pt((x, wall, 0.0)), 0.22, 0.2)
            timber(frame, 'oak_weathered', pt((x, 0.9, 0.0)), pt((x * 0.55, wall, 0.0)), 0.12, 0.12)
        timber(frame, 'oak_dark', pt((-half_w - 0.1, wall, 0.0)), pt((half_w + 0.1, wall, 0.0)), 0.2, 0.2)
        for x in (-half_w, half_w):
            if z < 0 or x < 0:
                timber(frame, 'oak_dark', pt((x * 1.04, wall, 0.0)), pt((x * 0.04, ridge, 0.0)), 0.16, 0.14)
        timber(frame, 'oak_weathered', pt((0.0, wall, 0.0)), pt((0.0, ridge - 0.1, 0.0)), 0.14, 0.14)
    for x in (-half_w, half_w):
        timber(frame, 'oak_dark', (x, 0.0, -1.7), (x, 0.0, 1.9), 0.22, 0.25)
        for z in (-1.5, 0.0, 1.5):
            block(frame, 'stone_rubble', (x, -0.15, z), (0.5, 0.3, 0.5), yaw=z, standing=True)
    block(frame, 'stone_rubble', (-half_w - 0.4, -0.1, 0.0), (0.5, 0.9, 2.6), standing=True)
    block(frame, 'stone_rubble', (-half_w - 0.1, -0.1, -1.8), (1.1, 0.6, 0.5), standing=True)
    # boards still on the standing frame's slope, and the rest fallen into the bay
    for k in range(lod(frame, 5, 4, 2)):
        t = 0.25 + 0.2 * k
        block(frame, 'roof_planks', (-half_w * (1 - t) - 0.1, wall + (ridge - wall) * t + 0.1, -0.8), (0.28, 0.04, 2.8), roll=0.5, long_axis=2)
    for k in range(lod(frame, 14, 8, 4)):
        sk = s.child('plank', k)
        block(frame, sk.choice(('roof_planks', 'oak_weathered')), (sk.uniform(-1.9, 1.9), 0.1 + 0.25 * sk.uniform(), sk.uniform(-1.2, 1.2)),
              (0.26, 0.04, sk.uniform(1.4, 2.6)), yaw=sk.uniform(-0.7, 0.7), pitch=sk.uniform(-0.45, 0.45), roll=sk.uniform(-0.3, 0.3), long_axis=2)
    for k in range(3):
        sk = s.child('rafter', k)
        a = (sk.uniform(-1.0, 1.0), 0.1, sk.uniform(-0.8, 0.8))
        b = (a[0] + sk.uniform(-2.0, 2.0), 0.5 + sk.uniform(0, 0.4), a[2] + sk.uniform(-1.5, 1.5))
        timber(frame, 'oak_dark', a, b, 0.14, 0.12)
    if near(frame):
        for k in range(10):
            sk = s.child('nettle', k)
            lump(frame, sk.choice(('leaf', 'leaf_dark', 'leaf_light')), (sk.uniform(-2.2, 2.2), 0.2, sk.uniform(-1.8, 1.8)), sk.uniform(0.2, 0.35))
        lump(frame, 'hay', (0.5, 0.03, 0.2), 0.45, 0.4)
