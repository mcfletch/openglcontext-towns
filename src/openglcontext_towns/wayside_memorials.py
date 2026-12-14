"""Wayside pieces that remember something: a wyvern's bones, graves, a cross, standing and boundary stones, a gatepost, a gibbet, a shrine."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside_kit import (
    UP,
    Placement,
    block,
    disc,
    drape,
    fine,
    loft,
    lump,
    near,
    organic_stored,
    path_tube,
    ring_points,
    ring_tube,
    rod,
    tube,
)
from openglcontext_towns.wayside_registry import wayside

BONE = 'bone_weathered'
STONES = ('stone_grey', 'stone_granite', 'stone_dark', 'stone_rubble')


def _stack(frame: Frame, stream: Stream, at: tuple[float, float], radius: float, courses: int) -> None:
    """A heap of flat stones in ``courses`` rings, each ring narrower than the one below, round a core of rubble."""
    x0, z0 = at
    prism(frame, 'stone_rubble', (x0, -0.1, z0), radius * 0.62, courses * 0.15, sides=7, radius_top=radius * 0.2)
    for course in range(courses):
        ring_radius = radius * (1.0 - 0.8 * course / max(courses, 1)) * 0.6
        count = max(3, round(6.0 - 5.0 * course / courses))
        for k in range(count if near(frame) else (count + 1) // 2):
            s = stream.child('stone', course, k)
            a = 2.0 * math.pi * (k + s.uniform(-0.3, 0.3)) / count + course * 0.7
            reach = ring_radius * (0.9 if count > 3 else 0.2)
            size = radius * s.uniform(0.38, 0.62)
            block(frame, s.choice(STONES), (x0 + math.cos(a) * reach, course * 0.15 - 0.02, z0 + math.sin(a) * reach),
                  (size, 0.11 + 0.05 * s.uniform(), size * s.uniform(0.6, 0.9)), yaw=s.uniform(0.0, math.pi),
                  pitch=s.uniform(-0.1, 0.1), roll=s.uniform(-0.1, 0.1), standing=True)


def _turf(frame: Frame, stream: Stream, spots: list[tuple[float, float, float]], leaf: str = 'leaf_light') -> None:
    """Turf lumps with a leaf clump on each, at (x, z, radius) in ``spots``."""
    for k, (x, z, r) in enumerate(spots):
        s = stream.child('turf', k)
        lump(frame, 'grass', (x + s.uniform(-0.1, 0.1), 0.0, z + s.uniform(-0.1, 0.1)), r, 0.4)
        if near(frame):
            lump(frame, leaf, (x + s.uniform(-0.2, 0.2), 0.12, z + s.uniform(-0.2, 0.2)), r * 0.45)


@wayside('wyvern_bones', radius=6.0, siting='hilltop', triangles=3300,
         reason='The wyvern that nested in the watchtower was brought down on the hill, and nobody has moved what the crows left.')
def wyvern_bones(frame: Frame, stream: Stream) -> None:
    """A ribcage of nine arches over a spine, a long neck to a skull and a jaw, a tail, and folded wing bones, half sunk in turf."""
    from openglcontext_towns.heroes.organics import place_organic
    s = stream.child('bones')
    if organic_stored(frame, 'wyvern_skeleton'):
        place_organic(frame, 'wyvern_skeleton', (0.0, 0.0, 0.0), length=7.4, yaw=math.pi / 2)
        _turf(frame, s, [(-2.4, 0.5, 0.7), (-0.4, -0.7, 0.8), (1.5, 0.6, 0.7), (3.0, -0.2, 0.6)])
        return
    scale = s.uniform(0.95, 1.1)
    count = 9
    # the spine: ribcage arches hold it up in the middle, the neck and tail lie nearly on the turf
    for k in range(count):
        t = (k + 0.5) / count
        x = (-1.4 + 0.35 * k) * scale
        height = (0.9 + 0.9 * math.sin(math.pi * t)) * scale
        half = (0.55 + 0.75 * math.sin(math.pi * t)) * scale
        broken = 0.55 if k in (1, 6) else 0.85 if k in (3, 7) else 1.0
        lean = s.child('lean', k).uniform(-0.12, 0.12)
        steps = 7
        for side in (-1, 1):
            reach = broken if side < 0 else 1.0
            arc = []
            for j in range(steps + 1):
                angle = math.pi * 0.5 * j / steps * reach
                arc.append((x + lean * math.sin(angle), height * math.cos(angle) - 0.12, side * half * math.sin(angle)))
            path_tube(frame, BONE, arc, 0.05 * scale, 0.025 * scale, sides=4)
    spine = [(-4.4 * scale + 0.0, 0.1, -0.5 * scale), (-3.0 * scale, 0.12, -0.2 * scale), (-1.5 * scale, 0.95, 0.0), (0.0, 1.75 * scale, 0.0),
             (1.5 * scale, 1.0, 0.0), (2.6 * scale, 0.5, 0.25 * scale), (3.7 * scale, 0.42, 0.6 * scale), (4.7 * scale, 0.14, 0.6 * scale)]
    path_tube(frame, BONE, spine, 0.07 * scale, 0.03 * scale, sides=5)
    # vertebrae strung along the spine
    for k in range(24 if fine(frame) else 12):
        t = k / (23 if fine(frame) else 11)
        seg = min(int(t * (len(spine) - 1)), len(spine) - 2)
        f = t * (len(spine) - 1) - seg
        p = np.array(spine[seg]) * (1 - f) + np.array(spine[seg + 1]) * f
        size = 0.17 * (1.0 - 0.6 * abs(t - 0.45)) * scale
        block(frame, BONE, tuple(p), (size * 0.9, size, size), yaw=s.child('v', k).uniform(0, 3.0), pitch=s.child('p', k).uniform(-0.2, 0.2))
    # the skull at the end of the neck and the jaw beside it
    head = np.array([4.7 * scale, 0.14, 0.6 * scale])
    tube(frame, BONE, head + np.array([-0.1, 0.1, 0.0]), head + np.array([0.95, 0.04, -0.12]), 0.2 * scale, 0.06 * scale, sides=5)
    block(frame, BONE, tuple(head + np.array([-0.15, 0.2, 0.0])), (0.4 * scale, 0.3 * scale, 0.42 * scale), yaw=0.2)
    for sign in (-1, 1):
        lump(frame, 'plain_dark', tuple(head + np.array([0.12, 0.34, sign * 0.17])), 0.07 * scale)
    jaw = np.array([4.5 * scale, 0.05, -0.55 * scale])
    for sign in (-1, 1):
        tube(frame, BONE, jaw + np.array([0.0, 0.0, sign * 0.1]), jaw + np.array([1.1, 0.0, sign * 0.04 - 0.08]), 0.045 * scale, 0.025 * scale,
             sides=4)
        if near(frame):
            for j in range(7 if fine(frame) else 3):
                f = (j + 1) / 8.0
                base = jaw + np.array([f * 1.1, 0.03, sign * 0.1 - f * 0.1 * 0 + sign * 0.0])
                tube(frame, BONE, tuple(base), tuple(base + np.array([0.0, 0.1, 0.0])), 0.02 * scale, 0.004, sides=3, caps=False)
    # folded wing: upper arm, forearm and four finger bones laid on the turf beside the ribs
    shoulder = np.array([0.4 * scale, 0.3, 1.1 * scale])
    elbow = shoulder + np.array([-1.3, 0.1, 0.9]) * scale
    wrist = elbow + np.array([1.7, 0.05, 0.5]) * scale
    path_tube(frame, BONE, [shoulder, elbow, wrist], 0.06 * scale, 0.045 * scale, sides=4)
    for joint in (shoulder, elbow, wrist):
        lump(frame, BONE, tuple(joint), 0.1 * scale, 0.8)
    for k in range(4):
        spread = (k - 1.5) * 0.28
        tip = wrist + np.array([-0.6 - 0.35 * k, -0.15, 1.6 - 0.18 * abs(k - 1.5) - spread * 0.5]) * scale
        rod(frame, BONE, wrist, tip, 0.02 * scale, sides=3)
    # the turf closing over what lies lowest
    _turf(frame, s, [(-3.4, -0.4, 0.8), (-2.2, 0.3, 0.7), (1.8, -0.3, 0.8), (3.5, 0.9, 0.7), (5.2, 0.5, 0.6), (5.2, -0.5, 0.7), (0.0, -1.1, 0.8)])


@wayside('grave_markers', radius=4.9, siting='hilltop', triangles=1200,
         reason='Five villagers and two of the adventurer\'s company who died clearing the watchtower lie in a row under a cairn.')
def grave_markers(frame: Frame, stream: Stream) -> None:
    """A row of seven graves, five with wooden markers and two with stone headstones, mounded with turf, and a cairn with a helmet at the end."""
    for k in range(7):
        s = stream.child('grave', k)
        x = -3.9 + 1.1 * k + s.uniform(-0.08, 0.08)
        z = s.uniform(-0.2, 0.2)
        yaw = s.uniform(-0.15, 0.15)
        lump(frame, 'grass' if k % 3 else 'dirt_dark', (x, 0.0, z + 0.55), 0.42, 0.32)
        if near(frame):
            lump(frame, s.choice(('flower_white', 'flower_yellow', 'leaf_light')), (x + s.uniform(-0.15, 0.15), 0.12, z + 0.55), 0.14)
        if k in (2, 5):
            block(frame, STONES[k % 2], (x, 0.0, z), (0.5, 0.62, 0.12), yaw=yaw, pitch=s.uniform(-0.05, 0.05), standing=True)
            tube(frame, STONES[k % 2], (x - math.sin(yaw) * 0.06, 0.62, z - math.cos(yaw) * 0.06),
                 (x + math.sin(yaw) * 0.06, 0.62, z + math.cos(yaw) * 0.06), 0.25, sides=8)
            if near(frame):
                for row in range(3):
                    block(frame, 'stone_dark', (x + s.child('t', row).uniform(-0.04, 0.04), 0.3 + 0.1 * row, z + 0.07), (0.28 - 0.05 * row, 0.03, 0.02),
                          yaw=yaw)
        else:
            lean = s.uniform(-0.12, 0.12)
            block(frame, 'oak_weathered', (x, 0.0, z), (0.1, 0.95, 0.08), yaw=yaw, roll=lean, standing=True, long_axis=1)
            block(frame, 'oak_weathered', (x - lean * 0.6, 0.68, z), (0.42, 0.08, 0.06), yaw=yaw, roll=lean, long_axis=0)
            if near(frame) and k in (0, 3):
                ring_tube(frame, 'leaf', (x - lean * 0.6, 0.68, z + 0.06), (0, 0, 1), 0.15, 0.03, segments=10)
            if near(frame) and k == 1:
                drape(frame, 'cloth_madder', (x - 0.08, 0.62, z + 0.05), (x + 0.1, 0.62, z + 0.05), 0.3, s)
    cairn_stream = stream.child('cairn')
    _stack(frame, cairn_stream, (3.95, -0.1), 0.9, 4)
    lump(frame, 'iron', (3.95, 0.7, -0.1), 0.15, 0.8)
    rod(frame, 'iron', (4.05, 0.72, -0.1), (4.35, 1.1, -0.05), 0.02, sides=3)


@wayside('wayside_cross', radius=2.1, siting='crossroads', triangles=500,
         reason='The villagers set up a stone cross at the crossroads to ask the saints to keep what came out of the tower from the road.')
def wayside_cross(frame: Frame, stream: Stream) -> None:
    """A ring-headed stone cross on a shaft, a socket block and three octagonal steps, with moss and offerings at its foot."""
    s = stream.child('cross')
    size = s.uniform(0.95, 1.1)
    y = 0.0
    for radius, height in ((1.7, 0.2), (1.3, 0.2), (0.95, 0.2)):
        prism(frame, 'stone_blocks', (0.0, y - (0.05 if y == 0 else 0), 0.0), radius * size, height * size + (0.05 if y == 0 else 0), sides=8)
        y += height * size
    block(frame, 'stone_blocks', (0.0, y, 0.0), (0.8 * size, 0.45 * size, 0.8 * size), standing=True)
    y += 0.45 * size
    prism(frame, 'stone_blocks', (0.0, y, 0.0), 0.2 * size, 2.1 * size, sides=8, radius_top=0.14 * size)
    y += 2.1 * size
    prism(frame, 'stone_blocks', (0.0, y, 0.0), 0.2 * size, 0.1 * size, sides=8, radius_top=0.16 * size)
    y += 0.1 * size
    block(frame, 'stone_blocks', (0.0, y, 0.0), (0.26 * size, 0.95 * size, 0.18 * size), standing=True)
    arm_y = y + 0.62 * size
    block(frame, 'stone_blocks', (0.0, arm_y, 0.0), (0.98 * size, 0.24 * size, 0.18 * size))
    ring_tube(frame, 'stone_blocks', (0.0, arm_y, 0.0), (0, 0, 1), 0.36 * size, 0.045 * size, segments=14, sides=4)
    if near(frame):
        for dx, dy in ((-0.5, 0.0), (0.5, 0.0), (0.0, 0.5), (0.0, -0.26)):
            block(frame, 'stone_dark', (dx * size, arm_y + dy * size, 0.1 * size), (0.07, 0.07, 0.03))
        drape(frame, 'cloth_madder', (-0.2 * size, arm_y - 0.12, 0.1), (-0.12 * size, arm_y - 0.12, 0.1), 0.45, s, columns=2, rows=2)
        for k in range(6):
            a = 2.0 * math.pi * (k + s.child('m', k).uniform(-0.2, 0.2)) / 6
            lump(frame, 'leaf_dark', (math.cos(a) * 1.55 * size, 0.1, math.sin(a) * 1.55 * size), 0.22, 0.6)
        for k in range(4):
            lump(frame, ('flower_white', 'flower_yellow', 'flower_pink', 'flower_red')[k], (0.6 * size * math.cos(k * 1.6 + 0.4), 0.62,
                                                                                         0.6 * size * math.sin(k * 1.6 + 0.4)), 0.1)


@wayside('standing_stone', radius=1.4, siting='field', triangles=600,
         reason='A boundary stone older than the village, leaning, with a ring cut in it; the farmers plough round it and leave bread at its foot.')
def standing_stone(frame: Frame, stream: Stream) -> None:
    """A tall leaning granite stone with a carved ring on its face, wedged with packing stones in a ring of turf."""
    s = stream.child('stone')
    height = s.uniform(2.2, 2.7)
    lean = s.uniform(0.08, 0.14)
    rings = []
    for j in range(6):
        t = j / 5.0
        width = (0.5 - 0.2 * t ** 1.3 + 0.1 * math.sin(3.0 * t)) * s.child('w', j).uniform(0.9, 1.1)
        depth = 0.3 - 0.1 * t
        rings.append(ring_points((lean * t * height, t * height, 0.0), width, depth, 7, stream=s.child('r', j), wobble=0.1, phase=0.3))
    loft(frame, 'stone_monolith', rings)
    face = 0.3 - 0.06
    ring_tube(frame, 'stone_dark', (lean * 0.5 * height, 0.5 * height, face), (0, 0, 1), 0.26, 0.035, segments=14)
    if near(frame):
        ring_tube(frame, 'stone_dark', (lean * 0.5 * height, 0.5 * height, face), (0, 0, 1), 0.12, 0.03, segments=10)
        block(frame, 'stone_dark', (lean * 0.5 * height, 0.5 * height, face), (0.04, 0.5, 0.04))
        block(frame, 'stone_dark', (lean * 0.5 * height, 0.5 * height, face), (0.5, 0.04, 0.04))
    for k in range(5):
        a = 0.5 + 2.0 * math.pi * k / 5
        sk = s.child('pack', k)
        block(frame, 'stone_rubble', (math.cos(a) * 0.62, -0.05, math.sin(a) * 0.42), (0.5, 0.32, 0.4), yaw=a + sk.uniform(-0.4, 0.4),
              roll=sk.uniform(-0.2, 0.2), standing=True)
    for k in range(8):
        a = s.child('tuft', k).uniform(0, 2 * math.pi)
        lump(frame, 'leaf_light' if k % 3 else 'flower_yellow', (math.cos(a) * 1.0, 0.1, math.sin(a) * 0.9), 0.24)
    lump(frame, 'loaf', (0.3, 0.05, 0.75), 0.07, 0.6)
    disc(frame, 'grass', (0.0, 0.015, 0.0), 1.15, sides=10, stream=s.child('turf'), wobble=0.1)


@wayside('imperial_milestone', radius=1.0, siting='roadside', triangles=400,
         reason='The empire marked every league of its road, and the village still stands beside the one stone that kept its top for two centuries.')
def imperial_milestone(frame: Frame, stream: Stream) -> None:
    """A square tapering stone pillar 1.2 m high with rows of worn lettering and carved bands, a broken top and the broken piece at its foot."""
    s = stream.child('mile')
    half = ((0.27, 0.0), (0.25, 0.45), (0.22, 0.95))
    rings = [ring_points((0.0, y, 0.0), h * math.sqrt(2), h * math.sqrt(2), 4, phase=math.pi / 4) for h, y in half]
    top_heights = [1.0 + s.child('top', k).uniform(0.0, 0.2) for k in range(4)]
    rings.append([(p[0] * 0.95, top_heights[k], p[2] * 0.95) for k, p in enumerate(ring_points((0, 0, 0), 0.22 * math.sqrt(2), 0.22 * math.sqrt(2), 4,
                                                                                               phase=math.pi / 4))])
    loft(frame, 'stone_blocks', rings, bottom=False)
    block(frame, 'stone_blocks', (0.0, -0.06, 0.0), (0.64, 0.2, 0.64), standing=True)
    for y in (0.22, 0.98):
        width = 0.56 if y < 0.5 else 0.47
        block(frame, 'stone_dark', (0.0, y, 0.0), (width, 0.035, width))
    if near(frame):
        for row, y in enumerate((0.42, 0.55, 0.68, 0.81)):
            face = 0.25 - 0.03 * (y / 0.95) + 0.002
            for k in range(7):
                if s.child('letter', row, k).chance(0.8):
                    block(frame, 'stone_dark', (-0.15 + 0.05 * k, y, face), (0.035, 0.065, 0.025), faces='xXYzZ')
    block(frame, 'stone_blocks', (0.52, 0.0, 0.42), (0.3, 0.22, 0.26), yaw=0.7, roll=0.1, standing=True)
    block(frame, 'stone_grey', (-0.45, 0.0, 0.5), (0.14, 0.1, 0.12), yaw=0.2, standing=True)
    for k in range(4):
        a = 0.8 + 1.4 * k
        lump(frame, 'leaf_dark', (math.cos(a) * 0.4, 0.05, math.sin(a) * 0.4), 0.14, 0.6)
    lump(frame, 'flower_white', (0.0, 0.1, 0.55), 0.1)


@wayside('gatepost_eagle', radius=2.2, siting='gate', triangles=2800,
         reason='The old estate gate kept the empire\'s stone eagle until a storm threw one down, and nobody has had the heart to lift it.')
def gatepost_eagle(frame: Frame, stream: Stream) -> None:
    """Two square stone gateposts 3 m apart, the left still crowned with a weathered eagle and the right with its eagle fallen at its foot."""
    s = stream.child('gate')
    for side, x in ((-1, -1.5), (1, 1.5)):
        rings = [ring_points((x, y, 0.0), 0.34, 0.34, 4, phase=math.pi / 4, stream=s.child('r', side, y), wobble=0.01)
                 for y in (-0.05, 0.6, 1.4, 2.0)]
        loft(frame, 'stone_blocks', rings)
        block(frame, 'stone_dark', (x, 2.0, 0.0), (0.74, 0.12, 0.74), standing=True)
        block(frame, 'stone_dark', (x, 2.12, 0.0), (0.6, 0.1, 0.6), standing=True)
        if near(frame):
            for y in (0.5, 1.15, 1.75):
                block(frame, 'iron', (x - side * 0.34, y, -0.1), (0.1, 0.07, 0.07))
    if organic_stored(frame, 'eagle_finial'):
        from openglcontext_towns.heroes.organics import place_organic
        place_organic(frame, 'eagle_finial', (-1.5, 2.22, 0.0), height=0.8, yaw=0.2)
        place_organic(frame, 'eagle_finial', (1.35, 0.0, 0.9), height=0.8, yaw=1.2, roll=1.4, anchor='base')
    else:
        _eagle(frame, Placement((-1.5, 2.22, 0.0), yaw=0.2), broken=False)
        _eagle(frame, Placement((1.35, 0.1, 0.9), yaw=1.2, pitch=0.2, roll=1.25), broken=True)
    for k in range(2):
        block(frame, 'oak_weathered', (0.1 + 0.4 * k, 0.0, 0.5 - 0.15 * k), (1.1, 0.04, 0.16), yaw=0.4 + 0.5 * k, roll=0.1, long_axis=0)
    lump(frame, 'leaf_dark', (1.7, 0.12, 0.45), 0.22, 0.6)
    lump(frame, 'leaf_light', (1.2, 0.1, 0.2), 0.2)


def _eagle(frame: Frame, place: Placement, *, broken: bool) -> None:
    """A stone eagle about 0.7 m tall with its wings half open, perched facing +z; ``broken`` takes the beak and a wing tip off it."""
    stone = 'stone_warm'
    for dx in (-0.07, 0.07):
        place.tube(frame, stone, (dx, 0.0, 0.02), (dx, 0.16, 0.0), 0.04, 0.035, sides=5)
        place.block(frame, stone, (dx, 0.01, 0.07), (0.04, 0.025, 0.1))
    place.block(frame, stone, (0.0, 0.31, -0.02), (0.26, 0.3, 0.42), pitch=-0.4)
    place.lump(frame, stone, (0.0, 0.34, 0.1), 0.15, 1.1)
    place.lump(frame, stone, (0.0, 0.58, 0.17), 0.095)
    if not broken:
        place.tube(frame, stone, (0.0, 0.57, 0.23), (0.0, 0.5, 0.36), 0.035, 0.008, sides=4)
    for side in (-1, 1):
        place.block(frame, stone, (side * 0.36, 0.5, -0.1), (0.44, 0.04, 0.22), yaw=side * 0.35, roll=side * 0.5)
        place.block(frame, stone, (side * 0.3, 0.38, -0.2), (0.36 if not (broken and side > 0) else 0.2, 0.035, 0.18), yaw=side * 0.6,
                    roll=side * 0.25)
        place.block(frame, stone, (side * 0.17, 0.4, -0.02), (0.18, 0.12, 0.3), roll=side * 0.4)
    place.block(frame, stone, (0.0, 0.2, -0.32), (0.08, 0.02, 0.3), pitch=-0.6)
    place.block(frame, stone, (0.07, 0.2, -0.31), (0.07, 0.02, 0.28), pitch=-0.6, yaw=-0.2)
    place.block(frame, stone, (-0.07, 0.2, -0.31), (0.07, 0.02, 0.28), pitch=-0.6, yaw=0.2)
    if near(frame):
        place.lump(frame, 'leaf_dark', (0.05, 0.08, 0.04), 0.07, 0.6)


@wayside('stone_cairn', radius=1.8, siting='cliff-foot', triangles=500,
         reason='Each hand that carried someone down from the tower added a stone, and the rag on the pole is the last one tied.')
def stone_cairn(frame: Frame, stream: Stream) -> None:
    """A waist-high cairn of flat stones with a pole stuck in the top and a rag on it, scattered stones and turf round the foot."""
    s = stream.child('cairn')
    _stack(frame, s, (0.0, 0.0), 1.3, 7)
    top = 7 * 0.15
    rod(frame, 'oak_weathered', (0.0, top - 0.3, 0.0), (0.1, 2.9, 0.04), 0.035, sides=5)
    drape(frame, 'cloth_madder', (0.1, 2.75, 0.04), (0.6, 2.7, 0.04), 0.3, s, columns=3, rows=2, billow=0.08)
    for k in range(6):
        sk = s.child('loose', k)
        a = sk.uniform(0, 2 * math.pi)
        size = sk.uniform(0.15, 0.3)
        block(frame, sk.choice(STONES), (math.cos(a) * 1.25, 0.0, math.sin(a) * 1.25), (size, size * 0.55, size * 0.8), yaw=a, standing=True)
    for k in range(4):
        a = 1.3 * k + 0.4
        lump(frame, 'leaf_light', (math.cos(a) * 1.35, 0.1, math.sin(a) * 1.35), 0.3)
    lump(frame, 'flower_white', (0.7, 0.55, 0.5), 0.08)


@wayside('gibbet_empty', radius=1.9, siting='crossroads', triangles=700,
         reason='The hanging post at the crossroads has been empty since the wyverns came; the cage swings open and the villagers go round by the hedge.')
def gibbet_empty(frame: Frame, stream: Stream) -> None:
    """A timber gibbet 3.4 m high on a stone footing, a chain of links from its arm to an empty iron cage with its door swung open."""
    s = stream.child('gibbet')
    reach = 1.15
    block(frame, 'stone_blocks', (0.0, -0.1, 0.0), (1.1, 0.4, 1.1), standing=True)
    beam(frame, 'oak_dark', np.array([0.0, 0.3, 0.0]), np.array([0.0, 3.4, 0.0]), 0.2, 0.2, np.array([1.0, 0.0, 0.0]))
    beam(frame, 'oak_dark', np.array([0.0, 3.3, 0.0]), np.array([reach, 3.3, 0.0]), 0.16, 0.16, UP)
    beam(frame, 'oak_dark', np.array([0.0, 2.55, 0.0]), np.array([reach * 0.75, 3.28, 0.0]), 0.11, 0.11, np.array([0.0, 0.0, 1.0]))
    cx = reach - 0.08
    links = 8 if near(frame) else 4
    for k in range(links):
        y = 3.22 - k * (0.85 / links)
        block(frame, 'iron', (cx, y, 0.0), (0.045, 0.14, 0.02), yaw=0.0 if k % 2 else math.pi / 2)
    base, mid, roof, r = 1.25, 1.7, 2.2, 0.22
    for k in range(8):
        a = 2.0 * math.pi * k / 8
        if k == 2:
            continue
        c, d = math.cos(a), math.sin(a)
        path_tube(frame, 'iron', [(cx + c * r * 0.9, base, d * r * 0.9), (cx + c * r, mid, d * r), (cx + c * r * 0.4, roof, d * r * 0.4)], 0.016, sides=3)
    for y, radius in ((base + 0.03, r * 0.9), (mid, r), (roof - 0.12, r * 0.55)):
        ring_tube(frame, 'iron', (cx, y, 0.0), UP, radius, 0.02, segments=10, sides=3)
    disc(frame, 'iron', (cx, base, 0.0), r * 0.9, sides=8)
    angle = 2.0 * math.pi * 2 / 8
    door = Placement((cx + math.cos(angle) * r, base, math.sin(angle) * r), yaw=-1.1)
    for x in (0.0, 0.2):
        door.tube(frame, 'iron', (x, 0.0, 0.0), (x, 0.95, 0.0), 0.014, sides=3, caps=False)
    for y in (0.0, 0.47, 0.95):
        door.tube(frame, 'iron', (0.0, y, 0.0), (0.2, y, 0.0), 0.014, sides=3, caps=False)
    lump(frame, 'plain_dark', (cx * 0.5, 3.42, 0.0), 0.09, 0.7)
    lump(frame, 'plain_dark', (cx * 0.5 + 0.1, 3.5, 0.0), 0.06)
    for k in range(3):
        sk = s.child('bone', k)
        a = sk.uniform(0, 6.28)
        tube(frame, BONE, (math.cos(a) * 0.9, 0.03, math.sin(a) * 0.9), (math.cos(a) * 0.9 + 0.25, 0.03, math.sin(a) * 0.9 + 0.1), 0.02, sides=4)
    disc(frame, 'dirt_dark', (0.0, 0.01, 0.0), 1.6, sides=10, stream=s.child('bare'), wobble=0.12)


@wayside('shrine_niche', radius=1.2, siting='roadside', triangles=500,
         reason='Travellers asked for a safe road past the hill, so the village built a niche into the wall where a candle is kept burning.')
def shrine_niche(frame: Frame, stream: Stream) -> None:
    """A stone wall stub with an arched niche holding a candle in a glass lantern, a shelf of offerings, ribbons and a worn step."""
    s = stream.child('shrine')
    depth = 0.5
    block(frame, 'stone_warm', (0.0, -0.05, 0.0), (1.8, 1.0, depth), standing=True)
    for side in (-1, 1):
        block(frame, 'stone_warm', (side * 0.59, 0.95, 0.0), (0.62, 0.95, depth), standing=True)
    block(frame, 'stone_rubble', (0.0, 0.95, -0.15), (0.56, 0.95, 0.2), standing=True)
    centre_y = 1.37
    for k in range(7):
        a = math.pi * (k + 0.5) / 7
        mid = 0.37
        block(frame, 'stone_blocks', (-math.cos(a) * mid, centre_y + math.sin(a) * mid, 0.0), (0.16, 0.2, depth), roll=a - math.pi / 2)
    block(frame, 'stone_dark', (0.0, 1.92, 0.0), (2.0, 0.1, 0.64), standing=False)
    block(frame, 'stone_dark', (0.0, 0.9, 0.12), (0.62, 0.06, 0.36))
    block(frame, 'flagstone', (0.0, 0.0, 0.55), (1.1, 0.08, 0.55), standing=True)
    # the candle in its glass
    block(frame, 'lamp', (0.0, 1.03, 0.08), (0.1, 0.16, 0.1), standing=True)
    block(frame, 'iron', (0.0, 1.19, 0.08), (0.12, 0.025, 0.12), standing=True)
    ring_tube(frame, 'iron', (0.0, 1.24, 0.08), UP, 0.035, 0.008, segments=6, sides=3)
    if near(frame):
        for k in range(4):
            block(frame, 'iron', ((-0.045, 0.045)[k % 2], 1.03, (0.035, 0.125)[k // 2]), (0.01, 0.16, 0.01), standing=True)
        prism(frame, 'clay_pot', (-0.22, 0.96, 0.18), 0.08, 0.06, sides=7, radius_top=0.1)
        lump(frame, 'loaf', (0.2, 1.0, 0.16), 0.07, 0.6)
        for k in range(3):
            block(frame, 'gold', (0.12 + 0.05 * k, 0.96, 0.28), (0.03, 0.006, 0.03), yaw=s.child('c', k).uniform(0, 3))
        lump(frame, 'flower_white', (-0.2, 1.05, 0.2), 0.07)
        lump(frame, 'flower_red', (0.28, 1.02, 0.1), 0.06)
        block(frame, 'oak_mid', (-0.12, 0.96, 0.05), (0.06, 0.2, 0.05), standing=True)
        for k, colour in enumerate(('cloth_madder', 'cloth_woad', 'cloth_weld')):
            drape(frame, colour, (-0.2 + 0.2 * k, 1.64, 0.27), (-0.15 + 0.2 * k, 1.64, 0.27), 0.34 + 0.05 * k, s.child('rib', k), columns=2, rows=2)
        for k in range(5):
            lump(frame, 'ivy', (0.85 * math.cos(k) * 0.9, 1.6 + 0.2 * (k % 3), 0.26), 0.17)
        for k in range(4):
            lump(frame, ('flower_yellow', 'flower_white', 'flower_pink', 'flower_yellow')[k], (-0.55 + 0.4 * k, 0.1, 0.6 + 0.1 * (k % 2)), 0.12)
