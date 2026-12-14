"""Where horses are tied and watered in the court: hitching rails, mounting blocks, troughs, a hand pump, hay and feed, and what horses leave.

Every model stands on the ground at its origin with its length along x and its front toward +z, except the hay rack, whose
origin is at the stable wall it hangs on (it stands out toward +z). The rails are oak posts hewn square with a round rail worn
pale on top where ropes have run, iron rings on staples, and a hank of rope. The trough is one block of stone hollowed
out, with a pump beside it; the wooden trough is planks banded in iron on trestles. ``horse_litter`` is the ground under a
rail: trampled earth, hoof prints, dung and straw, a flat decal that rests on the ground.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.court_wall import block_solid
from openglcontext_towns.heroes.furnishings_base import bar, nail, obox, revolve
from openglcontext_towns.heroes.grounds import SEED, Stamps, disc_solid, noise, sphere_solid, tone
from openglcontext_towns.parts import EYE
from openglcontext_towns.rng import Stream

__all__ = ['build_hitching_rail', 'build_mounting_block', 'build_trough_pump', 'build_trough_wood', 'build_hay_rack', 'build_feed_sacks',
           'build_hay_bundles', 'build_horse_litter', 'build_well']

UP = np.array([0.0, 1.0, 0.0])
Vec = tuple[float, float, float]


def _ring(stamps: Stamps, centre: Vec, radius: float, tube: float, *, count: int = 10, plane: str = 'xy') -> None:
    """An iron ring as a polygon of short rods, standing in the plane ``'xy'`` (across the rail) or ``'zy'``."""
    pts = []
    for k in range(count):
        a = 2 * math.pi * k / count
        u, v = math.cos(a) * radius, math.sin(a) * radius
        pts.append((centre[0] + u, centre[1] + v, centre[2]) if plane == 'xy' else (centre[0], centre[1] + v, centre[2] + u))
    for start, end in zip(pts, pts[1:] + pts[:1]):
        stamps.rod('iron', start, end, tube, sides=4, caps='none', smooth=False)


def build_hitching_rail(frame: Frame) -> None:
    """Two hewn oak posts 3 m apart with a round rail at 1.1 m worn pale on top, a lower rail, three iron rings and a hank of rope; 3.4 m long."""
    detail = frame.detail
    stream = Stream(SEED, 'hitching_rail')
    rng = noise(stream.child('shape'))
    half = 1.5
    if detail >= 2:
        for x in (-half, half):
            frame.box('oak_dark', np.array([x - 0.09, 0.0, -0.09]), EYE, (0.18, 1.35, 0.18), faces='xXyzZ', long_axis=1)
        frame.box('oak_mid', np.array([-half - 0.2, 1.03, -0.07]), EYE, (2 * half + 0.4, 0.14, 0.14), faces='xXyYzZ', long_axis=0)
        return
    for x in (-half, half):
        obox(frame, 'oak_dark', (x, 0.675, 0.0), np.eye(3), (0.09, 0.675, 0.09), bevel=0.02, grain=1, faces='xXYzZ')
        if detail == 0:
            obox(frame, 'oak_dark', (x, 1.38, 0.0), np.eye(3), (0.07, 0.03, 0.07), bevel=0.012, grain=1)
    # the lower rail is a plank on edge let into the posts, and each post has a brace to the ground
    frame.box('oak_dark', np.array([-half, 0.45, -0.035]), EYE, (2 * half, 0.13, 0.07), long_axis=0)
    with Stamps(frame) as st:
        shade = tone(stream.child('rail'), 0.8, 0.95)
        st.rod('oak_mid', (-half - 0.2, 1.1, 0.0), (half + 0.2, 1.1, 0.0), 0.07, sides=8 if detail == 0 else 5, caps='both', colour=shade, wobble=rng, wobble_amount=0.02)
        if detail == 0:
            # the top of the rail is worn pale by the ropes: short pale sleeves over the stretches where horses are tied
            for x in (-1.0, 0.0, 1.0):
                st.rod('oak_mid', (x - 0.25, 1.1, 0.0), (x + 0.25, 1.1, 0.0), 0.0725, sides=8, caps='none', colour=(1.12, 1.05, 0.95))
            for x in (-1.0, 0.0, 1.0):
                st.rod('iron', (x, 1.15, 0.075), (x, 1.15, 0.12), 0.012, sides=4, smooth=False)
                _ring(st, (x, 0.99, 0.12), 0.075, 0.011, plane='xy')
            # a hank of rope hung over the rail by the right post, its tail hanging
            for k in range(5):
                st.rod('sack', (1.1 + k * 0.03, 1.16 - 0.03 * (k % 2), 0.0), (1.1 + k * 0.03, 0.8, 0.09), 0.012, sides=4, caps='none', smooth=False)
            st.rod('sack', (1.2, 0.8, 0.09), (1.2, 0.62, 0.14), 0.014, 0.01, sides=4, smooth=False)
            for x in (-half, half):
                st.rod('oak_dark', (x, 0.4, 0.09), (x + (0.35 if x < 0 else -0.35), 0.95, 0.09), 0.03, sides=4, smooth=False, caps='none')
    # the posts stand in earth: a mound of trodden clay at each foot
    if detail == 0:
        with Stamps(frame) as st:
            for x in (-half, half):
                st.add('mud', disc_solid(10), (x, 0.01, 0.0), scale=(0.35, 1.0, 0.3), colour=(0.7, 0.65, 0.6))


def build_mounting_block(frame: Frame) -> None:
    """A mounting block of two squared stones: a step 0.28 m high under a block 0.5 m high, worn hollow on top and green in the joints."""
    detail = frame.detail
    stream = Stream(SEED, 'mounting_block')
    if detail >= 2:
        frame.box('stone_grey', np.array([-0.45, 0.0, -0.35]), EYE, (0.9, 0.75, 0.7), faces='xXzZ')
        return
    obox(frame, 'stone_grey', (0.0, 0.14, 0.0), np.eye(3), (0.47, 0.14, 0.36), bevel=0.04, grain=0)
    obox(frame, 'stone_grey', (-0.08, 0.5, -0.04), np.eye(3), (0.28, 0.25, 0.3), bevel=0.04, grain=1)
    if detail == 0:
        with Stamps(frame) as st:
            # moss in the joint and on the lower stone, grass in the angle between them
            for k in range(9):
                s = stream.child('moss', k)
                st.cards(s.choice(('leaf_dark', 'leaf')), (s.uniform(-0.45, 0.42), 0.03, s.uniform(-0.36, 0.36)), s.uniform(0.12, 0.22), s.uniform(0.1, 0.16), yaw=s.uniform(0, 3), count=2,
                         colour=(0.7, 0.9, 0.6))
            st.add('stone_dark', disc_solid(8), (-0.08, 0.755, -0.04), scale=(0.17, 1.0, 0.16), colour=(0.75, 0.75, 0.72))


def _trough(frame: Frame, material: str, length: float, width: float, height: float, wall: float, water: float, *, level: int) -> None:
    """A trough: an outer box of ``length`` by ``width`` by ``height`` hollowed with walls ``wall`` thick, water ``water`` below the rim."""
    hl, hw = length / 2.0, width / 2.0
    frame.box(material, np.array([-hl, 0.0, -hw]), EYE, (length, height, wall), faces='xXzZyY', long_axis=0)
    frame.box(material, np.array([-hl, 0.0, hw - wall]), EYE, (length, height, wall), faces='xXzZyY', long_axis=0)
    frame.box(material, np.array([-hl, 0.0, -hw + wall]), EYE, (wall, height, width - 2 * wall), faces='xXyYZ', long_axis=1)
    frame.box(material, np.array([hl - wall, 0.0, -hw + wall]), EYE, (wall, height, width - 2 * wall), faces='xXyYz', long_axis=1)
    frame.box(material, np.array([-hl + wall, 0.0, -hw + wall]), EYE, (length - 2 * wall, 0.14, width - 2 * wall), faces='y')
    frame.quad('water', (-hl + wall, height - water, -hw + wall), (-hl + wall, height - water, hw - wall), (hl - wall, height - water, hw - wall),
               (hl - wall, height - water, -hw + wall), cell=2.0)


def build_trough_pump(frame: Frame) -> None:
    """A stone trough 2 m long hollowed from one block, filled to within 8 cm of the rim, with an iron hand pump on a stone post at one end, a bucket and a wet patch."""
    detail = frame.detail
    if detail >= 2:
        frame.box('stone_grey', np.array([-1.0, 0.0, -0.4]), EYE, (2.0, 0.65, 0.8), faces='xXyYzZ')
        frame.box('stone_grey', np.array([-1.3, 0.0, -0.18]), EYE, (0.36, 1.1, 0.36), faces='xXyYzZ')
        return
    # the trough sits on two stone feet; the block's edges are rounded by wear
    _trough(frame, 'stone_grey', 2.0, 0.8, 0.65, 0.14, 0.09, level=detail)
    if detail == 0:
        obox(frame, 'stone_grey', (0.0, 0.66, -0.33), np.eye(3), (1.0, 0.02, 0.07), bevel=0.012, grain=0)
        obox(frame, 'stone_grey', (0.0, 0.66, 0.33), np.eye(3), (1.0, 0.02, 0.07), bevel=0.012, grain=0)
    # the pump: a stone post, an iron barrel with a spout over the trough, a long handle and a bucket on the post's hook
    x = -1.3
    frame.box('stone_blocks', np.array([x - 0.18, 0.0, -0.18]), EYE, (0.36, 0.6, 0.36), faces='xXyYzZ')
    obox(frame, 'oak_dark', (x, 0.85, 0.0), np.eye(3), (0.11, 0.5, 0.11), bevel=0.015, grain=1)
    if detail == 0:
        revolve(frame, 'iron', (x, 0.58, 0.0), [(0.0, 0.0), (0.12, 0.0), (0.1, 0.1), (0.07, 0.15), (0.07, 0.7), (0.095, 0.74), (0.095, 0.8), (0.0, 0.8)], count=10)
        bar(frame, 'iron', (x + 0.05, 1.22, 0.0), (x + 0.5, 1.08, 0.0), 0.05, 0.05)
        bar(frame, 'iron', (x + 0.5, 1.08, 0.0), (x + 0.5, 0.92, 0.0), 0.04, 0.04)
        bar(frame, 'iron', (x - 0.05, 1.3, 0.0), (x - 0.12, 1.55, 0.0), 0.025, 0.025)
        bar(frame, 'iron', (x - 0.12, 1.55, 0.0), (x + 0.7, 1.62, 0.0), 0.028, 0.028)
        # the bucket: staves, two hoops, a bail
        with Stamps(frame) as st:
            bx, bz = 0.55, 0.62
            st.rod('oak_mid', (bx, 0.0, bz), (bx, 0.32, bz), 0.15, 0.19, sides=12, caps='bottom', colour=(0.9, 0.85, 0.78))
            for y in (0.05, 0.27):
                st.rod('iron', (bx, y, bz), (bx, y + 0.02, bz), 0.158 + 0.012 * (y > 0.1) + 0.004, sides=12, caps='none')
            for a in np.linspace(0.0, math.pi, 8):
                p = (bx + math.cos(a) * 0.17, 0.32 + math.sin(a) * 0.17, bz)
                q = (bx + math.cos(a + 0.4) * 0.17, 0.32 + math.sin(a + 0.4) * 0.17, bz)
                st.rod('iron', p, q, 0.006, sides=3, caps='none', smooth=False)
            # a wet patch under the spout and drips down the trough's side
            st.add('puddle', disc_solid(16), (x + 0.5, 0.012, 0.0), scale=(0.6, 1.0, 0.5))
            st.add('puddle', disc_solid(16), (0.2, 0.012, 0.62), scale=(1.0, 1.0, 0.3))
    else:
        bar(frame, 'iron', (x, 0.6, 0.0), (x, 1.4, 0.0), 0.12, 0.12)
        bar(frame, 'iron', (x - 0.12, 1.55, 0.0), (x + 0.7, 1.62, 0.0), 0.04, 0.04)


def build_trough_wood(frame: Frame) -> None:
    """A plank trough on two trestles, two iron bands round it, filled with water, a hay-wisp caught in the corner."""
    detail = frame.detail
    stream = Stream(SEED, 'trough_wood')
    length, width, height = 2.0, 0.6, 0.6
    if detail >= 2:
        frame.box('oak_weathered', np.array([-1.0, 0.25, -0.3]), EYE, (2.0, 0.35, 0.6), faces='xXyYzZ')
        frame.box('oak_dark', np.array([-0.8, 0.0, -0.25]), EYE, (0.12, 0.25, 0.5), faces='xXzZ')
        return
    for x in (-0.75, 0.75):
        for z in (-0.22, 0.22):
            bar(frame, 'oak_dark', (x, 0.0, z), (x + (0.0), 0.28, z * 1.1), 0.1, 0.1)
        frame.box('oak_dark', np.array([x - 0.06, 0.24, -0.3]), EYE, (0.12, 0.06, 0.6), long_axis=2)
    y0 = 0.28
    hl, hw = length / 2.0, width / 2.0
    w = 0.04
    for sign in (-1.0, 1.0):
        planks = 3 if detail == 0 else 1
        for k in range(planks):
            s = stream.child('plank', int(sign), k)
            ph = (height - y0) / planks
            frame.box('oak_weathered', np.array([-hl, y0 + k * ph, sign * (hw - w) if sign > 0 else -hw]), EYE, (length, ph - 0.004, w),
                      faces='xXyYzZ', long_axis=0, color=tone(s, 0.72, 1.0))
    frame.box('oak_weathered', np.array([-hl, y0, -hw + w]), EYE, (w, height - y0, width - 2 * w), faces='xXyYZ', long_axis=1)
    frame.box('oak_weathered', np.array([hl - w, y0, -hw + w]), EYE, (w, height - y0, width - 2 * w), faces='xXyYz', long_axis=1)
    frame.box('oak_dark', np.array([-hl + w, y0, -hw + w]), EYE, (length - 2 * w, 0.02, width - 2 * w), faces='y')
    frame.quad('water', (-hl + w, height - 0.07, -hw + w), (-hl + w, height - 0.07, hw - w), (hl - w, height - 0.07, hw - w), (hl - w, height - 0.07, -hw + w), cell=2.0)
    if detail == 0:
        for x in (-0.6, 0.6):
            frame.box('iron', np.array([x - 0.02, y0 - 0.02, -hw - 0.012]), EYE, (0.04, height - y0 + 0.04, width + 0.024), faces='zZyY')
            for z in (-hw - 0.014, hw + 0.008):
                nail(frame, (x, y0 + 0.14, z), size=0.035)
                nail(frame, (x, y0 + 0.26, z), size=0.035)
        with Stamps(frame) as st:
            st.add('puddle', disc_solid(14), (0.0, 0.01, 0.55), scale=(0.8, 1.0, 0.2))


def build_hay_rack(frame: Frame) -> None:
    """A hay rack fixed to a stable wall: a sloped oak frame of vertical slats over a trough, hay pulled through the slats and fallen below. The wall is at z = 0."""
    detail = frame.detail
    stream = Stream(SEED, 'hay_rack')
    if detail >= 2:
        frame.box('oak_dark', np.array([-0.65, 1.0, 0.0]), EYE, (1.3, 0.85, 0.5), faces='xXyYZ')
        return
    # the trough along the bottom and the two side frames, tilted back to the wall
    obox(frame, 'oak_dark', (0.0, 1.0, 0.22), np.eye(3), (0.65, 0.04, 0.22), bevel=0.01, grain=0, faces='xXyYzZ')
    frame.box('oak_dark', np.array([-0.65, 1.0, 0.42]), EYE, (1.3, 0.12, 0.04), long_axis=0)
    for sx in (-1.0, 1.0):
        bar(frame, 'oak_dark', (sx * 0.64, 1.0, 0.03), (sx * 0.64, 1.85, 0.03), 0.07, 0.05)
        bar(frame, 'oak_dark', (sx * 0.64, 1.85, 0.03), (sx * 0.64, 1.1, 0.46), 0.05, 0.05)
    bar(frame, 'oak_dark', (-0.64, 1.85, 0.03), (0.64, 1.85, 0.03), 0.07, 0.05)
    slats = 11 if detail == 0 else 5
    with Stamps(frame) as st:
        for k in range(slats):
            x = -0.56 + 1.12 * k / (slats - 1)
            st.rod('oak_dark', (x, 1.1, 0.46), (x, 1.82, 0.05), 0.016, sides=4, smooth=False, caps='none')
        if detail == 0:
            for k in range(70):
                s = stream.child('hay', k)
                x, y = s.uniform(-0.55, 0.55), s.uniform(1.2, 1.75)
                z = 0.05 + (1.82 - y) * 0.55 + s.uniform(0.0, 0.05)
                a = (x, y, z)
                b = (x + s.uniform(-0.1, 0.1), y - s.uniform(0.05, 0.25), z + s.uniform(0.05, 0.2))
                st.rod('hay', a, b, 0.006, sides=3, caps='none', smooth=False, colour=tone(s, 0.8, 1.1, warm=0.2))
            # hay on the floor beneath
            for k in range(30):
                s = stream.child('fallen', k)
                x, z = s.uniform(-0.6, 0.6), s.uniform(0.2, 0.7)
                yaw = s.uniform(0, 3.14)
                st.rod('hay', (x, 0.005, z), (x + math.cos(yaw) * 0.25, 0.01, z + math.sin(yaw) * 0.25), 0.006, sides=3, caps='none', smooth=False, colour=tone(s, 0.7, 1.0, warm=0.2))
    if detail > 0:
        frame.box('hay', np.array([-0.55, 1.15, 0.06]), EYE, (1.1, 0.6, 0.3), faces='xXyYZ')


def build_feed_sacks(frame: Frame) -> None:
    """Three sacks of oats leaning on one another, the middle one open and spilling, a hoop-bound bucket, a hay hook, and grain on the ground."""
    detail = frame.detail
    stream = Stream(SEED, 'feed_sacks')
    if detail >= 2:
        frame.box('sack', np.array([-0.6, 0.0, -0.3]), EYE, (1.2, 0.7, 0.6), faces='xXyYzZ')
        return
    sides, rings = (10, 6) if detail == 0 else (6, 3)
    with Stamps(frame) as st:
        for k, (x, z, h, yaw) in enumerate(((-0.35, 0.0, 0.72, 0.3), (0.2, -0.05, 0.62, -0.2), (-0.05, 0.38, 0.45, 0.6))):
            s = stream.child('sack', k)
            colour = tone(s, 0.8, 1.05, warm=0.1)
            st.ball('sack', (x, h * 0.5, z), (0.25, h * 0.5, 0.18), sides=sides, rings=rings, yaw=yaw, colour=colour)
            if detail == 0:
                st.rod('sack', (x, h * 0.9, z), (x + 0.02, h + 0.1, z), 0.1, 0.05, sides=8, caps='none', colour=colour)
                st.rod('leather', (x, h * 0.9 + 0.04, z), (x, h * 0.9 + 0.06, z), 0.105, sides=8, caps='none')
        if detail == 0:
            # grain spilled from the open sack, in a little fan on the ground, and loose on the sack's lap
            for j in range(40):
                s = stream.child('grain', j)
                x, z = 0.5 + s.uniform(0.0, 1.0) ** 0.8 * 0.55 * math.cos(s.uniform(-0.8, 0.8)), 0.15 + s.uniform(-0.3, 0.3)
                st.add('hay', sphere_solid(4, 2), (x, 0.01, z), scale=(0.012, 0.006, 0.008), colour=tone(s, 0.8, 1.1, warm=0.3))
            st.rod('oak_mid', (0.9, 0.0, -0.1), (0.9, 0.28, -0.1), 0.13, 0.16, sides=10, caps='bottom', colour=(0.85, 0.8, 0.72))
            st.rod('iron', (0.9, 0.06, -0.1), (0.9, 0.08, -0.1), 0.135, sides=10, caps='none')
            st.rod('iron', (0.9, 0.22, -0.1), (0.9, 0.24, -0.1), 0.152, sides=10, caps='none')
            st.add('hay', disc_solid(10), (0.9, 0.27, -0.1), scale=(0.15, 1.0, 0.15), colour=(1.0, 0.95, 0.8))
    if detail == 1:
        frame.box('oak_mid', np.array([0.78, 0.0, -0.22]), EYE, (0.24, 0.3, 0.24), faces='xXyYzZ')


def build_hay_bundles(frame: Frame) -> None:
    """Three bales of hay, two stacked and one beside, bound with twine, with loose hay forked off the top and a pitchfork stuck in the stack."""
    detail = frame.detail
    stream = Stream(SEED, 'hay_bundles')
    bales = ((-0.5, 0.0, 0.0, 0.1), (0.5, 0.0, 0.05, -0.05), (-0.45, 0.45, 0.02, 0.2))
    size = (0.9, 0.45, 0.45)
    if detail >= 2:
        frame.box('hay', np.array([-1.0, 0.0, -0.3]), EYE, (2.0, 0.9, 0.9), faces='xXyYzZ')
        return
    for k, (x, y, z, yaw) in enumerate(bales):
        c, s_ = math.cos(yaw), math.sin(yaw)
        axes = np.array([[c, 0.0, -s_], [0.0, 1.0, 0.0], [s_, 0.0, c]])
        base = np.array([x, y, z]) + np.array([0.0, 0.0 if k < 2 else 0.0, 0.0])
        lift = 0.0 if k < 2 else 0.45
        frame.box('hay', base + np.array([0.0, lift, 0.0]) - axes[0] * 0.45 - axes[2] * 0.225, axes, size, faces='xXyYzZ', long_axis=0, color=tone(stream.child('b', k), 0.85, 1.05, warm=0.15))
    if detail == 0:
        with Stamps(frame) as st:
            for k, (x, y, z, yaw) in enumerate(bales):
                lift = 0.0 if k < 2 else 0.45
                c, s_ = math.cos(yaw), math.sin(yaw)
                for j in range(90):
                    s = stream.child('straw', k, j)
                    u, v = s.uniform(-0.45, 0.45), s.uniform(0.0, 0.45)
                    face = s.integer(0, 3)
                    if face == 0:    # the +z face
                        local = (u, v, 0.225)
                    elif face == 1:  # the -z face
                        local = (u, v, -0.225)
                    else:            # the top
                        local = (u, 0.45, s.uniform(-0.225, 0.225))
                    p = np.array([x + local[0] * c + local[2] * s_, y + lift + local[1], z - local[0] * s_ + local[2] * c])
                    d = np.array([c * s.uniform(0.6, 1.0) * (1 if s.uniform(0, 1) < 0.5 else -1), s.uniform(-0.1, 0.3), -s_ * s.uniform(0.6, 1.0)])
                    d = d / np.linalg.norm(d) * s.uniform(0.12, 0.3)
                    st.rod('hay', p, p + d, 0.005, sides=3, caps='none', smooth=False, colour=tone(s, 0.8, 1.15, warm=0.2))
                for end in (-0.12, 0.12):
                    st.rod('sack', (x + end * c, y + lift - 0.003, z - end * s_ - 0.23), (x + end * c, y + lift + 0.453, z - end * s_ - 0.23), 0.007, sides=3, caps='none', smooth=False)
            # loose hay forked off the top and fallen in front
            for j in range(60):
                s = stream.child('loose', j)
                x, z = s.uniform(-1.0, 1.1), s.uniform(0.3, 0.9) * (1 if s.uniform(0, 1) < 0.7 else 0.4)
                yaw = s.uniform(0, 6.28)
                st.rod('hay', (x, 0.01, z), (x + math.cos(yaw) * 0.3, 0.015, z + math.sin(yaw) * 0.3), 0.007, sides=3, caps='none', smooth=False,
                       colour=tone(s, 0.7, 1.05, warm=0.2))
            # the pitchfork: an ash shaft stuck in the stack, with an iron head of three tines
            st.rod('oak_mid', (0.9, 0.15, 0.2), (0.7, 1.5, 0.1), 0.017, 0.015, sides=6, caps='both')
            for dx in (-0.05, 0.0, 0.05):
                st.rod('iron', (0.9 + dx, 0.15, 0.2), (0.9 + dx * 0.4, -0.0 + 0.0, 0.18), 0.006, sides=3, caps='none', smooth=False)


def build_horse_litter(frame: Frame) -> None:
    """The ground under a hitching rail: trampled earth in an irregular patch, hoof prints, dung and straw; a decal 3 m by 2.2 m resting on the ground."""
    detail = frame.detail
    stream = Stream(SEED, 'horse_litter')
    if detail >= 2:
        frame.quad('mud', (-1.4, 0.012, 1.0), (1.4, 0.012, 1.0), (1.4, 0.012, -1.0), (-1.4, 0.012, -1.0), cell=3.0)
        return
    with Stamps(frame) as st:
        patches = 9 if detail == 0 else 4
        for k in range(patches):
            s = stream.child('earth', k)
            st.add('mud', disc_solid(14), (s.uniform(-1.0, 1.0), 0.012 + 0.002 * k, s.uniform(-0.6, 0.6)), scale=(s.uniform(0.5, 0.9), 1.0, s.uniform(0.35, 0.6)), roll=s.uniform(0, 3),
                   colour=tone(s, 0.65, 1.0))
        if detail == 0:
            for k in range(26):
                s = stream.child('hoof', k)
                x, z = s.uniform(-1.3, 1.3), s.uniform(-0.8, 0.8)
                a = s.uniform(0, 6.28)
                st.add('dirt_dark', disc_solid(8), (x, 0.03, z), scale=(0.07, 1.0, 0.055), roll=a, colour=(0.55, 0.5, 0.45))
                st.add('mud', disc_solid(8), (x + math.cos(a) * 0.02, 0.034, z - math.sin(a) * 0.02), scale=(0.04, 1.0, 0.03), roll=a, colour=(0.85, 0.8, 0.75))
            for k in range(7):
                s = stream.child('dung', k)
                cx, cz = s.uniform(-1.1, 1.1), s.uniform(-0.7, 0.7)
                for _ in range(s.integer(2, 5)):
                    st.ball('manure', (cx + s.uniform(-0.12, 0.12), 0.025, cz + s.uniform(-0.1, 0.1)), (0.07 * s.uniform(0.7, 1.2), 0.04, 0.06), sides=6, rings=3,
                            yaw=s.uniform(0, 3), colour=tone(s, 0.7, 1.2, warm=0.3))
            for k in range(46):
                s = stream.child('straw', k)
                x, z = s.uniform(-1.3, 1.3), s.uniform(-0.85, 0.85)
                yaw = s.uniform(0, 6.28)
                n = s.uniform(0.15, 0.4)
                st.rod('hay', (x, 0.03, z), (x + math.cos(yaw) * n, 0.036, z + math.sin(yaw) * n), 0.0055, sides=3, caps='none', smooth=False, colour=tone(s, 0.8, 1.15, warm=0.2))
        else:
            for k in range(3):
                s = stream.child('dung', k)
                st.ball('manure', (s.uniform(-1.0, 1.0), 0.02, s.uniform(-0.6, 0.6)), (0.1, 0.04, 0.08), sides=5, rings=2)


def build_well(frame: Frame) -> None:
    """A well head of three courses of fieldstone 1.2 m across and 0.65 m high on a flagged apron, two oak posts with a windlass, a bucket on its rope, a stone slab to lay over it and a wet patch."""
    detail = frame.detail
    stream = Stream(SEED, 'well')
    if detail >= 2:
        frame.box('stone_rubble', np.array([-0.62, 0.0, -0.62]), EYE, (1.24, 0.65, 1.24), faces='xXyYzZ')
        frame.box('oak_dark', np.array([-0.9, 1.7, -0.1]), EYE, (1.8, 0.2, 0.2))
        return
    sides = 14 if detail == 0 else 8
    rng = noise(stream.child('shape'))
    with Stamps(frame) as st:
        st.add('flagstone', disc_solid(sides + 2), (0.0, 0.01, 0.0), scale=(1.5, 1.0, 1.5))
        if detail == 0:
            for course in range(3):
                for k in range(12):
                    s = stream.child('stone', course, k)
                    a = (k + 0.5 * (course % 2)) * 2 * math.pi / 12
                    r = 0.58 + s.uniform(-0.02, 0.025)
                    st.add('stone_rubble', block_solid(0.85), (math.cos(a) * r, course * 0.21, math.sin(a) * r), scale=(0.17, 0.2, 0.16), rotation=_yaw(math.pi / 2 - a),
                           colour=tone(s, 0.65, 1.0), wobble=rng, wobble_amount=0.04, box_uv=True)
            st.add('water', disc_solid(12), (0.0, 0.5, 0.0), scale=0.44)
        else:
            st.rod('stone_rubble', (0.0, 0.0, 0.0), (0.0, 0.65, 0.0), 0.62, 0.6, sides=sides, caps='top')
        for sx in (-0.8, 0.8):
            st.rod('oak_dark', (sx, 0.0, 0.0), (sx, 1.7, 0.0), 0.07, 0.065, sides=6, caps='both')
        st.rod('oak_dark', (-0.9, 1.75, 0.0), (0.9, 1.75, 0.0), 0.07, sides=6)
        if detail == 0:
            st.rod('oak_mid', (-0.85, 1.35, 0.0), (0.85, 1.35, 0.0), 0.06, sides=8)
            st.rod('sack', (-0.1, 1.35, 0.0), (-0.1, 0.78, 0.0), 0.012, sides=4, caps='none')
            st.rod('oak_dark', (-0.1, 0.5, 0.0), (-0.1, 0.74, 0.0), 0.13, 0.15, sides=8, caps='bottom', colour=(0.85, 0.85, 0.85))
            st.rod('iron', (0.85, 1.35, 0.0), (1.02, 1.35, 0.0), 0.012, sides=4)
            st.rod('iron', (1.02, 1.35, 0.0), (1.02, 1.1, 0.08), 0.012, sides=4)
            st.add('puddle', disc_solid(14), (0.4, 0.014, 0.95), scale=(0.7, 1.0, 0.3))
            st.add('stone_grey', block_solid(0.85), (1.35, 0.0, -0.6), scale=(0.35, 0.07, 0.3), rotation=np.eye(3), colour=(0.8, 0.8, 0.78), box_uv=True)
    if detail < 2:
        frame.box('oak_dark', np.array([-0.95, 1.75, -0.12]), EYE, (1.9, 0.12, 0.24), long_axis=0)


def _yaw(angle: float) -> np.ndarray:
    """A turn of ``angle`` radians about +y."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
