"""Wayside pieces of farm work: skeps, a dovecote, a scarecrow, hay, washing, firewood, a pump, a well, tools and a dung heap."""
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
    lod,
    loft,
    lump,
    near,
    path_tube,
    ring_points,
    ring_tube,
    rod,
    timber,
    tube,
    wheel,
)
from openglcontext_towns.wayside_registry import wayside
from openglcontext_towns.yard import cart, trough


@wayside('beehive_row', radius=2.8, siting='yard', triangles=1600,
         reason='The widow who keeps the village bees sells honey and wax at the gate, and her six skeps stand behind a wall that keeps the wind off.')
def beehive_row(frame: Frame, stream: Stream) -> None:
    """Six straw skeps on a stone bench in front of a low wall, with flowers along the foot of it."""
    s = stream.child('bees')
    block(frame, 'stone_warm', (0.0, 0.0, -0.75), (4.4, 1.0, 0.4), standing=True)
    block(frame, 'stone_dark', (0.0, 1.0, -0.75), (4.5, 0.1, 0.5), standing=True)
    for end in (-1, 1):
        for back in (-1, 1):
            block(frame, 'stone_grey', (end * 2.0, 0.0, -0.1 + 0.35 * back), (0.22, 0.5, 0.22), standing=True)
    block(frame, 'stone_grey', (0.0, 0.5, -0.1), (4.5, 0.1, 0.9), standing=True)
    for k in range(6):
        sk = s.child('skep', k)
        x = -2.0 + 0.8 * k + sk.uniform(-0.05, 0.05)
        height = sk.uniform(0.42, 0.52)
        rings = []
        profile = ((0.0, 0.29), (0.12, 0.33), (0.25, 0.3), (0.36, 0.2), (0.45, 0.09))
        for dy, r in profile:
            y = 0.6 + dy * height / 0.45
            rings.append(ring_points((x, y, -0.1), r, r, lod(frame, 9, 7, 5), phase=sk.uniform(0, 1)))
        loft(frame, 'thatch_gold', rings)
        if near(frame):
            ring_tube(frame, 'thatch_gold_ridge', (x, 0.66, -0.1), UP, 0.31, 0.012, segments=9, sides=3)
            ring_tube(frame, 'thatch_gold_ridge', (x, 0.82, -0.1), UP, 0.325, 0.012, segments=9, sides=3)
            block(frame, 'opening_dark', (x, 0.605, 0.2), (0.12, 0.05, 0.02), faces='Z')
            if k % 2 == 0:
                lump(frame, 'plain_dark', (x + 0.05, 0.62, 0.22), 0.025)
    for k in range(9):
        sk = s.child('flower', k)
        lump(frame, sk.choice(('flower_pink', 'flower_white', 'flower_yellow', 'flower_red', 'leaf_light')), (-2.1 + 0.52 * k, 0.15, 0.55), 0.19)
    block(frame, 'stone_rubble', (0.0, 0.0, -1.05), (4.6, 1.5, 0.3), standing=True)
    block(frame, 'stone_dark', (0.0, 1.5, -1.05), (4.7, 0.1, 0.42), standing=True)


@wayside('dovecote', radius=1.8, siting='village', triangles=1100,
         reason='The manor kept doves for eggs and meat through the winter, and the tower outlasted the manor.')
def dovecote(frame: Frame, stream: Stream) -> None:
    """A round stone tower 5 m high with three rows of pigeonholes, a low door, string courses, and a conical thatch roof with a flight hole."""
    s = stream.child('dove')
    sides = lod(frame, 14, 12, 10)
    radius, wall = 1.35, 3.3
    prism(frame, 'stone_warm', (0.0, -0.1, 0.0), radius, wall + 0.1, sides=sides, radius_top=radius * 0.93, cap=False)
    prism(frame, 'stone_dark', (0.0, 0.5, 0.0), radius + 0.05, 0.14, sides=sides, cap=True)
    prism(frame, 'stone_dark', (0.0, 2.1, 0.0), radius * 0.97, 0.12, sides=sides, cap=True)
    prism(frame, 'stone_dark', (0.0, wall, 0.0), radius * 1.0, 0.14, sides=sides, radius_top=radius * 1.12, cap=False)
    prism(frame, 'thatch_gold', (0.0, wall + 0.14, 0.0), radius * 1.12, 1.9, sides=sides, radius_top=0.03, cap=False)
    prism(frame, 'thatch_gold_ridge', (0.0, wall + 0.14 + 1.9, 0.0), 0.05, 0.25, sides=5, radius_top=0.01, cap=False)
    block(frame, 'door_oak', (0.0, -0.05, radius * 0.98), (0.8, 1.7, 0.1), standing=True)
    block(frame, 'stone_dark', (0.0, 1.7, radius * 0.99), (1.0, 0.12, 0.2))
    if near(frame):
        count = lod(frame, 12, 8, 0)
        for row, y in enumerate((2.45, 2.8, 3.1)):
            for k in range(count):
                a = 2.0 * math.pi * (k + (0.5 if row % 2 else 0.0)) / count
                shell = radius * (0.97 - 0.07 * (y / wall))
                yaw = math.pi / 2 - a
                p = (math.cos(a) * shell, y, math.sin(a) * shell)
                block(frame, 'stone_dark', (p[0], y - 0.13, p[2]), (0.3, 0.05, 0.14), yaw=yaw)
                block(frame, 'opening_dark', p, (0.16, 0.18, 0.03), yaw=yaw, faces='Z')
        # the flight lantern in the roof, facing the open side
        block(frame, 'oak_dark', (0.0, wall + 1.05, radius * 0.5), (0.5, 0.45, 0.45), standing=True)
        block(frame, 'opening_dark', (0.0, wall + 1.2, radius * 0.5 + 0.23), (0.28, 0.25, 0.02), faces='Z')
        prism(frame, 'thatch_gold', (0.0, wall + 1.5, radius * 0.5), 0.4, 0.3, sides=4, radius_top=0.02, cap=False)
        for k in range(5):
            sk = s.child('pigeon', k)
            a = sk.uniform(0.0, 2.0 * math.pi)
            r = radius * 1.12 * (1.0 - 0.35)
            lump(frame, 'stone_grey', (math.cos(a) * r, wall + 0.55, math.sin(a) * r), 0.07, 0.8)
        for k in range(5):
            a = 0.9 * k
            lump(frame, 'leaf_dark' if k % 2 else 'ivy', (math.cos(a) * (radius + 0.02), 0.4 + 0.3 * (k % 3), math.sin(a) * (radius + 0.02)), 0.22)


@wayside('scarecrow', radius=1.1, siting='field', triangles=1100,
         reason='The farmers made a scarecrow after the wyverns left, and the crows have not yet worked out that the hat is all that is in it.')
def scarecrow(frame: Frame, stream: Stream) -> None:
    """A timber cross 2 m high with a sack head, a broad hat, a ragged coat on the arms, straw at the cuffs and a crow on one arm."""
    s = stream.child('crow')
    lean = s.uniform(-0.1, 0.1)
    block(frame, 'oak_weathered', (0.0, -0.1, 0.0), (0.1, 2.0, 0.1), roll=lean, standing=True, long_axis=1)
    block(frame, 'oak_weathered', (-lean * 1.4, 1.45, 0.0), (1.5, 0.08, 0.07), roll=lean, long_axis=0)
    for side in (-1, 1):
        beam(frame, 'oak_weathered', np.array([side * 0.2, -0.05, -0.5]), np.array([0.0, 0.9, 0.0]), 0.06, 0.06, np.array([1.0, 0, 0]))
    cy, cx = 1.45, -lean * 1.4
    # head and hat
    lump(frame, 'sack', (-lean * 1.9, 1.78, 0.0), 0.17, 1.05)
    prism(frame, 'plain_dark', (-lean * 1.9, 1.9, 0.0), 0.32, 0.03, sides=lod(frame, 10, 8, 6))
    prism(frame, 'plain_dark', (-lean * 1.9, 1.92, 0.0), 0.16, 0.2, sides=lod(frame, 8, 6, 5), radius_top=0.12)
    if near(frame):
        for side in (-1, 1):
            lump(frame, 'plain_dark', (-lean * 1.9 + side * 0.06, 1.78, 0.15), 0.025)
    # coat: a body panel and two sleeves hanging from the arms, ragged at the hem
    for face, z in ((1, 0.06), (-1, -0.06)):
        body = [(cx - 0.3, cy + 0.05, z), (cx + 0.3, cy + 0.05, z), (cx + 0.32, cy - 0.5, z * 1.5), (cx + 0.1, cy - 0.62, z * 1.5),
                (cx - 0.05, cy - 0.5, z * 1.5), (cx - 0.2, cy - 0.68, z * 1.5), (cx - 0.33, cy - 0.45, z * 1.5)]
        frame.polygon('cloth_russet', body if face > 0 else body[::-1])
    for side in (-1, 1):
        x = cx + side * 0.7
        drape(frame, 'cloth_russet', (x - 0.14, cy + 0.04, 0.0), (x + 0.14, cy + 0.04, 0.0), 0.5, s.child('sleeve', side), columns=3, rows=2)
        drape(frame, 'cloth_russet', (x + 0.14, cy + 0.04, 0.0), (x - 0.14, cy + 0.04, 0.0), 0.5, s.child('sleeve2', side), columns=3, rows=2)
        if near(frame):
            for k in range(3):
                lump(frame, 'hay', (cx + side * (0.74 + 0.04 * k), cy - 0.5 + 0.03 * k, 0.04 * (k - 1)), 0.07, 0.7)
    for k in range(4):
        lump(frame, 'hay', (cx + 0.12 * (k - 1.5), cy - 0.64, 0.1), 0.06)
    lump(frame, 'hay', (cx, cy + 0.2, 0.0), 0.1)
    # the crow on the left arm
    crow = (cx - 0.55, cy + 0.14, 0.0)
    lump(frame, 'plain_dark', crow, 0.075, 0.9)
    lump(frame, 'plain_dark', (crow[0] - 0.07, crow[1] + 0.07, 0.0), 0.04)
    tube(frame, 'iron', (crow[0] - 0.1, crow[1] + 0.07, 0.0), (crow[0] - 0.19, crow[1] + 0.05, 0.0), 0.012, 0.004, sides=3)
    block(frame, 'plain_dark', (crow[0] + 0.12, crow[1] - 0.01, 0.0), (0.12, 0.02, 0.05), roll=0.2)
    for k in range(4):
        sk = s.child('tuft', k)
        a = sk.uniform(0, 6.28)
        lump(frame, 'leaf_light', (math.cos(a) * 0.5, 0.08, math.sin(a) * 0.5), 0.17)


@wayside('hay_wagon', radius=2.8, siting='field', triangles=1700,
         reason='The last load of hay was left on its cart when the horn sounded, and the pitchfork is still where it was thrown.')
def hay_wagon(frame: Frame, stream: Stream) -> None:
    """A two-wheeled farm cart heaped with hay, a pitchfork leaning on it and wisps of hay on the ground."""
    s = stream.child('wagon')
    cart(frame, 0.0, 0.0, 0.0, s.child('cart'), loaded='hay')
    for k in range(7):
        sk = s.child('heap', k)
        x = -0.9 + 0.3 * k + sk.uniform(-0.1, 0.1)
        for layer in range(2):
            lump(frame, 'hay', (x, 1.3 + 0.28 * layer + sk.uniform(0, 0.08), sk.uniform(-0.3, 0.3) + 0.0), sk.uniform(0.38, 0.55) - 0.1 * layer, 0.75)
    for k in range(5 if near(frame) else 0):
        sk = s.child('wisp', k)
        lump(frame, 'hay', (sk.uniform(-1.6, 1.6), 0.08, sk.uniform(0.9, 1.9)), sk.uniform(0.15, 0.28), 0.5)
    fork = Placement((1.5, 0.0, 1.55), yaw=-0.3)
    fork.tube(frame, 'oak_weathered', (0.0, 0.0, 0.0), (0.0, 1.65, -0.55), 0.022, sides=5)
    fork.tube(frame, 'iron', (-0.1, 1.62, -0.55), (0.1, 1.62, -0.55), 0.015, sides=3)
    for dx in (-0.1, 0.0, 0.1):
        fork.tube(frame, 'iron', (dx, 1.62, -0.55), (dx, 1.98, -0.62), 0.012, 0.005, sides=3)


@wayside('hay_rick', radius=2.9, siting='field', triangles=1000,
         reason='Hay is stacked on staddle stones above the damp and the rats, and the ladder stays against it until the last cutting is in.')
def hay_rick(frame: Frame, stream: Stream) -> None:
    """A long thatched hay rick 4 m by 2.2 m on six staddle stones, a plank floor under it and a ladder against its side."""
    s = stream.child('rick')
    length = s.uniform(3.8, 4.4)
    half_l, half_w = length / 2, 1.1
    for k in range(3):
        for z in (-0.8, 0.8):
            x = -half_l + 0.35 + (length - 0.7) * k / 2
            prism(frame, 'stone_grey', (x, 0.0, z), 0.16, 0.45, sides=lod(frame, 8, 6, 5), radius_top=0.1, cap=False)
            prism(frame, 'stone_grey', (x, 0.45, z), 0.1, 0.05, sides=lod(frame, 8, 6, 5), radius_top=0.3)
    for z in (-0.8, 0.8):
        timber(frame, 'oak_dark', (-half_l, 0.52, z), (half_l, 0.52, z), 0.12, 0.1)
    for k in range(int(length / 0.3)):
        x = -half_l + 0.15 + 0.3 * k
        block(frame, 'oak_weathered', (x, 0.5, 0.0), (0.26, 0.05, 2.0), long_axis=2, faces='xXYzZ' if fine(frame) else 'Y')
    # the stack: vertical sides, a rounded eave and a thatched ridge
    sections = [-half_l, -half_l + 0.35, 0.0, half_l - 0.35, half_l]
    shrink = [0.82, 0.97, 1.0, 0.97, 0.82]
    profile = [(1.0, 0.55), (1.0, 1.5), (0.88, 2.15), (0.45, 2.6), (0.0, 2.8), (-0.45, 2.6), (-0.88, 2.15), (-1.0, 1.5), (-1.0, 0.55)]
    prev = None
    for x, scale in zip(sections, shrink):
        ring = [(x, 0.55 + (y - 0.55) * scale, z * half_w * scale) for z, y in profile]
        if prev is not None:
            for j in range(len(ring)):
                j1 = (j + 1) % len(ring)
                p, q = prev, ring
                mat = 'hay' if j in (0, 8, 1, 7) else 'thatch_gold'
                frame.quad(mat, p[j], q[j], q[j1], p[j1], cell=10.0)
        prev = ring
    end0 = [(sections[0], 0.55 + (y - 0.55) * shrink[0], z * half_w * shrink[0]) for z, y in profile]
    end1 = [(sections[-1], 0.55 + (y - 0.55) * shrink[-1], z * half_w * shrink[-1]) for z, y in profile]
    frame.polygon('hay', end0)
    frame.polygon('hay', end1[::-1])
    if near(frame):
        tube(frame, 'thatch_gold_ridge', (-half_l * 0.9, 2.82, 0.0), (half_l * 0.9, 2.82, 0.0), 0.1, sides=5)
        for k in range(6):
            sk = s.child('tuft', k)
            lump(frame, 'hay', (sk.uniform(-half_l, half_l), 0.07, sk.choice((-1, 1)) * sk.uniform(1.3, 1.7)), sk.uniform(0.15, 0.3), 0.5)
    # a ladder leaning on the near side
    for side in (-0.3, 0.3):
        timber(frame, 'oak_dark', (0.6 + side, 0.0, 2.0), (0.6 + side, 2.5, 1.0), 0.07, 0.05, normal=(0, 0, 1))
    for k in range(lod(frame, 8, 6, 3)):
        t = (k + 0.5) / lod(frame, 8, 6, 3)
        timber(frame, 'oak_mid', (0.3, 2.5 * t, 2.0 - t * 1.0), (0.9, 2.5 * t, 2.0 - t * 1.0), 0.04, 0.04)


@wayside('washing_line', radius=3.4, siting='yard', triangles=700,
         reason='Washday at the farm nearest the gate: the line is strung between two posts across the yard and the basket is waiting for the dry things.')
def washing_line(frame: Frame, stream: Stream) -> None:
    """Two forked posts 4.8 m apart, a line sagging between them with five cloths in different colours, a prop pole and a basket of linen."""
    s = stream.child('wash')
    span = 2.4
    for side in (-1, 1):
        x = side * span
        timber(frame, 'oak_dark', (x, -0.1, 0.0), (x, 2.0, 0.0), 0.11, 0.11)
        rod(frame, 'oak_dark', (x, 1.85, 0.0), (x + side * -0.1, 2.15, 0.0), 0.03, sides=4)
        rod(frame, 'oak_dark', (x, 1.85, 0.0), (x + side * 0.1, 2.15, 0.0), 0.03, sides=4)
    line = [(-span + 2 * span * k / 8, 2.0 - 0.28 * math.sin(math.pi * k / 8), 0.0) for k in range(9)]
    path_tube(frame, 'rope', line, 0.008, sides=3)
    colours = ('cloth_linen', 'cloth_madder', 'cloth_woad', 'cloth_weld', 'cloth_linen')
    slots = (-1.85, -0.95, -0.05, 0.85, 1.7)
    widths = (0.7, 0.45, 0.8, 0.5, 0.65)
    for k, (colour, x, w) in enumerate(zip(colours, slots, widths)):
        sk = s.child('cloth', k)
        top = 2.0 - 0.28 * math.sin(math.pi * (x + span) / (2 * span))
        drop = sk.uniform(0.7, 1.15)
        drape(frame, colour, (x - w / 2, top, 0.0), (x + w / 2, top, 0.0), drop, sk, columns=lod(frame, 6, 4, 2), rows=3, billow=0.07, hem=0.12)
        if near(frame):
            for peg in (-w / 2 + 0.05, w / 2 - 0.05):
                block(frame, 'oak_mid', (x + peg, top - 0.04, 0.0), (0.025, 0.1, 0.03))
    fork = 0.9
    rod(frame, 'oak_weathered', (fork, 0.0, 0.5), (fork - 0.05, 2.05, 0.04), 0.025, sides=4)
    if near(frame):
        prism(frame, 'thatch_gold', (1.4, 0.0, 1.5), 0.32, 0.3, sides=10, radius_top=0.4, cap=False)
        ring_tube(frame, 'thatch_gold_ridge', (1.4, 0.3, 1.5), UP, 0.4, 0.02, segments=10, sides=3)
        lump(frame, 'cloth_linen', (1.4, 0.3, 1.5), 0.3, 0.6)
        lump(frame, 'cloth_woad', (1.5, 0.38, 1.45), 0.18, 0.6)
        for k in range(4):
            lump(frame, 'leaf_light', (-2.0 + 1.3 * k, 0.1, 0.9), 0.22)
    disc(frame, 'dirt_dark', (0.0, 0.01, 0.1), 2.6, sides=10, rx=3.0, stream=s.child('bare'), wobble=0.1)


@wayside('wood_stack', radius=2.9, siting='yard', triangles=1200,
         reason='The farm\'s winter fuel is stacked round and roofed so the ends of the logs shed rain, with the chopping block and the axe beside it.')
def wood_stack(frame: Frame, stream: Stream) -> None:
    """A round stack of split logs 2.2 m high, ends outward, under a conical plank roof on four posts, with a chopping block and an axe."""
    s = stream.child('wood')
    radius = s.uniform(1.25, 1.4)
    sides = lod(frame, 14, 10, 8)
    prism(frame, 'oak_dark', (0.0, 0.0, 0.0), radius * 0.92, 2.1, sides=sides, cap=False)
    if near(frame):
        rows = 7
        count = lod(frame, 26, 14, 0)
        for row in range(rows):
            for k in range(count):
                sk = s.child('log', row, k)
                a = 2.0 * math.pi * (k + (0.5 if row % 2 else 0.0)) / count
                r = radius * 1.0
                y = 0.16 + 0.3 * row
                size = 0.14 + sk.uniform(-0.02, 0.025)
                c = (math.cos(a) * r, y, math.sin(a) * r)
                yaw = math.pi / 2 - a
                n = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
                side = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
                ring = [tuple(np.array(c) + n * 0.005 + (math.cos(t) * side + math.sin(t) * UP) * size)
                        for t in (2.0 * math.pi * j / 6 + 0.3 for j in range(6))]
                frame.polygon('oak_weathered', ring if fine(frame) else ring[::2], u_axis=side, v_up=UP)
    prism(frame, 'oak_weathered', (0.0, 2.1, 0.0), radius * 0.92, 0.0, sides=sides, cap=True)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        x, z = math.cos(a) * 1.65, math.sin(a) * 1.65
        timber(frame, 'oak_dark', (x, -0.1, z), (x, 2.6, z), 0.13, 0.13)
    prism(frame, 'roof_planks', (0.0, 2.55, 0.0), 2.0, 0.85, sides=lod(frame, 12, 10, 8), radius_top=0.05, cap=False)
    prism(frame, 'oak_dark', (0.0, 3.35, 0.0), 0.08, 0.2, sides=5, radius_top=0.03, cap=False)
    if near(frame):
        prism(frame, 'oak_mid', (1.55, 0.0, 1.3), 0.3, 0.45, sides=9)
        block(frame, 'oak_weathered', (1.55, 0.45, 1.3), (0.05, 0.4, 0.06), roll=0.3, pitch=0.2, standing=True, long_axis=1)
        block(frame, 'iron', (1.65, 0.78, 1.36), (0.18, 0.2, 0.025), yaw=0.2, roll=0.3)
        for k in range(10):
            sk = s.child('chip', k)
            a = sk.uniform(0, 6.28)
            d = sk.uniform(0.3, 0.7)
            block(frame, 'oak_weathered', (1.55 + math.cos(a) * d, 0.0, 1.3 + math.sin(a) * d), (0.12, 0.03, 0.05), yaw=a, standing=True)
        for k in range(3):
            block(frame, 'oak_weathered', (-1.0 + 0.2 * k, 0.0, 1.9), (0.14, 0.14, 0.45), yaw=0.3 * k, standing=True, long_axis=2)
    disc(frame, 'dirt_dark', (0.0, 0.012, 0.0), 2.5, sides=10, stream=s.child('bare'), wobble=0.1)


@wayside('trough_and_pump', radius=2.3, siting='village', triangles=500,
         reason='The village pump stands where the road widens before the gate, and its trough is for the animals driven in on market days.')
def trough_and_pump(frame: Frame, stream: Stream) -> None:
    """An iron pump with a long handle on a stone base, a flagged apron, a timber trough with water and two buckets."""
    s = stream.child('pump')
    block(frame, 'flagstone', (0.0, 0.0, 0.25), (2.6, 0.08, 2.0), standing=True)
    for k in range(5):
        sk = s.child('f', k)
        block(frame, 'stone_dark', (-1.2 + 0.6 * k, 0.0, 1.35), (0.5, 0.06, 0.3), yaw=sk.uniform(-0.2, 0.2), standing=True)
    block(frame, 'stone_blocks', (0.0, 0.0, 0.0), (0.5, 0.55, 0.5), standing=True)
    block(frame, 'stone_dark', (0.0, 0.55, 0.0), (0.58, 0.07, 0.58), standing=True)
    tube(frame, 'iron', (0.0, 0.62, 0.0), (0.0, 1.35, 0.0), 0.08, 0.065, sides=8)
    tube(frame, 'iron', (0.0, 1.15, 0.0), (0.0, 1.45, 0.0), 0.05, 0.05, sides=6)
    tube(frame, 'iron', (0.0, 1.0, 0.0), (0.0, 0.85, 0.0), 0.07, 0.09, sides=8)
    tube(frame, 'iron', (0.0, 0.85, 0.0), (0.0, 0.93, 0.3), 0.04, 0.035, sides=6)       # the spout
    tube(frame, 'iron', (0.0, 1.3, 0.0), (-0.1, 1.78, 0.0), 0.02, sides=4)
    tube(frame, 'iron', (-0.3, 1.8, 0.0), (0.7, 1.52, 0.0), 0.022, sides=4)             # the handle, long on the working side
    lump(frame, 'iron', (-0.32, 1.8, 0.0), 0.05)
    trough(frame, 0.7, 1.05, 1.8, 0.1 if s.chance(0.5) else -0.1, 'oak_dark')
    disc(frame, 'puddle', (0.0, 0.1, 0.9), 0.35, sides=7, rx=0.5)
    for x, z in ((-0.85, 0.35), (-0.55, 1.0)):
        prism(frame, 'oak_mid', (x, 0.07, z), 0.14, 0.26, sides=lod(frame, 9, 7, 5), radius_top=0.17, cap=False)
        prism(frame, 'iron', (x, 0.12, z), 0.15, 0.03, sides=lod(frame, 9, 7, 5), cap=False)
        if near(frame):
            path_tube(frame, 'iron', [(x - 0.17, 0.3, z), (x, 0.52, z), (x + 0.17, 0.3, z)], 0.008, sides=3)
    if near(frame):
        for k in range(4):
            lump(frame, 'leaf_dark', (-1.4 + 0.1 * k, 0.1, -0.6 + 0.3 * k), 0.2, 0.6)
        lump(frame, 'leaf_light', (1.55, 0.1, 0.4), 0.2)
        lump(frame, 'flower_white', (-1.35, 0.08, 1.1), 0.1)


@wayside('well_head_field', radius=2.2, siting='field', triangles=500,
         reason='A field well saves the walk to the village in haying, and the farmers who dug it left their windlass on a roof of old boards.')
def well_head_field(frame: Frame, stream: Stream) -> None:
    """A low stone ring with water in it, a windlass with rope and crank between two posts, a plank roof and a bucket on the rim."""
    s = stream.child('well')
    sides = lod(frame, 10, 8, 6)
    prism(frame, 'stone_rubble', (0.0, -0.1, 0.0), 0.7, 0.95, sides=sides, radius_top=0.66, cap=False)
    prism(frame, 'stone_dark', (0.0, 0.85, 0.0), 0.72, 0.1, sides=sides, radius_top=0.74, cap=False)
    prism(frame, 'puddle', (0.0, 0.35, 0.0), 0.49, 0.0, sides=sides, cap=True)
    ring = ring_points((0.0, 0.95, 0.0), 0.74, 0.74, sides)
    ring_in = ring_points((0.0, 0.95, 0.0), 0.5, 0.5, sides)
    floor_ring = ring_points((0.0, 0.35, 0.0), 0.5, 0.5, sides)
    for k in range(sides):
        k1 = (k + 1) % sides
        frame.quad('stone_dark', ring[k1], ring[k], ring_in[k], ring_in[k1], cell=10.0)
        frame.quad('stone_rubble', floor_ring[k], floor_ring[k1], ring_in[k1], ring_in[k], cell=10.0)
    for side in (-1, 1):
        timber(frame, 'oak_dark', (side * 0.9, -0.1, 0.0), (side * 0.9, 2.1, 0.0), 0.14, 0.14)
        timber(frame, 'oak_dark', (side * 0.9, 0.3, 0.0), (side * 0.65, 0.95, 0.0), 0.08, 0.08)
    timber(frame, 'oak_mid', (-1.1, 1.65, 0.0), (1.3, 1.65, 0.0), 0.12, 0.12)
    tube(frame, 'oak_mid', (-0.85, 1.65, 0.0), (0.85, 1.65, 0.0), 0.11, sides=8)
    path_tube(frame, 'rope', [(0.1, 1.6, 0.0), (0.1, 1.2, 0.0)], 0.012, sides=3)
    path_tube(frame, 'iron', [(1.3, 1.65, 0.0), (1.3, 1.65, 0.3), (1.45, 1.4, 0.3)], 0.02, sides=4)
    lump(frame, 'oak_mid', (1.45, 1.35, 0.3), 0.045)
    prism(frame, 'oak_mid', (0.1, 0.98, 0.0), 0.12, 0.22, sides=lod(frame, 9, 7, 5), radius_top=0.15, cap=False)
    # the roof: two plank slopes over the posts
    frame.quad('roof_planks', (-1.3, 1.95, 0.75), (1.5, 1.95, 0.75), (1.5, 2.35, 0.0), (-1.3, 2.35, 0.0), cell=10.0)
    frame.quad('roof_planks', (1.5, 1.95, -0.75), (-1.3, 1.95, -0.75), (-1.3, 2.35, 0.0), (1.5, 2.35, 0.0), cell=10.0)
    if near(frame):
        for z in (-0.75, 0.75):
            timber(frame, 'oak_dark', (-1.3, 1.95, z), (1.5, 1.95, z), 0.09, 0.07)
        prism(frame, 'oak_mid', (-0.45, 0.95, 0.5), 0.13, 0.25, sides=9, radius_top=0.16, cap=False)
        path_tube(frame, 'iron', [(-0.6, 1.2, 0.5), (-0.45, 1.4, 0.5), (-0.3, 1.2, 0.5)], 0.008, sides=3)
        disc(frame, 'yard_mud', (0.0, 0.012, 0.5), 1.4, sides=10, stream=s.child('mud'), wobble=0.1)
        for k in range(5):
            a = 1.1 * k
            lump(frame, 'leaf_light' if k % 2 else 'flower_yellow', (math.cos(a) * 1.5, 0.1, math.sin(a) * 1.4), 0.2)
    del s


@wayside('plough', radius=3.2, siting='field', triangles=900,
         reason='The ploughman dropped the stilts when the horn went, and the share is still in the furrow.')
def plough(frame: Frame, stream: Stream) -> None:
    """A wooden swing plough 2.5 m long with a beam, two stilts, coulter, share and mouldboard, standing in a furrow between ridges of turned soil."""
    s = stream.child('plough')
    for k, z in enumerate((-0.9, 0.0, 0.9)):
        rings = []
        for x in (-2.8, -2.3, -1.0, 0.5, 1.8, 2.6):
            width = 0.35 if z != 0.0 else 0.2
            fade = 0.4 if abs(x) > 2.4 else 1.0
            sk = s.child('r', k, x)
            rings.append([(x, 0.0, z - width), (x, 0.14 * fade + sk.uniform(0, 0.03), z - width * 0.45), (x, 0.17 * fade + sk.uniform(0, 0.03), z),
                          (x, 0.14 * fade, z + width * 0.45), (x, 0.0, z + width)])
        for a, b in zip(rings, rings[1:]):
            for j in range(4):
                frame.quad('soil', a[j], b[j], b[j + 1], a[j + 1], cell=10.0)
    disc(frame, 'dirt_dark', (0.0, 0.006, 0.0), 1.5, sides=10, rx=3.0)
    z = -0.45
    timber(frame, 'oak_dark', (-1.0, 0.45, z), (1.5, 0.95, z), 0.1, 0.12)                       # the beam, rising toward the yoke
    timber(frame, 'oak_dark', (-1.1, 0.3, z), (-1.0, 0.15, z), 0.12, 0.1)                       # the body block
    for dz in (-0.15, 0.15):
        timber(frame, 'oak_mid', (-1.0, 0.3, z + dz), (-2.05, 1.05, z + dz * 2.2), 0.05, 0.05)    # the stilts
    timber(frame, 'oak_mid', (-2.1, 1.07, z - 0.4), (-2.0, 1.07, z + 0.4), 0.04, 0.04)
    timber(frame, 'oak_mid', (-1.5, 0.65, z - 0.3), (-1.5, 0.65, z + 0.3), 0.04, 0.04)
    block(frame, 'iron', (-0.55, 0.45, z), (0.04, 0.6, 0.14), pitch=0.0, roll=0.5)            # the coulter's blade
    block(frame, 'iron', (-0.9, 0.04, z), (0.7, 0.04, 0.22), yaw=0.0, roll=-0.1)             # the share
    tube(frame, 'iron', (-0.55, 0.45, z), (-0.45, 1.0, z), 0.015, sides=4)
    # the mouldboard, a curved plank laid over the share
    for k in range(4):
        t = k / 3
        block(frame, 'oak_mid', (-1.1 + 0.2 * t, 0.15 + 0.25 * t, z + 0.14 + 0.1 * t), (0.5, 0.06, 0.12), yaw=-0.5, roll=0.5 + 0.4 * t)
    if near(frame):
        wheel(frame, 'oak_dark', 'iron', (1.4, 0.3, z - 0.1), 0.3, (0, 0, 1), spokes=6, width=0.05)
        path_tube(frame, 'iron', [(1.5, 0.95, z), (1.75, 0.8, z), (1.95, 0.45, z)], 0.015, sides=3)
        for k in range(5):
            sk = s.child('clod', k)
            lump(frame, 'dirt_dark', (sk.uniform(-2.2, 2.2), 0.06, sk.uniform(-1.1, 1.1)), sk.uniform(0.08, 0.14), 0.7)


@wayside('harrow', radius=2.7, siting='field', triangles=600,
         reason='The harrow was turned teeth-up at the field edge so the horses would not be hurt, and then the work stopped.')
def harrow(frame: Frame, stream: Stream) -> None:
    """A rectangular timber harrow 2.2 m by 1.4 m lying teeth up, with a drawbar and a chain trailing from it, and weeds growing through."""
    s = stream.child('harrow')
    tilt = s.uniform(-0.05, 0.05)
    bars = 5
    for k in range(bars):
        z = -0.65 + 1.3 * k / (bars - 1)
        timber(frame, 'oak_weathered', (-1.1, 0.1, z), (1.1, 0.1 + tilt, z), 0.09, 0.1)
        for j in range(lod(frame, 6, 4, 0)):
            x = -0.95 + 0.38 * j + (0.19 if k % 2 else 0.0)
            tube(frame, 'iron', (x, 0.14, z), (x, 0.36, z), 0.02, 0.005, sides=4, caps=False)
    for x in (-1.0, 0.0, 1.0):
        timber(frame, 'oak_dark', (x, 0.12, -0.7), (x, 0.12, 0.7), 0.1, 0.09)
    tube(frame, 'iron', (1.1, 0.12, 0.0), (1.9, 0.1, 0.1), 0.025, sides=4)
    timber(frame, 'oak_dark', (1.05, 0.14, -0.55), (1.9, 0.12, 0.0), 0.07, 0.07)
    timber(frame, 'oak_dark', (1.05, 0.14, 0.55), (1.9, 0.12, 0.0), 0.07, 0.07)
    link = [(1.9 + 0.12 * k, 0.03, 0.1 + 0.14 * math.sin(k * 0.8)) for k in range(6 if near(frame) else 3)]
    for k, p in enumerate(link):
        block(frame, 'iron', p, (0.1, 0.03, 0.05), yaw=0.2 * k)
    if near(frame):
        for k in range(7):
            sk = s.child('weed', k)
            lump(frame, sk.choice(('leaf', 'leaf_light', 'flower_yellow')), (sk.uniform(-1.2, 1.2), 0.12, sk.uniform(-0.8, 0.8)), sk.uniform(0.08, 0.14))
    disc(frame, 'dirt_dark', (0.3, 0.008, 0.0), 1.3, sides=10, rx=2.2)


@wayside('dung_heap', radius=2.7, siting='yard', triangles=1200,
         reason='Every yard keeps a heap by the gate to be spread on the fields in spring, and the barrow stays beside it with a fork stuck in.')
def dung_heap(frame: Frame, stream: Stream) -> None:
    """A heap of dung and straw 1.2 m high behind a three-sided pen of stakes and boards, with a wheelbarrow and a fork."""
    s = stream.child('dung')
    heap = [(0.0, 0.0, 1.0, 0.65), (0.7, 0.2, 0.7, 0.6), (-0.7, 0.1, 0.75, 0.6), (0.1, -0.5, 0.7, 0.65), (0.0, 0.0, 0.55, 0.95),
            (-0.3, 0.3, 0.5, 0.8), (0.4, -0.2, 0.5, 0.9)]
    for k, (x, z, r, squash) in enumerate(heap):
        sk = s.child('h', k)
        lump(frame, 'manure' if k % 3 else 'hay', (x + sk.uniform(-0.1, 0.1), 0.45 * r * squash if k < 4 else 0.45 + 0.1 * (k - 4), z), r, squash)
    for k in range(7):
        sk = s.child('straw', k)
        a = sk.uniform(0, 6.28)
        lump(frame, 'hay', (math.cos(a) * 1.5, 0.05, math.sin(a) * 1.3), sk.uniform(0.15, 0.3), 0.4)
    for x, z in ((-1.5, -1.1), (0.0, -1.35), (1.5, -1.1), (-1.5, 0.3), (1.5, 0.3)):
        timber(frame, 'oak_dark', (x, -0.1, z), (x, 1.2, z), 0.1, 0.1)
    for y in (0.35, 0.7):
        for (x0, z0), (x1, z1) in (((-1.5, -1.1), (0.0, -1.35)), ((0.0, -1.35), (1.5, -1.1)), ((-1.5, -1.1), (-1.5, 0.3)), ((1.5, -1.1), (1.5, 0.3))):
            timber(frame, 'oak_weathered', (x0, y, z0), (x1, y, z1), 0.18, 0.04)
    barrow = Placement((1.2, 0.0, 1.5), yaw=0.5)
    barrow.block(frame, 'oak_weathered', (0.0, 0.45, 0.0), (0.7, 0.04, 0.55))
    for z in (-0.27, 0.27):
        barrow.block(frame, 'oak_weathered', (0.0, 0.58, z), (0.7, 0.26, 0.03), roll=0.0)
    barrow.block(frame, 'oak_weathered', (0.37, 0.58, 0.0), (0.03, 0.26, 0.55))
    for z in (-0.2, 0.2):
        barrow.tube(frame, 'oak_mid', (0.3, 0.42, z), (-0.9, 0.62, z * 1.6), 0.025, sides=5)
        barrow.tube(frame, 'oak_mid', (-0.3, 0.42, z), (-0.3, 0.0, z), 0.025, sides=4)
    barrow.tube(frame, 'oak_dark', (0.6, 0.22, -0.05), (0.6, 0.22, 0.05), 0.2, sides=lod(frame, 10, 8, 5))
    barrow.lump(frame, 'manure', (0.0, 0.55, 0.0), 0.28, 0.6)
    fork = Placement((0.4, 0.5, 0.2))
    fork.tube(frame, 'oak_weathered', (0.0, 0.0, 0.0), (0.2, 1.7, -0.1), 0.022, sides=5)
    for dx in (-0.08, 0.0, 0.08):
        fork.tube(frame, 'iron', (dx, -0.02, 0.0), (dx, -0.35, 0.0), 0.012, 0.005, sides=3)
    fork.tube(frame, 'iron', (-0.1, -0.02, 0.0), (0.1, -0.02, 0.0), 0.014, sides=3)
    disc(frame, 'yard_mud', (0.0, 0.01, 0.2), 2.2, sides=10, stream=s.child('mud'), wobble=0.1)
