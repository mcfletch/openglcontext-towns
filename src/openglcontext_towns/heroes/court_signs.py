"""The signs of the Wyvern's Nest: a painted board on a wrought-iron scroll bracket at the porch, a board on a post at the street gate, and a wyvern's skull over the door.

Each picture is drawn in :mod:`openglcontext_towns.heroes.artwork_signs`. The hanging sign's origin is on the face of the porch pier
it is bolted to, its arm running out along +x; the post sign stands on its own foot with its board hung from an arm toward +x;
the skull's origin is at the wall it is mounted on, standing out toward +z, with its base at y = 0.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, chain, nail, obox
from openglcontext_towns.heroes.grounds import (
    SEED,
    Stamps,
    cylinder_solid,
    disc_solid,
    noise,
    sphere_solid,
    tone,
)
from openglcontext_towns.parts import EYE
from openglcontext_towns.rng import Stream

__all__ = ['build_hanging_sign', 'build_post_sign', 'build_wyvern_skull', 'SIGN_ARM']

#: The height of the hanging sign's arm above the ground, metres.
SIGN_ARM = 3.9
Vec = tuple[float, float, float]


def _spiral(centre: tuple[float, float], r0: float, r1: float, start: float, turns: float, count: int) -> list[tuple[float, float]]:
    """Points of a spiral about ``centre`` in the x-y plane, radius ``r0`` to ``r1`` while turning ``turns`` turns from angle ``start``."""
    return [(centre[0] + (r0 + (r1 - r0) * k / count) * math.cos(start + 2 * math.pi * turns * k / count),
             centre[1] + (r0 + (r1 - r0) * k / count) * math.sin(start + 2 * math.pi * turns * k / count)) for k in range(count + 1)]


def _strip(frame: Frame, points: Sequence[tuple[float, float]], z: float, width: float = 0.022) -> None:
    """Wrought iron bar following ``points`` in the plane z, as short straight lengths."""
    for a, b in zip(points, points[1:]):
        bar(frame, 'iron', (a[0], a[1], z), (b[0], b[1], z), width, width)


def _picture(frame: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z: float) -> None:
    """The painted picture on both faces of a board, ``x0`` to ``x1`` as seen from the +z side."""
    frame.quad(material, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), uv=[(0, 1), (1, 1), (1, 0), (0, 0)])
    frame.quad(material, (x1, y0, -z), (x0, y0, -z), (x0, y1, -z), (x1, y1, -z), uv=[(0, 1), (1, 1), (1, 0), (0, 0)])


def _framed_board(frame: Frame, material: str, cx: float, y0: float, picture: tuple[float, float], frame_width: float) -> tuple[float, float]:
    """A painted board of ``picture`` (width, height) in a carved oak frame, its lower edge at ``y0``; returns the board's top and half-width outside the frame."""
    detail = frame.detail
    pw, ph = picture
    fw = frame_width
    half_w, half_h = pw / 2 + fw, ph / 2 + fw
    cy = y0 + half_h
    if detail >= 2:
        frame.box('oak_dark', np.array([cx - half_w, y0, -0.04]), EYE, (2 * half_w, 2 * half_h, 0.08), faces='xXyYzZ')
        return y0 + 2 * half_h, half_w
    frame.box('oak_mid', np.array([cx - pw / 2, y0 + fw, -0.0225]), EYE, (pw, ph, 0.045), faces='xXyY', long_axis=1)
    _picture(frame, material, cx - pw / 2, cx + pw / 2, y0 + fw, y0 + fw + ph, 0.0235)
    # the frame: four moulded bars with a gilt bead inside them, and a rosette at each corner
    for sy in (-1.0, 1.0):
        obox(frame, 'oak_dark', (cx, cy + sy * (ph / 2 + fw / 2), 0.0), np.eye(3), (half_w, fw / 2, 0.045), bevel=0.012, grain=0)
    for sx in (-1.0, 1.0):
        obox(frame, 'oak_dark', (cx + sx * (pw / 2 + fw / 2), cy, 0.0), np.eye(3), (fw / 2, ph / 2, 0.045), bevel=0.012, grain=1)
    if detail == 0:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    p = (cx + sx * (half_w - fw / 2), cy + sy * (half_h - fw / 2), sz * 0.049)
                    with Stamps(frame) as st:
                        st.add('gold', cylinder_solid(8, 0.7, 'top', True), p, scale=(fw * 0.32, 0.018, fw * 0.32), axis=(0.0, 0.0, sz))
        for sz in (-1.0, 1.0):
            for (a, b) in (((cx - pw / 2, y0 + fw), (cx + pw / 2, y0 + fw)), ((cx - pw / 2, y0 + fw + ph), (cx + pw / 2, y0 + fw + ph))):
                bar(frame, 'gold', (a[0], a[1], sz * 0.046), (b[0], b[1], sz * 0.046), 0.008, 0.008)
    return y0 + 2 * half_h, half_w


def build_hanging_sign(frame: Frame) -> None:
    """The inn sign: an iron wall plate on the pier, an arm 1.9 m long braced by a scroll, a spiral and a trefoil finial, and from it on two chains a board in a carved frame, the wyvern on its nest on both faces.

    The arm is at 3.9 m; the board's lower edge is at 2.3 m, its picture 0.9 m wide and 1.0 m high.
    """
    detail = frame.detail
    reach = 1.9
    cx = 1.0
    top, half_w = _framed_board(frame, 'sign_wyvern', cx, 2.3, (0.9, 1.0), 0.075)
    if detail >= 2:
        bar(frame, 'iron', (0.0, SIGN_ARM, 0.0), (reach, SIGN_ARM, 0.0), 0.05, 0.05)
        return
    bar(frame, 'iron', (0.02, SIGN_ARM, 0.0), (reach, SIGN_ARM, 0.0), 0.04, 0.04)
    frame.box('iron', np.array([0.0, SIGN_ARM - 0.45, -0.045]), EYE, (0.025, 0.9, 0.09), long_axis=1)
    # a brace from the plate to the arm: a curve rising from low on the plate
    brace = [(0.03 + 0.95 * t, SIGN_ARM - 0.42 + 0.4 * (1 - (1 - t) ** 2.2)) for t in np.linspace(0.0, 1.0, 8 if detail == 0 else 3)]
    _strip(frame, brace, 0.0, 0.026)
    if detail == 0:
        for y in (SIGN_ARM - 0.4, SIGN_ARM - 0.15, SIGN_ARM + 0.1, SIGN_ARM + 0.35):
            nail(frame, (0.03, y, 0.0), size=0.03)
        # the end of the arm curls down into a spiral; a second, larger, scrolls up under the arm; a trefoil stands on the tip
        _strip(frame, _spiral((reach - 0.02, SIGN_ARM - 0.12), 0.12, 0.03, math.pi / 2, 1.2, 14), 0.0)
        _strip(frame, _spiral((0.55, SIGN_ARM - 0.17), 0.12, 0.025, -math.pi / 2, -1.1, 12), 0.0)
        _strip(frame, [(0.55, SIGN_ARM - 0.05), (0.72, SIGN_ARM - 0.12), (0.92, SIGN_ARM - 0.05)], 0.0, 0.018)
        for dx, dy, lean in ((0.0, 0.22, 0.0), (-0.07, 0.15, -0.5), (0.07, 0.15, 0.5)):
            bar(frame, 'iron', (reach + 0.01, SIGN_ARM + 0.02, 0.0), (reach + 0.01 + dx, SIGN_ARM + dy, 0.0), 0.02, 0.02)
            if lean:
                with Stamps(frame) as st:
                    st.add('iron', sphere_solid(6, 3), (reach + 0.01 + dx, SIGN_ARM + dy, 0.0), scale=0.022)
        with Stamps(frame) as st:
            st.add('iron', sphere_solid(8, 4), (reach + 0.01, SIGN_ARM + 0.24, 0.0), scale=0.03)
    # the board hangs from two S-hooks on the arm by chains to eyes in the top of its frame
    for dx in (-0.4, 0.4):
        x = cx + dx
        bar(frame, 'iron', (x, SIGN_ARM - 0.02, 0.0), (x, SIGN_ARM - 0.07, 0.0), 0.02, 0.02)
        chain(frame, (x, SIGN_ARM - 0.07, 0.0), (x, top + 0.02, 0.0), link=0.05)
        if detail == 0:
            with Stamps(frame) as st:
                st.add('iron', cylinder_solid(8, 1.0, 'none', True), (x, top, 0.0), scale=(0.018, 0.03, 0.018), axis=(0, 0, 1))
    # the cresting of the frame: a centre knob between two volutes
    if detail == 0:
        with Stamps(frame) as st:
            st.add('gold', sphere_solid(8, 5), (cx, top + 0.045, 0.0), scale=(0.04, 0.05, 0.04))
        for sx in (-1.0, 1.0):
            _strip(frame, [(cx + sx * (0.06 + 0.07 * k), top + 0.02 + 0.03 * math.sin(k * 1.6)) for k in range(4)], 0.0, 0.016)


def build_post_sign(frame: Frame) -> None:
    """A signpost at the street gate: an oak post 2.5 m high on a footing of stones, a cross arm carved at its end with a board of the nest hung from it, braced by a curved timber."""
    detail = frame.detail
    stream = Stream(SEED, 'post_sign')
    rng = noise(stream.child('shape'))
    arm_y = 2.25
    if detail >= 2:
        frame.box('oak_dark', np.array([-0.07, 0.0, -0.07]), EYE, (0.14, 2.5, 0.14), faces='xXyYzZ')
        frame.box('oak_dark', np.array([0.0, arm_y - 0.04, -0.04]), EYE, (1.1, 0.08, 0.08))
        frame.box('oak_mid', np.array([0.2, 1.1, -0.03]), EYE, (0.8, 1.0, 0.06))
        return
    obox(frame, 'oak_dark', (0.0, 1.25, 0.0), np.eye(3), (0.07, 1.25, 0.07), bevel=0.015, grain=1)
    bar(frame, 'oak_dark', (0.0, arm_y, 0.0), (1.1, arm_y, 0.0), 0.07, 0.07, bevel=0.012)
    bar(frame, 'oak_dark', (0.05, arm_y - 0.5, 0.0), (0.6, arm_y - 0.04, 0.0), 0.06, 0.05)
    cx = 0.65
    top, _half = _framed_board(frame, 'sign_gate', cx, 1.22, (0.64, 0.8), 0.06)
    for dx in (-0.25, 0.25):
        chain(frame, (cx + dx, arm_y - 0.04, 0.0), (cx + dx, top + 0.01, 0.0), link=0.04)
    if detail == 0:
        with Stamps(frame) as st:
            st.add('oak_dark', cylinder_solid(6, 0.6, 'both', False), (0.0, 2.5, 0.0), scale=(0.1, 0.1, 0.1))
            st.add('gold', sphere_solid(8, 5), (0.0, 2.65, 0.0), scale=0.05)
            for k in range(11):
                s = stream.child('stone', k)
                a = 2 * math.pi * k / 11
                st.add('stone_grey', sphere_solid(6, 3), (math.cos(a) * 0.22, 0.05, math.sin(a) * 0.22), scale=(0.1, 0.07, 0.09), colour=tone(s, 0.6, 0.9), wobble=rng, wobble_amount=0.1)
            for k in range(6):
                s = stream.child('weed', k)
                a = s.uniform(0, 6.28)
                st.cards('leaf', (math.cos(a) * 0.3, 0.1, math.sin(a) * 0.3), 0.25, 0.2, yaw=a, count=2, colour=tone(s, 0.7, 1.0))
    else:
        frame.box('stone_grey', np.array([-0.3, 0.0, -0.3]), EYE, (0.6, 0.12, 0.6))


def build_wyvern_skull(frame: Frame) -> None:
    """The skull of a wyvern on a carved oak shield and corbel: 0.6 m from the wall to the snout's tip, two horns swept back, the jaws a little open, teeth, dark orbits.

    The wall is at z = 0, the skull's base at y = 0 and its top at 0.66 m.
    """
    detail = frame.detail
    stream = Stream(SEED, 'wyvern_skull')
    if detail >= 2:
        frame.box('oak_dark', np.array([-0.25, 0.0, 0.0]), EYE, (0.5, 0.66, 0.05))
        frame.box('bone', np.array([-0.1, 0.12, 0.05]), EYE, (0.2, 0.28, 0.55))
        return
    # the shield: a plaque with a chamfered edge and a corbel under the skull
    obox(frame, 'oak_dark', (0.0, 0.33, 0.026), np.eye(3), (0.23, 0.33, 0.026), bevel=0.018, grain=1)
    obox(frame, 'oak_dark', (0.0, 0.05, 0.22), np.eye(3), (0.09, 0.05, 0.2), bevel=0.012, grain=2)
    if detail == 0:
        obox(frame, 'oak_dark', (0.0, 0.0, 0.2), np.eye(3), (0.13, 0.03, 0.12), bevel=0.01, grain=2)
        with Stamps(frame) as st:
            for sx in (-1.0, 1.0):
                for y in (0.07, 0.6):
                    st.add('iron', cylinder_solid(8, 0.7, 'top', True), (sx * 0.19, y, 0.052), scale=(0.018, 0.012, 0.018), axis=(0, 0, 1))
    bone = (0.95, 0.9, 0.8)
    sides = 10 if detail == 0 else 6
    with Stamps(frame) as st:
        # the cranium and the long snout above and the jaw below
        st.add('bone', sphere_solid(sides, 6 if detail == 0 else 3), (0.0, 0.37, 0.2), scale=(0.1, 0.1, 0.14), colour=bone)
        st.add('bone', cylinder_solid(sides, 0.45, 'both', True), (0.0, 0.34, 0.3), scale=(0.075, 0.3, 0.052), axis=(0.0, -0.06, 1.0), colour=bone)
        st.add('bone', cylinder_solid(sides, 0.4, 'both', True), (0.0, 0.2, 0.3), scale=(0.055, 0.28, 0.035), axis=(0.0, -0.22, 1.0), colour=(0.9, 0.85, 0.75))
        if detail == 0:
            for sx in (-1.0, 1.0):
                # brow ridge over the orbit, the orbit and the nostril
                st.add('bone', sphere_solid(6, 3), (sx * 0.075, 0.41, 0.3), scale=(0.03, 0.022, 0.06), colour=bone)
                st.add('plain_dark', sphere_solid(8, 4), (sx * 0.088, 0.375, 0.29), scale=(0.022, 0.032, 0.04))
                st.add('plain_dark', sphere_solid(6, 3), (sx * 0.02, 0.325, 0.595), scale=0.012)
                # the horns: two segments sweeping out and back from the top of the skull
                st.rod('bone', (sx * 0.06, 0.43, 0.12), (sx * 0.14, 0.5, 0.06), 0.03, 0.02, sides=6, colour=bone)
                st.rod('bone', (sx * 0.14, 0.5, 0.06), (sx * 0.2, 0.52, 0.0), 0.02, 0.006, sides=6, colour=bone)
                # the jaw's hinge and a cheek bone
                st.add('bone', sphere_solid(6, 3), (sx * 0.075, 0.27, 0.15), scale=(0.025, 0.03, 0.04), colour=bone)
            # teeth: curved cones along the edges of both jaws
            for k in range(7):
                z = 0.36 + 0.035 * k
                for sx in (-1.0, 1.0):
                    s = stream.child('tooth', k, int(sx))
                    st.rod('bone', (sx * (0.05 - 0.004 * k), 0.32 - 0.006 * k, z), (sx * (0.05 - 0.004 * k), 0.275 - 0.006 * k, z + 0.004), 0.007, 0.001, sides=4, caps='none',
                           colour=tone(s, 0.9, 1.05))
                    st.rod('bone', (sx * (0.035 - 0.003 * k), 0.205 - 0.015 * k, z - 0.02), (sx * (0.035 - 0.003 * k), 0.245 - 0.015 * k, z - 0.02), 0.006, 0.001, sides=4,
                           caps='none', colour=tone(s, 0.9, 1.05))
            # cracks and age: a few darker flecks
            for k in range(10):
                s = stream.child('fleck', k)
                st.add('stain', disc_solid(5), (s.uniform(-0.05, 0.05), 0.47 - 0.0 * k, 0.1 + s.uniform(0.0, 0.3)), scale=(0.012, 1.0, 0.02), colour=(0.8, 0.75, 0.6))
