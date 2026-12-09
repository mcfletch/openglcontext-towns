"""The ways through the court's wall: the street gate under its arch, the rear gate at the end of the garden path, and a postern.

Each model is drawn in the wall's own frame: its length along x with the centre of the opening at the origin, the outside toward
+z, the ground at y = 0. The street gate is two ashlar piers, a round arch of voussoirs 4.4 m between its springers, the wall's
fieldstone above it to a coping, a lantern on each pier and a pair of iron-bound oak leaves standing open against the court
side. The rear gate is two piers under an oak lintel with leaves standing open. The postern is a stone-framed doorway
1.1 m wide with a plank door ajar. A walker passes between the leaves of the street gate in a clear 4.4 m.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.court import GATE_CLEAR, GATE_REACH, HEIGHT, THICKNESS
from opengl_towns.heroes.court_wall import COPING, block_solid
from opengl_towns.heroes.furnishings_base import nail, obox
from opengl_towns.heroes.grounds import SEED, Stamps, cylinder_solid, noise, tone
from opengl_towns.parts import EYE
from opengl_towns.props import bracket_lantern
from opengl_towns.rng import Stream

__all__ = ['build_street_gate', 'build_rear_gate', 'build_postern']

SPRING = 2.4
ARCH_INNER = GATE_CLEAR / 2.0
ARCH_RING = 0.55
DEPTH = 1.5


def _leaf(frame: Frame, hinge_x: float, hinge_z: float, width: float, height: float, *, stream: Stream, side: float) -> None:
    """An oak leaf of vertical planks standing open at right angles to the wall, hinged at ``hinge_x``, ``hinge_z`` and reaching toward -z.

    ``side`` is +1 for the leaf on the +x jamb and -1 for the one on -x: the leaf's inner face looks into the opening, its outer toward the pier.
    Three iron straps with eyes run across its inner face, with studs; a batten and a diagonal brace stiffen the other.
    """
    detail = frame.detail
    thick = 0.1
    x0 = hinge_x - thick / 2.0
    axes = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    inner = -side
    if detail >= 2:
        frame.box('door_oak', np.array([x0 + 0.0, 0.0, hinge_z - width]), EYE, (thick, height, width), long_axis=1)
        return
    planks = 8 if detail == 0 else 4
    w = width / planks
    for k in range(planks):
        s = stream.child('plank', k)
        top = height - s.uniform(0.0, 0.05)
        z1 = hinge_z - k * w
        frame.box('door_oak', np.array([x0, 0.04, z1 - w + 0.004]), EYE, (thick, top - 0.04, w - 0.008), long_axis=1, color=tone(s, 0.72, 1.0))
    face = x0 + (thick + 0.002 if inner > 0 else -0.002)
    sign = 1.0 if inner > 0 else -1.0
    for y in (0.35, height * 0.5, height - 0.4):
        frame.box('iron', np.array([face if sign > 0 else face - 0.03, y, hinge_z - width + 0.05]), EYE, (0.03, 0.12, width - 0.05))
        frame.box('iron', np.array([face if sign > 0 else face - 0.05, y - 0.04, hinge_z - 0.17]), EYE, (0.05, 0.2, 0.17))
        if detail == 0:
            for k in range(6):
                nail(frame, (face + sign * 0.012, y + 0.035, hinge_z - 0.3 - k * (width - 0.4) / 5.0), size=0.045)
    for y in (0.35 + 0.05, height * 0.5 + 0.05):
        obox(frame, 'oak_dark', (x0 + thick / 2.0 - sign * (thick / 2.0 + 0.03), y, hinge_z - width / 2.0), axes, (width / 2.0 - 0.05, 0.07, 0.03), grain=0)
    if detail == 0:
        # a diagonal brace across the outer face, an iron ring and a drop-bar socket
        a = np.array([x0 + thick / 2.0 - sign * (thick / 2.0 + 0.07), 0.45, hinge_z - 0.1])
        b = np.array([a[0], height - 0.5, hinge_z - width + 0.1])
        along = (b - a) / np.linalg.norm(b - a)
        brace = np.stack([along, np.array([1.0, 0.0, 0.0]), np.cross(along, np.array([1.0, 0.0, 0.0]))])
        obox(frame, 'oak_dark', (a + b) / 2.0, brace, (float(np.linalg.norm(b - a)) / 2.0, 0.03, 0.05), grain=0)
        ring_z = hinge_z - width + 0.25
        with Stamps(frame) as stamps:
            stamps.rod('iron', (face + sign * 0.02, height * 0.5 - 0.05, ring_z), (face + sign * 0.03, height * 0.5 - 0.05, ring_z), 0.1, 0.1, sides=12, caps='none')
            stamps.rod('iron', (face + sign * 0.02, 1.05, ring_z), (face + sign * 0.02, 1.35, ring_z), 0.02, sides=5)


def _pier(frame: Frame, x0: float, x1: float, top: float, stream: Stream, *, depth: float) -> None:
    """An ashlar pier from ``x0`` to ``x1`` of ``depth`` across the wall, with a moulded foot, a cap slab and quoins at its outer corners."""
    detail = frame.detail
    width = x1 - x0
    centre = (x0 + x1) / 2.0
    frame.box('stone_blocks', np.array([x0, 0.3, -depth / 2.0]), EYE, (width, top - 0.3, depth), faces='xXzZ', color=(0.92, 0.9, 0.86))
    obox(frame, 'stone_warm', (centre, 0.18, 0.0), np.eye(3), (width / 2.0 + 0.08, 0.18, depth / 2.0 + 0.08), bevel=0.05, grain=0)
    obox(frame, 'stone_warm', (centre, top + 0.08, 0.0), np.eye(3), (width / 2.0 + 0.1, 0.08, depth / 2.0 + 0.1), bevel=0.03, grain=0)
    if detail == 0:
        rng = noise(stream.child('quoin'))
        block = block_solid(0.97)
        with Stamps(frame) as stamps:
            outer = 1.0 if centre > 0 else -1.0
            y, row = 0.34, 0
            while y < top - 0.1:
                height = min(0.3 if row % 3 else 0.36, top - y)
                for sz in (-1.0, 1.0):
                    for ox in (outer,):
                        s = stream.child('q', row, int(sz))
                        long_x = (row + (0 if sz > 0 else 1)) % 2 == 0
                        lx, lz = (0.62, 0.34) if long_x else (0.34, 0.62)
                        cx = ox * (abs(centre) + width / 2.0 - lx / 2.0 + 0.01)
                        cz = sz * (depth / 2.0 - lz / 2.0 + 0.01)
                        stamps.add('stone_warm', block, (cx, y + 0.002, cz), scale=(lx / 2.0 - 0.008, height - 0.008, lz / 2.0 - 0.008), rotation=np.eye(3),
                                   colour=tone(s, 0.62, 0.95), wobble=rng, wobble_amount=0.012, box_uv=True)
                y += height
                row += 1


def _voussoirs(frame: Frame, stream: Stream) -> None:
    """The ring of the arch: wedges of stone alternating in two shades, the keystone deeper than the rest."""
    count = 17 if frame.detail == 0 else 9
    for k in range(count):
        a0, a1 = math.pi * k / count, math.pi * (k + 1) / count
        mid = (a0 + a1) / 2.0
        c, s = math.cos(mid), math.sin(mid)
        mean = ARCH_INNER + ARCH_RING / 2.0
        centre = (-c * mean, SPRING + s * mean)
        length = math.pi * mean / count * 0.97
        keystone = k == count // 2
        depth = DEPTH + (0.1 if keystone else 0.06)
        axes = np.array([[s, c, 0.0], [-c, s, 0.0], [0.0, 0.0, 1.0]])
        material = 'stone_warm' if k % 2 else 'stone_blocks'
        width = ARCH_RING + (0.1 if keystone else 0.0)
        obox(frame, material, (centre[0], centre[1], 0.0), axes, (length / 2.0, width / 2.0, depth / 2.0), bevel=0.02 if k % 2 else 0.0, grain=0)


def _fill(frame: Frame, half_reach: float, top: float) -> None:
    """The wall's fieldstone over the arch: courses 0.3 m high from the springing to the coping, cut back to the ring."""
    outer = ARCH_INNER + ARCH_RING
    y = SPRING
    step = 0.3 if frame.detail == 0 else 0.6
    while y < top - 0.01:
        h = min(step, top - y)
        mid = y + h / 2.0 - SPRING
        reach = math.sqrt(max(outer ** 2 - mid ** 2, 0.0)) - 0.12 if mid < outer else 0.0
        if reach > 0.05:
            for sign in (-1.0, 1.0):
                lo, hi = (reach, half_reach) if sign > 0 else (-half_reach, -reach)
                frame.box('fieldstone', np.array([lo, y, -0.65]), EYE, (hi - lo, h, 1.3), faces='zZyY', long_axis=0, color=(0.82, 0.8, 0.76))
        else:
            frame.box('fieldstone', np.array([-half_reach, y, -0.65]), EYE, (2 * half_reach, h, 1.3), faces='zZyY', long_axis=0, color=(0.82, 0.8, 0.76))
        y += h


def build_street_gate(frame: Frame) -> None:
    """The street gate: piers, arch, fieldstone above it, coping, lanterns, bollards at the pier feet and the two leaves standing open."""
    detail = frame.detail
    stream = Stream(SEED, 'street_gate')
    reach = GATE_REACH['street_gate']
    top = 5.4
    if detail >= 2:
        for sign in (-1.0, 1.0):
            frame.box('stone_blocks', np.array([ARCH_INNER if sign > 0 else -reach, 0.0, -DEPTH / 2.0]), EYE, (reach - ARCH_INNER, top, DEPTH), faces='xXyYzZ')
        frame.box('stone_blocks', np.array([-reach, SPRING + ARCH_INNER, -DEPTH / 2.0]), EYE, (2 * reach, top - SPRING - ARCH_INNER, DEPTH))
        return
    for sign in (-1.0, 1.0):
        x0, x1 = (ARCH_INNER, reach) if sign > 0 else (-reach, -ARCH_INNER)
        _pier(frame, x0, x1, SPRING, stream.child('pier', int(sign)), depth=DEPTH)
    _voussoirs(frame, stream)
    _fill(frame, reach, top - 0.17)
    # the coping over the whole gate, and the string course that runs under it
    obox(frame, 'stone_warm', (0.0, top - 0.17 + 0.085, 0.0), np.eye(3), (reach + 0.1, 0.085, DEPTH / 2.0 + 0.12), bevel=0.02, grain=0)
    if detail == 0:
        obox(frame, 'stone_warm', (0.0, top - 0.45, DEPTH / 2.0 + 0.04), np.eye(3), (reach + 0.04, 0.05, 0.06), bevel=0.01, grain=0)
        obox(frame, 'stone_warm', (0.0, top - 0.45, -DEPTH / 2.0 - 0.04), np.eye(3), (reach + 0.04, 0.05, 0.06), bevel=0.01, grain=0)
        # lanterns on iron brackets either side of the arch on the outside
        for sign in (-1.0, 1.0):
            bracket_lantern(frame, (sign * (reach - 0.8), 3.4, DEPTH / 2.0 + 0.01), (0.0, 0.0, 1.0), 0.45)
        # bollards at the feet of the piers
        with Stamps(frame) as stamps:
            for sign in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    stamps.add('stone_grey', cylinder_solid(8, 0.8, 'top', True), (sign * (ARCH_INNER + 0.45), 0.0, sz * (DEPTH / 2.0 + 0.3)), scale=(0.22, 0.7, 0.22),
                               colour=tone(stream.child('bollard', int(sign), int(sz)), 0.6, 0.85))
    for sign in (-1.0, 1.0):
        _leaf(frame, sign * (ARCH_INNER - 0.06), -DEPTH / 2.0 + 0.3, ARCH_INNER - 0.1, 2.55, stream=stream.child('leaf', int(sign)), side=sign)
    # iron pintles where the leaves hang from the piers
    if detail < 2:
        for sign in (-1.0, 1.0):
            for y in (0.4, 1.35, 2.2):
                frame.box('iron', np.array([sign * ARCH_INNER - 0.06 if sign > 0 else -ARCH_INNER - 0.06, y, -DEPTH / 2.0 + 0.2]), EYE, (0.12, 0.1, 0.16))


def build_rear_gate(frame: Frame) -> None:
    """The rear gate: two piers 1.2 m wide, an oak lintel on stone corbels, and plank leaves standing open to the court side."""
    detail = frame.detail
    stream = Stream(SEED, 'rear_gate')
    reach = GATE_REACH['rear_gate']
    inner = 1.4
    top = 3.0
    if detail >= 2:
        for sign in (-1.0, 1.0):
            frame.box('stone_blocks', np.array([inner if sign > 0 else -reach, 0.0, -0.6]), EYE, (reach - inner, top + 0.3, 1.2), faces='xXyYzZ')
        frame.box('oak_dark', np.array([-reach, 2.55, -0.4]), EYE, (2 * reach, 0.35, 0.8))
        return
    for sign in (-1.0, 1.0):
        x0, x1 = (inner, reach) if sign > 0 else (-reach, -inner)
        _pier(frame, x0, x1, top, stream.child('pier', int(sign)), depth=1.2)
    # the lintel
    frame.box('oak_dark', np.array([-reach + 0.1, 2.5, -0.38]), EYE, (2 * reach - 0.2, 0.4, 0.76), long_axis=0)
    if detail == 0:
        for sign in (-1.0, 1.0):
            obox(frame, 'stone_warm', (sign * (inner + 0.12), 2.42, 0.0), np.eye(3), (0.2, 0.08, 0.5), bevel=0.02, grain=0)
        # iron straps over the lintel, and a stone above it level with the wall's coping
        for x in (-1.0, 0.0, 1.0):
            frame.box('iron', np.array([x - 0.05, 2.5, 0.385]), EYE, (0.1, 0.4, 0.02))
    for sign in (-1.0, 1.0):
        _leaf(frame, sign * (inner - 0.05), -0.45, inner - 0.1, 2.35, stream=stream.child('leaf', int(sign)), side=sign)


def build_postern(frame: Frame) -> None:
    """A stone-framed doorway 1.1 m wide and 2.2 m high in a length of the wall 3.2 m long, with a plank door standing ajar and a worn step."""
    detail = frame.detail
    stream = Stream(SEED, 'postern')
    reach = GATE_REACH['wall_postern']
    half = 0.55
    height = 2.2
    t = THICKNESS / 2.0 - 0.06
    if detail >= 2:
        for sign in (-1.0, 1.0):
            frame.box('fieldstone', np.array([half if sign > 0 else -reach, 0.0, -0.45]), EYE, (reach - half, HEIGHT, 0.9), faces='xXyYzZ')
        frame.box('fieldstone', np.array([-half, height, -0.45]), EYE, (2 * half, HEIGHT - height, 0.9), faces='yYzZ')
        return
    for sign in (-1.0, 1.0):
        lo, hi = (half, reach) if sign > 0 else (-reach, -half)
        frame.box('fieldstone', np.array([lo, 0.0, -t]), EYE, (hi - lo, COPING, 2 * t), faces='zZ', long_axis=0, color=(0.8, 0.78, 0.74))
        # the jamb: dressed blocks the thickness of the wall, with the reveal's face
        frame.box('stone_blocks', np.array([half if sign > 0 else -half - 0.3, 0.0, -0.45]), EYE, (0.3, height, 0.9), faces='xXzZ', long_axis=1)
    frame.box('fieldstone', np.array([-half - 0.3, height, -t]), EYE, (2 * half + 0.6, COPING - height, 2 * t), faces='zZ', long_axis=0, color=(0.8, 0.78, 0.74))
    # the lintel, a single stone with a shallow relieving arch over it
    obox(frame, 'stone_warm', (0.0, height + 0.14, 0.0), np.eye(3), (half + 0.4, 0.14, 0.48), bevel=0.02, grain=0)
    # the coping runs the whole length, as on a bay
    frame.box('stone_warm', np.array([-reach, COPING - 0.01, -0.47]), EYE, (2 * reach, 0.17, 0.94), faces='yYzZxX', long_axis=0)
    # the step, worn in the middle
    obox(frame, 'stone_step', (0.0, 0.05, 0.0), np.eye(3), (half + 0.1, 0.05, 0.55), bevel=0.02, grain=0)
    # the door, hinged on the -x jamb and standing ajar inward (toward -z) at 85 degrees, with a strap hinge and a latch
    angle = math.radians(85.0)
    hinge = np.array([-half + 0.02, 0.0, -0.1])
    along = np.array([math.cos(angle), 0.0, -math.sin(angle)])
    axes = np.stack([along, np.array([0.0, 1.0, 0.0]), np.cross(along, np.array([0.0, 1.0, 0.0]))])
    planks = 5 if detail == 0 else 2
    w = (2 * half - 0.04) / planks
    for k in range(planks):
        s = stream.child('plank', k)
        origin = hinge + along * (k * w) - axes[2] * 0.0225
        frame.box('door_oak', origin, axes, (w - 0.006, height - 0.04 - s.uniform(0.0, 0.03), 0.045), long_axis=1, color=tone(s, 0.72, 1.0))
    if detail == 0:
        for y in (0.4, 1.55):
            origin = hinge + np.array([0.0, y, 0.0]) + axes[2] * 0.02 - axes[0] * 0.0
            frame.box('iron', origin, axes, (0.8, 0.1, 0.02))
        for k in range(5):
            nail(frame, tuple(hinge + along * (0.15 + k * 0.15) + np.array([0.0, 1.55 + 0.05, 0.0]) + axes[2] * 0.03), size=0.04)
        frame.box('iron', hinge + along * (2 * half - 0.2) + np.array([0.0, 1.0, 0.0]) + axes[2] * 0.02, axes, (0.12, 0.06, 0.02))
    # a boot-scraped worn patch is the ground's, and ivy on the outside of the arch is a few cards
    if detail == 0:
        with Stamps(frame) as stamps:
            for k in range(14):
                s = stream.child('ivy', k)
                x = s.uniform(0.4, 1.5)
                y = s.uniform(0.3, 2.4) * (1.0 - 0.3 * (x - 0.4))
                size = s.uniform(0.3, 0.5)
                stamps.card(s.choice(('ivy', 'ivy_light')), (x, max(y, size * 0.5), t + 0.06), size, size * 0.9, np.eye(3), colour=tone(s, 0.65, 1.0))
