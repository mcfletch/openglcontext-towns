"""The shop's doors: the heavy runed front door and the plank door between the shop and the storeroom.

Each leaf is built once. Its origin is the foot of its hinge edge and its outside face is toward +z; the leaf runs along -x from its hinge (hung at
the right jamb) for the front door and along +x for the storeroom door. Shut, the leaf stands in its jamb; open, it is turned about its hinge.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, obox, revolve
from openglcontext_towns.parts import EYE

__all__ = ['build_front_leaf', 'build_store_leaf', 'build_store_seal', 'FRONT_LEAF', 'STORE_LEAF', 'SEAL']

#: Width, height and thickness of the front leaf and of the storeroom's.
FRONT_LEAF = (1.26, 2.3, 0.13)
STORE_LEAF = (0.93, 2.06, 0.07)
#: How far the shut storeroom door's seal reaches past the leaf's sides and above its head. The doorway's lining is weathered up to
#: 2 cm out of true.
SEAL = (0.05, 0.08)


def build_front_leaf(frame: Frame) -> None:
    """The front leaf: oak planks, its outside the picture of runes, iron straps and studs, a ring at the free edge and the eye knocker at the sigil.

    The eye has an iron lid-ring, a green iris that glows and a black pupil; it looks out at the street.
    """
    w, h, t = FRONT_LEAF

    def box(material: str, x: float, y: float, z: float, sx: float, sy: float, sz: float, **keywords: object) -> None:
        frame.box(material, np.array([-(x + sx), y, z]), EYE, (sx, sy, sz), **keywords)

    box('door_oak', 0.0, 0.0, -t, w, h, t, long_axis=1, faces='xXyYz')
    frame.quad('door_runes', (-w, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, h, 0.0), (-w, h, 0.0), uv=[(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)])
    straps = (h * 0.1, h * 0.5, h * 0.9)
    for y in straps:
        box('iron', 0.0, y - 0.07, -t - 0.02, w, 0.14, 0.02)
        box('iron', -0.1, y - 0.09, -t * 0.5 - 0.09, 0.2, 0.18, 0.18)
    for k in range(2):
        box('oak_dark', 0.08 + k * (w - 0.3), 0.0, -t - 0.05, 0.14, h, 0.04, long_axis=1)
    if frame.detail >= 2:
        return
    # the eye: an iron almond ring round a glowing iris at the height of the picture's sigil
    cx, cy = -w / 2.0, h * (1.0 - 0.27)
    revolve(frame, 'glow_green', (cx, cy, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.045, 0.03), (0.0, 0.03)], 10, axis=(0.0, 0.0, 1.0))
    revolve(frame, 'plain_dark', (cx, cy, 0.03), [(0.0, 0.0), (0.02, 0.0), (0.02, 0.012), (0.0, 0.012)], 8, axis=(0.0, 0.0, 1.0))
    for k in range(12 if frame.detail == 0 else 6):
        a = 2 * math.pi * k / (12 if frame.detail == 0 else 6)
        px, py = cx + 0.105 * math.cos(a) * 1.35, cy + 0.075 * math.sin(a)
        frame.box('iron', np.array([px - 0.022, py - 0.022, 0.0]), EYE, (0.044, 0.044, 0.045))
    # the ring that is the knocker hangs from the eye's lower lid
    revolve(frame, 'iron', (cx, cy - 0.2, 0.04), [(0.07, 0.0), (0.07, 0.025), (0.06, 0.025), (0.06, 0.0)], 12, axis=(0.0, 0.0, 1.0))
    if frame.detail >= 1:
        return
    for y in straps:
        for k in range(5):
            x = 0.16 + k * (w - 0.32) / 4
            box('iron', x - 0.025, y - 0.025, 0.0, 0.05, 0.05, 0.025)
    cx, cy = -(w - 0.17), 1.15
    box('iron', w - 0.17 - 0.05, cy - 0.05, 0.0, 0.1, 0.1, 0.05)
    for k in range(8):
        a = 2 * math.pi * k / 8
        px, py = cx + 0.09 * math.sin(a), cy - 0.02 + 0.09 * math.cos(a)
        axes = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        frame.box('iron', np.array([px, py, 0.05]) - axes[0] * 0.025 - axes[1] * 0.04, axes, (0.05, 0.08, 0.025))


def build_store_leaf(frame: Frame) -> None:
    """The storeroom door: plank, iron-strapped, with a small hatch at face height and a peephole in the hatch, a bolt and a latch on the shop side.

    The leaf runs along +x from its hinge; the shop side is toward +z.
    """
    w, h, t = STORE_LEAF
    frame.box('door_oak', np.array([0.0, 0.0, -t]), EYE, (w, h, t), long_axis=1)
    for y in (0.3, 1.0, 1.75):
        frame.box('iron', np.array([0.0, y - 0.06, 0.0]), EYE, (w * 0.95, 0.12, 0.02))
        frame.box('iron', np.array([-0.03, y - 0.08, -0.005]), EYE, (0.12, 0.16, 0.05))
    if frame.detail >= 2:
        return
    # the hatch: a small iron-framed flap and a peephole in it
    hx, hy = w * 0.5, 1.55
    obox(frame, 'iron', (hx, hy, 0.015), np.eye(3), (0.13, 0.1, 0.012), bevel=0.0)
    frame.box('plain_dark', np.array([hx - 0.12, hy - 0.09, 0.0265]), EYE, (0.24, 0.18, 0.004))
    revolve(frame, 'plain_dark', (hx, hy, 0.03), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.004), (0.0, 0.004)], 8, axis=(0.0, 0.0, 1.0))
    bar(frame, 'iron', (w * 0.7, 1.05, 0.03), (w * 0.95, 1.05, 0.03), 0.03, 0.03)
    frame.box('iron', np.array([w * 0.8, 1.0, 0.0]), EYE, (0.04, 0.12, 0.04))


def build_store_seal(frame: Frame) -> None:
    """The board that closes the gap round the shut storeroom door, from the leaf into the doorway's lining; its origin is the leaf's.

    The room behind a shut door is not drawn, so nothing of it may be in view past the leaf's edges.
    """
    w, h, t = STORE_LEAF
    side, head = SEAL
    frame.box('door_oak', np.array([-side, 0.0, -0.6 * t]), EYE, (w + 2.0 * side, h + head, 0.2 * t), long_axis=1)
