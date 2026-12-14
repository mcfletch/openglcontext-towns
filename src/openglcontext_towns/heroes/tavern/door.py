"""The front door: two heavy oak leaves bound with iron and cut with ward glyphs, built once each and placed shut or standing open.

Each model's origin is the foot of its hinge edge, its outside face toward +z: the left leaf runs along +x from the hinge, the right
leaf along -x. Shut, the leaves stand at their jambs; open, each is turned about the hinge on its inside face until it lies along the wall
of the passage, in front of the stone.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import EYE

__all__ = ['build_door_leaf', 'swung_origin', 'LEAF_WIDTH', 'LEAF_HEIGHT', 'LEAF_THICKNESS', 'LEAF_DEPTH']

LEAF_WIDTH = 1.09
LEAF_HEIGHT = 2.66
LEAF_THICKNESS = 0.13
#: From the outside face back to the farthest of the battens on the inside, where the hinge pin stands.
LEAF_DEPTH = LEAF_THICKNESS + 0.05


def swung_origin(shut: tuple[float, float, float], yaw: float) -> tuple[float, float, float]:
    """Where the origin of a leaf hung at ``shut`` goes when it is turned ``yaw`` radians about the hinge on its inside face."""
    x, y, z = shut
    return (x + LEAF_DEPTH * math.sin(yaw), y, z - LEAF_DEPTH * (1.0 - math.cos(yaw)))


def build_door_leaf(frame: Frame, *, hand: int = 1) -> None:
    """One leaf: planks with their grain upright, the carved face outside, three iron straps with hinge eyes, studs, a ring handle at the free edge and a lock plate.

    ``hand`` is +1 for the leaf hinged at the left jamb, which runs along +x from its hinge, and -1 for the leaf hinged at the right jamb, which is its mirror
    image and runs along -x.
    """
    w, h, t = LEAF_WIDTH, LEAF_HEIGHT, LEAF_THICKNESS

    def box(material: str, x: float, y: float, z: float, sx: float, sy: float, sz: float, **keywords: object) -> None:
        frame.box(material, np.array([x if hand > 0 else -(x + sx), y, z]), EYE, (sx, sy, sz), **keywords)

    # the edges and the inside are plain planks; the outside carries the picture of carved planks, straps and glyphs
    box('door_oak', 0.0, 0.0, -t, w, h, t, long_axis=1, faces='xXyYz')
    if hand > 0:
        corners = [np.array([0.0, 0.0, 0.0]), np.array([w, 0.0, 0.0]), np.array([w, h, 0.0]), np.array([0.0, h, 0.0])]
        uv = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    else:
        corners = [np.array([-w, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([0.0, h, 0.0]), np.array([-w, h, 0.0])]
        uv = [(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)]
    frame.quad('door_glyphs', *corners, uv=uv)
    strap_heights = (0.35, 1.3, 2.25)
    for y in strap_heights:
        # the strap on the inside, running the width, and its hinge eye
        box('iron', 0.0, y - 0.07, -t - 0.02, w, 0.14, 0.02)
        box('iron', -0.1, y - 0.09, -t * 0.5 - 0.09, 0.2, 0.18, 0.18)
    for k in range(2):
        box('oak_dark', 0.08 + k * (w - 0.3), 0.0, -t - 0.05, 0.14, h, 0.04, long_axis=1)
    # a lip along the head, and on the left leaf one down the free edge: they cover the joints the shut leaves leave
    box('oak_dark', 0.0, h - 0.06, -t - 0.03, w, 0.14, 0.03, long_axis=0)
    if hand > 0:
        box('oak_dark', w - 0.04, 0.0, -t - 0.03, 0.08, h + 0.08, 0.03, long_axis=1)
    if frame.detail >= 1:
        return
    # studs on the straps outside, as the picture draws them, raised so they catch the light
    for y in strap_heights:
        for k in range(4):
            x = 0.16 + k * (w - 0.32) / 3
            box('iron', x - 0.025, y - 0.025, 0.0, 0.05, 0.05, 0.025)
    # the ring handle at the free edge, a ring of eight short bars on a boss
    cx, cy = w - 0.17, 1.15
    box('iron', cx - 0.05, cy - 0.05, 0.0, 0.1, 0.1, 0.05)
    for k in range(8):
        a = 2 * math.pi * k / 8
        px, py = cx + 0.09 * math.sin(a), cy - 0.02 + 0.09 * math.cos(a)
        turn = a * hand
        axes = np.array([[math.cos(turn), -math.sin(turn), 0.0], [math.sin(turn), math.cos(turn), 0.0], [0.0, 0.0, 1.0]])
        origin = np.array([px * hand, py, 0.05]) - axes[0] * 0.025 - axes[1] * 0.04
        frame.box('iron', origin, axes, (0.05, 0.08, 0.025))
