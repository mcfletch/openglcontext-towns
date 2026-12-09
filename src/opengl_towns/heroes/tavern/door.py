"""The front door: a heavy oak leaf bound with iron and cut with ward glyphs, built once and placed shut or standing open.

The model's origin is the foot of the hinge edge; the leaf runs along +x from it, its outside face toward +z. Shut, the
node stands at the left jamb; open, the same model is turned about its hinge until it lies along the wall of the passage.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.parts import EYE

__all__ = ['build_door_leaf', 'LEAF_WIDTH', 'LEAF_HEIGHT', 'LEAF_THICKNESS']

LEAF_WIDTH = 1.62
LEAF_HEIGHT = 2.48
LEAF_THICKNESS = 0.13


def build_door_leaf(frame: Frame) -> None:
    """The leaf: planks with their grain upright, the carved face outside, three iron straps with hinge eyes, studs, a ring handle and a lock plate."""
    w, h, t = LEAF_WIDTH, LEAF_HEIGHT, LEAF_THICKNESS
    # the edges and the inside are plain planks; the outside carries the picture of carved planks, straps and glyphs
    frame.box('door_oak', np.array([0.0, 0.0, -t]), EYE, (w, h, t), long_axis=1, faces='xXyYz')
    frame.quad('door_glyphs', np.array([0.0, 0.0, 0.0]), np.array([w, 0.0, 0.0]), np.array([w, h, 0.0]), np.array([0.0, h, 0.0]),
               uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    strap_heights = (0.35, 1.2, 2.05)
    for y in strap_heights:
        # the strap on the inside, running the width, and its hinge eye
        frame.box('iron', np.array([0.0, y - 0.07, -t - 0.02]), EYE, (w, 0.14, 0.02))
        frame.box('iron', np.array([-0.1, y - 0.09, -t * 0.5 - 0.09]), EYE, (0.2, 0.18, 0.18))
    for k in range(2):
        frame.box('oak_dark', np.array([0.1 + k * (w - 0.35), 0.0, -t - 0.05]), EYE, (0.18, h, 0.04), long_axis=1)
    if frame.detail >= 1:
        return
    # studs on the straps outside, as the picture draws them, raised so they catch the light
    for y in strap_heights:
        for k in range(6):
            x = 0.18 + k * (w - 0.36) / 5
            frame.box('iron', np.array([x - 0.025, y - 0.025, 0.0]), EYE, (0.05, 0.05, 0.025))
    # the ring handle at the latch edge, a ring of eight short bars on a boss
    cx, cy = w - 0.22, 1.1
    frame.box('iron', np.array([cx - 0.05, cy - 0.05, 0.0]), EYE, (0.1, 0.1, 0.05))
    for k in range(8):
        a = 2 * math.pi * k / 8
        px, py = cx + 0.09 * math.sin(a), cy - 0.02 + 0.09 * math.cos(a)
        axes = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        frame.box('iron', np.array([px, py, 0.05]) - axes[0] * 0.025 - axes[1] * 0.04, axes, (0.05, 0.08, 0.025))
