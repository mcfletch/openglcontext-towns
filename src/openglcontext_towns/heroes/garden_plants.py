"""The plants of the kitchen garden.

Heads, fruit and bulbs (cabbages, lettuces, pumpkins, squashes, onions) are stored organic models. Leaves and small plants are
cards of the leaf atlas (:mod:`~openglcontext_towns.heroes.garden_atlas`) bent along a curve, so they have volume from above as
well as from the path.

Each function draws one plant in a frame's local coordinates, the rods and cards into ``st``
(a :class:`~openglcontext_towns.heroes.grounds.Stamps`) and the models into ``frame``. ``stream`` or ``s`` gives the plant's
variety.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.garden_atlas import MATERIAL, cell_uv
from openglcontext_towns.heroes.organics import place_organic
from openglcontext_towns.rng import Stream

if TYPE_CHECKING:
    from openglcontext_towns.heroes.grounds import Stamps

__all__ = ['GARDEN_MODELS', 'UP', 'beetroot', 'bean_card', 'cabbage', 'carrot', 'clump', 'leaf', 'leek', 'lettuce', 'onion', 'potato', 'pumpkin',
           'strawberry', 'sunflower_head', 'tone']

Vec = Sequence[float] | np.ndarray
#: The stored models the garden places, besides the ravens.
GARDEN_MODELS = ('cabbage', 'cabbage_white', 'lettuce', 'onion_bulb', 'pumpkin', 'squash', 'scarecrow')
UP = np.array([0.0, 1.0, 0.0])
#: How far apart the two faces of a card stand, metres.
_FACE = 0.0015


def tone(stream: Stream, low: float = 0.78, high: float = 1.0, warm: float = 0.0) -> tuple[float, float, float]:
    """A grey multiplier between ``low`` and ``high``, shifted toward red and away from blue by ``warm``."""
    t = stream.uniform(low, high)
    return (min(1.0, t * (1.0 + warm)), t, t * (1.0 - warm))


def _sheet(st: Stamps, cell: str, points: np.ndarray, normals: np.ndarray, side: np.ndarray, colour: Vec | None) -> None:
    """A grid of ``points`` (rows from the base of the picture to its tip, columns left to right) wearing ``cell``, seen from both sides.

    The engine flips the shading normal of a back face, which turns a card shaded as foliage dark from behind, so the sheet is two
    layers wound opposite ways and every viewer sees a front face.
    """
    rows, columns = points.shape[:2]
    left, top, right, bottom = cell_uv(cell)
    u, v = np.meshgrid(np.linspace(left, right, columns), np.linspace(bottom, top, rows))
    uvs = np.stack([u, v], axis=2).reshape(-1, 2)
    flat, facing = points.reshape(-1, 3), normals.reshape(-1, 3)
    count = len(flat)
    front = []
    for r in range(rows - 1):
        for c in range(columns - 1):
            a = r * columns + c
            front += [a, a + 1, a + columns + 1, a, a + columns + 1, a + columns]
    front_ = np.asarray(front, dtype='u4')
    back = front_.reshape(-1, 3)[:, ::-1].reshape(-1) + count
    tint = np.ones(3) if colour is None else np.asarray(colour, dtype='f8')
    st._push(MATERIAL, np.concatenate([flat + facing * _FACE, flat - facing * _FACE]), np.concatenate([facing, facing]),
             np.tile(side, (2 * count, 1)), np.concatenate([uvs, uvs]), np.tile(tint, (2 * count, 1)), np.concatenate([front_, back]))


def leaf(st: Stamps, cell: str, base: Vec, azimuth: float, length: float, width: float, *, lift: float = 0.3, droop: float = 0.8,
         cup: float = 0.0, segments: int = 3, colour: Vec | None = None) -> None:
    """One leaf of ``cell`` growing from ``base`` toward ``azimuth`` (about +y).

    It leaves the base ``lift`` radians from upright and bends a further ``droop`` radians by its tip, ``length`` along the curve
    and ``width`` across. ``cup`` raises its two edges above the midrib by that share of the width.
    """
    out = np.array([math.cos(azimuth), 0.0, math.sin(azimuth)])
    side = np.array([-math.sin(azimuth), 0.0, math.cos(azimuth)])
    across = np.array((-0.5, 0.0, 0.5) if cup else (-0.5, 0.5))
    points = np.zeros((segments + 1, len(across), 3))
    normals = np.zeros_like(points)
    spine = np.asarray(base, dtype='f8').copy()
    for row in range(segments + 1):
        angle = lift + droop * (row / segments) ** 1.5
        along = out * math.sin(angle) + UP * math.cos(angle)
        face = UP * math.sin(angle) - out * math.cos(angle)
        points[row] = spine + np.outer(across * width, side) + np.outer(np.abs(across) * 2.0 * cup * width, face)
        soft = face + UP * 0.6
        normals[row] = soft / np.linalg.norm(soft)
        spine = spine + along * (length / segments)
    _sheet(st, cell, points, normals, side, colour)


def clump(st: Stamps, cell: str, at: Vec, width: float, height: float, s: Stream, *, count: int = 4, lean: float = 0.3,
          colour: Vec | None = None) -> None:
    """A small plant: ``count`` pictures of ``cell`` rising from ``at``, each leaning ``lean`` radians outward."""
    base = np.asarray(at, dtype='f8')
    turn = s.uniform(0.0, math.tau)
    for k in range(count):
        a = turn + k * math.tau / count + s.uniform(-0.25, 0.25)
        root = base - np.array([math.cos(a), 0.0, math.sin(a)]) * width * 0.08
        leaf(st, cell, root, a, height * s.uniform(0.85, 1.1), width, lift=lean * s.uniform(0.6, 1.4), droop=lean * 0.7,
             segments=2, colour=colour)


def cabbage(frame: Frame, at: Vec, s: Stream, grown: float, *, white: bool = False) -> None:
    """A cabbage, savoy or ``white``, from a young one (``grown`` 0) to a full head (1)."""
    place_organic(frame, 'cabbage_white' if white else 'cabbage', (at[0], at[1] - 0.03, at[2]), width=0.32 + 0.22 * grown,
                  yaw=s.uniform(0.0, math.tau), pitch=s.uniform(-0.08, 0.08))


def lettuce(frame: Frame, at: Vec, s: Stream, width: float | None = None) -> None:
    """A loose-leaf lettuce, one in four of the bronze kind."""
    red = s.chance(0.25)
    place_organic(frame, 'lettuce', (at[0], at[1] - 0.02, at[2]), width=width or s.uniform(0.27, 0.37), yaw=s.uniform(0.0, math.tau),
                  material='org_lettuce_bronze' if red else None)


def leek(st: Stamps, at: Vec, s: Stream) -> None:
    """A leek: a blanched shank and a fan of flat blue-green leaves bending over at their tips."""
    x, y, z = at
    height = s.uniform(0.13, 0.2)
    st.rod('flower_white', (x, y - 0.03, z), (x, y + height, z), 0.024, 0.021, sides=6, caps='none', colour=(0.66, 0.74, 0.52),
           shade=(1.0, 0.75))
    plane = s.uniform(0.0, math.pi)
    for k in range(6):
        a = plane + math.pi * (k % 2) + s.uniform(-0.2, 0.2)
        leaf(st, 'leek', (x, y + height - 0.03 - 0.008 * (5 - k), z), a, s.uniform(0.28, 0.44), s.uniform(0.055, 0.075),
             lift=0.08 + 0.08 * (5 - k) + s.uniform(-0.05, 0.05), droop=s.uniform(0.3, 1.2), colour=tone(s, 0.55, 0.75))


def onion(frame: Frame, st: Stamps, at: Vec, s: Stream) -> None:
    """An onion: its bulb standing half out of the soil under a tuft of leaves, some of them gone over and lying."""
    x, y, z = at
    size = s.uniform(0.08, 0.12)
    place_organic(frame, 'onion_bulb', (x, y - size * 0.45, z), height=size, yaw=s.uniform(0.0, math.tau))
    flopped = s.chance(0.45)
    clump(st, 'onion', (x, y + size * 0.3, z), s.uniform(0.11, 0.16), s.uniform(0.18, 0.28), s, count=2,
          lean=0.85 if flopped else 0.2, colour=(0.95, 0.84, 0.55) if flopped else tone(s, 0.75, 0.95))


def carrot(st: Stamps, at: Vec, s: Stream) -> None:
    """A carrot: its orange shoulder at the soil and a head of feathery fronds."""
    x, y, z = at
    st.ball('flower_yellow', (x, y + 0.004, z), (0.026, 0.016, 0.026), sides=5, rings=2, colour=(0.82, 0.42, 0.2))
    turn = s.uniform(0.0, math.tau)
    for k in range(4):
        a = turn + k * math.tau / 4 + s.uniform(-0.3, 0.3)
        leaf(st, 'carrot', (x, y, z), a, s.uniform(0.2, 0.32), s.uniform(0.11, 0.16), lift=s.uniform(0.15, 0.7), droop=0.5,
             segments=2, colour=tone(s, 0.7, 0.95))


def beetroot(st: Stamps, at: Vec, s: Stream, *, chard: bool = False) -> None:
    """A beetroot with its red shoulder showing, or a plant of red-stalked ``chard``."""
    x, y, z = at
    if not chard:
        r = s.uniform(0.04, 0.06)
        st.ball('flower_pink', (x, y + r * 0.2, z), (r, r * 0.75, r), sides=7, rings=4, colour=(0.34, 0.1, 0.22))
    turn = s.uniform(0.0, math.tau)
    count = 7 if chard else 6
    for k in range(count):
        a = turn + k * math.tau / count + s.uniform(-0.3, 0.3)
        inner = k % 2
        length = s.uniform(0.26, 0.4) if chard else s.uniform(0.17, 0.26)
        leaf(st, 'chard' if chard else 'beet', (x, y, z), a, length * (0.85 if inner else 1.0), length * 0.62,
             lift=(0.1 if inner else 0.55) + s.uniform(-0.1, 0.15), droop=s.uniform(0.3, 0.8), cup=0.14, segments=2,
             colour=tone(s, 0.7, 0.95))


def strawberry(st: Stamps, at: Vec, s: Stream) -> None:
    """A low strawberry plant in fruit."""
    clump(st, 'strawberry', at, s.uniform(0.22, 0.28), s.uniform(0.18, 0.24), s, count=4, lean=0.75, colour=tone(s, 0.75, 1.0))


def potato(st: Stamps, at: Vec, s: Stream) -> None:
    """A potato plant yellowing toward lifting time."""
    clump(st, 'potato', at, s.uniform(0.4, 0.5), s.uniform(0.38, 0.48), s, count=5, lean=0.45, colour=tone(s, 0.65, 0.85, warm=0.12))


def bean_card(st: Stamps, at: Vec, s: Stream, *, warm: float = 0.0) -> None:
    """A length of runner bean vine, its leaves, flowers and pods, centred on ``at``."""
    height = s.uniform(0.26, 0.36)
    leaf(st, 'bean', (at[0], at[1] - height / 2, at[2]), s.uniform(0.0, math.tau), height, height * 0.85,
         lift=s.uniform(-0.25, 0.25), droop=s.uniform(-0.2, 0.3), segments=2, colour=tone(s, 0.7, 0.95, warm=warm))


def pumpkin(frame: Frame, at: Vec, s: Stream, width: float, *, squash: bool = False) -> None:
    """A pumpkin, or a grey-green ``squash``, ``width`` across, resting on the ground at ``at``."""
    place_organic(frame, 'squash' if squash else 'pumpkin', (at[0], at[1] - 0.015, at[2]), width=width, yaw=s.uniform(0.0, math.tau),
                  pitch=s.uniform(-0.12, 0.12), roll=s.uniform(-0.12, 0.12))


def sunflower_head(st: Stamps, centre: Vec, normal: Vec, radius: float, roll: float, colour: Vec | None = None) -> None:
    """The face of a sunflower: its picture on a shallow dish looking along ``normal``."""
    n = np.asarray(normal, dtype='f8')
    n = n / np.linalg.norm(n)
    right = np.cross(UP, n)
    right = right / np.linalg.norm(right)
    up = np.cross(n, right)
    c, d = math.cos(roll), math.sin(roll)
    right, up = right * c + up * d, up * c - right * d
    steps = np.linspace(-1.0, 1.0, 4)
    points = np.zeros((4, 4, 3))
    for row, v in enumerate(steps):
        for column, u in enumerate(steps):
            points[row, column] = (np.asarray(centre, dtype='f8') + (right * u + up * v) * radius
                                   + n * radius * 0.22 * (u * u + v * v - 0.8))
    _sheet(st, 'sunflower_head', points, np.tile(n, (4, 4, 1)), right, colour)
