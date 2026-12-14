"""Shapes the close's models share: a creature's frame of reference, upright foliage cards, and the small solids of wood and stone.

A :class:`Body` draws a creature in its own coordinates (forward, up, side) and puts each part where the model needs it: the model's z is forward
and x to the side, so a creature faces +z like every other model. The parts are smooth ellipsoids and swept tubes from
:mod:`~openglcontext_towns.heroes.furnishings_workshop_shapes`; at detail 1 and above they are cut to fewer sides and rows.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import obox
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, tube
from openglcontext_towns.heroes.yard_cards import card_uv
from openglcontext_towns.rng import unit as hash_unit

__all__ = ['Body', 'card', 'cross_cards', 'rot_y', 'unit_vector', 'board', 'slope_slab', 'rod', 'tone']

EYE = np.eye(3)
Array = np.ndarray
Triple = tuple[float, float, float]
Point = Sequence[float] | np.ndarray


def rot_y(angle: float) -> Array:
    """The matrix that turns a model's vectors ``angle`` radians about +y."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def unit_vector(v: Sequence[float]) -> Array:
    """``v`` scaled to length 1."""
    a = np.asarray(v, dtype='f8')
    return a / max(float(np.linalg.norm(a)), 1e-12)


class Body:
    """A creature's frame: a place on the floor, a yaw and a scale, mapping ``(forward, up, side)`` into the model.

    ``tier`` is 0 for full detail, 1 for fewer sides and rows and 2 for the coarsest shapes.
    """

    def __init__(self, f: Frame, x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw: float = 0.0, scale: float = 1.0) -> None:
        self.f = f
        self.origin = np.array([x, y, z], dtype='f8')
        self.turn = rot_y(yaw)
        self.s = scale
        self.tier = min(f.detail, 2)

    def at(self, forward: float, up: float, side: float) -> Array:
        """The model's point for ``(forward, up, side)`` in the creature's own metres."""
        return self.origin + self.turn @ (np.array([side, up, forward]) * self.s)

    def axes(self, pitch: float = 0.0, roll: float = 0.0) -> Array:
        """Rows: the creature's forward, up and side as the model's vectors, the forward tipped up by ``pitch`` radians and then the creature rolled by ``roll`` about it."""
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        forward = np.array([0.0, sp, cp])
        up = np.array([0.0, cp, -sp])
        side = np.array([1.0, 0.0, 0.0])
        return np.stack([self.turn @ forward, self.turn @ (up * cr - side * sr), self.turn @ (side * cr + up * sr)])

    def ball(self, material: str, centre: Triple, radii: Triple, *, count: int = 10, rows: int = 6, pitch: float = 0.0, roll: float = 0.0,
             bumps: Callable[[Array], Array] | None = None, cut: tuple[float, float] = (0.0, 1.0)) -> None:
        """An ellipsoid at ``centre`` with half-sizes ``radii`` along forward, up and side."""
        n, r = (count, rows) if self.tier == 0 else (max(5, count // 2 + 1), max(3, rows // 2 + 1)) if self.tier == 1 else (6, 4)
        ellipsoid(self.f, material, self.at(*centre), (radii[2] * self.s, radii[1] * self.s, radii[0] * self.s), axes=self._axes_for_ellipsoid(pitch, roll),
                  count=n, rows=r, bumps=bumps, cut=cut)

    def _axes_for_ellipsoid(self, pitch: float, roll: float) -> Array:
        """Rows for :func:`ellipsoid`: its radii are ordered (side, up, forward)."""
        forward, up, side = self.axes(pitch, roll)
        return np.stack([side, up, forward])

    def tube(self, material: str, points: Sequence[Triple], radii: float | Sequence[float], *, count: int = 6, ends: bool = True) -> None:
        """A smooth tube through ``points`` (forward, up, side); the radius is one number or one for each point."""
        scaled = radii * self.s if isinstance(radii, (int, float)) else [v * self.s for v in radii]
        sides = count if self.tier == 0 else max(3, count - 2)
        tube(self.f, material, [self.at(*p) for p in points], scaled, count=sides, ends=ends)

    def cone(self, material: str, base: Triple, tip: Triple, radius: float, *, count: int = 8) -> None:
        """A cone from a circle of ``radius`` at ``base`` to a point at ``tip``."""
        a, b = self.at(*base), self.at(*tip)
        length = float(np.linalg.norm(b - a))
        lathe(self.f, material, a, [(radius * self.s, 0.0), (0.0, length)], count=count if self.tier == 0 else 5, axis=tuple(unit_vector(b - a)))


def card(f: Frame, material: str, name: str, centre: Triple, width: float, height: float, yaw: float = 0.0, *, tilt: float = 0.0) -> None:
    """One cut-out card of the yard's atlas, ``width`` by ``height`` centred on ``centre``, facing the direction ``yaw`` and tipped back by ``tilt``.

    ``name`` is the card in :mod:`~openglcontext_towns.heroes.yard_cards`. A card is two quads wound opposite ways, 2 mm apart, so that every viewer
    sees a front face whose shading normal points up.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    ct, st = math.cos(tilt), math.sin(tilt)
    out = np.array([s, 0.0, c])
    right = np.array([c, 0.0, -s])
    up = np.array([0.0, ct, 0.0]) - out * st
    hw, hh = width / 2.0, height / 2.0
    corners = [np.asarray(centre, dtype='f8') + right * x + up * y for x, y in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    uv = card_uv(name)
    for sign, order in ((1.0, (0, 1, 2, 3)), (-1.0, (1, 0, 3, 2))):
        f.quad(material, *[tuple(corners[k] + out * 0.002 * sign) for k in order], uv=[uv[k] for k in order], shade=(0.0, 1.0, 0.0), cell=10.0)


def cross_cards(f: Frame, material: str, name: str, centre: Triple, width: float, height: float, *, count: int = 3, yaw: float = 0.0) -> None:
    """``count`` upright cards crossing at ``centre`` like the spokes of a wheel, turned ``yaw`` radians."""
    for k in range(count):
        card(f, material, name, centre, width, height, yaw + k * math.pi / count)


def tone(*address: int | float | str, low: float = 0.82, high: float = 1.08) -> float:
    """A brightness factor between ``low`` and ``high`` fixed by ``address``, for the boards of a weathered structure."""
    return low + (high - low) * hash_unit(*address)


def board(f: Frame, material: str, lo: Point, hi: Point, *, shade: float = 1.0, grain: int = 0) -> None:
    """A box from ``lo`` to ``hi`` darkened or lightened by ``shade``; ``grain`` is the axis the wood runs along (0 x, 1 y, 2 z)."""
    a, b = np.asarray(lo, dtype='f8'), np.asarray(hi, dtype='f8')
    f.box(material, a, EYE, tuple(b - a), long_axis=grain, color=None if shade == 1.0 else (shade, shade, shade))


def slope_slab(f: Frame, material: str, x0: float, x1: float, high: tuple[float, float], low: tuple[float, float], thick: float) -> None:
    """A slab from ``x0`` to ``x1`` whose upper face runs from ``high`` to ``low`` as ``(y, z)`` points, ``thick`` metres deep below it; its grain follows the slope."""
    dy, dz = low[0] - high[0], low[1] - high[1]
    length = math.hypot(dy, dz)
    down = np.array([0.0, dy, dz]) / length
    normal = np.array([0.0, dz, -dy]) / length
    top = np.array([(x0 + x1) / 2.0, (high[0] + low[0]) / 2.0, (high[1] + low[1]) / 2.0])
    obox(f, material, top - normal * thick / 2.0, np.stack([np.array([1.0, 0.0, 0.0]), normal, down]), ((x1 - x0) / 2.0, thick / 2.0, length / 2.0), grain=2)


def rod(f: Frame, material: str, a: Point, b: Point, radius: float, *, count: int = 6) -> None:
    """A round rod of ``radius`` between two points."""
    tube(f, material, [a, b], radius, count=count if f.detail == 0 else max(3, count - 2))
