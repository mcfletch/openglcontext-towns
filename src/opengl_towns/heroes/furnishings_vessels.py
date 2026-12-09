"""Small turned and thrown things the furnishings are laid with: mugs, jugs, bowls, bottles, jars, loaves, candles."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import Point, bar, box, disc, revolve, unit

__all__ = ['mug', 'jug', 'bowl', 'bottle', 'jar', 'candle', 'flame', 'loaf', 'boule', 'onion', 'rotated']


def rotated(x: float, z: float, yaw: float) -> tuple[float, float]:
    """The point ``(x, z)`` turned ``yaw`` radians about the vertical axis."""
    return x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)


def mug(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, *, height: float = 0.11, radius: float = 0.042, material: str = 'pewter',
        full: bool = True) -> None:
    """A tankard with a flaring foot and a handle on the side turned ``yaw`` from +x; ``full`` fills it with ale."""
    n = 8 if f.detail == 0 else 6
    r, h = radius, height
    profile = [(r, 0.0), (r * 1.04, h * 0.06), (r * 0.94, h), (r * 0.84, h), (r * 0.84, h * 0.86)]
    revolve(f, material, (x, y, z), profile, n)
    if full:
        disc(f, 'ale', (x, y + h * 0.84, z), r * 0.84, n)
    if f.detail > 0:
        return
    dx, dz = math.cos(yaw), -math.sin(yaw)

    def at(out: float, up: float) -> np.ndarray:
        return np.array([x + dx * (r + out), y + up, z + dz * (r + out)])

    bar(f, material, at(-0.004, h * 0.9), at(0.03, h * 0.58), 0.013, 0.011)
    bar(f, material, at(0.03, h * 0.58), at(-0.004, h * 0.2), 0.013, 0.011)


def jug(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, *, height: float = 0.2, radius: float = 0.07, material: str = 'clay_pot') -> None:
    """A belly jug with a flared lip and a strap handle."""
    n = 8 if f.detail == 0 else 6
    r, h = radius, height
    profile = [(r * 0.7, 0.0), (r, h * 0.38), (r * 0.5, h * 0.84), (r * 0.46, h * 0.9), (r * 0.56, h), (r * 0.4, h), (r * 0.4, h * 0.8)]
    revolve(f, material, (x, y, z), profile, n)
    if f.detail > 0:
        return
    dx, dz = math.cos(yaw), -math.sin(yaw)

    def at(out: float, up: float) -> np.ndarray:
        return np.array([x + dx * out, y + up, z + dz * out])

    bar(f, material, at(r * 0.45, h * 0.92), at(r * 1.3, h * 0.55), 0.022, 0.012)
    bar(f, material, at(r * 1.3, h * 0.55), at(r * 0.95, h * 0.3), 0.022, 0.012)


def bowl(f: Frame, x: float, y: float, z: float, radius: float = 0.11, height: float = 0.06, *, material: str = 'clay_pot', inner: str | None = None,
         count: int | None = None) -> None:
    """A round bowl with a thick rim, open at the top."""
    n = count or (12 if f.detail == 0 else 7)
    r, h = radius, height
    profile = [(r * 0.4, 0.0), (r * 0.72, h * 0.35), (r, h), (r * 0.9, h), (r * 0.62, h * 0.4)]
    revolve(f, material, (x, y, z), profile, n, materials=[material] * 3 + [inner or material] * 1)


def bottle(f: Frame, x: float, y: float, z: float, material: str, *, axis: Point = (0.0, 1.0, 0.0), radius: float = 0.04,
           length: float = 0.24, cork: bool = True) -> None:
    """A glass bottle with a shoulder and a neck, standing or lying along ``axis``; ``y`` is the base centre."""
    n = 10 if f.detail == 0 else 6
    r, h = radius, length
    profile = [(0.0, 0.0), (r * 0.85, 0.0), (r, h * 0.05), (r, h * 0.55), (r * 0.8, h * 0.68), (r * 0.36, h * 0.78), (r * 0.32, h * 0.93),
               (r * 0.4, h * 0.95), (r * 0.4, h), (0.0, h)]
    revolve(f, material, (x, y, z), profile, n, axis=axis)
    if cork and f.detail == 0:
        a = unit(axis)
        revolve(f, 'oak_mid', np.array([x, y, z]) + a * (h - 0.002), [(0.026, 0.0), (0.026, 0.012), (0.0, 0.012)], 6, axis=a)


def jar(f: Frame, x: float, y: float, z: float, material: str, *, radius: float = 0.05, height: float = 0.11, lid: str | None = 'oak_mid') -> None:
    """A wide-mouthed jar with a shoulder, closed by a lid."""
    n = 10 if f.detail == 0 else 6
    r, h = radius, height
    profile = [(0.0, 0.0), (r * 0.9, 0.0), (r, h * 0.12), (r, h * 0.7), (r * 0.78, h * 0.88), (r * 0.68, h * 0.92), (r * 0.68, h), (0.0, h)]
    revolve(f, material, (x, y, z), profile, n)
    if lid and f.detail == 0:
        revolve(f, lid, (x, y + h - 0.004, z), [(r * 0.74, 0.0), (r * 0.74, 0.014), (0.0, 0.014)], n)


def candle(f: Frame, x: float, y: float, z: float, height: float = 0.12, radius: float = 0.016, *, lit: bool = True, drips: bool = True) -> None:
    """A tallow candle standing on ``(x, y, z)`` with a flame, and wax run down one side."""
    n = 8 if f.detail == 0 else 5
    revolve(f, 'candle', (x, y, z), [(radius, 0.0), (radius, height), (radius * 0.8, height + 0.002), (0.0, height + 0.002)], n)
    if f.detail > 0:
        return
    if drips:
        box(f, 'candle', (x + radius - 0.002, y + height * 0.45, z - 0.004), (x + radius + 0.004, y + height - 0.002, z + 0.004), bevel=0.0015)
        box(f, 'candle', (x - 0.004, y + height * 0.6, z + radius - 0.002), (x + 0.004, y + height - 0.002, z + radius + 0.004), bevel=0.0015)
    if lit:
        flame(f, x, y + height + 0.002, z)


def flame(f: Frame, x: float, y: float, z: float, size: float = 1.0) -> None:
    """A small teardrop flame standing on ``(x, y, z)``."""
    s = size
    revolve(f, 'flame', (x, y, z), [(0.0, 0.0), (0.007 * s, 0.004 * s), (0.01 * s, 0.014 * s), (0.006 * s, 0.026 * s), (0.0, 0.04 * s)], 6)


def loaf(f: Frame, x: float, y: float, z: float, yaw: float = 0.0, length: float = 0.24, radius: float = 0.05) -> None:
    """A long loaf lying on ``(x, y, z)`` (its underside), pointing ``yaw`` from +x."""
    dx, dz = math.cos(yaw), -math.sin(yaw)
    start = np.array([x - dx * length / 2, y + radius * 0.85, z - dz * length / 2])
    n = 8 if f.detail == 0 else 6
    k = length
    revolve(f, 'loaf', start, [(0.0, 0.0), (radius * 0.8, k * 0.08), (radius, k * 0.3), (radius, k * 0.7), (radius * 0.8, k * 0.92), (0.0, k)], n, axis=(dx, 0.0, dz))


def boule(f: Frame, x: float, y: float, z: float, radius: float = 0.085) -> None:
    """A round loaf standing on ``(x, y, z)``, with its crown scored."""
    n = 10 if f.detail == 0 else 7
    r = radius
    revolve(f, 'loaf', (x, y, z), [(r * 0.8, 0.0), (r, r * 0.3), (r * 0.7, r * 0.85), (0.0, r * 1.05)], n)
    if f.detail == 0:
        for k in range(2):
            box(f, 'oak_dark', (x - r * 0.3 + k * r * 0.36, y + r * 0.97, z - r * 0.26), (x - r * 0.25 + k * r * 0.36, y + r * 1.0, z + r * 0.26))


def onion(f: Frame, x: float, y: float, z: float, radius: float = 0.035) -> None:
    """A bulb with a dry tip."""
    r = radius
    revolve(f, 'hay', (x, y, z), [(0.0, 0.0), (r * 0.6, 0.0), (r, r * 0.8), (r * 0.8, r * 1.6), (r * 0.25, r * 2.1), (0.0, r * 2.3)], 8 if f.detail == 0 else 5)
