"""Parts the potter's props and goods are made of: thrown vessels with a glaze over a bare foot, strap and ear handles, spouts, lids and feet.

A vessel is drawn from an outline of ``(radius, height)`` points running up its outside from the foot to the rim; the inside, the rim
and the glaze line are derived from it. Each draws into a :class:`~openglcontext_towns.frame.Frame` with its base centre at a point and reads
``frame.detail`` for how much to draw.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point
from openglcontext_towns.heroes.trades.shapes import lathe, smooth_path, tube

__all__ = ['GLAZES', 'Glaze', 'curve', 'thrown', 'strap_handle', 'ear_handle', 'spout', 'rings_on', 'level_columns']

#: A body clay and a glaze: the material of the bare clay, and the material over it (the same name when the vessel is unglazed).
Glaze = tuple[str, str]

#: The colour names goods are registered under, each with the material it is drawn in.
GLAZES: dict[str, str] = {
    'terracotta': 'terracotta', 'green': 'glaze_green', 'amber': 'glaze_amber', 'white': 'glaze_white', 'blue': 'glaze_blue',
    'brown': 'glaze_brown', 'yellow': 'glaze_yellow',
}


def level_columns(f: Frame, fine: int) -> int:
    """How many sides a round part gets at this detail: ``fine`` at 0, about two thirds at 1, a third at 2."""
    return fine if f.detail == 0 else max(6, fine * 2 // 3) if f.detail == 1 else max(5, fine // 3)


def curve(points: Sequence[tuple[float, float]], steps: int = 3) -> list[tuple[float, float]]:
    """A smooth ``(radius, height)`` curve through ``points`` with ``steps`` samples between each pair; the ends are kept."""
    path = smooth_path([np.array([r, y, 0.0]) for r, y in points], steps)
    return [(float(p[0]), float(p[1])) for p in path]


def rings_on(outline: Sequence[tuple[float, float]], count: int, amplitude: float, *, start: float = 0.0, end: float = 1.0) -> list[tuple[float, float]]:
    """``outline`` resampled with ``count`` thrown rings between the fractions ``start`` and ``end`` of its height, each swelling the radius by ``amplitude`` (a fraction).

    A thrown pot carries the marks of the fingers as shallow rings up its wall; the outline gains three points a ring.
    """
    if count <= 0:
        return list(outline)
    lo, hi = outline[0][1], outline[-1][1]
    y0, y1 = lo + (hi - lo) * start, lo + (hi - lo) * end
    ys = sorted({*(y for _, y in outline), *(y0 + (y1 - y0) * (k + 0.5) / (count * 3) for k in range(count * 3))})
    out = []
    for y in ys:
        r = _radius_at(outline, y)
        if y0 <= y <= y1:
            phase = (y - y0) / (y1 - y0) * count * 2 * math.pi
            r *= 1.0 + amplitude * math.sin(phase) * math.sin(math.pi * (y - y0) / (y1 - y0))
        out.append((r, y))
    return out


def _radius_at(outline: Sequence[tuple[float, float]], y: float) -> float:
    """The radius of a rising ``outline`` at height ``y``, interpolated between its points."""
    for (r0, y0), (r1, y1) in zip(outline, outline[1:], strict=False):
        if y0 <= y <= y1:
            return r0 if y1 - y0 < 1e-9 else r0 + (r1 - r0) * (y - y0) / (y1 - y0)
    return outline[-1][0] if y > outline[-1][1] else outline[0][0]


def thrown(f: Frame, base: Point, outline: Sequence[tuple[float, float]], clay: str, glaze: str, *, glazed_from: float = 0.0, wall: float = 0.005,
           depth: float | None = None, columns: int = 16, flat_rim: bool = False, turn: float = 0.0) -> None:
    """A vessel standing with its base centre at ``base``: its outside runs up ``outline``, then over a rim and down the inside.

    ``clay`` is the bare clay and ``glaze`` the glaze (the same material for an unglazed vessel). The glaze covers everything from
    ``glazed_from`` metres above the base and all of the inside. ``wall`` is the thickness at the rim. ``depth`` is how far the inside
    is drawn below the rim, for a narrow-necked vessel the eye cannot see far into; ``None`` draws it to the floor, which is as
    deep as the outline. ``flat_rim`` squares the rim instead of rounding it. ``turn`` rotates the seam.
    """
    top_r, top_y = outline[-1]
    rim = [(top_r - wall * 0.15, top_y + wall * 0.35), (top_r - wall * 0.55, top_y + wall * 0.5), (top_r - wall, top_y + wall * 0.1)] if not flat_rim \
        else [(top_r, top_y), (top_r - wall, top_y)]
    floor_y = outline[0][1] + wall
    low = floor_y if depth is None else max(top_y - depth, floor_y)
    inside = [(max(r - wall, 0.0015), y) for r, y in reversed(outline) if y >= low and y < top_y - 1e-6]
    if not inside:
        inside = [(max(top_r - wall, 0.0015), top_y - 0.001)]
    if inside[-1][1] > low + 1e-6:
        inside.append((max(_radius_at(outline, low) - wall, 0.0015), low))
    inside.append((0.0, inside[-1][1]))
    points = [*outline, *rim, *inside]
    names = [clay if k < len(outline) - 1 and (outline[k][1] + outline[k + 1][1]) / 2 < glazed_from else glaze for k in range(len(points) - 1)]
    lathe(f, clay, base, points, columns, materials=names, turn=turn)


def _rotate(d: float, y: float, yaw: float) -> np.ndarray:
    """The point at radial distance ``d`` along the direction ``yaw`` from +x (toward -z) and height ``y``."""
    return np.array([d * math.cos(yaw), y, -d * math.sin(yaw)])


def strap_handle(f: Frame, material: str, base: Point, yaw: float, controls: Sequence[tuple[float, float]], width: float, thickness: float) -> None:
    """A flat strap of clay from the wall to the wall, on the side of direction ``yaw`` (radians from +x toward -z).

    ``controls`` are ``(distance from the axis, height above the vessel's base)`` points the strap passes through, the first and last
    pressed against the body. ``width`` runs along the wall and ``thickness`` away from it.
    """
    b = np.asarray(base, dtype='f8')
    pts = smooth_path([b + _rotate(d, y, yaw) for d, y in controls], 2 if f.detail == 0 else 1)
    radial = _rotate(1.0, 0.0, yaw)
    tube(f, material, pts, width / 2, 6 if f.detail == 0 else 4, squash=thickness / width, up=tuple(float(v) for v in radial))


def ear_handle(f: Frame, material: str, base: Point, yaw: float, controls: Sequence[tuple[float, float]], radius: float) -> None:
    """A round loop of clay, a rolled coil, from the wall out and back to the wall, on the side of direction ``yaw``."""
    b = np.asarray(base, dtype='f8')
    pts = smooth_path([b + _rotate(d, y, yaw) for d, y in controls], 2 if f.detail == 0 else 1)
    tube(f, material, pts, radius, 5 if f.detail == 0 else 4)


def spout(f: Frame, material: str, base: Point, yaw: float, rim_y: float, rim_r: float, length: float, rise: float, width: float) -> None:
    """A pinched lip: a flattened beak of clay standing out from the rim at height ``rim_y`` and radius ``rim_r``, ``length`` outward and ``rise`` up."""
    b = np.asarray(base, dtype='f8')
    pts = [b + _rotate(rim_r - 0.012, rim_y - 0.012, yaw), b + _rotate(rim_r + length * 0.4, rim_y + rise * 0.15, yaw), b + _rotate(rim_r + length, rim_y + rise, yaw)]
    path = smooth_path(pts, 2)
    radii = [width * (0.42 + 0.13 * k / (len(path) - 1)) for k in range(len(path))]
    tube(f, material, path, radii, 6 if f.detail == 0 else 4, squash=0.35)
