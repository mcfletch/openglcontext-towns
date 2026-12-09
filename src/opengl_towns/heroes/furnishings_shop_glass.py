"""Blown-glass bottles, phials and jars for the shop's shelves: smooth lathe-turned shells with a thick lip and a pushed-in base, a liquid with a meniscus, and a cork, a wax seal or a wired stopper.

:func:`vessel` draws one standing on ``(x, y, z)`` and returns a :class:`Vessel` that says where the liquid stands and how wide the inside is at any height, so what floats
in a jar (an eye, a newt) is placed inside it. The shapes are the four a chemist's shelf holds: ``'round'`` (an apothecary's ball with a short neck), ``'phial'``
(a tall narrow tube), ``'squat'`` (a wide-mouthed jar) and ``'flask'`` (a pear with a long neck). Sizes are 4 to 12 cm.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_workshop_shapes import lathe, ring, skin, tube

__all__ = ['Vessel', 'vessel', 'SHAPES', 'GLASS_THICKNESS']

#: The thickness of the glass wall, metres.
GLASS_THICKNESS = 0.0025

#: Per shape, the outside from the heel up as ``(radius / R, height / H)``, then the neck's radius over R and the lip's. The last point is the lip's top edge.
SHAPES: dict[str, tuple[tuple[tuple[float, float], ...], float]] = {
    'round': (((0.0, 0.025), (0.5, 0.0), (0.82, 0.02), (0.99, 0.15), (1.0, 0.34), (0.86, 0.55), (0.5, 0.72), (0.26, 0.82), (0.23, 0.9), (0.3, 0.97), (0.31, 1.0)), 0.3),
    'phial': (((0.0, 0.02), (0.7, 0.0), (0.97, 0.02), (1.0, 0.1), (1.0, 0.6), (0.85, 0.7), (0.55, 0.78), (0.5, 0.92), (0.62, 0.98), (0.62, 1.0)), 0.55),
    'squat': (((0.0, 0.03), (0.6, 0.0), (0.93, 0.02), (1.0, 0.1), (1.0, 0.68), (0.86, 0.8), (0.7, 0.88), (0.68, 0.96), (0.74, 1.0)), 0.66),
    'flask': (((0.0, 0.03), (0.5, 0.0), (0.88, 0.02), (1.0, 0.1), (0.94, 0.3), (0.62, 0.5), (0.3, 0.6), (0.24, 0.78), (0.24, 0.94), (0.32, 0.985), (0.33, 1.0)), 0.3),
}


@dataclass(frozen=True)
class Vessel:
    """What a drawn vessel tells the code that puts things in it: its centre, its liquid's surface and the inside width."""

    x: float
    y: float
    z: float
    radius: float
    height: float
    fill_y: float
    outline: tuple[tuple[float, float], ...]

    def inner_radius(self, y: float) -> float:
        """The radius of the inside at height ``y`` above the floor, less the glass wall; 0 above the lip or below the base."""
        rel = y - self.y
        pts = self.outline
        if rel < pts[0][1] or rel > pts[-1][1]:
            return 0.0
        for (r0, y0), (r1, y1) in zip(pts, pts[1:], strict=False):
            if y0 <= rel <= y1 and y1 > y0:
                return max(0.0, (r0 + (r1 - r0) * (rel - y0) / (y1 - y0)) - 2 * GLASS_THICKNESS)
        return 0.0


def _spline(points: Sequence[tuple[float, float]], per: int) -> list[tuple[float, float]]:
    """A Catmull-Rom curve through ``points``, ``per`` samples to each span."""
    p = np.asarray(points, dtype='f8')
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out: list[np.ndarray] = []
    t = np.linspace(0.0, 1.0, per, endpoint=False)[:, None]
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-1:])
    return [(float(a), float(b)) for a, b in np.vstack(out)]


def _outline(shape: str, radius: float, height: float, detail: int) -> list[tuple[float, float]]:
    """The outside of the glass from the centre of the base up to the lip, ``(radius, height)``, rounded between the control points."""
    controls, _neck = SHAPES[shape]
    pts = [(rf * radius, yf * height) for rf, yf in controls]
    curve = _spline(pts, 2 if detail == 0 else 1)
    return [(max(0.0, r), y) for r, y in curve]


def vessel(f: Frame, x: float, y: float, z: float, *, shape: str, radius: float, height: float, glass: str, liquid: str | None, fill: float = 0.8,
           closure: str = 'cork', label: str | None = None, twine: bool = False, seal: str = 'seal_red', yaw: float = 0.0) -> Vessel:
    """A glass vessel of ``shape`` standing on ``(x, y, z)``: ``radius`` is its widest half-width and ``height`` its overall height.

    ``liquid`` is a material name (or ``None`` for an empty vessel) and ``fill`` the share of the height it reaches. ``closure`` is ``'cork'``, ``'wax'`` (a cork under a
    run of sealing wax in the colour ``seal``), ``'wire'`` (a cork held by crossed iron wire) or ``'none'``. ``label`` is a paper label material worn on the front, ``twine`` a
    few turns of cord round the neck.
    """
    n = 16 if f.detail == 0 else 9
    out = _outline(shape, radius, height, f.detail)
    t = GLASS_THICKNESS
    neck = SHAPES[shape][1] * radius
    lip = out[-1][0]
    top = out[-1][1]
    # the shell: up the outside, across the lip and down the inside to the thick base
    inner = [(max(0.0, r - t), min(top, yy + (t * 1.5 if yy < height * 0.3 else 0.0))) for r, yy in reversed(out)]
    lathe(f, glass, (x, y, z), [*out, *inner], count=n)
    fill_y = height * fill
    if liquid is not None:
        wall = np.array([max(0.0, r - t * 1.2) for r, _ in out])
        ys = np.array([yy for _, yy in out])
        bottom = [(0.0, t * 1.8)]
        body = [(float(np.interp(yy, ys, wall)), yy) for yy in np.linspace(t * 2, fill_y - 0.0015, 7 if f.detail == 0 else 3)]
        r_top = float(np.interp(fill_y, ys, wall))
        meniscus = [(r_top, fill_y + 0.0015), (r_top * 0.6, fill_y - 0.0004), (0.0, fill_y - 0.0008)]
        lathe(f, liquid, (x, y, z), [*bottom, *body, *meniscus], count=n)
    mouth = max(lip - t, 0.004)
    if closure != 'none':
        # the cork stands in the mouth and proud of it
        lathe(f, 'cork', (x, y, z), [(0.0, top - 0.013), (mouth * 0.88, top - 0.013), (mouth * 0.97, top - 0.002), (mouth * 1.04, top + 0.001), (mouth * 1.0, top + 0.009), (0.0, top + 0.0095)],
              count=max(8, n // 2))
    if f.detail == 0:
        _fit(f, x, y, z, closure, seal, mouth, top, neck, yaw)
        if twine:
            _twine(f, x, y, z, neck, top, out)
        if label is not None:
            _label(f, x, y, z, label, shape, radius, height, out, yaw)
        _glint(f, x, y, z, radius, height, out, yaw)
    return Vessel(x, y, z, radius, height, y + fill_y, tuple(out))


def _fit(f: Frame, x: float, y: float, z: float, closure: str, seal: str, mouth: float, top: float, neck: float, yaw: float) -> None:
    """The seal or the wire that holds the cork."""
    c = (x, y, z)
    if closure == 'wax':
        dome = [(0.0, top + 0.014), (mouth * 0.8, top + 0.012), (mouth * 1.1, top + 0.004), (mouth * 1.22, top - 0.006), (mouth * 1.12, top - 0.014), (mouth * 1.02, top - 0.012)]
        lathe(f, seal, c, [(r, yy) for r, yy in dome], count=12)
        for k, (a, drop) in enumerate(((0.5, 0.032), (2.3, 0.022), (4.1, 0.04), (5.3, 0.018))):
            a += yaw
            r = mouth * 1.1
            lathe(f, seal, (x + r * math.sin(a), y + top - 0.006, z + r * math.cos(a)), [(0.0042, 0.0), (0.0032, -drop * 0.7), (0.0036, -drop * 0.9), (0.0, -drop)], count=6)
    elif closure == 'wire':
        r = mouth * 1.1
        ring(f, 'iron', (x, y + top - 0.012, z), r, 0.0012, count=12, sides=4)
        for a in (0.0, math.pi / 2):
            a += yaw
            path = [(x - r * math.cos(a), y + top - 0.012, z + r * math.sin(a)), (x - r * 0.55 * math.cos(a), y + top + 0.009, z + r * 0.55 * math.sin(a)),
                    (x + r * 0.55 * math.cos(a), y + top + 0.009, z - r * 0.55 * math.sin(a)), (x + r * math.cos(a), y + top - 0.012, z - r * math.sin(a))]
            tube(f, 'iron', path, 0.0011, count=4)


def _twine(f: Frame, x: float, y: float, z: float, neck: float, top: float, out: list[tuple[float, float]]) -> None:
    """Three turns of cord low on the neck."""
    y0 = top - 0.012
    r = max(neck, 0.008) + 0.0028
    for k in range(3):
        ring(f, 'twine', (x, y + y0 - k * 0.0034, z), r, 0.0016, count=12, sides=4)


def _label(f: Frame, x: float, y: float, z: float, material: str, shape: str, radius: float, height: float, out: list[tuple[float, float]], yaw: float) -> None:
    """A paper label curved round the belly, facing the front."""
    ys = np.array([yy for _, yy in out])
    rs = np.array([r for r, _ in out])
    h = min(height * 0.36, 0.048)
    width = h * 0.8
    y0 = height * (0.2 if shape != 'flask' else 0.15)
    y_mid = y0 + h / 2
    rm = float(np.interp(y_mid, ys, rs))
    half = min(width / (2 * max(rm, 1e-3)), 1.2)
    rows = np.linspace(y0, y0 + h, 4)
    angles = np.linspace(-half, half, 9) + yaw
    grid = np.zeros((len(angles), len(rows), 3))
    for i, a in enumerate(angles):
        for j, yy in enumerate(rows):
            r = float(np.interp(yy, ys, rs)) + 0.0007
            grid[i, j] = (x + r * math.sin(a), y + yy, z + r * math.cos(a))
    skin(f, material, grid, around=((x, y, z), (0.0, 1.0, 0.0)), uv='unit')


def _glint(f: Frame, x: float, y: float, z: float, radius: float, height: float, out: list[tuple[float, float]], yaw: float) -> None:
    """A thin pale streak up the shoulder where a window's light would catch the glass."""
    ys = np.array([yy for _, yy in out])
    rs = np.array([r for r, _ in out])
    a = -0.95 + yaw
    rows = np.linspace(height * 0.22, height * 0.58, 5)
    grid = np.zeros((2, len(rows), 3))
    for j, yy in enumerate(rows):
        r = float(np.interp(yy, ys, rs)) + 0.0009
        for i, da in enumerate((0.0, 0.1)):
            grid[i, j] = (x + r * math.sin(a + da), y + yy, z + r * math.cos(a + da))
    skin(f, 'glass_glint', grid, around=((x, y, z), (0.0, 1.0, 0.0)), uv='unit')
