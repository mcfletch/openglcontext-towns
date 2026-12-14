"""Pen work shared by the workshop's drawn charts: wavering lines and arcs, alchemical glyphs, hatching, stars, ink blots and scorch marks.

Every function draws into a Pillow ``ImageDraw`` at the pixel scale of the page it is given and takes the page's random generator, so a chart drawn twice is the same chart.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import ImageDraw

from openglcontext_towns.heroes.artwork_workshop_pages import BLUE, INK, RED, _rune

__all__ = ['INK', 'RED', 'BLUE', 'GOLD', 'Ink', 'GLYPHS', 'wavering', 'arc_points', 'glyph', 'hatch', 'star', 'blot', 'scorch', 'word']

Point = tuple[float, float]
#: A faded gold-brown for the second colour of an illuminated chart.
GOLD = (150, 104, 32)
#: How many glyphs :func:`glyph` draws.
GLYPHS = 12


def wavering(points: Sequence[Point], rng: np.random.Generator, amount: float = 1.4, step: float = 9.0) -> list[Point]:
    """``points`` joined by a pen that wanders: every segment is cut into ``step`` pixel pieces and each point moves by up to ``amount`` pixels, smoothly along the line."""
    out: list[Point] = []
    phase = rng.uniform(0.0, 6.28)
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        length = math.hypot(bx - ax, by - ay)
        n = max(1, int(length / step))
        for k in range(n):
            t = k / n
            drift = amount * math.sin(phase + (k + t) * 0.9) + rng.uniform(-0.3, 0.3) * amount
            nx, ny = (by - ay) / max(length, 1e-9), -(bx - ax) / max(length, 1e-9)
            out.append((ax + (bx - ax) * t + nx * drift, ay + (by - ay) * t + ny * drift))
        phase += n * 0.9
    out.append(points[-1])
    return out


def arc_points(cx: float, cy: float, rx: float, ry: float, start: float, end: float, count: int | None = None) -> list[Point]:
    """The points of an elliptical arc from angle ``start`` to ``end`` radians, one every few pixels."""
    n = count or max(8, int(abs(end - start) * max(rx, ry) / 6.0))
    return [(cx + rx * math.cos(start + (end - start) * k / n), cy + ry * math.sin(start + (end - start) * k / n)) for k in range(n + 1)]


class Ink:
    """A pen on one page: lines, circles and ellipses that waver, in the ink given to each call."""

    def __init__(self, draw: ImageDraw.ImageDraw, rng: np.random.Generator, unit: float) -> None:
        #: The surface drawn on, the page's generator and the pen's size: a line's width is this many pixels at ``weight`` 1.
        self.draw, self.rng, self.unit = draw, rng, unit

    def line(self, points: Sequence[Point], ink: tuple[int, int, int] = INK, weight: float = 1.0, wobble: float = 1.0) -> None:
        pts = wavering(points, self.rng, self.unit * 0.5 * wobble, self.unit * 3.0)
        self.draw.line(pts, fill=ink, width=max(1, round(self.unit * weight)), joint='curve')

    def circle(self, cx: float, cy: float, r: float, ink: tuple[int, int, int] = INK, weight: float = 1.0) -> None:
        self.ellipse(cx, cy, r, r, ink, weight)

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, ink: tuple[int, int, int] = INK, weight: float = 1.0, tilt: float = 0.0) -> None:
        start = self.rng.uniform(0.0, 6.28)
        pts = arc_points(cx, cy, rx, ry, start, start + 6.4)
        if tilt:
            c, s = math.cos(tilt), math.sin(tilt)
            pts = [(cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c) for x, y in pts]
        self.line(pts, ink, weight, 0.7)

    def arc(self, cx: float, cy: float, rx: float, ry: float, start: float, end: float, ink: tuple[int, int, int] = INK, weight: float = 1.0) -> None:
        self.line(arc_points(cx, cy, rx, ry, start, end), ink, weight, 0.7)

    def dot(self, x: float, y: float, r: float, ink: tuple[int, int, int] = INK) -> None:
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=ink)

    def polygon(self, points: Sequence[Point], ink: tuple[int, int, int] = INK, weight: float = 1.0) -> None:
        self.line([*points, points[0]], ink, weight)


def glyph(ink: Ink, index: int, x: float, y: float, size: float, colour: tuple[int, int, int] = INK, weight: float = 1.0) -> None:
    """One of :data:`GLYPHS` alchemical marks centred on ``(x, y)`` in a box ``size`` across: sun, moon, mercury, cross, fire, earth, star, eye, hourglass, vessel, serpent, key."""
    k, r = index % GLYPHS, size / 2.0
    if k == 0:
        ink.circle(x, y, r * 0.8, colour, weight)
        ink.dot(x, y, r * 0.12, colour)
    elif k == 1:
        ink.arc(x - r * 0.1, y, r * 0.75, r * 0.85, math.pi * 0.55, math.pi * 1.45, colour, weight)
        ink.arc(x + r * 0.2, y, r * 0.55, r * 0.85, math.pi * 0.62, math.pi * 1.38, colour, weight)
    elif k == 2:
        ink.circle(x, y - r * 0.1, r * 0.4, colour, weight)
        ink.line([(x, y + r * 0.3), (x, y + r * 0.95)], colour, weight)
        ink.line([(x - r * 0.3, y + r * 0.65), (x + r * 0.3, y + r * 0.65)], colour, weight)
        ink.arc(x, y - r * 0.6, r * 0.35, r * 0.25, math.pi, 2 * math.pi, colour, weight)
    elif k == 3:
        ink.line([(x, y - r), (x, y + r)], colour, weight)
        ink.line([(x - r * 0.6, y - r * 0.3), (x + r * 0.6, y - r * 0.3)], colour, weight)
        ink.circle(x, y + r * 0.55, r * 0.2, colour, weight)
    elif k == 4:
        ink.polygon([(x, y - r * 0.85), (x + r * 0.8, y + r * 0.6), (x - r * 0.8, y + r * 0.6)], colour, weight)
    elif k == 5:
        ink.polygon([(x - r * 0.8, y - r * 0.5), (x + r * 0.8, y - r * 0.5), (x, y + r * 0.85)], colour, weight)
        ink.line([(x - r * 0.5, y), (x + r * 0.5, y)], colour, weight)
    elif k == 6:
        pts = [(x + r * 0.9 * math.cos(-math.pi / 2 + 4 * math.pi * j / 5), y + r * 0.9 * math.sin(-math.pi / 2 + 4 * math.pi * j / 5)) for j in range(6)]
        ink.line(pts, colour, weight)
    elif k == 7:
        ink.arc(x, y, r * 0.9, r * 0.5, math.pi, 2 * math.pi, colour, weight)
        ink.arc(x, y, r * 0.9, r * 0.5, 0.0, math.pi, colour, weight)
        ink.circle(x, y, r * 0.22, colour, weight)
        ink.dot(x, y, r * 0.08, colour)
    elif k == 8:
        ink.line([(x - r * 0.6, y - r * 0.85), (x + r * 0.6, y - r * 0.85), (x - r * 0.6, y + r * 0.85), (x + r * 0.6, y + r * 0.85), (x - r * 0.6, y - r * 0.85)], colour, weight)
    elif k == 9:
        ink.arc(x, y - r * 0.2, r * 0.7, r * 0.7, 0.0, math.pi, colour, weight)
        ink.line([(x - r * 0.7, y - r * 0.2), (x - r * 0.7, y - r * 0.8)], colour, weight)
        ink.line([(x + r * 0.7, y - r * 0.2), (x + r * 0.7, y - r * 0.8)], colour, weight)
        ink.line([(x - r * 0.4, y + r * 0.85), (x + r * 0.4, y + r * 0.85)], colour, weight)
    elif k == 10:
        pts = [(x + r * 0.15 * j * (-1) ** j * 0.35 + math.sin(j * 0.8) * r * 0.3, y - r + r * 2 * j / 9) for j in range(10)]
        ink.line(pts, colour, weight)
        ink.dot(*pts[-1], r * 0.1, colour)
    else:
        ink.circle(x, y - r * 0.5, r * 0.3, colour, weight)
        ink.line([(x, y - r * 0.2), (x, y + r * 0.9)], colour, weight)
        ink.line([(x, y + r * 0.9), (x + r * 0.35, y + r * 0.9)], colour, weight)
        ink.line([(x, y + r * 0.55), (x + r * 0.3, y + r * 0.55)], colour, weight)


def hatch(ink: Ink, box: tuple[float, float, float, float], pitch: float, angle: float = 0.7, colour: tuple[int, int, int] = INK, weight: float = 0.6) -> None:
    """Parallel shading lines ``pitch`` pixels apart over the rectangle ``box`` (x0, y0, x1, y1), clipped to it."""
    x0, y0, x1, y1 = box
    c, s = math.cos(angle), math.sin(angle)
    diagonal = math.hypot(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    for k in range(-int(diagonal / pitch / 2), int(diagonal / pitch / 2) + 1):
        ox, oy = cx - s * k * pitch, cy + c * k * pitch
        a, b = (ox - c * diagonal, oy - s * diagonal), (ox + c * diagonal, oy + s * diagonal)
        clipped = _clip(a, b, box)
        if clipped is not None:
            ink.draw.line(clipped, fill=colour, width=max(1, round(ink.unit * weight)))


def _clip(a: Point, b: Point, box: tuple[float, float, float, float]) -> tuple[Point, Point] | None:
    """The part of the segment ``a``-``b`` inside ``box`` (Liang-Barsky), or ``None``."""
    x0, y0, x1, y1 = box
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return (a[0] + dx * t0, a[1] + dy * t0), (a[0] + dx * t1, a[1] + dy * t1)


def star(ink: Ink, x: float, y: float, size: float, colour: tuple[int, int, int] = INK) -> None:
    """A star of four long and four short rays with a dot at its heart."""
    for k in range(8):
        a = math.pi * k / 4.0
        length = size * (1.0 if k % 2 == 0 else 0.55)
        ink.draw.line([(x, y), (x + length * math.cos(a), y + length * math.sin(a))], fill=colour, width=max(1, round(ink.unit * 0.7)))
    ink.dot(x, y, size * 0.18, colour)


def word(ink: Ink, x: float, y: float, width: float, height: float, colour: tuple[int, int, int] = INK, runes: bool = False) -> None:
    """One word of fake script in a box ``width`` by ``height``: rune strokes when ``runes`` (the mark chosen by the pen's generator), a wavering baseline of dashes otherwise."""
    if runes:
        n = max(1, int(width / (height * 0.8)))
        for k in range(n):
            _rune(ink.draw, int(ink.rng.integers(0, 24)), x + k * width / n, y, width / n * 0.8, height, colour, max(1, round(ink.unit * 0.8)))
        return
    pts = []
    t = 0.0
    while t < width:
        pts.append((x + t, y + height * (0.5 + 0.3 * math.sin(t * 0.6 + x) * ink.rng.uniform(0.4, 1.0))))
        t += max(2.0, height * 0.3)
    if len(pts) > 1:
        ink.draw.line(pts, fill=colour, width=max(1, round(ink.unit * 0.7)))


def blot(ink: Ink, x: float, y: float, r: float, colour: tuple[int, int, int] = (26, 24, 44)) -> None:
    """An ink blot: a disc with a lobed edge and a few spatters round it."""
    pts = [(x + r * (0.8 + 0.3 * ink.rng.random()) * math.cos(a), y + r * (0.8 + 0.3 * ink.rng.random()) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 14, endpoint=False)]
    ink.draw.polygon(pts, fill=colour)
    for _ in range(5):
        a, d = ink.rng.uniform(0, 6.28), ink.rng.uniform(1.3, 2.4) * r
        ink.dot(x + d * math.cos(a), y + d * math.sin(a), r * ink.rng.uniform(0.06, 0.18), colour)


def scorch(ink: Ink, x: float, y: float, r: float) -> None:
    """A burn mark: a brown ring with a black core, as of a hot flask set down on the page."""
    for k, tone in enumerate(((120, 84, 40), (84, 52, 26), (40, 26, 16))):
        rr = r * (1.0 - 0.28 * k)
        ink.draw.ellipse([x - rr, y - rr * 0.9, x + rr, y + rr * 0.9], fill=tone)
