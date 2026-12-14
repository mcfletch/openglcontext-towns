"""The workshop's charts: a star chart, an anatomy, an alchemical diagram, a map with lines drawn between its points, an orrery plan, a palm, a tree of names, a machine drawing, a table of the moon, a page of sigils and a plan of the town.

Each is ink on aged paper, drawn at its own aspect and squeezed square into its texture, with a fold, a blot or a burn on the page. They hang on the walls and beams and lie on the tables. :data:`CHARTS`
lists them with their aspect (width over height).
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PIL import ImageDraw

from openglcontext_towns.heroes.artwork_core import Picture
from openglcontext_towns.heroes.artwork_workshop_ink import (
    BLUE,
    GOLD,
    INK,
    RED,
    Ink,
    arc_points,
    blot,
    glyph,
    hatch,
    scorch,
    star,
    word,
)
from openglcontext_towns.heroes.artwork_workshop_pages import _sheet

__all__ = ['CHARTS', 'CHART_ASPECTS', 'chart_painters']

Draw = Callable[[ImageDraw.ImageDraw, int, int, np.random.Generator], None]

#: Width over height of each chart.
CHART_ASPECTS: dict[str, float] = {
    'ws_chart_stars': 1.0, 'ws_chart_anatomy': 0.7, 'ws_chart_alchemy': 0.75, 'ws_chart_map': 1.3, 'ws_chart_orrery': 1.0, 'ws_chart_hand': 0.7, 'ws_chart_tree': 0.75,
    'ws_chart_machine': 1.3, 'ws_chart_moon': 0.8, 'ws_chart_sigils': 0.75, 'ws_chart_town': 1.2,
}


def _pen(draw: ImageDraw.ImageDraw, rng: np.random.Generator, h: int) -> Ink:
    return Ink(draw, rng, h / 330.0)


def _marks(ink: Ink, w: int, h: int) -> None:
    """The wear of a chart: a crease down the middle, a blot and, now and again, a burn."""
    rng = ink.rng
    ink.draw.line([(w * 0.5 + rng.uniform(-8, 8), 0), (w * 0.5 + rng.uniform(-8, 8), h)], fill=(150, 130, 96), width=max(2, round(ink.unit)))
    ink.draw.line([(0, h * 0.5 + rng.uniform(-8, 8)), (w, h * 0.5 + rng.uniform(-8, 8))], fill=(154, 134, 100), width=max(2, round(ink.unit)))
    blot(ink, w * rng.uniform(0.1, 0.9), h * rng.uniform(0.82, 0.95), h * rng.uniform(0.012, 0.025))
    if rng.random() < 0.6:
        scorch(ink, w * float(rng.choice([rng.uniform(0.05, 0.2), rng.uniform(0.8, 0.95)])), h * rng.uniform(0.05, 0.95), h * 0.03)


def _chart(size: int, name: str, draw_chart: Callable[[Ink, int, int], None], tone: tuple[float, float, float] = (0.80, 0.70, 0.50)) -> Picture:
    def draw(d: ImageDraw.ImageDraw, w: int, h: int, rng: np.random.Generator) -> None:
        ink = _pen(d, rng, h)
        ink.draw.rectangle([w * 0.025, h * 0.025, w * 0.975, h * 0.975], outline=INK, width=round(ink.unit * 1.6))
        ink.draw.rectangle([w * 0.04, h * 0.04, w * 0.96, h * 0.96], outline=INK, width=max(1, round(ink.unit * 0.6)))
        draw_chart(ink, w, h)
        _marks(ink, w, h)

    return _sheet(size, name, CHART_ASPECTS[name], draw, tone)


def _caption(ink: Ink, x: float, y: float, w: float, h: float, lines: int = 2, colour: tuple[int, int, int] = INK) -> None:
    for k in range(lines):
        word(ink, x, y + k * h * 1.4, w * ink.rng.uniform(0.6, 1.0), h, colour)


def ws_chart_stars(size: int) -> Picture:
    """A star chart: a ring of the twelve houses round a disc of constellations, the ecliptic in red and the equator in blue, the phases of the moon in the corners."""
    def chart(ink: Ink, w: int, h: int) -> None:
        cx, cy, r = w / 2, h / 2, h * 0.43
        rng = ink.rng
        for f, weight in ((1.0, 1.4), (0.92, 0.8), (0.74, 1.0), (0.04, 0.6)):
            ink.circle(cx, cy, r * f, INK, weight)
        for k in range(72):
            a = 2 * math.pi * k / 72
            n = 0.06 if k % 6 == 0 else 0.03
            ink.draw.line([(cx + r * 0.92 * math.cos(a), cy + r * 0.92 * math.sin(a)), (cx + r * (0.92 - n) * math.cos(a), cy + r * (0.92 - n) * math.sin(a))], fill=INK, width=max(1, round(ink.unit * 0.6)))
        for k in range(12):
            a = 2 * math.pi * (k + 0.5) / 12
            glyph(ink, k, cx + r * 0.83 * math.cos(a), cy + r * 0.83 * math.sin(a), r * 0.1, GOLD if k % 3 == 0 else INK, 0.8)
            ink.draw.line([(cx + r * 0.74 * math.cos(2 * math.pi * k / 12), cy + r * 0.74 * math.sin(2 * math.pi * k / 12)), (cx + r * 0.92 * math.cos(2 * math.pi * k / 12), cy + r * 0.92 * math.sin(2 * math.pi * k / 12))], fill=INK, width=max(1, round(ink.unit * 0.6)))
        ink.ellipse(cx, cy, r * 0.72, r * 0.3, RED, 1.3, tilt=0.4)
        ink.line([(cx - r * 0.72, cy), (cx + r * 0.72, cy)], BLUE, 0.9)
        ink.line([(cx, cy - r * 0.72), (cx, cy + r * 0.72)], BLUE, 0.9)
        for _ in range(11):
            a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.08, 0.66)
            x, y = cx + r * d * math.cos(a), cy + r * d * math.sin(a)
            pts = [(x, y)]
            for _k in range(int(rng.integers(3, 7))):
                x += rng.uniform(-0.13, 0.13) * r
                y += rng.uniform(-0.13, 0.13) * r
                pts.append((x, y))
            ink.line(pts, BLUE, 0.7)
            for px, py in pts:
                star(ink, px, py, r * rng.uniform(0.012, 0.03))
            word(ink, pts[-1][0] + r * 0.02, pts[-1][1] + r * 0.02, r * 0.14, r * 0.035, INK, runes=True)
        ink.dot(cx + r * 0.3, cy - r * 0.2, r * 0.045, RED)
        for k, (mx, my) in enumerate(((0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9))):
            x, y = w * mx, h * my
            ink.circle(x, y, h * 0.04, INK, 1.0)
            ink.draw.pieslice([x - h * 0.04, y - h * 0.04, x + h * 0.04, y + h * 0.04], 90 + 90 * k, 270 + 90 * k, fill=INK)

    return _chart(size, 'ws_chart_stars', chart, (0.70, 0.66, 0.54))


def ws_chart_anatomy(size: int) -> Picture:
    """A figure drawn in a circle and a square, its heart and lungs marked, the lines of the humours in red running to notes in the margin."""
    def chart(ink: Ink, w: int, h: int) -> None:
        cx, cy = w / 2, h * 0.5
        rng = ink.rng
        ink.circle(cx, cy + h * 0.02, h * 0.34, INK, 1.0)
        ink.polygon([(cx - h * 0.3, cy - h * 0.3), (cx + h * 0.3, cy - h * 0.3), (cx + h * 0.3, cy + h * 0.3), (cx - h * 0.3, cy + h * 0.3)], INK, 1.0)
        ink.ellipse(cx, cy - h * 0.255, h * 0.045, h * 0.055, INK, 1.2)
        ink.line([(cx - h * 0.02, cy - h * 0.2), (cx - h * 0.02, cy - h * 0.18)], INK, 1.0)
        body = [(cx - h * 0.1, cy - h * 0.18), (cx - h * 0.09, cy - h * 0.02), (cx - h * 0.06, cy + h * 0.05), (cx - h * 0.07, cy + h * 0.28), (cx - h * 0.07, cy + h * 0.3)]
        ink.line(body, INK, 1.2)
        ink.line([(x + 2 * (cx - x), y) for x, y in body], INK, 1.2)
        ink.line([(cx - h * 0.1, cy - h * 0.16), (cx - h * 0.28, cy - h * 0.1), (cx - h * 0.31, cy - h * 0.1)], INK, 1.1)
        ink.line([(cx + h * 0.1, cy - h * 0.16), (cx + h * 0.27, cy - h * 0.2), (cx + h * 0.3, cy - h * 0.2)], INK, 1.1)
        ink.line([(cx - h * 0.1, cy - h * 0.14), (cx - h * 0.27, cy - h * 0.02)], INK, 0.8)
        ink.line([(cx + h * 0.1, cy - h * 0.14), (cx + h * 0.25, cy - h * 0.07)], INK, 0.8)
        ink.line([(cx - h * 0.05, cy + h * 0.3), (cx - h * 0.1, cy + h * 0.34), (cx - h * 0.14, cy + h * 0.31)], INK, 1.0)
        ink.line([(cx + h * 0.05, cy + h * 0.3), (cx + h * 0.1, cy + h * 0.34), (cx + h * 0.14, cy + h * 0.31)], INK, 1.0)
        for k in range(6):
            ink.arc(cx, cy - h * (0.14 - 0.03 * k), h * (0.075 - 0.004 * k), h * 0.025, 0.1, math.pi - 0.1, INK, 0.7)
        ink.line([(cx, cy - h * 0.17), (cx, cy + h * 0.05)], INK, 0.7)
        ink.polygon([(cx + h * 0.012, cy - h * 0.1), (cx + h * 0.045, cy - h * 0.1), (cx + h * 0.04, cy - h * 0.06), (cx + h * 0.02, cy - h * 0.04)], RED, 1.4)
        ink.ellipse(cx - h * 0.05, cy - h * 0.1, h * 0.025, h * 0.04, BLUE, 0.9)
        ink.ellipse(cx + h * 0.0, cy - h * 0.02, h * 0.04, h * 0.025, INK, 0.9, tilt=0.3)
        for k in range(7):
            y = h * (0.12 + 0.11 * k)
            side = -1 if k % 2 == 0 else 1
            x0 = w * (0.1 if side < 0 else 0.9)
            ink.line([(x0 + side * -w * 0.0, y), (cx + side * h * rng.uniform(0.02, 0.1), cy + (y - cy) * 0.5)], RED if k % 3 == 0 else INK, 0.6)
            word(ink, x0 - (0.0 if side < 0 else w * 0.2), y - h * 0.03, w * 0.2, h * 0.025, INK)
            glyph(ink, k + 3, x0, y, h * 0.035, RED if k % 3 == 0 else INK, 0.7)
        ink.ellipse(w * 0.2, h * 0.88, h * 0.05, h * 0.055, INK, 1.0)
        ink.ellipse(w * 0.2, h * 0.9, h * 0.035, h * 0.025, INK, 0.8)
        _caption(ink, w * 0.3, h * 0.84, w * 0.5, h * 0.022, 3)

    return _chart(size, 'ws_chart_anatomy', chart)


def ws_chart_alchemy(size: int) -> Picture:
    """An alchemical diagram: a circle holding a triangle and a square, seven medallions of the planets round it, a vessel over a flame beneath and arrows between the stages."""
    def chart(ink: Ink, w: int, h: int) -> None:
        cx, cy, r = w / 2, h * 0.4, w * 0.36
        for f in (1.0, 0.88, 0.5):
            ink.circle(cx, cy, r * f, INK, 1.1)
        tri = [(cx + r * 0.88 * math.cos(-math.pi / 2 + 2 * math.pi * k / 3), cy + r * 0.88 * math.sin(-math.pi / 2 + 2 * math.pi * k / 3)) for k in range(3)]
        ink.polygon(tri, RED, 1.2)
        ink.polygon([(cx - r * 0.62, cy - r * 0.62), (cx + r * 0.62, cy - r * 0.62), (cx + r * 0.62, cy + r * 0.62), (cx - r * 0.62, cy + r * 0.62)], INK, 1.0)
        for k in range(7):
            a = -math.pi / 2 + 2 * math.pi * k / 7
            x, y = cx + r * 1.22 * math.cos(a), cy + r * 1.22 * math.sin(a)
            ink.circle(x, y, r * 0.17, INK, 0.9)
            glyph(ink, k, x, y, r * 0.22, INK, 0.9)
            ink.line([(cx + r * math.cos(a), cy + r * math.sin(a)), (x - r * 0.17 * math.cos(a), y - r * 0.17 * math.sin(a))], INK, 0.7)
        glyph(ink, 0, cx, cy, r * 0.5, GOLD, 1.4)
        for k in range(24):
            a = 2 * math.pi * k / 24
            word(ink, cx + r * 0.7 * math.cos(a) - r * 0.02, cy + r * 0.7 * math.sin(a) - r * 0.02, r * 0.05, r * 0.05, INK, runes=True)
        base = h * 0.81
        ink.polygon([(w * 0.42, base - h * 0.09), (w * 0.58, base - h * 0.09), (w * 0.6, base), (w * 0.4, base)], INK, 1.0)
        ink.arc(w * 0.5, base - h * 0.09, w * 0.08, h * 0.04, math.pi, 2 * math.pi, INK, 1.0)
        for k in range(3):
            fx = w * (0.44 + 0.06 * k)
            ink.line([(fx, base + h * 0.01), (fx - w * 0.008, base + h * 0.04), (fx, base + h * 0.07)], RED, 1.2)
        for fx in (0.22, 0.78):
            ink.line([(w * fx, h * 0.85), (w * (0.5 + (fx - 0.5) * 0.45), h * 0.83)], INK, 0.9)
            ink.draw.polygon([(w * (0.5 + (fx - 0.5) * 0.45), h * 0.83), (w * (0.5 + (fx - 0.5) * 0.52), h * 0.82), (w * (0.5 + (fx - 0.5) * 0.52), h * 0.845)], fill=INK)
            glyph(ink, 4 if fx < 0.5 else 5, w * fx, h * 0.86, h * 0.06, RED, 1.0)
        _caption(ink, w * 0.1, h * 0.91, w * 0.4, h * 0.02, 2)
        _caption(ink, w * 0.55, h * 0.91, w * 0.35, h * 0.02, 2, RED)

    return _chart(size, 'ws_chart_alchemy', chart, (0.78, 0.68, 0.48))


def ws_chart_map(size: int) -> Picture:
    """A map of coast and hills with towns marked, red lines drawn between three of them and distances set against the lines."""
    def chart(ink: Ink, w: int, h: int) -> None:
        rng = ink.rng
        cx, cy = w * 0.52, h * 0.52
        harmonics = [(k, rng.uniform(0.03, 0.12) / k ** 0.5, rng.uniform(0, 6.28)) for k in range(2, 11)]

        def coast(f: float) -> list[tuple[float, float]]:
            pts = []
            for a in np.linspace(0, 2 * math.pi, 120):
                radius = 1.0 + sum(amp * math.sin(k * a + ph) for k, amp, ph in harmonics)
                pts.append((cx + w * 0.34 * f * radius * math.cos(a), cy + h * 0.33 * f * radius * math.sin(a)))
            return pts
        ink.draw.polygon(coast(1.0), fill=(212, 190, 140))
        for f, weight in ((1.0, 1.5), (1.05, 0.7), (1.1, 0.5), (1.17, 0.35)):
            ink.line(coast(f) + [coast(f)[0]], INK, weight, 1.5)
        for _ in range(26):
            mx, my = cx + rng.uniform(-0.2, 0.22) * w, cy + rng.uniform(-0.28, -0.04) * h
            s = h * rng.uniform(0.015, 0.03)
            ink.line([(mx - s, my + s), (mx, my - s), (mx + s, my + s)], INK, 0.7)
            ink.line([(mx, my - s), (mx + s * 0.4, my + s)], INK, 0.5)
        river = [(cx - w * 0.05, cy - h * 0.2)]
        for _ in range(8):
            river.append((river[-1][0] + rng.uniform(-0.03, 0.04) * w, river[-1][1] + h * 0.045))
        ink.line(river, BLUE, 1.1)
        towns = [(cx - w * 0.17, cy + h * 0.13), (cx + w * 0.07, cy + h * 0.06), (cx + w * 0.18, cy - h * 0.1), (cx - w * 0.09, cy - h * 0.12), (cx + w * 0.1, cy + h * 0.2)]
        for k, (x, y) in enumerate(towns):
            ink.circle(x, y, h * 0.014, INK, 1.0)
            ink.dot(x, y, h * 0.006, RED if k < 3 else INK)
            word(ink, x + h * 0.02, y - h * 0.012, w * 0.07, h * 0.022, INK)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            ink.line([towns[i], towns[j]], RED, 1.2, 0.4)
            mx, my = (towns[i][0] + towns[j][0]) / 2, (towns[i][1] + towns[j][1]) / 2
            word(ink, mx, my - h * 0.03, w * 0.04, h * 0.02, RED)
        ink.circle(w * 0.12, h * 0.8, h * 0.07, INK, 0.8)
        for quarter in range(4):
            a = math.pi * quarter / 2
            ink.line([(w * 0.12, h * 0.8), (w * 0.12 + h * 0.1 * math.cos(a), h * 0.8 + h * 0.1 * math.sin(a))], INK, 1.0)
        ink.draw.polygon([(w * 0.12, h * 0.68), (w * 0.12 - h * 0.012, h * 0.72), (w * 0.12 + h * 0.012, h * 0.72)], fill=RED)
        for k in range(3):
            ink.arc(w * 0.88, h * 0.82, h * (0.03 + 0.03 * k), h * (0.012 + 0.012 * k), math.pi, 2 * math.pi, BLUE, 0.7)
        ink.line([(w * 0.12, h * 0.1), (w * 0.4, h * 0.1)], INK, 0.8)
        for k in range(9):
            ink.draw.line([(w * (0.12 + 0.035 * k), h * 0.1), (w * (0.12 + 0.035 * k), h * 0.1 - h * 0.012)], fill=INK, width=max(1, round(ink.unit * 0.6)))

    return _chart(size, 'ws_chart_map', chart, (0.84, 0.76, 0.58))


def ws_chart_orrery(size: int) -> Picture:
    """A plan of the planets: nested orbits about a sun, loops of epicycle, a ruler of degrees and a planet marked in red where two lines meet."""
    def chart(ink: Ink, w: int, h: int) -> None:
        cx, cy, r = w / 2, h / 2, h * 0.42
        rng = ink.rng
        for f in (0.2, 0.34, 0.5, 0.68, 0.86, 1.0):
            ink.ellipse(cx, cy, r * f, r * f * 0.82, INK, 0.8, tilt=0.12)
        for k in range(36):
            a = 2 * math.pi * k / 36
            ink.draw.line([(cx + r * 1.02 * math.cos(a), cy + r * 1.02 * 0.82 * math.sin(a)), (cx + r * 1.06 * math.cos(a), cy + r * 1.06 * 0.82 * math.sin(a))], fill=INK, width=max(1, round(ink.unit * 0.6)))
        for k in range(8):
            a = 2 * math.pi * k / 8
            ink.draw.line([(cx, cy), (cx + r * math.cos(a), cy + r * 0.82 * math.sin(a))], fill=(150, 124, 90), width=max(1, round(ink.unit * 0.5)))
        glyph(ink, 0, cx, cy, r * 0.14, GOLD, 1.5)
        for k, f in enumerate((0.2, 0.34, 0.5, 0.68, 0.86, 1.0)):
            a = rng.uniform(0, 6.28)
            x, y = cx + r * f * math.cos(a), cy + r * f * 0.82 * math.sin(a)
            ink.circle(x, y, r * 0.03, INK, 0.9)
            glyph(ink, k + 1, x + r * 0.07, y - r * 0.07, r * 0.07, INK, 0.7)
            if k == 3:
                loop = [(x + r * 0.1 * math.cos(t) + r * 0.04 * t, y + r * 0.1 * math.sin(t)) for t in np.linspace(0, 12, 60)]
                ink.line(loop, RED, 0.7)
        ink.line([(cx - r * 1.1, cy + r * 0.5), (cx + r * 0.9, cy - r * 0.6)], RED, 1.0)
        _caption(ink, w * 0.07, h * 0.07, w * 0.25, h * 0.022, 3)

    return _chart(size, 'ws_chart_orrery', chart, (0.72, 0.66, 0.5))


def ws_chart_hand(size: int) -> Picture:
    """A palm with its lines drawn in red and its mounts numbered, the finger joints marked, a column of notes at the side."""
    def chart(ink: Ink, w: int, h: int) -> None:
        cx, cy = w * 0.42, h * 0.66
        rng = ink.rng
        palm = [(cx - w * 0.2, cy + h * 0.32), (cx - w * 0.26, cy + h * 0.02), (cx - w * 0.2, cy - h * 0.12), (cx + w * 0.16, cy - h * 0.14), (cx + w * 0.22, cy + h * 0.02), (cx + w * 0.16, cy + h * 0.32)]
        ink.line(palm, INK, 1.3)
        tips = []
        for _k, (dx, length, wid) in enumerate(((-0.2, 0.22, 0.05), (-0.09, 0.3, 0.055), (0.02, 0.32, 0.055), (0.13, 0.27, 0.05))):
            x0 = cx + w * dx
            tips.append(x0)
            ink.line([(x0 - w * wid, cy - h * 0.13), (x0 - w * wid * 0.9, cy - h * (0.13 + length)), (x0 + w * wid * 0.1, cy - h * (0.15 + length)), (x0 + w * wid, cy - h * (0.13 + length * 0.95)), (x0 + w * wid, cy - h * 0.13)], INK, 1.1)
            for j in range(1, 3):
                ink.line([(x0 - w * wid, cy - h * (0.13 + length * j / 3)), (x0 + w * wid, cy - h * (0.13 + length * j / 3))], INK, 0.6)
        ink.line([(cx - w * 0.25, cy - h * 0.1), (cx - w * 0.36, cy - h * 0.2), (cx - w * 0.33, cy - h * 0.0)], INK, 1.2)
        for pts in (
            [(cx - w * 0.2, cy - h * 0.04), (cx, cy - h * 0.03), (cx + w * 0.2, cy - h * 0.07)],
            [(cx - w * 0.22, cy + h * 0.03), (cx - w * 0.05, cy + h * 0.06), (cx + w * 0.17, cy + h * 0.04)],
            [(cx - w * 0.15, cy - h * 0.08), (cx - w * 0.14, cy + h * 0.14), (cx - w * 0.1, cy + h * 0.28)],
        ):
            ink.line([*pts], RED, 1.2, 1.5)
        for k in range(6):
            mx, my = cx + w * rng.uniform(-0.16, 0.14), cy + h * rng.uniform(-0.09, 0.28)
            ink.circle(mx, my, h * 0.018, INK, 0.7)
            glyph(ink, k + 6, mx, my, h * 0.024, INK, 0.6)
        for k in range(10):
            y = h * (0.12 + 0.07 * k)
            word(ink, w * 0.74, y, w * 0.2, h * 0.02, INK)
            ink.line([(w * 0.73, y + h * 0.01), (cx + w * 0.2, cy - h * 0.1 + h * 0.03 * k)], RED if k % 4 == 0 else (130, 110, 80), 0.4)

    return _chart(size, 'ws_chart_hand', chart)


def ws_chart_tree(size: int) -> Picture:
    """A tree of names: a root box at the top, boxes with a glyph in each branching down three rows, some lines in red and one box struck through."""
    def chart(ink: Ink, w: int, h: int) -> None:
        rng = ink.rng
        rows = [[0.5], [0.28, 0.72], [0.18, 0.39, 0.61, 0.82], [0.12, 0.23, 0.34, 0.45, 0.56, 0.67, 0.78, 0.89]]
        ys = [0.12, 0.34, 0.56, 0.78]
        boxes = []
        for level, (xs, y) in enumerate(zip(rows, ys)):
            row = []
            for x in xs:
                bw, bh = w * (0.16 if level < 3 else 0.075), h * (0.075 if level < 3 else 0.09)
                px, py = w * x, h * y
                ink.polygon([(px - bw / 2, py - bh / 2), (px + bw / 2, py - bh / 2), (px + bw / 2, py + bh / 2), (px - bw / 2, py + bh / 2)], INK, 1.0)
                glyph(ink, int(rng.integers(0, 12)), px, py - (bh * 0.1 if level < 3 else 0), min(bw, bh) * 0.55, GOLD if level == 0 else INK, 0.8)
                if level < 3:
                    word(ink, px - bw * 0.4, py + bh * 0.2, bw * 0.8, bh * 0.2, INK)
                row.append((px, py, bh))
            boxes.append(row)
        struck = int(rng.integers(0, 4))
        for level in range(3):
            for k, (px, py, bh) in enumerate(boxes[level + 1]):
                px0, py0, bh0 = boxes[level][k // 2]
                ink.line([(px0, py0 + bh0 / 2), (px0, (py0 + py) / 2), (px, (py0 + py) / 2), (px, py - bh / 2)], RED if (level + k) % 4 == 3 else INK, 0.8)
        px, py, bh = boxes[2][struck]
        ink.line([(px - w * 0.09, py - bh * 0.6), (px + w * 0.09, py + bh * 0.6)], RED, 1.4)
        ink.line([(px + w * 0.09, py - bh * 0.6), (px - w * 0.09, py + bh * 0.6)], RED, 1.4)
        _caption(ink, w * 0.1, h * 0.9, w * 0.5, h * 0.022, 2)

    return _chart(size, 'ws_chart_tree', chart)


def ws_chart_machine(size: int) -> Picture:
    """A machine drawn in section: a train of toothed wheels, a vessel with a coiled pipe, dimension lines with arrowheads and a cartouche in the corner."""
    def chart(ink: Ink, w: int, h: int) -> None:
        rng = ink.rng
        cx, cy = w * 0.3, h * 0.45
        wheels = [(cx, cy, h * 0.17, 18), (cx + h * 0.3, cy - h * 0.08, h * 0.11, 12), (cx + h * 0.5, cy + h * 0.12, h * 0.08, 9)]
        for x, y, r, teeth in wheels:
            ink.circle(x, y, r, INK, 1.1)
            ink.circle(x, y, r * 0.85, INK, 0.6)
            ink.circle(x, y, r * 0.18, INK, 1.0)
            for k in range(teeth):
                a = 2 * math.pi * k / teeth
                ink.draw.line([(x + r * math.cos(a), y + r * math.sin(a)), (x + r * 1.1 * math.cos(a), y + r * 1.1 * math.sin(a))], fill=INK, width=round(ink.unit * 1.5))
            for k in range(3):
                a = 2 * math.pi * k / 3 + 0.4
                ink.draw.line([(x + r * 0.18 * math.cos(a), y + r * 0.18 * math.sin(a)), (x + r * 0.85 * math.cos(a), y + r * 0.85 * math.sin(a))], fill=INK, width=round(ink.unit * 0.9))
            ink.line([(x - r * 1.3, y), (x + r * 1.3, y)], (120, 100, 70), 0.4)
        vx, vy = w * 0.78, h * 0.5
        ink.line([(vx - w * 0.07, vy - h * 0.2), (vx - w * 0.07, vy + h * 0.14), (vx - w * 0.03, vy + h * 0.22), (vx + w * 0.07, vy + h * 0.22), (vx + w * 0.1, vy + h * 0.14), (vx + w * 0.1, vy - h * 0.2)], INK, 1.2)
        ink.line([(vx - w * 0.07, vy - h * 0.2), (vx - w * 0.03, vy - h * 0.25), (vx + w * 0.07, vy - h * 0.25), (vx + w * 0.1, vy - h * 0.2)], INK, 1.2)
        hatch(ink, (vx - w * 0.065, vy, vx + w * 0.095, vy + h * 0.2), ink.unit * 4, 0.8, INK, 0.4)
        coil = [(vx + w * 0.01 + w * 0.05 * math.cos(t), vy - h * 0.2 + h * 0.012 * t + h * 0.012 * math.sin(t)) for t in np.linspace(0, 18, 120)]
        ink.line(coil, RED, 0.9)
        for dx, label_y in ((0.0, 0.88), (0.5, 0.86)):
            x0 = w * (0.13 + dx * 0.55)
            ink.line([(x0, h * label_y), (x0 + w * 0.3, h * label_y)], INK, 0.6)
            for tx in (x0, x0 + w * 0.3):
                ink.draw.polygon([(tx, h * label_y), (tx + (w * 0.012 if tx == x0 else -w * 0.012), h * label_y - h * 0.008), (tx + (w * 0.012 if tx == x0 else -w * 0.012), h * label_y + h * 0.008)], fill=INK)
            word(ink, x0 + w * 0.1, h * label_y - h * 0.032, w * 0.1, h * 0.022, INK)
        ink.polygon([(w * 0.62, h * 0.07), (w * 0.94, h * 0.07), (w * 0.94, h * 0.19), (w * 0.62, h * 0.19)], INK, 1.0)
        _caption(ink, w * 0.64, h * 0.09, w * 0.28, h * 0.025, 3)
        glyph(ink, int(rng.integers(0, 12)), w * 0.09, h * 0.12, h * 0.07, RED, 1.0)

    return _chart(size, 'ws_chart_machine', chart, (0.74, 0.7, 0.58))


def ws_chart_moon(size: int) -> Picture:
    """A table of the moon: twenty-four phases in rows, each with a date and a tide, and the dark ones circled in red."""
    def chart(ink: Ink, w: int, h: int) -> None:
        rng = ink.rng
        for row in range(6):
            for col in range(4):
                x, y = w * (0.17 + 0.22 * col), h * (0.14 + 0.135 * row)
                r = h * 0.04
                ink.circle(x, y, r, INK, 0.8)
                phase = (row * 4 + col) / 24.0
                ink.draw.pieslice([x - r, y - r, x + r, y + r], 90, 270, fill=INK if phase < 0.5 else None, outline=None)
                ink.draw.ellipse([x - r * abs(1 - 4 * (phase % 0.5)), y - r, x + r * abs(1 - 4 * (phase % 0.5)), y + r], fill=INK if 0.25 < phase % 0.5 < 0.5 else (204, 180, 132))
                ink.circle(x, y, r, INK, 0.8)
                word(ink, x - r, y + r * 1.2, r * 2, h * 0.018, INK)
                if rng.random() < 0.2:
                    ink.circle(x, y, r * 1.35, RED, 1.0)
        ink.line([(w * 0.06, h * 0.9), (w * 0.94, h * 0.9)], INK, 0.8)
        for k in range(14):
            x = w * (0.08 + 0.065 * k)
            ink.line([(x, h * 0.9), (x, h * (0.9 - 0.04 * abs(math.sin(k * 0.55 + 1.0))))], BLUE, 1.0)

    return _chart(size, 'ws_chart_moon', chart, (0.76, 0.7, 0.54))


def ws_chart_sigils(size: int) -> Picture:
    """A page of twenty sigils in boxes, each of a ring, a few strokes and a glyph, a cross through the failed ones and a note by each."""
    def chart(ink: Ink, w: int, h: int) -> None:
        rng = ink.rng
        for row in range(5):
            for col in range(4):
                x0, y0 = w * (0.08 + 0.225 * col), h * (0.07 + 0.18 * row)
                bw, bh = w * 0.2, h * 0.15
                ink.polygon([(x0, y0), (x0 + bw, y0), (x0 + bw, y0 + bh), (x0, y0 + bh)], INK, 0.6)
                cx, cy = x0 + bw / 2, y0 + bh * 0.42
                r = min(bw, bh) * 0.36
                ink.circle(cx, cy, r, INK, 0.9)
                pts = [(cx + r * 0.85 * math.cos(a), cy + r * 0.85 * math.sin(a)) for a in rng.uniform(0, 6.28, int(rng.integers(3, 6)))]
                ink.line([*pts, pts[0]], INK, 0.8)
                glyph(ink, int(rng.integers(0, 12)), cx, cy, r * 0.8, GOLD if rng.random() < 0.25 else INK, 0.8)
                word(ink, x0 + bw * 0.1, y0 + bh * 0.8, bw * 0.8, bh * 0.14, INK, runes=bool(rng.random() < 0.5))
                if rng.random() < 0.3:
                    ink.line([(x0 + bw * 0.1, y0 + bh * 0.1), (x0 + bw * 0.9, y0 + bh * 0.9)], RED, 1.4)
                    ink.line([(x0 + bw * 0.9, y0 + bh * 0.1), (x0 + bw * 0.1, y0 + bh * 0.9)], RED, 1.4)

    return _chart(size, 'ws_chart_sigils', chart)


def ws_chart_town(size: int) -> Picture:
    """A plan of the town: blocks of houses along crooked streets, a river and a wall, one block ringed in red and numbered lines running from it to others."""
    def chart(ink: Ink, w: int, h: int) -> None:
        rng = ink.rng
        river = [(w * 0.06, h * (0.74 + 0.05 * math.sin(k * 0.7))) for k in range(1)]
        river = [(w * (0.06 + 0.88 * k / 14), h * (0.76 + 0.06 * math.sin(k * 0.7 + 1.0))) for k in range(15)]
        ink.line(river, BLUE, 1.6)
        ink.line([(x, y + h * 0.02) for x, y in river], BLUE, 1.0)
        wall = arc_points(w * 0.5, h * 0.45, w * 0.42, h * 0.34, math.pi * 1.02, math.pi * 2.0, 40)
        ink.line(wall, INK, 1.6)
        for x, y in wall[::5]:
            ink.circle(x, y, h * 0.014, INK, 1.0)
        blocks = []
        for gx in range(7):
            for gy in range(5):
                if rng.random() < 0.2:
                    continue
                x0, y0 = w * (0.12 + 0.115 * gx) + rng.uniform(-6, 6), h * (0.14 + 0.1 * gy) + rng.uniform(-6, 6)
                bw, bh = w * rng.uniform(0.07, 0.095), h * rng.uniform(0.06, 0.08)
                ink.polygon([(x0, y0), (x0 + bw, y0), (x0 + bw, y0 + bh), (x0, y0 + bh)], INK, 0.8)
                hatch(ink, (x0, y0, x0 + bw, y0 + bh), ink.unit * 5, 0.8, (120, 96, 70), 0.4)
                blocks.append((x0 + bw / 2, y0 + bh / 2))
        home = blocks[int(rng.integers(len(blocks) // 3, 2 * len(blocks) // 3))]
        ink.circle(home[0], home[1], h * 0.05, RED, 1.5)
        for _ in range(4):
            other = blocks[int(rng.integers(0, len(blocks)))]
            ink.line([home, other], RED, 0.8, 0.4)
            ink.circle(other[0], other[1], h * 0.014, RED, 0.8)
            word(ink, other[0] + h * 0.02, other[1] - h * 0.03, w * 0.05, h * 0.02, RED)
        ink.draw.polygon([(w * 0.9, h * 0.1), (w * 0.89, h * 0.17), (w * 0.91, h * 0.17)], fill=INK)
        _caption(ink, w * 0.08, h * 0.9, w * 0.3, h * 0.022, 2)

    return _chart(size, 'ws_chart_town', chart, (0.82, 0.74, 0.56))


#: The painter of each chart.
CHARTS: dict[str, Callable[[int], Picture]] = {
    'ws_chart_stars': ws_chart_stars, 'ws_chart_anatomy': ws_chart_anatomy, 'ws_chart_alchemy': ws_chart_alchemy, 'ws_chart_map': ws_chart_map, 'ws_chart_orrery': ws_chart_orrery,
    'ws_chart_hand': ws_chart_hand, 'ws_chart_tree': ws_chart_tree, 'ws_chart_machine': ws_chart_machine, 'ws_chart_moon': ws_chart_moon, 'ws_chart_sigils': ws_chart_sigils,
    'ws_chart_town': ws_chart_town,
}


def chart_painters() -> dict[str, Callable[[int], Picture]]:
    """The painters of the charts by name."""
    return dict(CHARTS)
