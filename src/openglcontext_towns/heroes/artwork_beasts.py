"""The six beasts of the siege as drawings: a list of parts (body, wing, head and so on) in painter order.

A beast is drawn on a design sheet 100 units wide and 150 high, y down, and :func:`render_beast` rasterises it into
the box of a picture. The same drawing becomes bas-relief heights, the pieces of a stained-glass window or a woven
figure: each part names its ``kind`` and how the relief rises, and each ribbon-shaped part can carry scales, fur or
feathers placed along the ribbon.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import curve, ribbon_polygon

__all__ = ['Part', 'Beast', 'BEASTS', 'BeastLayers', 'render_beast', 'ribbon', 'outline', 'claws', 'SHEET_WIDTH', 'SHEET_HEIGHT']

Array = np.ndarray
Point = tuple[float, float]

SHEET_WIDTH = 100.0
SHEET_HEIGHT = 150.0


@dataclass(frozen=True)
class Part:
    """One shape of a beast: a closed outline or a ribbon along a path."""

    #: What the part is: body, belly, wing, bone, head, horn, claw, eye, fire, tooth, fin, spine, tongue, water, tail, mane.
    kind: str
    #: Control points of a smooth closed outline, or of the centre line of a ribbon.
    points: tuple[Point, ...]
    #: Width at each point for a ribbon; empty for an outline.
    widths: tuple[float, ...] = ()
    #: Whether an outline is a smooth curve through its points; false draws straight edges.
    smooth: bool = True
    #: Marks placed along a ribbon: ``scales``, ``fur`` or ``feathers``.
    decor: str = ''
    #: Relief height of the part, 0 to 1.
    level: float = 0.8


@dataclass(frozen=True)
class Beast:
    """A named beast: its parts from back to front, and the palette its window uses."""

    name: str
    parts: tuple[Part, ...]


def ribbon(kind: str, points: Sequence[Point], widths: Sequence[float], decor: str = '', level: float = 0.8) -> Part:
    """A ribbon part along ``points`` that is ``widths`` wide at each."""
    return Part(kind, tuple(points), tuple(widths), True, decor, level)


def outline(kind: str, points: Sequence[Point], smooth: bool = True, level: float = 0.8) -> Part:
    """A closed part through ``points``, a smooth curve unless ``smooth`` is false."""
    return Part(kind, tuple(points), (), smooth, '', level)


def _mirror(points: Sequence[Point]) -> list[Point]:
    return [(SHEET_WIDTH - x, y) for x, y in points]


def _wing(shoulder: Point, wrist: Point, tips: Sequence[Point], root: Point, pull: float = 0.3) -> list[Part]:
    """A bat wing: membrane scalloped between finger tips, finger bones and the arm."""
    outline: list[Point] = [shoulder, wrist, tips[0]]
    for a, b in zip(tips, tips[1:], strict=False):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        control = (mid[0] + (shoulder[0] - mid[0]) * pull * 2, mid[1] + (shoulder[1] - mid[1]) * pull * 2)
        for t in np.linspace(0.0, 1.0, 9)[1:-1]:
            outline.append(((1 - t) ** 2 * a[0] + 2 * (1 - t) * t * control[0] + t * t * b[0],
                            (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * control[1] + t * t * b[1]))
        outline.append(b)
    last = tips[-1]
    mid = ((last[0] + root[0]) / 2, (last[1] + root[1]) / 2)
    control = (mid[0] + (shoulder[0] - mid[0]) * pull * 2, mid[1] + (shoulder[1] - mid[1]) * pull * 2)
    for t in np.linspace(0.0, 1.0, 9)[1:-1]:
        outline.append(((1 - t) ** 2 * last[0] + 2 * (1 - t) * t * control[0] + t * t * root[0],
                        (1 - t) ** 2 * last[1] + 2 * (1 - t) * t * control[1] + t * t * root[1]))
    outline.append(root)
    parts = [Part('wing', tuple((float(x), float(y)) for x, y in outline), (), False, '', 0.45)]
    elbow = ((shoulder[0] + wrist[0]) / 2 + (wrist[1] - shoulder[1]) * -0.12, (shoulder[1] + wrist[1]) / 2 - 3)
    parts.append(ribbon('bone', [shoulder, elbow, wrist], [4.4, 3.6, 2.6], '', 0.7))
    for tip in tips:
        mid = ((wrist[0] + tip[0]) / 2, (wrist[1] + tip[1]) / 2)
        parts.append(ribbon('bone', [wrist, mid, tip], [2.4, 1.8, 0.7], '', 0.65))
    return parts


def _feather(root: Point, angle: float, length: float, width: float, kind: str = 'feather', level: float = 0.7) -> Part:
    """A leaf-shaped feather from ``root`` along ``angle`` (radians, y down)."""
    dx, dy = np.cos(angle), np.sin(angle)
    nx, ny = -dy, dx
    pts = [(root[0], root[1]),
           (root[0] + dx * length * 0.35 + nx * width * 0.5, root[1] + dy * length * 0.35 + ny * width * 0.5),
           (root[0] + dx * length * 0.8 + nx * width * 0.4, root[1] + dy * length * 0.8 + ny * width * 0.4),
           (root[0] + dx * length, root[1] + dy * length),
           (root[0] + dx * length * 0.8 - nx * width * 0.4, root[1] + dy * length * 0.8 - ny * width * 0.4),
           (root[0] + dx * length * 0.35 - nx * width * 0.5, root[1] + dy * length * 0.35 - ny * width * 0.5)]
    return Part(kind, tuple((float(x), float(y)) for x, y in pts), (), True, '', level)


def _fan(root: Point, start: float, stop: float, count: int, length: float, width: float, kind: str = 'feather',
         level: float = 0.6, taper: float = 0.0) -> list[Part]:
    parts = []
    for i in range(count):
        t = i / max(1, count - 1)
        angle = np.radians(start + (stop - start) * t)
        parts.append(_feather(root, float(angle), length * (1.0 - taper * abs(t - 0.5)), width, kind, level))
    return parts


def claws(base: Point, direction: float, count: int = 3, length: float = 5.0, spread: float = 28.0, width: float = 1.8) -> list[Part]:
    """Curved claws fanned about ``direction`` (degrees, y down)."""
    parts = []
    for i in range(count):
        a = np.radians(direction + (i - (count - 1) / 2) * spread / max(1, count - 1) * 2 / 2)
        tip = (base[0] + np.cos(a) * length, base[1] + np.sin(a) * length)
        mid = (base[0] + np.cos(a - 0.25) * length * 0.55, base[1] + np.sin(a - 0.25) * length * 0.55)
        parts.append(ribbon('claw', [base, mid, tip], [width * 1.4, width, 0.4], '', 0.9))
    return parts


def _teeth(start: Point, end: Point, count: int, depth: float, up: bool = True) -> list[Part]:
    """A row of triangular teeth along a jaw line, pointing across it."""
    parts = []
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = (dx * dx + dy * dy) ** 0.5
    nx, ny = (dy / length, -dx / length) if up else (-dy / length, dx / length)
    for i in range(count):
        t = (i + 0.5) / count
        c = (start[0] + dx * t, start[1] + dy * t)
        half = length / count * 0.4
        ux, uy = dx / length * half, dy / length * half
        parts.append(Part('tooth', ((c[0] - ux, c[1] - uy), (c[0] + nx * depth, c[1] + ny * depth), (c[0] + ux, c[1] + uy)),
                          (), False, '', 0.95))
    return parts


def _spines(points: Sequence[Point], widths: Sequence[float], count: int, height: float, side: float = 1.0,
            kind: str = 'spine') -> list[Part]:
    """Triangular spines along one side of a ribbon."""
    line = curve(points, per=12)
    wid = np.interp(np.linspace(0, len(points) - 1, len(line)), np.arange(len(points)), widths)
    tangent = np.gradient(line, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    parts = []
    for i in range(count):
        k = int((i + 0.5) / count * (len(line) - 1))
        n = np.array([-tangent[k, 1], tangent[k, 0]]) * side
        base = line[k] + n * wid[k] * 0.4
        h = height * (0.7 + 0.3 * np.sin(i * 1.7) ** 2) * (1.0 - 0.4 * i / count)
        left = line[max(0, k - 2)] + n * wid[max(0, k - 2)] * 0.4
        right = line[min(len(line) - 1, k + 2)] + n * wid[min(len(line) - 1, k + 2)] * 0.4
        tip = base + n * h + tangent[k] * h * 0.5
        parts.append(Part(kind, tuple((float(p[0]), float(p[1])) for p in (left, tip, right)), (), False, '', 0.85))
    return parts


def _waves(y: float, rows: int, amplitude: float, wavelength: float, kind: str = 'water') -> list[Part]:
    """Rows of scalloped waves across the sheet from ``y`` down, each row in front of the one above."""
    parts = []
    for row in range(rows):
        yy = y + row * amplitude * 1.35
        offset = (row % 2) * wavelength / 2
        pts: list[Point] = []
        x = -wavelength + offset
        while x < SHEET_WIDTH + wavelength:
            pts.append((x, yy))
            pts.append((x + wavelength / 2, yy - amplitude))
            x += wavelength
        outline = [*pts, (SHEET_WIDTH + wavelength, SHEET_HEIGHT + 5), (-wavelength, SHEET_HEIGHT + 5)]
        parts.append(Part(kind, tuple(outline), (), False, '', 0.35 + 0.05 * row))
    return parts


# ---------------------------------------------------------------- the beasts


def _dragon() -> Beast:
    neck = [(40, 34), (46, 46), (53, 60), (57, 78), (54, 96), (48, 108)]
    neck_w = [8, 11, 17, 25, 27, 22]
    tail = [(48, 108), (42, 122), (46, 136), (60, 142), (74, 134), (80, 120)]
    tail_w = [20, 15, 11, 8, 6, 3]
    far = _wing((50, 52), (58, 8), [(78, 6), (86, 28), (78, 48)], (56, 66))
    near = _wing((56, 58), (84, 14), [(99, 30), (99, 56), (90, 76)], (62, 88))
    leg = [(60, 96), (68, 112), (62, 126), (60, 138)]
    leg_w = [18, 11, 7, 6]
    parts: list[Part] = [
        *far,
        ribbon('tail', tail, tail_w, 'scales', 0.75),
        *_spines(tail, tail_w, 9, 5.0, -1.0),
        outline('tail', [(80, 116), (74, 108), (88, 112), (86, 122), (80, 130)], False, 0.8),
        ribbon('leg', leg, leg_w, 'scales', 0.7),
        ribbon('leg', [(60, 138), (50, 144)], [6, 6], '', 0.7),
        *claws((50, 144), 165, 3, 6.0, 40),
        ribbon('body', neck, neck_w, 'scales', 0.8),
        outline('body', [(46, 96), (56, 88), (68, 96), (70, 110), (58, 118), (46, 112)], True, 0.82),
        ribbon('belly', [(44, 46), (48, 60), (50, 78), (46, 96)], [3, 5, 6, 5], '', 0.85),
        *_spines(neck, neck_w, 10, 5.5, 1.0),
        *near,
        ribbon('leg', [(46, 64), (32, 72), (22, 62)], [10, 7, 6], 'scales', 0.85),
        *claws((22, 62), 200, 3, 6.0, 40),
        ribbon('leg', [(52, 104), (44, 118), (38, 132), (36, 142)], [14, 9, 6, 5], 'scales', 0.85),
        ribbon('leg', [(36, 142), (26, 146)], [5, 5], '', 0.85),
        *claws((26, 146), 170, 3, 6.0, 40),
        # head, facing left, jaw open on a gout of flame
        outline('fire', [(30, 30), (18, 22), (6, 24), (12, 30), (0, 33), (13, 37), (8, 44), (22, 39), (30, 36)], True, 0.5),
        outline('head', [(28, 24), (34, 18), (42, 16), (50, 20), (50, 30), (44, 33), (34, 33), (27, 29)], True, 0.9),
        outline('head', [(28, 33), (36, 38), (46, 38), (50, 34), (44, 42), (33, 41), (27, 37)], True, 0.85),
        *_teeth((28, 32), (46, 33), 5, 3.2, False),
        ribbon('horn', [(46, 18), (54, 8), (64, 8)], [4.5, 3, 1], '', 0.95),
        ribbon('horn', [(42, 17), (46, 8), (54, 2)], [3.5, 2.5, 0.8], '', 0.95),
        outline('eye', [(36, 22), (40, 20), (42, 23), (38, 25)], True, 1.0),
    ]
    return Beast('dragon', tuple(parts))


def _wyvern() -> Beast:
    body = [(60, 28), (52, 42), (50, 60), (50, 80), (46, 98)]
    body_w = [8, 11, 18, 24, 24]
    tail = [(46, 100), (56, 114), (72, 124), (88, 116), (84, 98), (90, 84)]
    tail_w = [20, 13, 10, 7, 5, 3]
    wing = _wing((50, 58), (14, 14), [(2, 32), (4, 56), (18, 76)], (44, 92))
    parts: list[Part] = [
        ribbon('leg', [(46, 98), (38, 114), (44, 128), (46, 138)], [16, 10, 7, 6], 'scales', 0.6),
        ribbon('leg', [(46, 138), (58, 144)], [6, 6], '', 0.6),
        *claws((58, 144), 10, 3, 6.0, 40),
        ribbon('tail', tail, tail_w, 'scales', 0.75),
        *_spines(tail, tail_w, 8, 4.0, 1.0),
        outline('tail', [(90, 84), (84, 78), (96, 70), (94, 84), (98, 92)], False, 0.9),
        *wing,
        ribbon('body', body, body_w, 'scales', 0.8),
        outline('body', [(42, 92), (52, 86), (64, 94), (66, 108), (54, 116), (42, 108)], True, 0.82),
        ribbon('belly', [(56, 42), (54, 60), (54, 80), (50, 96)], [3, 5, 6, 5], '', 0.85),
        *_spines(body, body_w, 8, 4.5, -1.0),
        ribbon('leg', [(56, 100), (64, 116), (60, 130), (62, 140)], [18, 11, 7, 6], 'scales', 0.85),
        ribbon('leg', [(62, 140), (74, 146)], [6, 6], '', 0.85),
        *claws((74, 146), 10, 3, 6.0, 40),
        # the head faces right, jaws wide, forked tongue
        outline('head', [(56, 26), (64, 18), (74, 18), (84, 24), (84, 30), (72, 32), (60, 33)], True, 0.9),
        outline('head', [(60, 33), (72, 34), (82, 33), (76, 40), (64, 41)], True, 0.85),
        *_teeth((62, 32), (82, 31), 5, 3.0, False),
        ribbon('tongue', [(82, 35), (92, 36), (98, 32)], [2.4, 1.6, 0.8], '', 0.9),
        ribbon('horn', [(60, 19), (56, 8), (62, 0)], [4, 3, 0.8], '', 0.95),
        ribbon('horn', [(66, 17), (68, 6), (76, 2)], [3.4, 2.4, 0.8], '', 0.95),
        outline('eye', [(68, 21), (72, 20), (73, 24), (69, 24)], True, 1.0),
        *claws((14, 12), 245, 1, 7.0, 0, 1.8),
    ]
    return Beast('wyvern', tuple(parts))


def _serpent() -> Beast:
    neck = [(70, 24), (60, 32), (40, 38), (24, 52), (24, 72), (36, 90), (40, 108)]
    neck_w = [9, 11, 13, 14, 14, 14, 13]
    hump = [(44, 118), (52, 98), (64, 94), (76, 104), (78, 120)]
    hump_w = [13, 14, 14, 13, 12]
    tail = [(84, 124), (90, 108), (96, 96), (98, 84)]
    tail_w = [11, 8, 5, 2]
    rows = _waves(100, 4, 5.0, 22.0)
    parts: list[Part] = [
        *_spines(neck, neck_w, 12, 5.5, 1.0, 'fin'),
        ribbon('body', neck, neck_w, 'scales', 0.8),
        ribbon('belly', [(62, 31), (46, 40), (30, 54), (30, 72), (40, 88)], [3, 4, 5, 5, 5], '', 0.85),
        rows[0],
        *_spines(hump, hump_w, 6, 5.0, 1.0, 'fin'),
        ribbon('body', hump, hump_w, 'scales', 0.8),
        rows[1],
        *_spines(tail, tail_w, 4, 4.0, 1.0, 'fin'),
        ribbon('body', tail, tail_w, 'scales', 0.8),
        rows[2],
        rows[3],
        # the head, a crest like a fan of spines behind it
        *_fan((66, 22), 190, 290, 6, 14, 4.5, 'fin', 0.8),
        outline('head', [(64, 17), (74, 13), (86, 15), (94, 20), (90, 26), (78, 27), (66, 28)], True, 0.9),
        outline('head', [(70, 28), (82, 29), (92, 27), (86, 34), (74, 34)], True, 0.85),
        *_teeth((72, 27), (90, 26), 4, 2.6, False),
        ribbon('tongue', [(92, 29), (98, 32), (100, 28)], [1.6, 1.2, 0.6], '', 0.9),
        outline('eye', [(76, 17), (80, 16), (81, 19), (77, 20)], True, 1.0),
    ]
    return Beast('serpent', tuple(parts))


def _wolf() -> Beast:
    body = [(46, 58), (50, 72), (58, 90), (64, 108)]
    body_w = [22, 28, 16, 22]
    parts: list[Part] = [
        ribbon('tail', [(64, 112), (78, 116), (88, 104), (90, 82)], [10, 18, 20, 10], 'fur', 0.7),
        ribbon('leg', [(56, 100), (68, 114), (58, 128), (56, 142)], [18, 11, 7, 7], 'fur', 0.65),
        ribbon('leg', [(56, 142), (46, 146)], [7, 7], '', 0.65),
        *claws((46, 146), 175, 3, 5.0, 36),
        ribbon('body', body, body_w, 'fur', 0.8),
        outline('body', [(52, 94), (62, 88), (74, 98), (72, 112), (60, 118), (52, 108)], True, 0.82),
        ribbon('leg', [(54, 108), (50, 120), (44, 130), (44, 142)], [16, 10, 7, 7], 'fur', 0.85),
        ribbon('leg', [(44, 142), (34, 146)], [7, 7], '', 0.85),
        *claws((34, 146), 175, 3, 5.0, 36),
        ribbon('leg', [(48, 62), (34, 72), (24, 64)], [11, 8, 7], 'fur', 0.9),
        *claws((24, 64), 215, 3, 5.5, 40),
        ribbon('leg', [(52, 66), (44, 82), (34, 86)], [10, 8, 6], 'fur', 0.75),
        *claws((34, 86), 190, 3, 5.0, 36),
        outline('mane', [(34, 42), (42, 36), (52, 38), (58, 50), (54, 62), (46, 68), (44, 58), (38, 64), (38, 52), (32, 54)], False, 0.9),
        outline('ear', [(38, 24), (36, 4), (48, 20)], False, 1.0),
        outline('ear', [(46, 24), (52, 6), (58, 26)], False, 0.95),
        outline('mouth', [(18, 40), (32, 40), (42, 45), (38, 54), (24, 49)], True, 0.3),
        outline('head', [(20, 36), (24, 31), (32, 28), (37, 22), (45, 19), (54, 23), (57, 32), (54, 41), (46, 44), (38, 41), (30, 40), (22, 41)], True, 1.0),
        outline('head', [(20, 41), (30, 43), (40, 46), (46, 48), (42, 57), (32, 57), (24, 50)], True, 0.95),
        outline('nose', [(17, 33), (23, 32), (24, 38), (18, 39)], True, 1.0),
        *_teeth((22, 41), (36, 41), 3, 4.6, False),
        *_teeth((24, 46), (38, 49), 3, 3.8, True),
        outline('eye', [(36, 28), (42, 26), (44, 29), (38, 31)], True, 1.0),
    ]
    return Beast('wolf', tuple(parts))


def _basilisk() -> Beast:
    body = [(52, 52), (52, 66), (52, 84), (50, 98)]
    body_w = [14, 24, 28, 22]
    tail = [(52, 94), (66, 104), (76, 116), (64, 130), (42, 134), (30, 142)]
    tail_w = [14, 11, 9, 7, 5, 2]
    parts: list[Part] = [
        ribbon('tail', tail, tail_w, 'scales', 0.75),
        *_spines(tail, tail_w, 8, 4.0, -1.0),
        ribbon('leg', [(48, 98), (44, 114), (46, 128)], [9, 6, 5], 'scales', 0.7),
        *claws((46, 128), 100, 3, 8.0, 60),
        ribbon('leg', [(56, 98), (58, 114), (60, 128)], [9, 6, 5], 'scales', 0.8),
        *claws((60, 128), 80, 3, 8.0, 60),
        # feathered wings held half open
        *_fan((48, 66), 150, 210, 5, 34, 9, 'feather', 0.55),
        *_fan((56, 66), -30, 30, 5, 34, 9, 'feather', 0.65),
        ribbon('body', body, body_w, 'feathers', 0.8),
        ribbon('body', [(52, 40), (46, 30), (44, 20)], [12, 9, 7], 'feathers', 0.85),
        # cock's head, comb and wattle, beak agape
        outline('head', [(34, 14), (40, 8), (50, 8), (54, 16), (50, 24), (40, 24)], True, 0.95),
        outline('comb', [(38, 10), (36, 2), (42, 6), (44, -2), (48, 6), (52, 0), (52, 10)], False, 1.0),
        outline('beak', [(34, 14), (22, 18), (34, 21)], False, 1.0),
        outline('beak', [(35, 21), (24, 26), (36, 25)], False, 0.95),
        ribbon('tongue', [(26, 21), (20, 22), (16, 20)], [1.2, 0.9, 0.5], '', 0.95),
        outline('wattle', [(38, 25), (36, 33), (42, 30)], True, 0.95),
        outline('eye', [(42, 14), (46, 13), (47, 17), (43, 17)], True, 1.0),
    ]
    return Beast('basilisk', tuple(parts))


def _griffin() -> Beast:
    body = [(46, 54), (50, 74), (54, 94), (54, 112)]
    body_w = [16, 24, 26, 22]
    parts: list[Part] = [
        *_fan((54, 66), -20, -110, 8, 52, 11, 'feather', 0.5, taper=0.4),
        *_fan((52, 66), -90, -170, 6, 44, 10, 'feather', 0.6, taper=0.3),
        ribbon('tail', [(56, 112), (72, 120), (82, 106), (76, 90)], [9, 8, 6, 5], 'fur', 0.7),
        outline('tuft', [(76, 94), (72, 80), (80, 84), (86, 76), (84, 92)], False, 0.8),
        ribbon('leg', [(56, 104), (68, 118), (58, 130), (58, 142)], [18, 12, 8, 7], 'fur', 0.7),
        ribbon('leg', [(58, 142), (68, 146)], [7, 7], '', 0.7),
        *claws((68, 146), 5, 3, 5.0, 36),
        ribbon('body', body, body_w, 'fur', 0.8),
        outline('body', [(48, 96), (58, 90), (70, 100), (68, 114), (56, 120), (48, 110)], True, 0.82),
        ribbon('leg', [(52, 108), (44, 120), (40, 132), (42, 142)], [18, 11, 8, 7], 'fur', 0.9),
        ribbon('leg', [(42, 142), (32, 146)], [7, 7], '', 0.9),
        *claws((32, 146), 175, 3, 5.0, 36),
        ribbon('foreleg', [(42, 64), (30, 72), (20, 66)], [9, 6, 5], 'feathers', 0.9),
        *claws((20, 66), 210, 3, 6.5, 40),
        ribbon('foreleg', [(44, 70), (36, 86), (28, 92)], [8, 6, 5], 'feathers', 0.75),
        *claws((28, 92), 190, 3, 6.0, 40),
        ribbon('body', [(44, 50), (40, 40), (36, 30)], [14, 12, 10], 'feathers', 0.9),
        outline('mane', [(30, 36), (36, 44), (44, 56), (52, 46), (46, 34), (38, 30)], False, 0.95),
        outline('ear', [(42, 18), (44, 4), (50, 14)], False, 1.0),
        outline('ear', [(36, 17), (36, 2), (42, 15)], False, 1.0),
        outline('head', [(24, 26), (30, 18), (40, 16), (48, 20), (50, 30), (42, 36), (30, 34)], True, 1.0),
        outline('beak', [(24, 24), (10, 28), (14, 34), (26, 32)], True, 1.0),
        outline('beak', [(26, 33), (14, 38), (22, 41), (30, 36)], True, 0.95),
        outline('eye', [(34, 24), (38, 23), (39, 26), (35, 27)], True, 1.0),
    ]
    return Beast('griffin', tuple(parts))


BEASTS: dict[str, Beast] = {b.name: b for b in (_dragon(), _wyvern(), _serpent(), _wolf(), _basilisk(), _griffin())}


# ---------------------------------------------------------------- drawing


@dataclass
class BeastLayers:
    """A beast rasterised into a picture."""

    #: Index into ``beast.parts`` of the front-most part at each pixel (at the supersampled size), -1 where none.
    label: Array
    #: Marks (scales, fur, feathers) as a 0 to 255 mask at the supersampled size, already clipped to their parts.
    marks: Array
    #: Supersampling factor of ``label`` and ``marks``.
    ss: int


def _outline(part: Part) -> Array:
    if part.widths:
        return ribbon_polygon(part.points, part.widths)
    return curve(part.points, closed=True, per=8) if part.smooth else np.asarray(part.points, dtype='f8')


def _marks(part: Part, rng: np.random.Generator) -> list[Array]:
    """Polylines of the scales, fur or feathers of a ribbon part, in sheet units."""
    line = curve(part.points, per=14)
    along = np.linspace(0, len(part.points) - 1, len(line))
    wid = np.interp(along, np.arange(len(part.points)), part.widths)
    tangent = np.gradient(line, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    step = np.linalg.norm(np.diff(line, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    out: list[Array] = []
    if part.decor in ('scales', 'feathers'):
        pitch = 2.6 if part.decor == 'scales' else 3.6
        rows = int(arc[-1] / (pitch * 0.8))
        for r in range(rows):
            k = int(np.searchsorted(arc, (r + 0.5) * pitch * 0.8))
            if k >= len(line):
                break
            half = wid[k] / 2.0
            count = max(1, int(wid[k] / pitch))
            for c in range(count + 1):
                t = -half + (c + 0.5 * (r % 2)) * pitch
                if abs(t) > half - pitch * 0.3:
                    continue
                centre = line[k] + normal[k] * t
                radius = pitch * 0.55
                angles = np.radians(np.linspace(-85, 85, 7))
                arc_pts = [centre + radius * (np.cos(a) * tangent[k] + np.sin(a) * normal[k]) for a in angles]
                out.append(np.array(arc_pts))
                if part.decor == 'feathers':
                    out.append(np.array([centre, centre + tangent[k] * radius * 1.4]))
    elif part.decor == 'fur':
        count = int(arc[-1] * float(np.mean(wid)) / 5.5)
        for _ in range(count):
            k = int(rng.integers(0, len(line)))
            centre = line[k] + normal[k] * rng.uniform(-0.45, 0.45) * wid[k]
            direction = tangent[k] + normal[k] * rng.normal(0, 0.35)
            direction /= np.linalg.norm(direction)
            length = rng.uniform(2.0, 4.2)
            bend = np.array([-direction[1], direction[0]]) * rng.normal(0, 0.5)
            out.append(np.array([centre, centre + direction * length * 0.5 + bend, centre + direction * length]))
    return out


def render_beast(beast: Beast, height: int, aspect: float, offset: Point = (0.0, 0.0), scale: float | None = None,
                 ss: int = 2, mark_width: float = 0.8, seed: int = 1, detail: bool = True) -> BeastLayers:
    """Rasterise ``beast`` for a picture ``height`` pixels tall and ``aspect`` times as wide.

    The 100 by 150 sheet is scaled to fit the picture (or by ``scale`` picture heights per 150 sheet units) and moved
    by ``offset`` sheet units from the centred position.
    """
    width = max(1, round(height * aspect))
    fit = min(width / SHEET_WIDTH, height / SHEET_HEIGHT) if scale is None else scale * height / SHEET_HEIGHT
    px = fit * ss
    ox = (width * ss - SHEET_WIDTH * px) / 2 + offset[0] * px
    oy = (height * ss - SHEET_HEIGHT * px) / 2 + offset[1] * px
    rng = np.random.default_rng(seed)
    label = np.full((height * ss, width * ss), -1, dtype='i2')
    owner = np.full((height * ss, width * ss), -1, dtype='i2')

    def to_px(points: Array) -> list[tuple[float, float]]:
        return [(float(x) * px + ox, float(y) * px + oy) for x, y in points]

    for index, part in enumerate(beast.parts):
        mask = Image.new('L', (width * ss, height * ss), 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon(to_px(_outline(part)), fill=255)
        if part.widths:
            for (x, y), w in ((part.points[0], part.widths[0]), (part.points[-1], part.widths[-1])):
                r = w * px / 2
                cx, cy = x * px + ox, y * px + oy
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        covered = np.asarray(mask) > 127
        label[covered] = index
        if detail and part.decor:
            layer = Image.new('L', (width * ss, height * ss), 0)
            pen = ImageDraw.Draw(layer)
            for stroke in _marks(part, rng):
                pen.line(to_px(stroke), fill=255, width=max(1, round(mark_width * px)))
            owner[(np.asarray(layer) > 0) & covered] = index
    # a mark stays only where its own part is still the front-most one
    marks = ((owner == label) & (owner >= 0)).astype('u1') * 255
    return BeastLayers(label, marks, ss)
