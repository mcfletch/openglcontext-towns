"""Stained glass for the cathedral of the Silver Huntress: her window, four windows of her legend, the boughs and stars of the aisles, the clerestory and the rose.

A window is drawn as a map of piece numbers, each piece a region of one colour of glass, and the lead came runs along every boundary between
pieces. The windows are tall and narrow, so the pictures are drawn at their own proportions, ``size`` pixels wide. Positions are in picture
heights: ``x`` from the picture's middle line, ``y`` down from the top, 1 being the whole height.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, seeded
from openglcontext_towns.heroes.artwork_glass import GLASS, _colours, _down, _hash_colour, _lead

__all__ = ['WINDOW_ASPECT', 'WINDOW_PAINTERS', 'GlassCanvas', 'window_goddess', 'window_legend', 'window_boughs', 'window_stars', 'window_clerestory', 'window_rose', 'LEGENDS']

Array = np.ndarray

#: The glass of the fine windows: pale leaf green, silver blue, rose and amber, light enough to filter the day and not to darken it.
PALE: dict[str, tuple[int, int, int]] = {
    'ruby': (228, 142, 156), 'cobalt': (150, 176, 232), 'emerald': (132, 206, 160), 'amber': (242, 210, 150), 'violet': (192, 170, 226), 'white': (246, 247, 240), 'sky': (196, 228, 246),
    'teal': (140, 210, 204), 'rose': (238, 186, 204), 'olive': (196, 210, 140), 'smoke': (208, 204, 210),
}
Point = tuple[float, float]

#: Width over height of each window's picture: the apse windows, the lower and upper aisle windows and the clerestory.
WINDOW_ASPECT = {'goddess': 1.44 / 13.3, 'legend': 1.44 / 13.3, 'boughs': 1.4 / 4.1, 'stars': 2.0 / 4.7, 'clerestory': 2.4 / 10.2}

#: What the four windows of the legend show, medallion by medallion from the top: the icons drawn in each.
LEGENDS: dict[str, tuple[tuple[str, ...], ...]] = {
    'moon': (('night', 'crescent', 'star'), ('night', 'crescent', 'figure'), ('night', 'star', 'star'), ('dawn', 'figure', 'star'), ('night', 'wave', 'crescent')),
    'bough': (('earth', 'seed'), ('earth', 'sapling'), ('dawn', 'figure', 'tree'), ('day', 'tree', 'flower'), ('day', 'figure', 'figure', 'tree')),
    'deer': (('day', 'deer'), ('dawn', 'deer', 'figure'), ('day', 'wave', 'deer'), ('night', 'deer', 'star'), ('dawn', 'figure', 'deer')),
    'bow': (('day', 'bow', 'arrow'), ('night', 'arrow', 'star'), ('night', 'star', 'flower'), ('dawn', 'figure', 'bow', 'crescent'), ('day', 'bow', 'tree')),
}


class GlassCanvas:
    """A picture of ``width`` pixels at ``aspect`` (width over height) drawn as numbered pieces at ``ss`` times that size."""

    def __init__(self, width: int, aspect: float, ss: int = 2, *, fine: bool = False) -> None:
        self.width, self.aspect, self.ss, self.fine = width, aspect, ss, fine
        self.height = max(2, round(width / aspect))
        self.scale = self.height * ss
        self.ids = Image.new('I', (self.width * ss, self.height * ss), 0)
        self.marks = Image.new('L', (self.width * ss, self.height * ss), 0)
        self.keys: dict[int, str] = {}
        self._next = 1
        self._draw = ImageDraw.Draw(self.ids)
        self._pen = ImageDraw.Draw(self.marks)

    def px(self, points: Sequence[Point]) -> list[Point]:
        """Picture units to pixels: ``x`` from the middle line, ``y`` down."""
        cx = self.width * self.ss / 2.0
        return [(cx + x * self.scale, y * self.scale) for x, y in points]

    def _piece(self, key: str) -> int:
        number, self._next = self._next, self._next + 1
        self.keys[number] = key
        return number

    def poly(self, points: Sequence[Point], key: str) -> None:
        """A piece of glass of colour ``key`` over the polygon through ``points``."""
        self._draw.polygon(self.px(points), fill=self._piece(key))

    def ellipse(self, centre: Point, rx: float, ry: float, key: str) -> None:
        """A piece in the shape of an ellipse."""
        (x, y), = self.px([centre])
        self._draw.ellipse([x - rx * self.scale, y - ry * self.scale, x + rx * self.scale, y + ry * self.scale], fill=self._piece(key))

    def ribbon(self, points: Sequence[Point], widths: Sequence[float] | float, key: str, per: int = 8) -> None:
        """A piece along a smooth path of ``points``, as wide as ``widths`` says at each point."""
        path = _smooth(points, per)
        w = np.interp(np.linspace(0, len(points) - 1, len(path)), np.arange(len(points)), np.broadcast_to(np.asarray(widths, dtype='f8'), len(points)))
        left, right = [], []
        for k, (x, y) in enumerate(path):
            ax, ay = path[min(k + 1, len(path) - 1)]
            bx, by = path[max(k - 1, 0)]
            dx, dy = ax - bx, ay - by
            n = math.hypot(dx, dy) or 1.0
            left.append((x - dy / n * w[k] / 2.0, y + dx / n * w[k] / 2.0))
            right.append((x + dy / n * w[k] / 2.0, y - dx / n * w[k] / 2.0))
        self.poly([*left, *reversed(right)], key)

    def mark(self, points: Sequence[Point], width: float = 0.0012) -> None:
        """A line of grisaille paint over the glass: a feature of a face, a fold of cloth."""
        self._pen.line(self.px(points), fill=255, width=max(1, round(width * self.scale)), joint='curve')

    def finish(self, rng: np.random.Generator, *, solid: Array | None = None) -> Picture:
        """The textures of the window: glass in its colours, lead along every boundary, grisaille where marked, light coming through."""
        ids = np.asarray(self.ids, dtype='i4')
        ss = self.ss
        palette = PALE if self.fine else GLASS
        base = _colours(ids[::ss, ::ss], lambda i: _hash_colour(palette[self.keys.get(i, 'cobalt')], i, 0.06 if self.fine else 0.1))
        paint = _down(np.asarray(self.marks, dtype='f4') / 255.0, ss) * 0.9
        lead = _down(_lead(ids, max(0.25, (0.3 if self.fine else 0.5) * self.height / 2364.0) * ss / 2.0), ss)
        if solid is not None:
            lead = np.maximum(lead, solid)
        h, w = lead.shape
        glass = np.clip(base * (0.86 + 0.16 * fbm((h, w), rng, 2, 40, 1.0)[..., None]), 0, 1)
        bubbles = Image.new('L', (w, h), 0)
        pen = ImageDraw.Draw(bubbles)
        for _ in range(int(0.06 * h)):
            cx, cy, r = rng.random() * w, rng.random() * h, rng.uniform(1.0, 2.6)
            pen.ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(rng.integers(120, 255)))
        glass = np.clip(glass + 0.22 * (np.asarray(bubbles, dtype='f4') / 255.0)[..., None] * (1.0 - glass * 0.5), 0, 1)
        glass = glass * (1.0 - 0.7 * paint[..., None])
        came = np.array([0.075, 0.075, 0.085], dtype='f4') + 0.05 * fbm((h, w), rng, 8, 120, 0.6)[..., None]
        colour = glass * (1.0 - lead[..., None]) + came * lead[..., None]
        # pale glass glows less and keeps its colour: a pale pane lit as strongly as a deep one reads as white
        glow = 0.34 * glass ** 1.8 if self.fine else 0.6 * glass
        emissive = glow * (1.0 - lead[..., None])
        height = blur(lead, 1.4, False) + 0.06 * (0.12 * fbm((h, w), rng, 3, 30, 1.2)) * (1.0 - lead)
        return Picture(np.clip(colour, 0, 1), height, strength=1.2, ao=1.0 - 0.25 * lead, roughness=0.1 * (1.0 - lead) + 0.6 * lead,
                       metallic=0.8 * lead, emissive=np.clip(emissive, 0, 1), wrap=False)


def _smooth(points: Sequence[Point], per: int) -> list[Point]:
    """A Catmull-Rom curve through ``points``."""
    if len(points) < 3:
        return list(points)
    pts = [points[0], *points, points[-1]]
    out: list[Point] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for k in range(per):
            t = k / per
            out.append(tuple(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3) for a, b, c, d in zip(p0, p1, p2, p3, strict=True)))  # type: ignore[arg-type]
    out.append(points[-1])
    return out


# ------------------------------------------------------------------------------------------------- shared parts


def lattice(canvas: GlassCanvas, colours: Sequence[str], step: float = 0.018, *, y0: float = 0.0, y1: float = 1.0) -> None:
    """A background of diamond quarries, a third of them in the second colour."""
    count_y = int((y1 - y0) / step) + 2
    count_x = int(canvas.aspect / step) + 3
    for j in range(-1, count_y):
        for i in range(-count_x // 2 - 1, count_x // 2 + 2):
            x = (i + (j % 2) * 0.5) * step
            y = y0 + j * step * 1.0
            key = colours[(i + j * 2) % len(colours)]
            tall = 1.0 if canvas.fine else 0.5
            canvas.poly([(x, y - step * tall), (x + step * 0.5, y), (x, y + step * tall), (x - step * 0.5, y)], key)


def border(canvas: GlassCanvas, colours: Sequence[str], margin: float = 0.012, block: float = 0.03) -> None:
    """A border of alternating blocks round the window with a white line inside it."""
    half = canvas.aspect / 2.0
    for side in (-1.0, 1.0):
        n = int(1.0 / block)
        for k in range(n):
            canvas.poly([(side * half, k * block), (side * (half - margin), k * block), (side * (half - margin), (k + 1) * block), (side * half, (k + 1) * block)], colours[k % len(colours)])
        canvas.poly([(side * (half - margin), 0.0), (side * (half - margin - 0.003), 0.0), (side * (half - margin - 0.003), 1.0), (side * (half - margin), 1.0)], 'white')
    n = int(canvas.aspect / block / 2) + 1
    for k in range(-n, n):
        for y0, y1, y2 in ((0.0, margin, margin + 0.003), (1.0, 1.0 - margin, 1.0 - margin - 0.003)):
            canvas.poly([(k * block, y0), ((k + 1) * block, y0), ((k + 1) * block, y1), (k * block, y1)], colours[k % len(colours)])
            canvas.poly([(k * block, y1), ((k + 1) * block, y1), ((k + 1) * block, y2), (k * block, y2)], 'white')


def crescent(canvas: GlassCanvas, centre: Point, radius: float, key: str = 'white', tilt: float = 0.0) -> None:
    """A crescent moon: a disc less a smaller disc cut from its side."""
    cx, cy = centre
    outer = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in np.linspace(tilt + 0.9, tilt + 2 * math.pi - 0.9, 18)]
    inner = [(cx + 0.42 * radius + 0.78 * radius * math.cos(a), cy + 0.78 * radius * math.sin(a)) for a in np.linspace(tilt + 2 * math.pi - 1.25, tilt + 1.25, 18)]
    canvas.poly([*outer, *inner[::-1][::-1]], key)


def star(canvas: GlassCanvas, centre: Point, radius: float, key: str = 'amber', points: int = 8) -> None:
    """A star of ``points`` rays, a lozenge at each ray's tip."""
    cx, cy = centre
    pts = []
    for k in range(points * 2):
        r = radius if k % 2 == 0 else radius * 0.38
        a = math.pi * k / points - math.pi / 2
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    canvas.poly(pts, key)


def leaf(canvas: GlassCanvas, base: Point, tip: Point, width: float, key: str = 'emerald') -> None:
    """A leaf from ``base`` to ``tip``, widest in the middle."""
    (bx, by), (tx, ty) = base, tip
    dx, dy = tx - bx, ty - by
    n = math.hypot(dx, dy) or 1.0
    px, py = -dy / n * width / 2.0, dx / n * width / 2.0
    canvas.poly([(bx, by), (bx + dx * 0.3 + px, by + dy * 0.3 + py), (bx + dx * 0.7 + px * 0.7, by + dy * 0.7 + py * 0.7), (tx, ty),
                 (bx + dx * 0.7 - px * 0.7, by + dy * 0.7 - py * 0.7), (bx + dx * 0.3 - px, by + dy * 0.3 - py)], key)


def bough(canvas: GlassCanvas, path: Sequence[Point], leaf_length: float, keys: Sequence[str] = ('emerald', 'olive')) -> None:
    """A stem along ``path`` with a leaf at each side of every point."""
    canvas.ribbon(path, 0.0032, 'olive')
    for k, (x, y) in enumerate(path[1:], 1):
        side = 1.0 if k % 2 else -1.0
        leaf(canvas, (x, y), (x + side * leaf_length, y - leaf_length * 0.55), leaf_length * 0.5, keys[k % len(keys)])
        leaf(canvas, (x, y), (x - side * leaf_length * 0.8, y - leaf_length * 0.7), leaf_length * 0.45, keys[(k + 1) % len(keys)])


def deer(canvas: GlassCanvas, cx: float, cy: float, size: float = 1.0, face: float = 1.0) -> None:
    """A white deer in profile, standing, with branching antlers; ``face`` is 1 for looking toward +x, -1 for -x."""
    s = size

    def at(x: float, y: float) -> Point:
        return (cx + face * x * s, cy + y * s)

    for x in (-0.034, -0.024, 0.026, 0.036):
        canvas.ribbon([at(x, 0.01), at(x + 0.002, 0.026), at(x, 0.044)], 0.0075, 'white')
    canvas.ellipse(at(0.0, 0.0), 0.046 * s, 0.017 * s, 'white')
    canvas.ribbon([at(0.034, -0.006), at(0.05, -0.026), at(0.058, -0.04)], 0.011, 'white')
    canvas.ellipse(at(0.062, -0.043), 0.011 * s, 0.0075 * s, 'white')
    canvas.poly([at(-0.044, -0.006), at(-0.055, -0.016), at(-0.048, 0.004)], 'white')
    for base in ((0.058, -0.05), (0.066, -0.05)):
        tips = ((0.052, -0.08), (0.064, -0.085), (0.075, -0.075))
        for tip in tips:
            canvas.ribbon([at(*base), at((base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2 - 0.004), at(*tip)], 0.0022, 'amber')
        if base[0] > 0.06:
            break
    canvas.mark([at(0.066, -0.044), at(0.067, -0.044)], 0.002)


def figure(canvas: GlassCanvas, cx: float, top: float, height: float, robe: str = 'cobalt', cloak: str = 'white', *, arms: str = 'down') -> None:
    """An elf in a long robe: a head with pointed ears and long hair, a robe flaring to the hem and a cloak over the shoulders; ``height`` is the whole figure."""
    h = height

    def p(x: float, y: float) -> Point:
        return (cx + x * h, top + y * h)

    canvas.poly([p(-0.09, 0.14), p(0.09, 0.14), p(0.16, 1.0), p(-0.16, 1.0)], robe)
    canvas.poly([p(-0.1, 0.13), p(0.1, 0.13), p(0.12, 0.5), p(0.0, 0.58), p(-0.12, 0.5)], cloak)
    canvas.poly([p(-0.17, 0.97), p(0.17, 0.97), p(0.17, 1.0), p(-0.17, 1.0)], 'amber')
    canvas.ribbon([p(0.0, 0.12), p(-0.07, 0.3), p(-0.12, 0.62), p(-0.1, 0.9)], 0.05 * h, 'amber')
    canvas.ribbon([p(0.0, 0.12), p(0.07, 0.3), p(0.12, 0.62), p(0.1, 0.9)], 0.05 * h, 'amber')
    canvas.ellipse(p(0.0, 0.07), 0.05 * h, 0.06 * h, 'rose')
    canvas.poly([p(-0.07, 0.065), p(-0.15, 0.03), p(-0.07, 0.085)], 'rose')
    canvas.poly([p(0.07, 0.065), p(0.15, 0.03), p(0.07, 0.085)], 'rose')
    if arms == 'up':
        canvas.ribbon([p(-0.08, 0.2), p(-0.2, 0.3), p(-0.24, 0.12)], 0.05 * h, robe)
        canvas.ribbon([p(0.08, 0.2), p(0.2, 0.3), p(0.24, 0.12)], 0.05 * h, robe)


def _finish(canvas: GlassCanvas, name: str) -> Picture:
    return canvas.finish(seeded(name))


# ------------------------------------------------------------------------------------------------- the windows


def window_goddess(size: int, fine: bool = False) -> Picture:
    """The great window of the apse: the Silver Huntress, tall and slender, her ears long and pointed, her hair loose to the knee, a crescent in her crown, a flowering bough in one hand and a bow in the other, a white deer at her feet among boughs, under a star and a moon."""
    aspect = WINDOW_ASPECT['goddess']
    c = GlassCanvas(size, aspect, fine=fine)
    lattice(c, ('cobalt', 'cobalt', 'violet', 'sky'), 0.02)
    border(c, ('ruby', 'amber'), 0.012, 0.035)
    star(c, (0.0, 0.035), 0.02, 'amber', 8)
    crescent(c, (0.0, 0.1), 0.018, 'white', 0.4)
    # halo and rays behind the head
    c.ellipse((0.0, 0.21), 0.03, 0.03, 'amber')
    for k in range(12):
        a = k * math.pi / 6
        c.ribbon([(0.03 * math.cos(a), 0.21 + 0.03 * math.sin(a)), (0.043 * math.cos(a), 0.21 + 0.043 * math.sin(a))], 0.004, 'white')
    # hair, the face, the ears and the crescent of the crown
    c.ribbon([(0.0, 0.18), (-0.02, 0.3), (-0.032, 0.5), (-0.036, 0.64)], 0.016, 'amber')
    c.ribbon([(0.0, 0.18), (0.02, 0.3), (0.032, 0.5), (0.036, 0.64)], 0.016, 'amber')
    c.ellipse((0.0, 0.212), 0.0145, 0.023, 'rose')
    c.poly([(-0.0135, 0.205), (-0.036, 0.185), (-0.0135, 0.22)], 'rose')
    c.poly([(0.0135, 0.205), (0.036, 0.185), (0.0135, 0.22)], 'rose')
    crescent(c, (0.0, 0.17), 0.012, 'white', -math.pi / 2 + 0.3)
    c.mark([(-0.008, 0.208), (-0.003, 0.207)])
    c.mark([(0.003, 0.207), (0.008, 0.208)])
    c.mark([(-0.003, 0.224), (0.003, 0.224)])
    # the bough in her right hand (left of the window) and the bow in her left
    c.ribbon([(-0.02, 0.3), (-0.034, 0.37), (-0.036, 0.31)], 0.01, 'cobalt')
    bough(c, [(-0.036, 0.31), (-0.034, 0.26), (-0.032, 0.2), (-0.034, 0.15)], 0.014)
    for fx, fy in ((-0.026, 0.18), (-0.04, 0.22), (-0.03, 0.24)):
        c.ellipse((fx, fy), 0.0045, 0.0045, 'rose')
    c.ribbon([(0.02, 0.3), (0.034, 0.36), (0.038, 0.42)], 0.01, 'cobalt')
    c.ribbon([(0.036, 0.26), (0.042, 0.36), (0.04, 0.48), (0.034, 0.56)], 0.006, 'ruby')
    c.mark([(0.036, 0.265), (0.032, 0.41), (0.034, 0.56)], 0.0012)
    # the robe, the cloak over it and the girdle
    c.poly([(-0.02, 0.245), (0.02, 0.245), (0.028, 0.5), (0.038, 0.8), (-0.038, 0.8), (-0.028, 0.5)], 'cobalt')
    c.poly([(-0.025, 0.245), (0.025, 0.245), (0.032, 0.4), (0.0, 0.46), (-0.032, 0.4)], 'white')
    c.poly([(-0.028, 0.5), (0.028, 0.5), (0.03, 0.53), (-0.03, 0.53)], 'ruby')
    c.poly([(-0.039, 0.77), (0.039, 0.77), (0.04, 0.8), (-0.04, 0.8)], 'amber')
    for k, (sx, sy) in enumerate(((-0.01, 0.58), (0.012, 0.62), (-0.016, 0.69), (0.008, 0.72), (-0.003, 0.64), (0.02, 0.75), (-0.022, 0.75))):
        star(c, (sx, sy), 0.006, 'amber' if k % 2 else 'white', 6)
    c.mark([(-0.008, 0.55), (-0.012, 0.76)], 0.0012)
    c.mark([(0.01, 0.55), (0.015, 0.76)], 0.0012)
    # the ground, boughs and the white deer
    c.poly([(-0.042, 0.9), (0.042, 0.9), (0.042, 0.945), (-0.042, 0.945)], 'teal')
    bough(c, [(-0.034, 0.94), (-0.036, 0.9), (-0.032, 0.86), (-0.036, 0.82)], 0.014)
    bough(c, [(0.034, 0.94), (0.036, 0.9), (0.032, 0.86), (0.036, 0.82)], 0.014)
    deer(c, -0.004, 0.88, 0.55)
    return _finish(c, 'window_goddess' + ('_fine' if fine else ''))


def _medallion(canvas: GlassCanvas, centre: Point, radius: float, icons: Sequence[str], k: int) -> None:
    """One scene of a legend in a round of glass: a sky, and the icons it shows."""
    cx, cy = centre
    sky = icons[0]
    canvas.ellipse(centre, radius * 1.1, radius * 1.1, 'white')
    canvas.ellipse(centre, radius, radius, {'night': 'cobalt', 'dawn': 'rose', 'day': 'sky', 'earth': 'amber'}[sky])
    if sky == 'earth':
        canvas.poly([(cx - radius * 0.9, cy + radius * 0.35), (cx + radius * 0.9, cy + radius * 0.35), (cx + radius * 0.7, cy + radius * 0.8), (cx - radius * 0.7, cy + radius * 0.8)], 'olive')
    icons = icons[1:]
    n = len(icons)
    for j, icon in enumerate(icons):
        ox = (j - (n - 1) / 2.0) * radius * 0.7
        x, y = cx + ox, cy + (radius * 0.12 if icon in ('figure', 'deer', 'tree', 'sapling') else -radius * 0.2 * ((j + k) % 2))
        r = radius * (0.55 if n > 2 else 0.7)
        if icon == 'crescent':
            crescent(canvas, (x, y), r * 0.55, 'white', 0.3 * j)
        elif icon == 'star':
            star(canvas, (x, y), r * 0.4, 'amber', 8)
        elif icon == 'figure':
            figure(canvas, x, y - r * 0.9, r * 1.8, 'white' if sky != 'dawn' else 'violet', 'cobalt')
        elif icon == 'tree':
            canvas.ribbon([(x, y + r * 0.8), (x, y), (x - r * 0.05, y - r * 0.3)], r * 0.12, 'amber')
            canvas.ellipse((x, y - r * 0.5), r * 0.5, r * 0.45, 'emerald')
            canvas.ellipse((x - r * 0.3, y - r * 0.25), r * 0.3, r * 0.25, 'olive')
            canvas.ellipse((x + r * 0.28, y - r * 0.3), r * 0.28, r * 0.24, 'olive')
        elif icon == 'sapling':
            canvas.ribbon([(x, y + r * 0.7), (x, y)], r * 0.06, 'olive')
            leaf(canvas, (x, y + r * 0.2), (x + r * 0.35, y - r * 0.2), r * 0.2)
            leaf(canvas, (x, y + r * 0.1), (x - r * 0.35, y - r * 0.3), r * 0.2)
        elif icon == 'seed':
            canvas.ellipse((x, y + r * 0.3), r * 0.15, r * 0.22, 'amber')
        elif icon == 'flower':
            for a in range(6):
                canvas.ellipse((x + r * 0.22 * math.cos(a * math.pi / 3), y + r * 0.22 * math.sin(a * math.pi / 3)), r * 0.15, r * 0.15, 'rose')
            canvas.ellipse((x, y), r * 0.12, r * 0.12, 'amber')
        elif icon == 'deer':
            deer(canvas, x, y + r * 0.1, r * 0.9 / 0.1 * 0.1, 1.0 if j % 2 == 0 else -1.0)
        elif icon == 'wave':
            for w in range(3):
                canvas.ribbon([(x - r * 0.8, y + r * (0.3 + 0.18 * w)), (x - r * 0.3, y + r * (0.2 + 0.18 * w)), (x + r * 0.3, y + r * (0.4 + 0.18 * w)), (x + r * 0.8, y + r * (0.3 + 0.18 * w))], r * 0.1, ('teal', 'sky', 'cobalt')[w])
        elif icon == 'bow':
            canvas.ribbon([(x - r * 0.2, y - r * 0.7), (x + r * 0.2, y), (x - r * 0.2, y + r * 0.7)], r * 0.1, 'ruby')
            canvas.mark([(x - r * 0.2, y - r * 0.7), (x - r * 0.2, y + r * 0.7)], 0.0012)
        elif icon == 'arrow':
            canvas.ribbon([(x - r * 0.7, y + r * 0.5), (x + r * 0.7, y - r * 0.5)], r * 0.08, 'white')
            canvas.poly([(x + r * 0.7, y - r * 0.5), (x + r * 0.45, y - r * 0.55), (x + r * 0.62, y - r * 0.3)], 'amber')


def window_legend(size: int, name: str, fine: bool = False) -> Picture:
    """A window of the legend: five roundels, one above another, each a scene told in a few pieces of glass, in a lattice with a border."""
    aspect = WINDOW_ASPECT['legend']
    c = GlassCanvas(size, aspect, fine=fine)
    colours = {'moon': ('violet', 'cobalt', 'sky'), 'bough': ('emerald', 'teal', 'olive'), 'deer': ('ruby', 'violet', 'rose'), 'bow': ('amber', 'ruby', 'rose')}[name]
    lattice(c, colours, 0.02)
    border(c, ('ruby', 'amber', 'cobalt'), 0.012, 0.035)
    scenes = LEGENDS[name]
    radius = aspect / 2.0 - 0.013
    for k, icons in enumerate(scenes):
        cy = 0.14 + k * (0.86 / len(scenes)) * 1.0 + 0.0
        _medallion(c, (0.0, cy), radius, icons, k)
        if k < len(scenes) - 1:
            star(c, (0.0, cy + 0.86 / len(scenes) / 2.0 + 0.002), 0.012, 'white', 4)
    return _finish(c, 'window_legend_' + name + ('_fine' if fine else ''))


def window_boughs(size: int, fine: bool = False) -> Picture:
    """The aisle window of boughs: a flowering bough climbing a pale green field, leaves in emerald and olive, rose blossoms, in a border of amber and green."""
    c = GlassCanvas(size, WINDOW_ASPECT['boughs'], fine=fine)
    lattice(c, ('white', 'white', 'sky', 'olive'), 0.05)
    border(c, ('emerald', 'amber'), 0.03, 0.08)
    path = [(0.0, 0.95), (-0.05, 0.8), (0.04, 0.65), (-0.05, 0.5), (0.04, 0.35), (-0.04, 0.2), (0.0, 0.08)]
    bough(c, path, 0.08, ('emerald', 'olive', 'teal'))
    for k, (x, y) in enumerate(path[1:-1]):
        star(c, (x * 1.9, y - 0.03), 0.028, 'rose' if k % 2 else 'amber', 6)
    return _finish(c, 'window_boughs' + ('_fine' if fine else ''))


def window_stars(size: int, fine: bool = False) -> Picture:
    """The balcony window of stars: a deep blue field of small stars round a crescent in a quatrefoil, with a border of amber and ruby."""
    c = GlassCanvas(size, WINDOW_ASPECT['stars'], fine=fine)
    lattice(c, ('cobalt', 'cobalt', 'violet'), 0.045)
    border(c, ('amber', 'ruby'), 0.03, 0.07)
    for cy in (0.28, 0.72):
        for k in range(4):
            a = k * math.pi / 2
            c.ellipse((0.06 * math.cos(a), cy + 0.06 * math.sin(a)), 0.055, 0.055, 'sky')
        c.ellipse((0.0, cy), 0.06, 0.06, 'cobalt')
        crescent(c, (0.0, cy), 0.05, 'white', 0.3)
        star(c, (0.0, cy), 0.016, 'amber', 8)
    for y in (0.1, 0.5, 0.9):
        star(c, (0.0, y), 0.04, 'amber', 8)
    for k, (x, y) in enumerate(((-0.1, 0.18), (0.1, 0.18), (-0.1, 0.4), (0.1, 0.4), (-0.1, 0.6), (0.1, 0.6), (-0.1, 0.82), (0.1, 0.82))):
        star(c, (x, y), 0.018, 'white' if k % 2 else 'amber', 6)
    return _finish(c, 'window_stars' + ('_fine' if fine else ''))


def window_clerestory(size: int, fine: bool = False) -> Picture:
    """The clerestory window: clear white and pale blue quarries with a roundel of her crescent at every fifth of its height, so the nave is lit rather than darkened."""
    c = GlassCanvas(size, WINDOW_ASPECT['clerestory'], fine=fine)
    lattice(c, ('white', 'white', 'white', 'sky'), 0.04)
    border(c, ('amber', 'cobalt', 'ruby'), 0.03, 0.06)
    for k in range(5):
        cy = 0.1 + k * 0.2
        c.ellipse((0.0, cy), 0.095, 0.095, 'amber')
        c.ellipse((0.0, cy), 0.082, 0.082, ('cobalt', 'ruby', 'emerald', 'violet', 'cobalt')[k])
        crescent(c, (0.0, cy), 0.06, 'white', 0.3)
        star(c, (0.0, cy), 0.018, 'amber', 8)
    return _finish(c, 'window_clerestory' + ('_fine' if fine else ''))


def window_rose(size: int, fine: bool = False) -> Picture:
    """The rose over the great doors, square and round: her crescent and star at the heart, eight petals of her colours, a ring of leaves and a ring of small lights of stars and boughs."""
    c = GlassCanvas(size, 1.0, fine=fine)
    # the rose is drawn over the whole square, from -0.5 to 0.5 across and 0 to 1 down
    cx, cy = 0.0, 0.5
    c.ellipse((cx, cy), 0.75, 0.75, 'cobalt')
    for r, keys in ((0.48, ('cobalt', 'violet')), (0.44, ('ruby', 'amber'))):
        n = 24
        for k in range(n):
            a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
            c.poly([(cx + (r + 0.04) * math.cos(a0), cy + (r + 0.04) * math.sin(a0)), (cx + (r + 0.04) * math.cos(a1), cy + (r + 0.04) * math.sin(a1)),
                    (cx + (r - 0.08) * math.cos(a1), cy + (r - 0.08) * math.sin(a1)), (cx + (r - 0.08) * math.cos(a0), cy + (r - 0.08) * math.sin(a0))], keys[k % 2])
    for k in range(12):
        a = 2 * math.pi * (k + 0.5) / 12
        x, y = cx + 0.38 * math.cos(a), cy + 0.38 * math.sin(a)
        c.ellipse((x, y), 0.052, 0.052, 'white')
        star(c, (x, y), 0.04, ('amber', 'ruby', 'emerald')[k % 3], 6) if k % 2 else leaf(c, (x - 0.02 * math.cos(a), y - 0.02 * math.sin(a)), (x + 0.035 * math.cos(a), y + 0.035 * math.sin(a)), 0.04, 'emerald')
    for k in range(8):
        a = 2 * math.pi * k / 8
        petal = [(cx + 0.12 * math.cos(a), cy + 0.12 * math.sin(a))]
        for t in np.linspace(-0.3, 0.3, 7):
            petal.append((cx + 0.31 * math.cos(a + t * 0.9), cy + 0.31 * math.sin(a + t * 0.9)))
        c.poly(petal, ('ruby', 'cobalt', 'emerald', 'amber')[k % 4])
        c.poly([(cx + 0.14 * math.cos(a), cy + 0.14 * math.sin(a)), (cx + 0.26 * math.cos(a + 0.12), cy + 0.26 * math.sin(a + 0.12)), (cx + 0.26 * math.cos(a - 0.12), cy + 0.26 * math.sin(a - 0.12))], 'white')
    c.ellipse((cx, cy), 0.12, 0.12, 'white')
    c.ellipse((cx, cy), 0.1, 0.1, 'cobalt')
    crescent(c, (cx - 0.008, cy), 0.07, 'white', 0.3)
    star(c, (cx + 0.02, cy), 0.032, 'amber', 8)
    yy, xx = np.mgrid[0:c.height * c.ss, 0:c.width * c.ss].astype('f4')
    outside = np.hypot((xx - c.width * c.ss / 2.0) / c.scale, (yy - c.height * c.ss / 2.0) / c.scale) > 0.5
    return c.finish(seeded('window_rose' + ('_fine' if fine else '')), solid=_down(outside.astype('f4'), c.ss))


#: The painters of the dark windows, taking the picture's width in pixels.
_BASE: dict[str, Callable[..., Picture]] = {
    'glass_goddess': window_goddess, 'glass_legend_moon': lambda size, fine=False: window_legend(size, 'moon', fine), 'glass_legend_bough': lambda size, fine=False: window_legend(size, 'bough', fine),
    'glass_legend_deer': lambda size, fine=False: window_legend(size, 'deer', fine), 'glass_legend_bow': lambda size, fine=False: window_legend(size, 'bow', fine), 'glass_boughs': window_boughs,
    'glass_stars': window_stars, 'glass_clerestory': window_clerestory, 'glass_rose_goddess': window_rose,
}

def _fine(painter: Callable[..., Picture]) -> Callable[[int], Picture]:
    return lambda size: painter(size, True)


#: Every painter, the fine windows with the suffix ``_fine``.
WINDOW_PAINTERS: dict[str, Callable[[int], Picture]] = {
    **{name + '_fine': _fine(painter) for name, painter in _BASE.items()},
    **_BASE,
}
