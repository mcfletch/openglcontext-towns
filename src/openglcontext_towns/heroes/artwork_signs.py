"""The inn signs, painted on weathered boards (the wyvern on its nest, the board at the gate), and the parchment notices of the jobs board."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from openglcontext_towns.heroes.artwork_beasts import (
    BEASTS,
    Beast,
    Part,
    _wing,
    claws,
    outline,
    render_beast,
    ribbon,
)
from openglcontext_towns.heroes.artwork_core import (
    Picture,
    Sketch,
    blur,
    cavity,
    fbm,
    mix,
    ramp,
    seeded,
    smoothstep,
    streaks,
    weighted_voronoi,
)
from openglcontext_towns.heroes.artwork_surfaces import oak_grain

__all__ = ['sign_wyvern', 'sign_gate', 'notice', 'NOTICE_VARIANTS', 'WYVERN_ASPECT', 'GATE_ASPECT']

Array = np.ndarray

#: Width over height of the hanging sign's picture and of the gate board's.
WYVERN_ASPECT = 0.9
GATE_ASPECT = 0.8
NOTICE_ASPECT = 0.72

#: The notices drawn for the jobs board, each with the beast or thing sketched on it and how it is signed.
NOTICE_VARIANTS = 'abcdef'
_NOTICE_SKETCHES = {'a': 'wolf', 'b': 'tower', 'c': 'coins', 'd': 'wyvern', 'e': 'serpent', 'f': 'griffin'}
_NOTICE_SIGNATURES = {'a': ('scribble', 'blot'), 'b': ('seal',), 'c': ('left_seal', 'scribble'), 'd': ('seal',), 'e': ('scribble',),
                      'f': ('left_seal', 'scribble')}


def _square(image: Image.Image, size: int) -> Array:
    return np.asarray(image.resize((size, size), Image.Resampling.BOX if image.width >= size else Image.Resampling.BILINEAR),
                      dtype='f4') / 255.0


def _script_row(sketch: Sketch, mask: Image.Image, x0: float, x1: float, baseline: float, x_height: float,
                rng: np.random.Generator, width: float) -> None:
    """A row of strokes that read as hand-writing and are not letters, from ``x0`` to ``x1``."""
    x = x0
    while x < x1:
        letters = int(rng.integers(2, 7))
        for _ in range(letters):
            step = x_height * rng.uniform(0.35, 0.6)
            top = baseline - x_height * rng.uniform(0.6, 1.0)
            if rng.random() < 0.18:
                top = baseline - x_height * rng.uniform(1.5, 2.0)
            low = baseline + (x_height * rng.uniform(0.4, 0.8) if rng.random() < 0.12 else 0.0)
            points = [(x, baseline), (x + step * 0.35, top), (x + step * 0.7, baseline - x_height * 0.2), (x + step, low)]
            sketch.line(mask, points, width)
            x += step * 1.05
            if x >= x1:
                return
        x += x_height * rng.uniform(0.5, 0.9)


def _sketch_beast(sketch: Sketch, mask: Image.Image, box: tuple[float, float, float, float], name: str) -> None:
    x0, y0, x1, y1 = box
    height = round((y1 - y0) * sketch.height)
    layers = render_beast(BEASTS[name], height, 2.0 / 3.0, ss=2, mark_width=0.5)
    label = layers.label
    covered = label >= 0
    edge = np.zeros(label.shape, dtype=bool)
    edge[:, :-1] |= label[:, :-1] != label[:, 1:]
    edge[:-1, :] |= label[:-1, :] != label[1:, :]
    ink = ((edge & covered) | (layers.marks > 0)).astype('u1') * 255
    left = round((x0 + x1) / 2 * sketch.height * sketch.ss - label.shape[1] / 2)
    top = round(y0 * sketch.height * sketch.ss)
    fill = np.zeros(label.shape, dtype=np.uint8)
    fill[covered] = 150
    mask.paste(Image.fromarray(fill), (left, top), Image.fromarray(fill))
    mask.paste(Image.fromarray(ink), (left, top), Image.fromarray(ink))


def _sketch_tower(sketch: Sketch, mask: Image.Image, box: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2
    half = (x1 - x0) * 0.22
    top = y0 + (y1 - y0) * 0.2
    pts = [(cx - half, y1), (cx - half, top), (cx + half, top), (cx + half, y1)]
    sketch.line(mask, [*pts, pts[0]], 0.003)
    # crenellations
    n = 5
    for i in range(n):
        xa = cx - half + 2 * half * i / n
        xb = xa + 2 * half / n * 0.5
        sketch.line(mask, [(xa, top), (xa, top - 0.02), (xb, top - 0.02), (xb, top)], 0.003)
    # roof cone behind, a door, slits, courses of stone
    sketch.line(mask, [(cx - half * 1.2, y1), (cx + half * 1.2, y1)], 0.003)
    sketch.line(mask, [(cx - half * 0.35, y1), (cx - half * 0.35, y1 - 0.04), (cx, y1 - 0.06), (cx + half * 0.35, y1 - 0.04),
                       (cx + half * 0.35, y1)], 0.003)
    for k in range(3):
        sketch.line(mask, [(cx - 0.005, top + 0.04 + k * 0.04), (cx - 0.005, top + 0.065 + k * 0.04)], 0.004)
    for row in range(5):
        y = top + 0.025 + row * 0.025
        sketch.line(mask, [(cx - half, y), (cx + half, y)], 0.0015)
    # a flag
    sketch.line(mask, [(cx, top - 0.02), (cx, top - 0.07)], 0.003)
    sketch.polygon(mask, [(cx, top - 0.07), (cx + 0.035, top - 0.06), (cx, top - 0.05)], smooth=False)
    # hatching to one side
    for i in range(8):
        y = top + 0.01 + i * 0.016
        sketch.line(mask, [(cx + half * 0.3, y + 0.01), (cx + half * 0.95, y)], 0.0015)


def _sketch_coins(sketch: Sketch, mask: Image.Image, box: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2 - 0.03
    w = (x1 - x0) * 0.3
    top = y0 + (y1 - y0) * 0.3
    body = [(cx - w * 0.3, top), (cx - w, top + (y1 - top) * 0.5), (cx - w * 0.9, y1), (cx, y1 + 0.01), (cx + w * 0.9, y1),
            (cx + w, top + (y1 - top) * 0.5), (cx + w * 0.3, top)]
    sketch.polygon(mask, body, value=120)
    sketch.line(mask, [*body, body[0]], 0.003)
    sketch.line(mask, [(cx - w * 0.38, top + 0.008), (cx + w * 0.38, top + 0.008)], 0.003)
    sketch.polygon(mask, [(cx - w * 0.3, top), (cx - w * 0.5, top - 0.03), (cx, top - 0.01), (cx + w * 0.5, top - 0.03),
                          (cx + w * 0.3, top)], smooth=False)
    for dx, dy in ((0.07, -0.06), (0.11, -0.025), (0.08, 0.0), (0.135, 0.015)):
        c = (x1 - 0.1 + dx - 0.02, y1 + dy - 0.012)
        sketch.ellipse(mask, c, 0.026, 0.026, value=255)
        sketch.ellipse(mask, c, 0.019, 0.019, value=0)
        sketch.line(mask, [(c[0] - 0.008, c[1]), (c[0] + 0.008, c[1])], 0.002)


def _scribble(sketch: Sketch, mask: Image.Image, origin: tuple[float, float], rng: np.random.Generator) -> None:
    """A signature: a flourish of loops ending in a long stroke."""
    x, y = origin
    pts = []
    for i in range(30):
        t = i / 29
        pts.append((x + t * 0.22, y + 0.012 * np.sin(t * 25) * (1 - t) + 0.005 * np.sin(t * 60) + rng.normal(0, 0.0015)))
    sketch.line(mask, pts, 0.0028)
    sketch.line(mask, [(x - 0.01, y + 0.02), (x + 0.12, y + 0.016), (x + 0.26, y + 0.004)], 0.0022)


def _seal(sketch: Sketch, mask: Image.Image, centre: tuple[float, float], radius: float, rng: np.random.Generator) -> None:
    angles = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    pts = [(centre[0] + radius * (1 + rng.normal(0, 0.07)) * np.cos(a), centre[1] + radius * (1 + rng.normal(0, 0.07)) * np.sin(a))
           for a in angles]
    sketch.polygon(mask, pts)


def notice(size: int, variant: str) -> Picture:
    """A parchment notice (0.72 wide to 1 high) of illegible script under a ruled heading, with an ink sketch and a seal or signature."""
    rng = seeded('notice_' + variant)
    sketch = Sketch(size, NOTICE_ASPECT)
    ink = sketch.mask()
    wax = sketch.mask()
    w = NOTICE_ASPECT
    # heading and its rules
    _script_row(sketch, ink, 0.16, w - 0.16, 0.095, 0.034, rng, 0.0042)
    sketch.line(ink, [(0.1, 0.125), (w - 0.1, 0.125)], 0.003)
    sketch.line(ink, [(0.1, 0.135), (w - 0.1, 0.135)], 0.0015)
    box = (0.14, 0.145, w - 0.14, 0.42)
    subject = _NOTICE_SKETCHES[variant]
    if subject == 'tower':
        _sketch_tower(sketch, ink, box)
    elif subject == 'coins':
        _sketch_coins(sketch, ink, box)
    else:
        _sketch_beast(sketch, ink, box, subject)
    y = 0.44
    row = 0
    while y < 0.86:
        indent = 0.05 if row % 6 == 0 else 0.0
        end = w - 0.1 - (rng.uniform(0.0, 0.12) if row % 6 == 5 else 0.0)
        _script_row(sketch, ink, 0.1 + indent, end, y, 0.014, rng, 0.0017)
        y += 0.034
        row += 1
    signed = _NOTICE_SIGNATURES[variant]
    if 'seal' in signed:
        _seal(sketch, wax, (w * 0.5, 0.925), 0.052, rng)
    if 'left_seal' in signed:
        _seal(sketch, wax, (w * 0.28, 0.92), 0.046, rng)
    if 'scribble' in signed:
        _scribble(sketch, ink, (w * (0.5 if 'left_seal' in signed else 0.45), 0.935), rng)
    if 'blot' in signed:
        sketch.ellipse(ink, (w * 0.84, 0.95), 0.012, 0.008, value=200)
    ink_a = blur(_square(ink, size), 0.5, False)
    ink_a = np.clip(ink_a * (0.8 + 0.3 * fbm(size, rng, 4, 40, 0.5)), 0, 1)
    wax_a = np.clip(blur(_square(wax, size), 0.6, False) * 1.4, 0, 1)
    v, u = np.mgrid[0:size, 0:size].astype('f4') / size
    fibre = fbm(size, rng, 40, size / 2, 0.3)
    mottle = fbm(size, rng, 2, 10, 1.3)
    base = ramp(np.clip(0.58 + 0.1 * mottle + 0.04 * fibre, 0, 1), [(0, (196, 170, 122)), (0.5, (226, 208, 162)), (1, (240, 226, 186))])
    stain = smoothstep(0.62, 0.9, 0.5 + 0.3 * fbm(size, rng, 2, 8, 1.2))
    base = base * (1.0 - 0.1 * stain[..., None]) + np.array([0.04, 0.0, -0.04], dtype='f4') * stain[..., None]
    edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    burn = 1.0 - smoothstep(0.0, 0.08, edge + 0.015 * fbm(size, rng, 4, 30, 1.0))
    base = base * (1.0 - 0.4 * burn[..., None]) * np.array([1.0, 0.94, 0.85], dtype='f4') ** burn[..., None]
    # a fold across the middle each way
    fold = np.exp(-((u - 0.5) / 0.004) ** 2) + np.exp(-((v - 0.46) / 0.004) ** 2)
    fold_edge = np.exp(-((u - 0.508) / 0.012) ** 2) * 0.5 + np.exp(-((v - 0.468) / 0.012) ** 2) * 0.5
    base = base * (1.0 - 0.18 * fold[..., None] + 0.05 * fold_edge[..., None])
    ink_rgb = np.array([0.17, 0.12, 0.08], dtype='f4')
    colour = mix(base, ink_rgb, (0.92 * ink_a)[..., None])
    wax_rgb = np.array([0.52, 0.1, 0.09], dtype='f4') * (0.8 + 0.4 * blur(fbm(size, rng, 6, 50, 0.6), 1.0, False)[..., None])
    colour = mix(colour, wax_rgb, wax_a[..., None])
    crumple = blur(fbm(size, rng, 2, 14, 1.4), 2.0, False)
    height = 0.2 * crumple + 0.01 * fibre - 0.25 * fold + 0.05 * ink_a + 0.45 * wax_a
    ao = cavity(height, size / 50.0, 1.2, False)
    rough = np.clip(0.88 - 0.08 * ink_a - 0.4 * wax_a, 0.3, 1.0)
    return Picture(np.clip(colour * (0.85 + 0.15 * ao[..., None]), 0, 1), height, strength=0.5, ao=ao, roughness=rough, wrap=False)


# ---------------------------------------------------------------- the wyvern on its nest

Point = tuple[float, float]


def _nest() -> tuple[list[Part], list[Part], list[Part]]:
    """The nest as parts: the sticks behind the eggs, the eggs, and the sticks in front, on the 100 by 150 sheet."""
    rng = np.random.default_rng(11)
    back: list[Part] = []
    for k in range(15):
        x0 = 14 + rng.uniform(0, 14) + k * 3.2
        y0 = 118 + rng.uniform(-4, 6)
        angle = rng.uniform(-0.5, 0.5) + (0.35 if k % 2 else -0.35)
        length = rng.uniform(22, 38)
        x1, y1 = x0 + np.cos(angle) * length, y0 + np.sin(angle) * length * 0.5
        back.append(ribbon('twig', [(x0, y0), ((x0 + x1) / 2, (y0 + y1) / 2 + rng.uniform(-3, 3)), (x1, y1)], [rng.uniform(2.2, 3.2)] * 3, '', 0.5))
    eggs: list[Part] = []
    for cx, cy, rx, ry, turn in ((37, 117, 6.6, 8.6, -0.3), (51, 120, 7.0, 9.0, 0.1), (64, 117, 6.4, 8.4, 0.35)):
        pts = []
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            r = 1.0 + 0.12 * np.sin(a)
            x, y = rx * np.cos(a), ry * np.sin(a) * r
            pts.append((cx + x * np.cos(turn) - y * np.sin(turn), cy + x * np.sin(turn) + y * np.cos(turn)))
        eggs.append(outline('egg', pts, True, 0.9))
    front: list[Part] = []
    for k in range(18):
        t = (k + rng.uniform(-0.3, 0.3)) / 17
        x0 = 10 + 80 * t
        y0 = 126 + 10 * np.sin(np.pi * t) + rng.uniform(-2, 3)
        direction = (1 if k % 2 else -1) * rng.uniform(0.15, 0.6)
        length = rng.uniform(20, 34)
        x1, y1 = x0 + np.cos(direction) * length, y0 + np.sin(direction) * length * 0.35 + rng.uniform(-3, 3)
        front.append(ribbon('twig', [(x0, y0), ((x0 + x1) / 2, (y0 + y1) / 2 + rng.uniform(-3, 3)), (x1, y1)], [rng.uniform(2.4, 3.6)] * 3, '', 0.7))
    for sx, sy, lean in ((8, 122, -0.6), (92, 120, 0.7), (12, 132, 0.4), (88, 133, -0.4)):
        back.append(ribbon('twig', [(sx, sy), (sx + 8 * np.cos(lean - 1.0), sy + 6 * np.sin(lean - 1.0)), (sx + 18 * np.cos(lean - 1.2), sy - 8 * np.sin(abs(lean)))], [2.6, 2.4, 1.6], '', 0.5))
    return back, eggs, front


def _wyvern_nest() -> Beast:
    """A wyvern perched on the rim of a nest of sticks and eggs, wings half open, head turned left with jaws parted, tail curling up behind."""
    back, eggs, front = _nest()
    far = _wing((58, 66), (88, 22), [(99, 44), (97, 66), (82, 84)], (60, 90))
    near = _wing((48, 66), (16, 24), [(2, 46), (6, 68), (22, 84)], (46, 90))
    tail = [(56, 96), (72, 106), (88, 108), (94, 96), (88, 84)]
    tail_w = [14, 10, 7, 5, 3]
    neck = [(54, 72), (45, 58), (36, 46), (30, 38)]
    neck_w = [16, 12, 9, 8]
    parts: list[Part] = [
        *back, *eggs, *far,
        ribbon('tail', tail, tail_w, 'scales', 0.75),
        outline('tail', [(88, 86), (80, 80), (94, 72), (95, 86), (99, 94)], False, 0.9),
        ribbon('leg', [(60, 92), (66, 106), (62, 118), (62, 124)], [16, 11, 7, 6], 'scales', 0.6),
        *claws((62, 124), 100, 3, 6.0, 40),
        ribbon('body', [(56, 64), (54, 80), (52, 98)], [16, 24, 22], 'scales', 0.8),
        outline('body', [(44, 90), (54, 84), (64, 92), (64, 106), (52, 112), (44, 104)], True, 0.82),
        ribbon('belly', [(48, 70), (47, 84), (48, 98)], [3, 5, 5], '', 0.85),
        *near,
        ribbon('neck', neck, neck_w, 'scales', 0.85),
        ribbon('leg', [(50, 94), (44, 106), (46, 118), (46, 124)], [16, 11, 7, 6], 'scales', 0.85),
        *claws((46, 124), 80, 3, 6.0, 40),
        outline('head', [(18, 30), (26, 24), (36, 24), (42, 30), (40, 40), (30, 42), (22, 37)], True, 0.9),
        outline('head', [(18, 30), (7, 33), (9, 38), (22, 37)], True, 0.95),
        outline('head', [(22, 38), (11, 43), (14, 47), (28, 45), (36, 41)], True, 0.85),
        ribbon('tongue', [(11, 44), (4, 49), (1, 54)], [1.8, 1.2, 0.6], '', 0.9),
        ribbon('horn', [(36, 25), (42, 14), (52, 11)], [4, 3, 0.8], '', 0.95),
        ribbon('horn', [(40, 28), (48, 20), (56, 20)], [3, 2.2, 0.7], '', 0.95),
        outline('eye', [(27, 28), (31, 27), (32, 31), (28, 32)], True, 1.0),
        *front,
    ]
    return Beast('wyvern_nest', tuple(parts))


NEST = _wyvern_nest()

#: Colours of the figure's parts, by kind.
DYES = {'body': (62, 112, 68), 'tail': (62, 112, 68), 'neck': (66, 120, 70), 'head': (74, 130, 74), 'leg': (58, 104, 62), 'belly': (216, 186, 104),
        'wing': (150, 56, 42), 'bone': (84, 38, 30), 'horn': (226, 210, 168), 'claw': (226, 210, 168), 'eye': (240, 190, 50), 'tongue': (190, 50, 50),
        'tooth': (240, 232, 210), 'spine': (216, 170, 58), 'twig': (104, 74, 46), 'egg': (226, 214, 184), 'fire': (240, 170, 50)}
TWIG_DARK = (70, 48, 30)


def _figure_pixels(layers_label: Array, beast: Beast, dyes: dict[str, tuple[int, int, int]], twig_alt: bool = True) -> Array:
    """The colour of each pixel of a rendered beast: each part's dye, a lighter twig for every second stick."""
    default = (62, 112, 68)
    table = np.array([dyes.get(p.kind, default) for p in beast.parts] + [(0, 0, 0)], dtype='u1')
    if twig_alt:
        for k, p in enumerate(beast.parts):
            if p.kind == 'twig' and k % 3 == 0:
                table[k] = TWIG_DARK
            elif p.kind == 'twig' and k % 3 == 1:
                table[k] = (128, 94, 58)
    return table[layers_label]


def _paint_figure(paint: Image.Image, beast: Beast, size: int, ss: int, *, height: float, centre: tuple[float, float], scale: float | None = None,
                  seed: int = 4, dyes: dict[str, tuple[int, int, int]] | None = None) -> None:
    """Paint ``beast`` onto ``paint`` with dark edges and gold scale-marks.

    ``height`` is the picture height the sheet spans and ``centre`` where the sheet's middle falls, in picture units (height 1).
    """
    pixels = round(height * size)
    layers = render_beast(beast, pixels, 2.0 / 3.0, ss=ss, mark_width=0.7, seed=seed, scale=scale)
    label = layers.label
    rgb = _figure_pixels(label, beast, dyes or DYES)
    covered = label >= 0
    edge = np.zeros(label.shape, dtype=bool)
    edge[:, :-1] |= label[:, :-1] != label[:, 1:]
    edge[:-1, :] |= label[:-1, :] != label[1:, :]
    rgb[layers.marks > 0] = (232, 190, 74)
    rgb[edge & covered] = (22, 24, 22)
    outer = np.zeros(label.shape, dtype=bool)
    for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        outer |= np.roll(covered, step, axis=axis)
    outer &= ~covered
    rgb[outer] = (18, 20, 22)
    mask = Image.fromarray(((covered | outer) * 255).astype('u1'))
    left = round(paint.width * centre[0] - label.shape[1] / 2)
    top = round(paint.height * centre[1] - label.shape[0] / 2)
    paint.paste(Image.fromarray(rgb), (left, top), mask)


def _gradient(paint: Image.Image, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> None:
    """Fill ``paint`` with a vertical blend from ``top`` to ``bottom``."""
    height = paint.height
    column = np.linspace(0.0, 1.0, height)[:, None, None]
    colours = np.array(top, dtype='f4') * (1 - column) + np.array(bottom, dtype='f4') * column
    paint.paste(Image.fromarray(np.repeat(colours, paint.width, axis=1).astype('u1')), (0, 0))


def _border(paint: Image.Image, pen: ImageDraw.ImageDraw, aspect: float, ss: int, size: int) -> None:
    """A pale border painted round the board with a thin gold line inside it."""
    unit = size * ss
    frame = 0.04
    border = Image.new('L', paint.size, 0)
    bp = ImageDraw.Draw(border)
    bp.rectangle([0, 0, paint.width, paint.height], fill=255)
    bp.rectangle([frame * unit, frame * unit, (aspect - frame) * unit, (1 - frame) * unit], fill=0)
    paint.paste((222, 210, 174), (0, 0), border)
    pen.rectangle([(frame + 0.006) * unit, (frame + 0.006) * unit, (aspect - frame - 0.006) * unit, (1 - frame - 0.006) * unit], outline=(206, 162, 60), width=ss * 3)


def _weathered(size: int, aspect: float, rng: np.random.Generator, paint: Image.Image, ss: int) -> Picture:
    """A painted picture on boards: the paint faded, crazed, flaked at the edges and the seams, the oak showing through, with a normal and roughness."""
    colour = _square(paint, size)
    v, u = np.mgrid[0:size, 0:size].astype('f4') / size
    boards = np.minimum((v * 4).astype(int), 3)
    across = (v * 4) % 1.0
    tone, ridges = oak_grain(size, rng, boards, across, 5.0, 'x')
    wood = ramp(np.clip(tone * 0.9 + 0.1, 0, 1), [(0.0, (66, 54, 42)), (0.5, (116, 96, 74)), (1.0, (156, 134, 104))])
    seam = np.minimum(across, 1 - across) * size / 4
    # cracked paint: the crazing of old varnish, from the edges of irregular cells
    sites = rng.random((160, 3)) * np.array([1.0, 1.0, 0.0])
    _, edge_distance, _ = weighted_voronoi(size, sites, buckets=4)
    crack_gate = smoothstep(0.35, 0.65, 0.5 + 0.4 * fbm(size, rng, 3, 14, 1.0))
    cracks = (1.0 - smoothstep(0.4, 1.6, edge_distance)) * crack_gate
    seam_crack = 1.0 - smoothstep(0.5, 2.0, seam)
    flake_noise = 0.5 + 0.28 * fbm(size, rng, 3, 14, 1.2) + 0.1 * fbm(size, rng, 10, 60, 0.8)
    wear = 0.6 * (1.0 - smoothstep(0.0, 0.25, np.minimum(np.minimum(u * aspect, aspect - u * aspect), np.minimum(v, 1 - v))))
    flake = smoothstep(0.92 - 0.2 * wear - 0.1 * seam_crack, 1.0 - 0.2 * wear - 0.1 * seam_crack, flake_noise)
    fade = colour * 0.82 + (colour @ np.array([0.3, 0.59, 0.11], dtype='f4'))[..., None] * 0.18
    grime = 0.78 + 0.22 * np.clip(0.5 + 0.5 * streaks(size, rng, 60, 3.0), 0, 1)
    fade = fade * grime[..., None] * (1.0 - 0.45 * cracks[..., None])
    rim = np.exp(-((flake_noise - 0.95 + 0.2 * wear) / 0.025) ** 2)
    out = mix(fade, wood * 0.9, flake[..., None])
    out = out * (1.0 - 0.3 * rim[..., None] * (1.0 - flake[..., None]))
    out = out * (1.0 - 0.5 * seam_crack[..., None] * (0.6 + 0.4 * (1 - flake[..., None])))
    height = 0.3 * (1.0 - flake) + 0.04 * ridges - 0.12 * cracks * (1 - flake) - 0.2 * seam_crack + 0.04 * blur(fbm(size, rng, 3, 20, 1.0), 1.5, False)
    ao = cavity(height, size / 80.0, 3.0, False)
    rough = np.where(flake > 0.5, 0.93, 0.55 + 0.15 * cracks)
    return Picture(np.clip(out * (0.75 + 0.25 * ao[..., None]), 0, 1), height, strength=1.1, ao=ao, roughness=rough, wrap=False)


def sign_wyvern(size: int) -> Picture:
    """The hanging sign (0.9 wide to 1 high): a green wyvern with red wings perched on a nest of sticks and three eggs, against a dusk sky, in a pale border; paint crazed and flaking."""
    rng = seeded('sign_wyvern')
    aspect = WYVERN_ASPECT
    ss = 2
    width = round(size * aspect)
    paint = Image.new('RGB', (width * ss, size * ss), (0, 0, 0))
    pen = ImageDraw.Draw(paint)
    unit = size * ss
    _gradient(paint, (26, 44, 84), (176, 112, 70))
    # a low sun behind the wyvern, and a ridge of rock at the foot
    sun = Image.new('L', paint.size, 0)
    ImageDraw.Draw(sun).ellipse([width * ss * 0.5 - unit * 0.3, unit * 0.52 - unit * 0.3, width * ss * 0.5 + unit * 0.3, unit * 0.52 + unit * 0.3], fill=255)
    paint.paste((236, 190, 96), (0, 0), sun.filter(ImageFilter.GaussianBlur(unit * 0.03)))
    pen.polygon([(0, unit * 0.9), (width * ss * 0.2, unit * 0.82), (width * ss * 0.38, unit * 0.88), (width * ss * 0.7, unit * 0.8), (width * ss, unit * 0.87),
                 (width * ss, unit), (0, unit)], fill=(34, 30, 34))
    _paint_figure(paint, NEST, size, ss, height=1.0, centre=(0.5, 0.5), scale=0.95)
    # a small stamped sun-ray flourish in the top corners
    for sign in (-1, 1):
        cx = width * ss * (0.5 + sign * 0.4)
        for k in range(5):
            angle = np.radians(60 + k * 14)
            pen.line([(cx, unit * 0.1), (cx + sign * np.cos(angle) * unit * 0.06, unit * 0.1 + np.sin(angle) * unit * 0.06)], fill=(232, 190, 74), width=ss * 2)
    _border(paint, pen, aspect, ss, size)
    return _weathered(size, aspect, rng, paint, ss)


def sign_gate(size: int) -> Picture:
    """The board at the street gate (0.8 wide to 1 high): the nest alone, three eggs in a heap of sticks with rays above them, on red, in a pale border."""
    rng = seeded('sign_gate')
    aspect = GATE_ASPECT
    ss = 2
    width = round(size * aspect)
    paint = Image.new('RGB', (width * ss, size * ss), (0, 0, 0))
    pen = ImageDraw.Draw(paint)
    unit = size * ss
    pen.rectangle([0, 0, width * ss, unit], fill=(112, 30, 30))
    centre = (width * ss / 2, unit * 0.52)
    for k in range(17):
        angle = np.pi * (k + 0.5) / 17 + np.pi
        spread = np.pi / 34
        pen.polygon([centre, (centre[0] + np.cos(angle - spread) * unit, centre[1] + np.sin(angle - spread) * unit),
                     (centre[0] + np.cos(angle + spread) * unit, centre[1] + np.sin(angle + spread) * unit)], fill=(150, 44, 34) if k % 2 else (128, 36, 32))
    nest = Beast('nest', tuple(p for p in NEST.parts if p.kind in ('twig', 'egg')))
    dyes = {'twig': (112, 80, 50), 'egg': (236, 222, 186)}
    _paint_figure(paint, nest, size, ss, height=1.2, centre=(0.5, 0.17), scale=0.83, dyes=dyes)
    _border(paint, pen, aspect, ss, size)
    return _weathered(size, aspect, rng, paint, ss)
