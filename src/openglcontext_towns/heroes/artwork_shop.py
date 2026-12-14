"""The pictures of the magic shop, drawn in code: dressed ashlar, red clay roof tiles, the runed door, the hanging sign and bottle-glass roundels.

Each painter takes the side of the picture in pixels and returns a :class:`~openglcontext_towns.heroes.artwork_core.Picture`; the table that
names them is in :mod:`openglcontext_towns.heroes.artwork`.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    Sketch,
    blur,
    cavity,
    fbm,
    mix,
    ramp,
    rune_strokes,
    seeded,
    smoothstep,
    streaks,
)
from openglcontext_towns.heroes.artwork_signs import _weathered
from openglcontext_towns.heroes.artwork_surfaces import oak_grain

__all__ = ['ashlar', 'tile_red', 'door_runes', 'sign_eye', 'roundel_glass', 'label_neat', 'label_spiky', 'DOOR_ASPECT', 'EYE_ASPECT', 'LABEL_ASPECT']

Array = np.ndarray

#: Width over height of the runed door leaf's picture and of the shop's sign.
DOOR_ASPECT = 1.2 / 2.35
EYE_ASPECT = 0.85
#: Width over height of a jar label's picture.
LABEL_ASPECT = 0.8


def ashlar(size: int) -> Picture:
    """Dressed sandstone in courses of 0.3 m, 2.4 m to the tile: blocks of 0.4 to 0.9 m, each its own grey or buff, tool marks, chipped arrises, soot and damp."""
    rng = seeded('ashlar')
    courses = 8
    course_h = size / courses
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    row = np.floor(y / course_h).astype(int)
    block = np.zeros((size, size), dtype=int)
    d_joint = np.zeros((size, size), dtype='f4')
    tone = np.zeros((size, size), dtype='f4')
    hue = np.zeros((size, size), dtype='f4')
    next_id = 0
    for r in range(courses):
        count = int(rng.integers(3, 5))
        cuts = np.sort(rng.uniform(0.0, size, count))
        cuts = np.sort(np.concatenate([cuts, [cuts[0] + size]]))
        lengths = np.diff(cuts)
        while float(np.min(lengths)) < size * 0.14:
            cuts = np.sort(rng.uniform(0.0, size, count))
            cuts = np.sort(np.concatenate([cuts, [cuts[0] + size]]))
            lengths = np.diff(cuts)
        sel = row == r
        xs = (x[sel] - cuts[0]) % size
        index = np.searchsorted(cuts[1:] - cuts[0], xs, side='right')
        index = np.minimum(index, count - 1)
        left = xs - (cuts[index] - cuts[0])
        right = (cuts[index + 1] - cuts[0]) - xs
        block[sel] = next_id + index
        d_x = np.minimum(left, right)
        d_y = np.minimum(y[sel] - r * course_h, (r + 1) * course_h - y[sel])
        d_joint[sel] = np.minimum(d_x, d_y)
        tone[sel] = rng.uniform(0.82, 1.12, count)[index]
        hue[sel] = rng.uniform(0.0, 1.0, count)[index]
        next_id += count
    joint = 6.0 * size / 1024.0
    face = smoothstep(joint * 0.5, joint * 1.5, d_joint)
    chip = fbm(size, rng, 6, 80, 0.9)
    arris = smoothstep(0.0, 14.0 * size / 1024.0, d_joint + 5.0 * chip)
    tool = streaks(size, rng, 90.0, 12.0, 'x')
    broad = fbm(size, rng, 3, 14, 1.1)
    grey = np.array([0.46, 0.45, 0.43], dtype='f4')
    buff = np.array([0.55, 0.48, 0.38], dtype='f4')
    stone = mix(grey, buff, (0.25 + 0.6 * hue)[..., None])
    stone = stone * (tone * (0.97 + 0.03 * tool) * (0.96 + 0.04 * broad))[..., None]
    soot = np.clip(0.5 + 0.35 * streaks(size, rng, 18, 2.5), 0, 1) * smoothstep(0.1, 0.8, 0.5 + 0.4 * fbm(size, rng, 2, 8, 1.1))
    stone = stone * (1.0 - 0.38 * soot[..., None])
    damp = smoothstep(0.6, 0.95, 0.5 + 0.35 * fbm(size, rng, 4, 20, 1.0))
    stone = stone * (1.0 - 0.18 * damp[..., None])
    mortar = np.array([0.40, 0.38, 0.34], dtype='f4') * (0.8 + 0.2 * fbm(size, rng, 20, 120, 0.5)[..., None])
    colour = mix(mortar, stone, face[..., None])
    height = 0.7 * face * (0.6 + 0.4 * arris) + 0.03 * tool + 0.05 * broad - 0.05 * (1.0 - face)
    height = blur(height, 0.8)
    ao = cavity(height, size / 50.0, 2.0)
    colour = colour * (0.62 + 0.38 * ao)[..., None]
    rough = np.clip(0.86 + 0.1 * (1 - face) - 0.1 * damp, 0.5, 1.0)
    return Picture(np.clip(colour * 1.35, 0, 1), height, strength=1.4, ao=ao, roughness=rough)


def tile_red(size: int) -> Picture:
    """Plain clay roof tiles, 1.3 m to the tile: eight to a row and thirteen rows, each tile its own red, orange or brown, overlapping, with moss in the gaps, cracked tiles and a few pale replacements."""
    rng = seeded('tile_red')
    rows, cols = 13, 8
    tile_h, tile_w = size / rows, size / cols
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    row = np.floor(y / tile_h).astype(int)
    offset = (row % 2) * 0.5 * tile_w
    col = np.floor(((x + offset) % size) / tile_w).astype(int)
    u = (((x + offset) % size) / tile_w) % 1.0
    v = (y / tile_h) % 1.0
    shade = rng.uniform(0.0, 1.0, (rows, cols))
    base = ramp(shade[row, col], [(0.0, (112, 52, 36)), (0.35, (150, 70, 44)), (0.7, (176, 88, 52)), (1.0, (132, 66, 52))])
    pale = rng.random((rows, cols)) < 0.04
    base = np.where(pale[row, col][..., None], np.array([0.78, 0.5, 0.36], dtype='f4'), base)
    # each tile rises toward the head and its lower edge lies over the one below, throwing a shadow
    lower_lip = smoothstep(0.72, 1.0, v)
    shadow = smoothstep(0.0, 0.18, v) * 0.35
    side = np.minimum(u, 1 - u)
    groove = 1.0 - smoothstep(0.0, 0.06, side)
    glaze = fbm(size, rng, 10, 60, 0.9)
    base = base * (0.9 + 0.1 * glaze[..., None]) * (1.0 - 0.45 * groove[..., None]) * (1.0 - shadow[..., None] * 0.6)
    # cracks across a few tiles
    cracked = rng.random((rows, cols)) < 0.05
    crack_line = np.abs(np.sin((u * 7.0 + v * 4.0 + shade[row, col] * 6.0) * 1.2)) < 0.03
    crack = cracked[row, col] & crack_line & (v > 0.2)
    base = np.where(crack[..., None], base * 0.35, base)
    moss_field = smoothstep(0.7, 0.98, 0.5 + 0.34 * fbm(size, rng, 3, 18, 1.0))
    moss = np.clip(moss_field * (0.25 + 0.6 * (groove + shadow)), 0, 1)
    moss_c = np.array([0.20, 0.30, 0.10], dtype='f4') * (0.7 + 0.5 * fbm(size, rng, 30, 120, 0.5)[..., None])
    lichen = smoothstep(0.78, 0.95, 0.5 + 0.4 * fbm(size, rng, 6, 40, 0.8)) * 0.5
    colour = mix(base, moss_c, (moss * 0.6)[..., None])
    colour = mix(colour, np.array([0.62, 0.6, 0.45], dtype='f4'), lichen[..., None] * 0.5)
    height = 0.6 * (v * (1.0 - groove * 0.4)) + 0.2 * lower_lip - 0.25 * groove - 0.2 * crack + 0.08 * moss
    height = blur(height, 0.7)
    ao = np.clip(1.0 - 0.7 * shadow - 0.4 * groove, 0.2, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=1.6, ao=ao, roughness=np.clip(0.78 + 0.15 * moss - 0.1 * glaze, 0.4, 1.0))


def door_runes(size: int) -> Picture:
    """A heavy oak door leaf, 1.2 wide to 2.35 high: iron straps and studs, a great eye-sigil at the head, rows of runes cut over every plank; the cuts carry a green-violet glow."""
    rng = seeded('door_runes')
    aspect = DOOR_ASPECT
    sketch = Sketch(size, aspect)
    cuts, glow, iron, rivets = sketch.mask(), sketch.mask(), sketch.mask(), sketch.mask()
    cx = aspect * 0.5
    # the sigil: a ring, an almond eye and radiating ticks, at head height
    for ring_r in (0.155, 0.12):
        steps = 48
        ring = [(cx + ring_r * math.cos(2 * math.pi * k / steps), 0.27 + ring_r * math.sin(2 * math.pi * k / steps)) for k in range(steps + 1)]
        sketch.line(cuts, ring, 0.006)
        sketch.line(glow, ring, 0.006)
    eye = [(cx - 0.1, 0.27), (cx - 0.05, 0.235), (cx, 0.225), (cx + 0.05, 0.235), (cx + 0.1, 0.27), (cx + 0.05, 0.305), (cx, 0.315), (cx - 0.05, 0.305), (cx - 0.1, 0.27)]
    sketch.line(cuts, eye, 0.006)
    sketch.line(glow, eye, 0.007)
    sketch.ellipse(glow, (cx, 0.27), 0.028, 0.028)
    sketch.ellipse(cuts, (cx, 0.27), 0.028, 0.028)
    for k in range(16):
        a = 2 * math.pi * k / 16
        tick = [(cx + 0.165 * math.cos(a), 0.27 + 0.165 * math.sin(a)), (cx + 0.2 * math.cos(a), 0.27 + 0.2 * math.sin(a))]
        sketch.line(cuts, tick, 0.005)
        sketch.line(glow, tick, 0.005)
    # rows of runes over the planks, skipping the sigil and the straps
    straps = (0.1, 0.5, 0.9)
    for r in range(17):
        y = 0.075 + r * 0.054
        if abs(y - 0.27) < 0.22 or any(abs(y - s) < 0.04 for s in straps):
            continue
        for c in range(9):
            x = 0.06 + c * (aspect - 0.12) / 8
            if rng.random() < 0.15:
                continue
            for stroke in rune_strokes(int(rng.integers(0, 12))):
                pts = [(x + (sx - 0.5) * 0.04, y + (sy - 0.5) * 0.04) for sx, sy in stroke]
                sketch.line(cuts, pts, 0.0042)
                if rng.random() < 0.8:
                    sketch.line(glow, pts, 0.0042)
    for y in straps:
        sketch.polygon(iron, [(0.0, y - 0.02), (aspect, y - 0.02), (aspect, y + 0.02), (0.0, y + 0.02)], smooth=False)
        sketch.polygon(iron, [(aspect * 0.78, y), (aspect * 0.86, y - 0.045), (aspect * 0.95, y), (aspect * 0.86, y + 0.045)], smooth=False)
        count = int(aspect / 0.05)
        for i in range(count):
            sketch.ellipse(rivets, ((i + 0.5) * aspect / count, y), 0.008, 0.008)
    from openglcontext_towns.heroes.artwork_relief import _to_square
    cut = _to_square(np.asarray(cuts, dtype='f4') / 255.0, size)
    shine = _to_square(np.asarray(glow, dtype='f4') / 255.0, size)
    strap = _to_square(np.asarray(iron, dtype='f4') / 255.0, size)
    rivet = _to_square(np.asarray(rivets, dtype='f4') / 255.0, size)
    v, u = np.mgrid[0:size, 0:size].astype('f4')
    px, py = u / size * aspect, v / size
    planks = 5
    column = np.floor(px / (aspect / planks)).astype(int)
    across = px / (aspect / planks) - column
    plank = column * 2 + (py > rng.random(planks)[column]).astype(int)
    tone, ridges = oak_grain(size, rng, plank, across, 6.0, 'y')
    seam = np.minimum(across, 1 - across) * (aspect / planks) * size
    gap = smoothstep(1.0, 5.0, seam)
    wear = np.exp(-(((px - aspect * 0.15) / 0.08) ** 2 + ((py - 0.52) / 0.12) ** 2))
    tone = np.clip(tone + 0.18 * wear - 0.1 * smoothstep(0.8, 1.0, py), 0, 1)
    wood = ramp(tone, [(0.0, (22, 14, 9)), (0.5, (52, 34, 20)), (1.0, (92, 64, 38))])
    height = 0.5 + 0.03 * ridges + 0.25 * gap - 0.4 * blur(cut, 0.8, False) + 0.32 * strap + 0.15 * rivet
    height = blur(height, 0.8, False)
    ao = cavity(height, size / 60.0, 2.2, False)
    wood = wood * (0.45 + 0.55 * gap)[..., None] * (0.7 + 0.3 * ao)[..., None] * (1.0 - 0.55 * cut)[..., None]
    tint = np.array([0.35, 1.0, 0.7], dtype='f4')
    wood = wood + 0.12 * blur(shine, 3.0, False)[..., None] * tint
    iron_rgb = np.array([0.075, 0.075, 0.085], dtype='f4') * (0.85 + 0.3 * fbm(size, rng, 6, 60, 0.8)[..., None]) + 0.18 * rivet[..., None]
    metal = np.clip(strap * 0.85 + rivet, 0, 1)
    colour = mix(wood, iron_rgb, np.clip(strap + 0.6 * rivet, 0, 1)[..., None])
    pulse = 0.55 + 0.45 * fbm(size, rng, 3, 12, 1.0)
    emissive = (blur(shine, 1.0, False) * (1.0 - strap) * (0.7 + 0.5 * pulse))[..., None] * np.array([0.25, 0.95, 0.6], dtype='f4')
    emissive[..., 2] += 0.15 * blur(shine, 1.0, False) * (1.0 - strap)
    rough = mix(np.clip(0.75 - 0.25 * wear, 0.3, 0.95), 0.5, metal)
    return Picture(np.clip(colour, 0, 1), height, strength=1.3, ao=ao, roughness=rough, metallic=metal, emissive=np.clip(emissive, 0, 1), wrap=False)


def sign_eye(size: int) -> Picture:
    """The shop's hanging sign (0.85 wide to 1 high): a gold open hand with an open eye in its palm, on a deep violet board in a pale border; paint crazed and flaking."""
    rng = seeded('sign_eye')
    aspect = EYE_ASPECT
    ss = 2
    width = round(size * aspect)
    unit = size * ss
    paint = Image.new('RGB', (width * ss, unit), (30, 22, 56))
    pen = ImageDraw.Draw(paint)
    px = width * ss
    # a night sky shading to violet, stars
    for row in range(unit):
        t = row / unit
        pen.line([(0, row), (px, row)], fill=(int(24 + 40 * t), int(18 + 14 * t), int(52 + 40 * t)))
    for _ in range(26):
        sx, sy = rng.random() * px, rng.random() * unit * 0.8
        pen.ellipse([sx - ss * 1.5, sy - ss * 1.5, sx + ss * 1.5, sy + ss * 1.5], fill=(222, 214, 170))
    gold, shade = (214, 170, 78), (150, 108, 44)
    cx = px * 0.5
    # the palm and the five fingers, drawn as stout tapering strokes
    palm = [(cx - unit * 0.17, unit * 0.78), (cx - unit * 0.2, unit * 0.58), (cx - unit * 0.17, unit * 0.44), (cx + unit * 0.17, unit * 0.44), (cx + unit * 0.21, unit * 0.58),
            (cx + unit * 0.15, unit * 0.78)]
    pen.polygon(palm, fill=gold)
    for dx, tip, lean in ((-0.15, 0.22, -0.05), (-0.075, 0.15, -0.02), (0.0, 0.12, 0.0), (0.075, 0.16, 0.02), (0.15, 0.24, 0.05)):
        pen.polygon([(cx + dx * unit - unit * 0.032, unit * 0.46), (cx + (dx + lean) * unit - unit * 0.026, unit * tip), (cx + (dx + lean) * unit + unit * 0.026, unit * tip),
                     (cx + dx * unit + unit * 0.032, unit * 0.46)], fill=gold)
        pen.line([(cx + (dx + lean) * unit, unit * tip), (cx + dx * unit, unit * 0.46)], fill=shade, width=ss * 2)
    pen.polygon([(cx - unit * 0.17, unit * 0.64), (cx - unit * 0.34, unit * 0.52), (cx - unit * 0.3, unit * 0.46), (cx - unit * 0.12, unit * 0.54)], fill=gold)
    pen.rectangle([cx - unit * 0.14, unit * 0.78, cx + unit * 0.12, unit * 0.9], fill=(70, 40, 90))
    # the open eye in the palm
    ex, ey = cx + unit * 0.0, unit * 0.6
    eye = [(ex - unit * 0.14, ey), (ex - unit * 0.07, ey - unit * 0.07), (ex + unit * 0.07, ey - unit * 0.07), (ex + unit * 0.14, ey), (ex + unit * 0.07, ey + unit * 0.07),
           (ex - unit * 0.07, ey + unit * 0.07)]
    pen.polygon(eye, fill=(240, 232, 214), outline=(40, 24, 24))
    pen.ellipse([ex - unit * 0.055, ey - unit * 0.055, ex + unit * 0.055, ey + unit * 0.055], fill=(60, 170, 120))
    pen.ellipse([ex - unit * 0.025, ey - unit * 0.025, ex + unit * 0.025, ey + unit * 0.025], fill=(14, 10, 18))
    for k in range(9):
        a = math.pi * (1.1 + 0.8 * k / 8)
        pen.line([(ex + unit * 0.15 * math.cos(a) * 0.9, ey + unit * 0.15 * math.sin(a)), (ex + unit * 0.2 * math.cos(a), ey + unit * 0.2 * math.sin(a) - unit * 0.02)], fill=(40, 24, 24), width=ss * 2)
    frame = 0.04
    border = Image.new('L', paint.size, 0)
    bp = ImageDraw.Draw(border)
    bp.rectangle([0, 0, px, unit], fill=255)
    bp.rectangle([frame * unit, frame * unit, (aspect - frame) * unit, (1 - frame) * unit], fill=0)
    paint.paste((196, 186, 160), (0, 0), border)
    return _weathered(size, aspect, rng, paint, ss)


def roundel_glass(size: int) -> Picture:
    """Bottle-glass roundels in lead, 0.6 m to the tile: a grid of thick discs each catching the light at its own angle, in a pale green and blue glass."""
    rng = seeded('roundel_glass')
    cells = 5
    cell = size / cells
    y, x = np.mgrid[0:size, 0:size].astype('f4') + 0.5
    row = (np.floor(y / cell)).astype(int)
    off = (row % 2) * 0.5 * cell
    xs = (x + off) % size
    col = np.floor(xs / cell).astype(int)
    fx = (xs / cell) % 1.0 - 0.5
    fy = (y / cell) % 1.0 - 0.5
    r = np.hypot(fx, fy)
    inside = r < 0.43
    boss = np.exp(-(r / 0.08) ** 2)
    ring = np.exp(-(((r - 0.32) / 0.07) ** 2))
    tone = rng.uniform(0.0, 1.0, (cells, cells))[row % cells, col % cells]
    glass = ramp(tone, [(0.0, (60, 110, 100)), (0.5, (70, 120, 130)), (1.0, (90, 120, 80))]) * (0.75 + 0.25 * ring[..., None] + 0.3 * boss[..., None])
    lead = np.array([0.17, 0.17, 0.19], dtype='f4') * (0.8 + 0.4 * fbm(size, rng, 10, 60, 0.6)[..., None])
    colour = np.where(inside[..., None], glass, lead)
    height = np.where(inside, 0.6 * boss + 0.3 * ring + 0.2 * (0.43 - r), 0.7)
    rough = np.where(inside, 0.08, 0.55)
    metal = np.where(inside, 0.0, 0.85)
    return Picture(np.clip(colour, 0, 1), blur(height, 0.8), strength=2.0, roughness=rough, metallic=metal)


def _label(size: int, name: str, spiky: bool) -> Picture:
    """A scrap of parchment with rows of handwriting that are not letters: round and even, or angular, tall and slanted."""
    rng = seeded(name)
    aspect = LABEL_ASPECT
    sketch = Sketch(size, aspect)
    ink = sketch.mask()
    rows = 5 if not spiky else 4
    for r in range(rows):
        y = 0.2 + r * (0.6 / rows)
        x = 0.1
        while x < aspect - 0.12:
            step = rng.uniform(0.03, 0.05) if not spiky else rng.uniform(0.04, 0.07)
            if spiky:
                top = y - rng.uniform(0.07, 0.12)
                sketch.line(ink, [(x, y), (x + step * 0.4, top), (x + step, y + 0.01)], 0.008)
            else:
                sketch.line(ink, [(x, y), (x + step * 0.3, y - 0.035), (x + step * 0.6, y), (x + step, y - 0.02)], 0.009)
            x += step + (0.01 if not spiky else 0.02)
    cover = np.clip(sketch.field(ink), 0.0, 1.0)
    from openglcontext_towns.heroes.artwork_relief import _to_square
    mark = _to_square(cover, size)
    v, u = np.mgrid[0:size, 0:size].astype('f4') / size
    fibre = fbm(size, rng, 4, 60, 0.9)
    paper = np.array([0.80, 0.72, 0.55], dtype='f4') * (0.9 + 0.1 * fibre[..., None])
    stain = smoothstep(0.5, 0.9, 0.5 + 0.4 * fbm(size, rng, 2, 8, 1.0))
    paper = paper * (1.0 - 0.25 * stain[..., None])
    edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    paper = paper * (0.65 + 0.35 * smoothstep(0.0, 0.06, edge))[..., None]
    ink_rgb = np.array([0.07, 0.04, 0.12] if spiky else [0.12, 0.08, 0.05], dtype='f4')
    colour = mix(paper, ink_rgb, np.clip(mark * 0.95, 0, 1)[..., None])
    height = 0.5 - 0.1 * mark + 0.03 * fibre
    return Picture(np.clip(colour, 0, 1), blur(height, 0.6, False), strength=0.8, roughness=0.9, wrap=False)


def label_neat(size: int) -> Picture:
    """A jar label in the shopkeeper's round, even hand."""
    return _label(size, 'label_neat', False)


def label_spiky(size: int) -> Picture:
    """A jar label in a tall, angular hand that is not the shopkeeper's, in violet-black ink."""
    return _label(size, 'label_spiky', True)
