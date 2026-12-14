"""Carved oak: the six bas-relief beasts, the rune and knot band and the warded door."""
from __future__ import annotations

import numpy as np
from PIL import Image

from openglcontext_towns.heroes.artwork_beasts import BEASTS, BeastLayers, render_beast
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
)
from openglcontext_towns.heroes.artwork_surfaces import oak_grain

__all__ = ['relief_beast', 'relief_band', 'door_glyphs']

Array = np.ndarray

_CARVED_OAK = [(0.0, (30, 17, 8)), (0.4, (66, 40, 20)), (0.75, (104, 68, 36)), (1.0, (150, 104, 60))]


def _to_square(field: Array, size: int, soften: float = 0.0) -> Array:
    """A float field drawn at some other size, area-averaged to ``size`` square."""
    image = Image.fromarray(field.astype('f4'), mode='F').resize((size, size), Image.Resampling.BOX)
    out = np.asarray(image, dtype='f4')
    return blur(out, soften, wrap=False) if soften else out


def _edges(label: Array) -> Array:
    """1 where a pixel differs from its neighbour to the right or below."""
    edge = np.zeros(label.shape, dtype='f4')
    edge[:, :-1] += label[:, :-1] != label[:, 1:]
    edge[:-1, :] += label[:-1, :] != label[1:, :]
    return np.clip(edge, 0, 1)


def _wood(size: int, rng: np.random.Generator, axis: str, rings: float, wrap: bool = False) -> tuple[Array, Array]:
    """Grain tone and ridge height for one board running along ``axis``."""
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    across = x if axis == 'y' else y
    plank = np.zeros((size, size), dtype=int)
    return oak_grain(size, rng, plank, across, rings, axis)


def _carved_colour(tone: Array, height: Array, size: int, ao: Array, extra_dark: Array | None = None) -> Array:
    """Dark oak darkened in the cuts and polished pale on the raised edges that hands have worn."""
    colour = ramp(tone * 0.9, _CARVED_OAK)
    convex = np.clip((height - blur(height, size / 110.0, False)) * 7.0, 0.0, 1.0)
    shade = (0.45 + 0.55 * ao) * (0.5 + 0.6 * smoothstep(0.15, 0.8, height))
    colour = colour * shade[..., None]
    colour = colour + convex[..., None] * np.array([0.2, 0.15, 0.09], dtype='f4')
    if extra_dark is not None:
        colour = colour * (1.0 - extra_dark)[..., None]
    return np.clip(colour, 0, 1)


def _braid(size: int, aspect: float, strip: tuple[float, float, float, float], vertical: bool) -> Array:
    """Height of a two-strand braid in the rectangle ``strip`` (x0, y0, x1, y1 in picture units).

    The strands run along the strip's long side and cross where their paths meet, each passing over the other in turn.
    """
    x0, y0, x1, y1 = strip
    v, u = np.mgrid[0:size, 0:size].astype('f4')
    px = (u + 0.5) / size * aspect
    py = (v + 0.5) / size
    along = py if vertical else px
    across = px if vertical else py
    low, high = (x0, x1) if vertical else (y0, y1)
    start, stop = (y0, y1) if vertical else (x0, x1)
    centre = (low + high) / 2
    half = (high - low) / 2
    wavelength = (high - low) * 1.9
    weave = np.sin(2 * np.pi * (along - start) / wavelength)
    amp = half * 0.5
    width = half * 0.42
    in_strip = (along >= start) & (along <= stop) & (across >= low) & (across <= high)
    d_a = np.abs(across - (centre + amp * weave)) - width
    d_b = np.abs(across - (centre - amp * weave)) - width
    h_a = np.sqrt(np.clip(1.0 - ((d_a + width) / width) ** 2, 0, 1))
    h_b = np.sqrt(np.clip(1.0 - ((d_b + width) / width) ** 2, 0, 1))
    crossing = np.round(2.0 * (along - start) / wavelength).astype(int)
    a_over = crossing % 2 == 0
    groove = 3.5 / size
    over_h = np.where(a_over, h_a, h_b)
    over_d = np.where(a_over, d_a, d_b)
    under_h = np.where(a_over, h_b, h_a) * smoothstep(0.0, groove, over_d)
    return np.where(in_strip, np.maximum(over_h, under_h), 0.0).astype('f4')


def _frame(size: int, aspect: float) -> tuple[Array, Array]:
    """Height of a panel frame (two bars round a braid, a boss in each corner) and the coverage of the frame."""
    v, u = np.mgrid[0:size, 0:size].astype('f4')
    px = (u + 0.5) / size * aspect
    py = (v + 0.5) / size
    d = np.minimum(np.minimum(px, aspect - px), np.minimum(py, 1.0 - py))
    bar_w = 0.012
    outer = np.sqrt(np.clip(1.0 - ((d - bar_w) / bar_w) ** 2, 0, 1))
    inner_c = 0.088
    inner = np.sqrt(np.clip(1.0 - ((d - inner_c) / bar_w) ** 2, 0, 1))
    height = 0.9 * np.maximum(outer, inner)
    cover = np.where(d < inner_c + bar_w, 1.0, 0.0).astype('f4')
    braids = np.zeros((size, size), dtype='f4')
    edge = 2 * bar_w
    reach = inner_c - bar_w
    for vertical, rect in (
            (False, (reach, edge, aspect - reach, reach)),
            (False, (reach, 1.0 - reach, aspect - reach, 1.0 - edge)),
            (True, (edge, reach, reach, 1.0 - reach)),
            (True, (aspect - reach, reach, aspect - edge, 1.0 - reach))):
        braids = np.maximum(braids, _braid(size, aspect, rect, vertical))
    # a round boss, ringed, in each corner
    corner = np.minimum(px, aspect - px)
    corner_y = np.minimum(py, 1.0 - py)
    r = np.hypot(corner - 0.05, corner_y - 0.05)
    boss = np.sqrt(np.clip(1.0 - (r / 0.034) ** 2, 0, 1)) * (r < 0.034)
    ring = np.exp(-((r - 0.044) / 0.005) ** 2) * 0.6
    height = np.maximum(height, 0.75 * braids * (d < inner_c))
    height = np.maximum(height, np.maximum(0.9 * boss, ring) * ((corner < 0.1) & (corner_y < 0.1)))
    return height.astype('f4'), cover


def relief_beast(size: int, name: str) -> Picture:
    """A framed panel 2 wide by 3 high with beast ``name`` raised from a punched field."""
    rng = seeded('relief_' + name)
    aspect = 2.0 / 3.0
    beast = BEASTS[name]
    layers: BeastLayers = render_beast(beast, size, aspect, scale=0.8, ss=2, mark_width=0.7)
    levels = np.array([p.level for p in beast.parts] + [0.0], dtype='f4')
    covered = (layers.label >= 0).astype('f4')
    level_map = levels[layers.label] * covered
    cover = _to_square(covered, size)
    raw = _to_square(level_map, size)
    sharp = blur(raw, 1.6, False) / (blur(cover, 1.6, False) + 1e-3)
    soft = blur(raw, size / 60.0, False) / (blur(cover, size / 60.0, False) + 1e-3)
    silhouette = smoothstep(0.02, 0.55, blur(cover, 2.2, False))
    beast_h = (0.3 + 0.62 * (0.55 * sharp + 0.45 * soft)) * silhouette
    outline = _to_square(_edges(layers.label), size)
    cuts = np.clip(blur(outline, 0.8, False) * 3.0, 0, 1)
    marks = np.clip(blur(_to_square(layers.marks.astype('f4') / 255.0, size), 0.7, False) * 1.8, 0, 1)
    # the field is recessed and punched with a lattice of small round pits
    v, u = np.mgrid[0:size, 0:size].astype('f4')
    px = u / size * aspect
    py = v / size
    pitch = 0.03
    pit_d = np.hypot((px % pitch) - pitch / 2, (py % pitch) - pitch / 2)
    pits = np.clip(1.0 - pit_d / (pitch * 0.2), 0, 1)
    tone, ridges = _wood(size, rng, 'y', 7.0)
    field = 0.2 + 0.015 * ridges - 0.07 * pits + 0.02 * blur(fbm(size, rng, 3, 20, 1.2), 1.5, False)
    frame_h, frame_cover = _frame(size, aspect)
    height = mix(field, beast_h, silhouette)
    height = np.where(frame_cover > 0, np.maximum(frame_h, 0.2), height)
    height = height - 0.22 * cuts * (frame_cover == 0) - 0.09 * marks
    height = blur(height, 0.6, False) + 0.012 * ridges
    ao = cavity(height, size / 70.0, 2.4, False)
    pit_dark = 0.35 * pits * (cover < 0.5) * (frame_cover == 0)
    colour = _carved_colour(tone, height, size, ao, np.clip(pit_dark + 0.3 * cuts * (frame_cover == 0), 0, 1))
    rough = np.clip(0.62 - 0.22 * smoothstep(0.5, 0.95, height) + 0.15 * (1 - ao), 0.3, 0.9)
    return Picture(np.clip(colour, 0, 1), height, strength=1.6, ao=ao, roughness=rough, wrap=False)


def _tile_rune_row(size: int, centre: float, count: int, rng: np.random.Generator, height: float) -> Array:
    """A mask (0 to 1) of ``count`` rune-like marks in a row at ``centre`` (tile fractions) across the whole tile."""
    sketch = Sketch(size, 1.0)
    mask = sketch.mask()
    step = 1.0 / count
    for i in range(count):
        strokes = rune_strokes(int(rng.integers(0, 12)))
        x0 = (i + 0.2) * step
        w = step * 0.55
        for stroke in strokes:
            pts = [(x0 + sx * w, centre - height / 2 + sy * height) for sx, sy in stroke]
            sketch.line(mask, pts, 0.018)
    return sketch.field(mask)


def relief_band(size: int) -> Picture:
    """A strip of runes above and a braid of knotwork below, each between bars, one metre to the tile."""
    rng = seeded('relief_band')
    tone, ridges = _wood(size, rng, 'x', 8.0)
    v, u = np.mgrid[0:size, 0:size].astype('f4') / size
    seam = np.minimum(np.minimum(v, 1.0 - v), np.abs(v - 0.5))
    bar = np.sqrt(np.clip(1.0 - (seam / 0.03) ** 2, 0, 1))
    runes = _tile_rune_row(size, 0.25, 8, rng, 0.28)
    # braid strip below the middle bar, wrapping in x because its wavelength divides the tile
    amp, wave = 0.085, 1.0 / 4.0
    weave = np.sin(2 * np.pi * u / wave)
    width = 0.06
    d_a = np.abs(v - (0.75 + amp * weave))
    d_b = np.abs(v - (0.75 - amp * weave))
    h_a = np.sqrt(np.clip(1.0 - (d_a / width) ** 2, 0, 1))
    h_b = np.sqrt(np.clip(1.0 - (d_b / width) ** 2, 0, 1))
    crossing = np.round(2.0 * u / wave).astype(int)
    a_over = crossing % 2 == 0
    over_h = np.where(a_over, h_a, h_b)
    over_d = np.where(a_over, d_a, d_b) - width
    under_h = np.where(a_over, h_b, h_a) * smoothstep(0.0, 0.012, over_d)
    braid = np.maximum(over_h, under_h) * (np.abs(v - 0.75) < 0.17)
    height = 0.3 + 0.012 * ridges + 0.6 * bar + 0.45 * braid - 0.22 * runes * (1 - bar)
    height = np.maximum(height, 0.9 * bar)
    height = blur(height, 0.7)
    ao = cavity(height, size / 60.0, 2.4)
    colour = _carved_colour(tone, height, size, ao)
    rough = np.clip(0.62 - 0.2 * smoothstep(0.5, 0.9, height) + 0.15 * (1 - ao), 0.3, 0.9)
    return Picture(np.clip(colour, 0, 1), height, strength=1.4, ao=ao, roughness=rough)


def _ward_glyph(sketch: Sketch, mask: Image.Image, centre: tuple[float, float], radius: float, rng: np.random.Generator,
                width: float) -> None:
    """A circular ward: two rings, a ring of rune marks between them and a six-pointed star round an eye."""
    cx, cy = centre
    for r in (radius, radius * 0.78, radius * 0.4):
        points = [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 72)]
        sketch.line(mask, points, width)
    for i in range(14):
        a = 2 * np.pi * i / 14
        mid = radius * 0.89
        for stroke in rune_strokes(i + int(rng.integers(0, 4))):
            pts = []
            for sx, sy in stroke:
                local_r = mid + (sy - 0.5) * radius * 0.16
                local_a = a + (sx - 0.5) * 0.14
                pts.append((cx + local_r * np.cos(local_a), cy + local_r * np.sin(local_a)))
            sketch.line(mask, pts, width * 0.7)
    star = []
    for i in range(6):
        a = np.pi * i / 3 - np.pi / 2
        star.append((cx + radius * 0.76 * np.cos(a), cy + radius * 0.76 * np.sin(a)))
    for tri in ((0, 2, 4, 0), (1, 3, 5, 1)):
        sketch.line(mask, [star[i] for i in tri], width)
    sketch.ellipse(mask, (cx, cy), radius * 0.13, radius * 0.07)
    for k in range(8):
        a = 2 * np.pi * k / 8
        sketch.line(mask, [(cx + radius * 0.2 * np.cos(a), cy + radius * 0.2 * np.sin(a)),
                           (cx + radius * 0.33 * np.cos(a), cy + radius * 0.33 * np.sin(a))], width * 0.8)


def door_glyphs(size: int) -> Picture:
    """An oak door leaf of vertical planks with three iron straps, a carved ward at head height and runes down the stiles."""
    rng = seeded('door_glyphs')
    aspect = 1.09 / 2.66
    sketch = Sketch(size, aspect)
    cuts = sketch.mask()
    iron = sketch.mask()
    rivets = sketch.mask()
    # one ward at head height, small runes down both stiles, and a ward on the lower panel
    _ward_glyph(sketch, cuts, (aspect * 0.5, 0.31), 0.17, rng, 0.011)
    for side in (0.07, aspect - 0.07):
        for k in range(7):
            y = 0.17 + k * 0.105
            if abs(y - 0.31) < 0.15:
                continue
            for stroke in rune_strokes(int(rng.integers(0, 12))):
                sketch.line(cuts, [(side + (sx - 0.5) * 0.034, y + (sy - 0.5) * 0.05) for sx, sy in stroke], 0.0045)
    for y in (0.12, 0.5, 0.88):
        sketch.polygon(iron, [(0.0, y - 0.022), (aspect, y - 0.022), (aspect, y + 0.022), (0.0, y + 0.022)], smooth=False)
        # the strap ends in a fleur: a diamond on the hinge side
        sketch.polygon(iron, [(aspect * 0.80, y), (aspect * 0.86, y - 0.04), (aspect * 0.93, y), (aspect * 0.86, y + 0.04)], smooth=False)
        for i in range(int(aspect / 0.045)):
            sketch.ellipse(rivets, ((i + 0.5) * 0.045 + (aspect - int(aspect / 0.045) * 0.045) / 2, y), 0.008, 0.008)
    cut = _to_square(np.asarray(cuts, dtype='f4') / 255.0, size)
    strap = _to_square(np.asarray(iron, dtype='f4') / 255.0, size)
    rivet = _to_square(np.asarray(rivets, dtype='f4') / 255.0, size)
    v, u = np.mgrid[0:size, 0:size].astype('f4')
    px = u / size * aspect
    py = v / size
    planks = 4
    column = np.floor(px / (aspect / planks)).astype(int)
    across = px / (aspect / planks) - column
    plank = column * 2 + (py > rng.random(planks)[column]).astype(int)
    tone, ridges = oak_grain(size, rng, plank, across, 6.0, 'y')
    seam = np.minimum(across, 1 - across) * (aspect / planks) * size
    gap = smoothstep(1.0, 4.5, seam)
    # hands wear the door pale at latch height; boots scuff its foot
    handle = np.exp(-(((px - aspect * 0.84) / 0.07) ** 2 + ((py - 0.58) / 0.09) ** 2))
    scuff = smoothstep(0.82, 1.0, py) * (0.6 + 0.4 * fbm(size, rng, 6, 40, 0.5))
    tone = np.clip(tone + 0.2 * handle - 0.12 * scuff, 0, 1)
    height = 0.45 + 0.02 * ridges + 0.25 * gap - 0.35 * blur(cut, 0.8, False) + 0.3 * strap + 0.12 * rivet
    height = blur(height, 0.8, False)
    ao = cavity(height, size / 60.0, 2.2, False)
    wood = _carved_colour(tone, height, size, ao)
    wood = wood * (0.5 + 0.5 * gap)[..., None]
    iron_rgb = np.array([0.1, 0.1, 0.11], dtype='f4') * (0.85 + 0.25 * fbm(size, rng, 6, 60, 0.8)[..., None]) + 0.2 * rivet[..., None]
    rust = np.clip(0.5 + 0.3 * fbm(size, rng, 6, 40, 0.8), 0, 1) * 0.5 * strap
    iron_rgb = iron_rgb + rust[..., None] * np.array([0.14, 0.05, 0.02], dtype='f4')
    colour = mix(wood, iron_rgb, np.clip(strap + 0.6 * rivet, 0, 1)[..., None])
    metal = np.clip(strap * 0.85 + rivet, 0, 1)
    rough = np.clip(0.7 - 0.25 * handle + 0.1 * (1 - ao), 0.3, 0.95)
    rough = mix(rough, 0.5, metal)
    return Picture(np.clip(colour, 0, 1), height, strength=1.3, ao=ao, roughness=rough, metallic=metal, wrap=False)

