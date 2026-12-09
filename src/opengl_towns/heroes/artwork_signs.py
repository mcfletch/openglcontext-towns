"""The inn sign, painted on weathered boards, and the parchment notices of the jobs board."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from opengl_towns.heroes.artwork_beasts import BEASTS, render_beast
from opengl_towns.heroes.artwork_core import (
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
from opengl_towns.heroes.artwork_figures import FIGURES
from opengl_towns.heroes.artwork_surfaces import oak_grain

__all__ = ['sign_wyrm', 'notice']

Array = np.ndarray

SIGN_ASPECT = 0.9 / 0.7
NOTICE_ASPECT = 0.72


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


def _sketch_wolf(sketch: Sketch, mask: Image.Image, box: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = box
    height = round((y1 - y0) * sketch.height)
    layers = render_beast(BEASTS['wolf'], height, 2.0 / 3.0, ss=2, mark_width=0.5)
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
    return
    fill = np.zeros(label.shape, dtype=np.uint8)
    fill[covered] = 150
    mask.paste(Image.fromarray(fill), (left, top), Image.fromarray(fill))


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
    for k, (dx, dy) in enumerate(((0.07, -0.06), (0.11, -0.025), (0.08, 0.0), (0.135, 0.015))):
        c = (x1 - 0.1 + dx - 0.02, y1 + dy - 0.012)
        sketch.ellipse(mask, c, 0.026, 0.026, value=255)
        sketch.ellipse(mask, c, 0.019, 0.019, value=0)
        sketch.line(mask, [(c[0] - 0.008, c[1]), (c[0] + 0.008, c[1])], 0.002)
        del k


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
    unit = 1.0
    # heading and its rules
    _script_row(sketch, ink, 0.16, w - 0.16, 0.095, 0.034, rng, 0.0042)
    sketch.line(ink, [(0.1, 0.125), (w - 0.1, 0.125)], 0.003)
    sketch.line(ink, [(0.1, 0.135), (w - 0.1, 0.135)], 0.0015)
    box = (0.14, 0.145, w - 0.14, 0.42)
    drawn = {'a': _sketch_wolf, 'b': _sketch_tower, 'c': _sketch_coins}[variant]
    drawn(sketch, ink, box)
    y = 0.44
    row = 0
    while y < 0.86:
        indent = 0.05 if row % 6 == 0 else 0.0
        end = w - 0.1 - (rng.uniform(0.0, 0.12) if row % 6 == 5 else 0.0)
        _script_row(sketch, ink, 0.1 + indent, end, y, 0.014, rng, 0.0017)
        y += 0.034
        row += 1
    if variant == 'a':
        _scribble(sketch, ink, (w * 0.45, 0.935), rng)
        sketch.ellipse(ink, (w * 0.84, 0.95), 0.012, 0.008, value=200)
    elif variant == 'b':
        _seal(sketch, wax, (w * 0.5, 0.925), 0.052, rng)
    else:
        _seal(sketch, wax, (w * 0.28, 0.92), 0.046, rng)
        _scribble(sketch, ink, (w * 0.5, 0.94), rng)
    del unit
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
    height = 0.5 * crumple + 0.02 * fibre - 0.25 * fold + 0.05 * ink_a + 0.45 * wax_a * (1.0 + 0.0 * fibre)
    height = height + 0.2 * wax_a * np.exp(-((np.hypot(u - 0.5, v - 0.5)) / 0.4) ** 2) * 0.0
    ao = cavity(height, size / 50.0, 1.2, False)
    rough = np.clip(0.88 - 0.08 * ink_a - 0.4 * wax_a, 0.3, 1.0)
    return Picture(np.clip(colour * (0.85 + 0.15 * ao[..., None]), 0, 1), height, strength=0.7, ao=ao, roughness=rough, wrap=False)


def sign_wyrm(size: int) -> Picture:
    """A hanging sign of weathered boards: a green and gold wyrm asleep round a cask, a blank banner, a pale border."""
    rng = seeded('sign_wyrm')
    aspect = SIGN_ASPECT
    ss = 2
    width = round(size * aspect)
    paint = Image.new('RGB', (width * ss, size * ss), (0, 0, 0))
    pen = ImageDraw.Draw(paint)
    unit = size * ss

    def px(x: float, y: float) -> tuple[float, float]:
        return x * unit, y * unit

    pen.rectangle([0, 0, width * ss, size * ss], fill=(30, 52, 86))
    # ground of the field: a darker lower third
    pen.rectangle([px(0, 0.78)[0], px(0, 0.78)[1], width * ss, size * ss], fill=(26, 44, 74))
    # the wyrm and cask
    pixels = round(1.2 * size)
    layers = render_beast(FIGURES['wyrm_cask'], pixels, 2.0 / 3.0, ss=ss, mark_width=0.7, seed=4)
    label = layers.label
    dyes = {'body': (66, 124, 66), 'tail': (66, 124, 66), 'neck': (66, 124, 66), 'head': (74, 134, 70), 'crest': (216, 170, 58),
            'cask': (128, 74, 40), 'hoop': (44, 44, 50), 'eyelid': (20, 30, 20)}
    table = np.array([dyes.get(p.kind, (66, 124, 66)) for p in FIGURES['wyrm_cask'].parts] + [(0, 0, 0)], dtype='u1')
    rgb = table[label]
    covered = label >= 0
    edge = np.zeros(label.shape, dtype=bool)
    edge[:, :-1] |= label[:, :-1] != label[:, 1:]
    edge[:-1, :] |= label[:-1, :] != label[1:, :]
    rgb[(layers.marks > 0)] = (222, 178, 66)
    rgb[edge & covered] = (22, 26, 24)
    outer = np.zeros(label.shape, dtype=bool)
    for shift_axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        outer |= np.roll(covered, step, axis=shift_axis)
    outer &= ~covered
    rgb[outer] = (18, 22, 24)
    mask = Image.fromarray(((covered | outer) * 255).astype('u1'))
    left = round(width * ss / 2 - label.shape[1] / 2)
    top = round(size * ss * 0.43 - label.shape[0] / 2)
    paint.paste(Image.fromarray(rgb), (left, top), mask)
    # a banner across the foot, its ends notched, with marks that are not letters
    by0, by1 = 0.8, 0.94
    wb = aspect
    banner = [px(wb * 0.12, by0), px(wb * 0.88, by0), px(wb * 0.82, (by0 + by1) / 2), px(wb * 0.88, by1), px(wb * 0.12, by1),
              px(wb * 0.18, (by0 + by1) / 2)]
    pen.polygon(banner, fill=(222, 208, 168))
    pen.line([*banner, banner[0]], fill=(40, 30, 22), width=ss * 2)
    sk = Sketch(size, aspect, ss)
    ink = sk.mask()
    _script_row(sk, ink, wb * 0.24, wb * 0.76, 0.884, 0.03, rng, 0.0045)
    paint.paste((52, 36, 26), (0, 0), ink)
    # a pale border painted round the board, with a thin gold line inside it
    frame = 0.04
    for inset, colour in ((0.0, (222, 210, 174)), (frame, (30, 52, 86))):
        pass
    border = Image.new('L', paint.size, 0)
    bp = ImageDraw.Draw(border)
    bp.rectangle([0, 0, width * ss, size * ss], fill=255)
    bp.rectangle([px(frame, frame)[0], px(frame, frame)[1], px(aspect - frame, 1 - frame)[0], px(aspect - frame, 1 - frame)[1]], fill=0)
    paint.paste((222, 210, 174), (0, 0), border)
    pen.rectangle([px(frame + 0.006, frame + 0.006)[0], px(frame + 0.006, frame + 0.006)[1],
                   px(aspect - frame - 0.006, 1 - frame - 0.006)[0], px(aspect - frame - 0.006, 1 - frame - 0.006)[1]],
                  outline=(206, 162, 60), width=ss * 3)
    colour = _square(paint, size)
    # weathered boards under the paint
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
    near_edge = 1.0 - smoothstep(0.0, 0.16, np.minimum(np.minimum(u, 1 - u * 0 - 0.0 * u), 1.0))
    wear = 0.6 * smoothstep(0.0, 0.25, np.minimum(np.minimum(u * aspect, aspect - u * aspect), np.minimum(v, 1 - v)) * -1 + 0.25)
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
    del near_edge
    return Picture(np.clip(out * (0.75 + 0.25 * ao[..., None]), 0, 1), height, strength=1.1, ao=ao, roughness=rough, wrap=False)
