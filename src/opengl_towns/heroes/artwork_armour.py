"""The pictures of the keeper's harness and the thief's leathers: dented plate, stitched leather, a faded tabard, an engraved plaque.

``plate_steel`` and the leathers repeat; the tabard, the brass plaque and the runed axe cheek are drawn once over a panel. Each is a
:class:`~opengl_towns.heroes.artwork_core.Picture`, drawn from fixed seeds.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from opengl_towns.heroes.artwork_beasts import BEASTS, render_beast
from opengl_towns.heroes.artwork_core import (
    Picture,
    blur,
    cavity,
    fbm,
    mix,
    rune_strokes,
    scatter_sites,
    seeded,
    smoothstep,
    streaks,
    weighted_voronoi,
    wrap_lines,
)

__all__ = ['plate_steel', 'leather', 'tabard_faded', 'plaque_brass', 'axe_cheek', 'LEATHER_TONES', 'TABARD_ASPECT', 'PLAQUE_ASPECT']

Array = np.ndarray

#: The dyes of the leathers by name: a sun-browned oiled hide, a darker brown and a black that has worn brown at the edges.
LEATHER_TONES: dict[str, tuple[int, int, int]] = {
    'leather_stitched': (92, 56, 30),
    'leather_studded': (62, 38, 24),
    'leather_black': (26, 22, 20),
}

#: Width over height of the tabard's picture and of the brass plaque's.
TABARD_ASPECT = 0.74
PLAQUE_ASPECT = 2.4


def _ellipses(size: int, sites: Array, spread: float) -> Array:
    """A wrap-around field of 0 to 1 soft round marks at the ``x, y, radius`` rows of ``sites`` (radius in pixel units of 1/size)."""
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    out = np.zeros((size, size), dtype='f4')
    for cx, cy, r in sites:
        dx = np.abs(x - cx)
        dy = np.abs(y - cy)
        dx = np.minimum(dx, 1.0 - dx)
        dy = np.minimum(dy, 1.0 - dy)
        d = np.hypot(dx, dy) / max(r, 1e-6)
        out = np.maximum(out, np.exp(-(d * spread) ** 2))
    return out


def plate_steel(size: int) -> Picture:
    """Plate steel in 0.7 m tiles: brushed along x, hand-polished and oiled in patches, scratched, dented and speckled where oil has not reached."""
    rng = seeded('plate_steel')
    brushed = streaks(size, rng, across=size / 9.0, along=3.0, axis='x')
    tone = fbm(size, rng, 2, 7, 1.0)
    polish = smoothstep(0.1, 0.9, 0.5 + 0.35 * fbm(size, rng, 2, 6, 1.2))
    oil = smoothstep(0.3, 1.0, 0.5 + 0.3 * fbm(size, rng, 3, 9, 1.0))
    base = np.array([0.5, 0.52, 0.56], dtype='f4')
    colour = base[None, None] * (1.0 + 0.05 * tone[..., None] + 0.02 * brushed[..., None])
    colour = colour + polish[..., None] * 0.07
    # oil darkens the steel to a warm, glossy brown-black
    colour = mix(colour, np.array([0.3, 0.26, 0.23], dtype='f4')[None, None] * (1.0 + 0.1 * tone[..., None]), (0.5 * oil)[..., None])
    # scratches
    lines = []
    for _ in range(90):
        x0, y0 = rng.random(2) * size
        angle = rng.normal(0.0, 0.5)
        length = rng.uniform(0.02, 0.12) * size
        lines.append([(x0, y0), (x0 + np.cos(angle) * length, y0 + np.sin(angle) * length)])
    scratch = blur(wrap_lines(size, lines, max(1.0, size / 700.0)), 0.6)
    colour = colour + scratch[..., None] * 0.16 * (1.0 - 0.7 * oil[..., None])
    # dents: round, shallow, with a bright rim catching the light
    sites = np.column_stack([rng.random(26), rng.random(26), rng.uniform(0.012, 0.05, 26)])
    dent = _ellipses(size, sites, 1.7)
    rim = np.clip(blur(dent, size / 150.0) - dent, 0.0, 1.0)
    colour = colour * (1.0 - 0.14 * dent[..., None]) + rim[..., None] * 0.1
    # a few specks of rust where oil has not reached
    rust_sites = scatter_sites(rng, [float(r) for r in rng.uniform(0.003, 0.008, 40)], gap=0.6, tries=20)
    rust = _ellipses(size, rust_sites, 1.6) * (1.0 - oil) * smoothstep(0.1, 0.5, 0.5 + 0.5 * fbm(size, rng, 4, 20, 1.0))
    colour = mix(colour, np.array([0.34, 0.2, 0.11], dtype='f4')[None, None], (0.75 * rust)[..., None])
    height = -0.9 * blur(dent, size / 300.0) - 0.4 * scratch + 0.08 * brushed + 0.04 * fbm(size, rng, 30, size / 3.0, 0.3) - 0.2 * rust
    roughness = np.clip(0.44 - 0.2 * polish - 0.14 * oil + 0.12 * scratch + 0.45 * rust + 0.04 * brushed, 0.12, 0.95)
    metallic = np.clip(1.0 - 0.8 * rust, 0.0, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=0.75, ao=np.clip(1.0 - 0.2 * dent, 0, 1), roughness=roughness, metallic=metallic)


def leather(size: int, name: str) -> Picture:
    """Leather in 0.3 m tiles: pebbled grain, a stitched seam down the tile's edge, oil, scuffs and, for the studded hide, rows of domed studs.

    ``name`` is one of :data:`LEATHER_TONES`; the black hide shows brown where it has worn.
    """
    tone = np.array(LEATHER_TONES[name], dtype='f4') / 255.0
    rng = seeded(name)
    sites = rng.random((max(60, size * 3 // 4), 3))
    sites[:, 2] = 0.0
    ident, edge, _ = weighted_voronoi(size, sites)
    cell = rng.uniform(0.0, 1.0, len(sites)).astype('f4')[ident]
    grain = 0.35 + 0.65 * smoothstep(0.0, 2.6 * size / 1024.0 + 0.8, edge)
    patch = fbm(size, rng, 2, 8, 1.0)
    oil = smoothstep(0.45, 0.8, 0.5 + 0.35 * fbm(size, rng, 3, 10, 1.0))
    v, u = (np.mgrid[0:size, 0:size].astype('f4') + 0.5) / size
    d = np.minimum(u, 1.0 - u)
    # wear: a pale scuff along the seams and over the high points of the grain
    wear = smoothstep(0.1, 0.0, d) * (0.5 + 0.5 * fbm(size, rng, 6, 40, 0.8)) * 0.55 + 0.25 * smoothstep(0.3, 0.9, 0.5 + 0.4 * patch) * grain
    black = name == 'leather_black'
    bare = np.array([0.34, 0.22, 0.13] if black else [0.5, 0.34, 0.2], dtype='f4')
    colour = tone[None, None] * (0.86 + 0.1 * cell[..., None] + 0.09 * patch[..., None] - 0.1 * (1.0 - grain)[..., None])
    colour = colour * (1.0 - 0.3 * oil[..., None])
    colour = mix(colour, bare[None, None] * (0.8 + 0.3 * grain[..., None]), np.clip(wear, 0, 0.85)[..., None])
    height = 0.55 * grain + 0.12 * cell + 0.1 * patch
    roughness = np.clip(0.62 - 0.3 * oil + 0.25 * np.clip(wear, 0, 1) - 0.1 * grain, 0.2, 0.95)
    metallic = np.zeros((size, size), dtype='f4')
    ao = np.clip(0.8 + 0.2 * grain, 0, 1)
    # the seam: a pinched fold and a row of waxed-thread stitches on each side of it
    fold = np.exp(-(d / 0.007) ** 2)
    height = height + 0.8 * fold
    colour = colour * (1.0 - 0.45 * fold[..., None])
    stitches = 16.0
    along = (v * stitches) % 1.0
    for centre in (0.026, 0.05):
        reach = np.abs(d - centre)
        thread = (reach < 0.0045) & (along < 0.62) & (d > 0.015)
        shade = 0.85 + 0.15 * np.sin(along * np.pi)
        wax = np.array([0.78, 0.68, 0.5], dtype='f4')[None, None] * shade[..., None]
        colour = np.where(thread[..., None], wax * (0.9 + 0.1 * cell[..., None]), colour)
        height = height + 0.5 * thread
        roughness = np.where(thread, 0.7, roughness)
    ao = ao * (1.0 - 0.35 * fold)
    if name == 'leather_studded':
        pitch = 0.125
        gu = ((u - 0.25) / (pitch * 1.5)) % 1.0
        gv = (v / pitch) % 1.0
        row = (u > 0.2) & (u < 0.8)
        du = (gu - 0.5) * pitch * 1.5
        dv = (gv - 0.5) * pitch
        r = np.hypot(du, dv) / 0.026
        stud = (r < 1.0) & row
        dome = np.sqrt(np.clip(1.0 - r * r, 0, 1))
        iron = np.array([0.34, 0.35, 0.37], dtype='f4')[None, None] * (0.7 + 0.5 * dome[..., None] * (0.7 + 0.3 * cell[..., None]))
        colour = np.where(stud[..., None], iron, colour)
        height = height + 1.1 * dome * stud
        metallic = np.where(stud, 1.0, metallic).astype('f4')
        roughness = np.where(stud, 0.34, roughness)
        ao = ao * np.where((r < 1.35) & (r >= 1.0) & row, 0.6, 1.0)
    return Picture(np.clip(colour, 0, 1), blur(height, 0.4), strength=0.9, ao=ao, roughness=roughness, metallic=metallic)


def _weave(size: int, rng: np.random.Generator, aspect: float) -> tuple[Array, Array]:
    """Weft and warp threads of a plain cloth, and the shade they give; both ``(size, size)``."""
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    pitch = max(2.0, 3.5 * size / 1024.0)
    weft = 0.5 + 0.5 * np.cos(2 * np.pi * y / pitch)
    warp = 0.5 + 0.5 * np.cos(2 * np.pi * x / (pitch / aspect))
    row = np.floor(y / pitch).astype('i4')
    slub = rng.normal(0.0, 0.03, int(row.max()) + 2).astype('f4')[row]
    return 0.82 + 0.12 * weft + 0.06 * warp * (1.0 - weft) + slub, 0.5 * weft + 0.3 * warp


def tabard_faded(size: int) -> Picture:
    """A knight's tabard of sun-faded blue wool with a gold wyvern, a yellowed border, a wine stain, a burn and a frayed hem; drawn once, 0.74 wide for 1 high."""
    rng = seeded('tabard_faded')
    width = round(size * TABARD_ASPECT)
    canvas = Image.new('RGB', (width * 2, size * 2), (62, 84, 124))
    pen = ImageDraw.Draw(canvas)
    unit = size * 2
    # the border, a band of faded ochre with a thin dark line inside it
    inset = 0.05
    for box in ((0, 0, width * 2, inset * unit), (0, unit - inset * unit, width * 2, unit), (0, 0, inset * unit, unit), (width * 2 - inset * unit, 0, width * 2, unit)):
        pen.rectangle(box, fill=(176, 146, 84))
    pen.rectangle((inset * unit, inset * unit, width * 2 - inset * unit, unit - inset * unit), outline=(40, 38, 40), width=max(2, round(unit * 0.006)))
    layers = render_beast(BEASTS['wyvern'], round(size * 0.62), 2.0 / 3.0, ss=2, mark_width=0.6, seed=4)
    covered = layers.label >= 0
    edge = np.zeros(covered.shape, dtype=bool)
    edge[:, :-1] |= layers.label[:, :-1] != layers.label[:, 1:]
    edge[:-1, :] |= layers.label[:-1, :] != layers.label[1:, :]
    rgb = np.zeros(covered.shape + (3,), dtype='u1')
    rgb[covered] = (206, 170, 84)
    rgb[(layers.marks > 0) & covered] = (150, 118, 56)
    rgb[edge & covered] = (44, 36, 30)
    mask = Image.fromarray((covered * 255).astype('u1'))
    left = round(width - covered.shape[1] / 2)
    top = round(unit * 0.52 - covered.shape[0] / 2)
    canvas.paste(Image.fromarray(rgb), (left, top), mask)
    flat = canvas.resize((width, size), Image.Resampling.BOX).resize((size, size), Image.Resampling.BILINEAR)
    colour = np.asarray(flat, dtype='f4') / 255.0
    shade, relief = _weave(size, rng, TABARD_ASPECT)
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    luminance = colour @ np.array([0.3, 0.59, 0.11], dtype='f4')
    faded = colour * 0.72 + luminance[..., None] * 0.28 + np.array([0.04, 0.035, 0.03], dtype='f4')
    # sun has bleached the top and the left, where the tabard faces the door
    sun = smoothstep(0.7, 0.0, y) * 0.35 + smoothstep(0.8, 0.0, x) * 0.12
    faded = mix(faded, np.array([0.72, 0.7, 0.64], dtype='f4')[None, None], sun[..., None] * (0.6 + 0.4 * fbm(size, rng, 3, 20, 1.0)[..., None]))
    # a wine stain, and a burn from a hearth spark
    stain = _ellipses(size, np.array([[0.32, 0.78, 0.07], [0.37, 0.84, 0.035]]), 1.6) * (0.7 + 0.3 * fbm(size, rng, 6, 30, 1.0))
    faded = mix(faded, np.array([0.28, 0.1, 0.11], dtype='f4')[None, None], (0.55 * np.clip(stain, 0, 1))[..., None])
    burn = _ellipses(size, np.array([[0.72, 0.36, 0.012]]), 1.8)
    faded = mix(faded, np.array([0.06, 0.05, 0.045], dtype='f4')[None, None], burn[..., None])
    colour = faded * shade[..., None]
    # the hem: bare warp threads below the cloth
    v = y
    hem = v > 0.965
    threads = 0.5 + 0.5 * np.cos(2 * np.pi * x * size / max(2.0, 3.5 * size / 1024.0 / TABARD_ASPECT) * 0.5)
    frayed = np.array([0.66, 0.6, 0.5], dtype='f4')[None, None] * (0.55 + 0.45 * threads[..., None])
    colour = np.where(hem[..., None], frayed * (0.5 + 0.5 * smoothstep(0.1, 0.4, threads)[..., None]), colour)
    height = relief + 0.2 * luminance - 0.6 * burn
    return Picture(np.clip(colour, 0, 1), blur(height, 0.5, False), strength=0.9, ao=np.clip(0.8 + 0.25 * relief - 0.3 * burn, 0, 1), roughness=1.0, wrap=False)


def plaque_brass(size: int) -> Picture:
    """A brass plate 2.4 wide for 1 high, a wyvern and three lines of rune-like letters engraved into it, green in the corners; drawn once."""
    rng = seeded('plaque_brass')
    wide = round(size * PLAQUE_ASPECT)
    sketch = Image.new('L', (wide * 2, size * 2), 0)
    pen = ImageDraw.Draw(sketch)
    beast = render_beast(BEASTS['wyvern'], round(size * 0.84), 2.0 / 3.0, ss=2, mark_width=0.5, seed=2)
    covered = beast.label >= 0
    sketch.paste(Image.fromarray((covered * 140).astype('u1')), (round(size * 2 * 0.1), round(size * 2 * 0.08)))
    for row, y in enumerate((0.3, 0.52, 0.74)):
        x = 0.62
        for k in range((9, 11, 7)[row]):
            for stroke in rune_strokes(int(rng.integers(0, 12))):
                pts = [(2 * size * (x + 0.045 * sx), 2 * size * (y - 0.07 + 0.14 * sy)) for sx, sy in stroke]
                pen.line(pts, fill=255, width=max(2, round(size * 0.014)))
            x += 0.07 if k % 4 != 3 else 0.12
    engrave = np.asarray(sketch.resize((size, size), Image.Resampling.BOX), dtype='f4') / 255.0
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    brushed = streaks(size, rng, across=size / 12.0, along=3.0, axis='x')
    polish = smoothstep(0.0, 1.0, fbm(size, rng, 2, 5, 1.0) * 0.25 + 0.5)
    corner = np.exp(-((np.minimum(x, 1 - x) / 0.07) ** 2 + (np.minimum(y, 1 - y) / 0.17) ** 2)) * (0.6 + 0.4 * fbm(size, rng, 4, 30, 1.0))
    brass = np.array([0.74, 0.58, 0.26], dtype='f4')
    colour = brass[None, None] * (0.8 + 0.2 * polish[..., None] + 0.05 * brushed[..., None])
    colour = mix(colour, np.array([0.18, 0.4, 0.32], dtype='f4')[None, None], (0.55 * np.clip(corner, 0, 1))[..., None])
    colour = mix(colour, np.array([0.2, 0.14, 0.07], dtype='f4')[None, None], (0.85 * engrave)[..., None])
    rim = np.exp(-(np.minimum(np.minimum(x, 1 - x) / 0.4, np.minimum(y, 1 - y)) / 0.04) ** 2)
    colour = colour * (1.0 - 0.3 * rim[..., None])
    height = -0.7 * blur(engrave, 0.7, False) + 0.3 * rim + 0.05 * brushed
    return Picture(np.clip(colour, 0, 1), height, strength=0.8, ao=np.clip(1.0 - 0.3 * engrave, 0, 1),
                   roughness=np.clip(0.3 + 0.1 * (1 - polish) + 0.3 * engrave + 0.3 * corner, 0.1, 0.95),
                   metallic=np.clip(1.0 - 0.6 * corner, 0.0, 1.0), wrap=False)


def axe_cheek(size: int) -> Picture:
    """The flat of an axe head: steel with a vertical row of runes sunk into it, a rim, a rubbed pale patch round the eye; drawn once, square."""
    rng = seeded('axe_cheek')
    brushed = streaks(size, rng, across=size / 10.0, along=3.0, axis='x')
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    sketch = Image.new('L', (size * 2, size * 2), 0)
    pen = ImageDraw.Draw(sketch)
    for k in range(7):
        for stroke in rune_strokes(k * 5 + 2):
            pts = [(2 * size * (0.4 + 0.2 * sx), 2 * size * (0.12 + 0.105 * k + 0.08 * sy)) for sx, sy in stroke]
            pen.line(pts, fill=255, width=max(2, round(size * 0.02)))
    pen.line([(2 * size * 0.34, 2 * size * 0.07), (2 * size * 0.66, 2 * size * 0.07)], fill=255, width=max(2, round(size * 0.015)))
    pen.line([(2 * size * 0.34, 2 * size * 0.93), (2 * size * 0.66, 2 * size * 0.93)], fill=255, width=max(2, round(size * 0.015)))
    engrave = np.asarray(sketch.resize((size, size), Image.Resampling.BOX), dtype='f4') / 255.0
    rubbed = smoothstep(0.35, 0.1, np.hypot(x - 0.2, y - 0.5)) * (0.6 + 0.4 * fbm(size, rng, 3, 12, 1.0))
    colour = np.array([0.5, 0.52, 0.56], dtype='f4')[None, None] * (1.0 + 0.06 * brushed[..., None]) + rubbed[..., None] * 0.14
    colour = mix(colour, np.array([0.76, 0.6, 0.28], dtype='f4')[None, None], (0.9 * engrave)[..., None])
    nicks = _ellipses(size, np.array([[0.93, 0.3, 0.01], [0.95, 0.62, 0.014], [0.92, 0.8, 0.008]]), 1.6)
    colour = colour * (1.0 - 0.3 * nicks[..., None])
    height = -0.5 * blur(engrave, 0.7, False) + 0.05 * brushed - 0.6 * nicks
    cav = cavity(height, size / 80.0, 1.0, False)
    return Picture(np.clip(colour, 0, 1), height, strength=0.7, ao=cav, roughness=np.clip(0.36 - 0.12 * rubbed + 0.1 * engrave, 0.1, 0.9), metallic=1.0, wrap=False)
