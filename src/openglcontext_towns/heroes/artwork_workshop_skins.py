"""Skins for the workshop's creatures and the stained wood of its tables: fur, feathers, scales, toad hide, chitin, imp hide, an eyeball and a jellyfish bell."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    fbm,
    ramp,
    rune_strokes,
    seeded,
    smoothstep,
    streaks,
    weighted_voronoi,
)

__all__ = ['ws_rug', 'wool', 'ws_tabletop', 'ws_fur', 'ws_feather', 'ws_scales', 'ws_toad', 'ws_chitin', 'ws_imp', 'ws_eyeball', 'ws_jelly', 'ws_runestone']

Array = np.ndarray


def _grid(size: int) -> tuple[Array, Array]:
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    return x / size, y / size


def _wrapped_distance(size: int, cx: float, cy: float) -> Array:
    x, y = _grid(size)
    dx = np.abs(x - cx)
    dy = np.abs(y - cy)
    return np.hypot(np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy))


def _sites(rng: np.random.Generator, per_side: int, jitter: float = 0.8) -> Array:
    """A jittered grid of sites for cells that tile: rows of ``x, y, weight``."""
    k = np.arange(per_side)
    gx, gy = np.meshgrid(k, k)
    x = (gx + 0.5 + rng.uniform(-jitter / 2, jitter / 2, gx.shape)) / per_side
    y = (gy + 0.5 + rng.uniform(-jitter / 2, jitter / 2, gy.shape)) / per_side
    return np.stack([x.ravel() % 1.0, y.ravel() % 1.0, np.zeros(x.size)], axis=1)


def ws_tabletop(size: int) -> Picture:
    """Dark oak boards running along u, scored by knives, with ink blots, scorched rings, wax drops and the ring of a cup; tiles."""
    rng = seeded('ws_tabletop')
    x, y = _grid(size)
    boards = 4
    board = np.floor(y * boards).astype(int)
    seam = ((y + 0.5 / size) * boards) % 1.0
    seam = np.minimum(seam, 1 - seam)
    grain = streaks(size, rng, 3.0, size / 5.0, axis='x') + 0.5 * streaks(size, rng, 9.0, size / 4.0, axis='x')
    tone = rng.uniform(0.85, 1.1, boards)[board]
    base = np.array([0.20, 0.13, 0.08], dtype='f4')
    colour = base[None, None] * (tone * (1.0 + 0.16 * grain))[..., None]
    dirt = fbm(size, rng, 2, 10, 1.0)
    colour *= (0.85 + 0.12 * dirt)[..., None]
    height = 0.35 * grain
    # scores and gaps between boards
    gap = smoothstep(0.012, 0.0, seam)
    colour *= (1.0 - 0.8 * gap)[..., None]
    height -= 1.5 * gap
    for _ in range(30):
        cx, cy = rng.random(2)
        angle = rng.uniform(-0.35, 0.35) + (math.pi / 2 if rng.random() < 0.3 else 0.0)
        length = rng.uniform(0.04, 0.14)
        dx, dy = x - cx, y - cy
        dx -= np.round(dx)
        dy -= np.round(dy)
        along = dx * math.cos(angle) + dy * math.sin(angle)
        across = np.abs(-dx * math.sin(angle) + dy * math.cos(angle))
        cut = (np.abs(along) < length) & (across < 0.0016)
        colour[cut] *= 0.55
        height[cut] -= 0.8
    # ink blots
    ink = np.zeros((size, size), dtype='f4')
    for _ in range(6):
        d = _wrapped_distance(size, *rng.random(2))
        r = rng.uniform(0.012, 0.035)
        ink = np.maximum(ink, smoothstep(r * 1.1, r * 0.6, d + 0.01 * fbm(size, rng, 6, 30, 1.0)))
    colour = colour * (1.0 - ink[..., None]) + np.array([0.025, 0.03, 0.07], dtype='f4') * ink[..., None]
    # scorched rings: a dark disc with a brown halo
    for _ in range(3):
        cx, cy = rng.random(2)
        d = _wrapped_distance(size, cx, cy)
        r = rng.uniform(0.03, 0.06)
        burn = smoothstep(r, r * 0.55, d)
        halo = smoothstep(r * 1.6, r, d) * (1 - burn)
        colour = colour * (1 - 0.6 * halo[..., None]) * (1 - 0.9 * burn[..., None])
        height -= 0.5 * burn
    # cup rings: thin pale-dark circles
    for _ in range(5):
        d = _wrapped_distance(size, *rng.random(2))
        r = rng.uniform(0.02, 0.035)
        ringed = smoothstep(0.003, 0.0, np.abs(d - r))
        colour *= (1.0 - 0.35 * ringed)[..., None]
    # wax drops
    for _ in range(8):
        d = _wrapped_distance(size, *rng.random(2))
        r = rng.uniform(0.006, 0.014)
        drop = smoothstep(r, r * 0.6, d)
        colour = colour * (1 - drop[..., None]) + np.array([0.62, 0.56, 0.42], dtype='f4') * drop[..., None]
        height += 1.2 * drop
    return Picture(np.clip(colour, 0, 1), height, strength=0.55, ao=np.clip(1.0 - 0.5 * gap, 0, 1), roughness=0.62 - 0.25 * ink)


def ws_fur(size: int) -> Picture:
    """Dark brown-grey fur in fine strands, lighter at the tips; tiles."""
    rng = seeded('ws_fur')
    strand = streaks(size, rng, size / 3.0, size / 24.0) + 0.6 * streaks(size, rng, size / 5.0, size / 40.0)
    patch = fbm(size, rng, 2, 8, 1.0)
    tips = np.clip(0.5 + 0.35 * strand, 0, 1)
    base = ramp(tips, [(0.0, (22, 17, 14)), (0.5, (62, 50, 42)), (1.0, (122, 104, 86))])
    colour = base * (0.85 + 0.15 * patch)[..., None]
    return Picture(np.clip(colour, 0, 1), 0.7 * strand, strength=0.8, ao=np.clip(0.55 + 0.35 * tips, 0, 1), roughness=0.92)


def ws_feather(size: int) -> Picture:
    """Black feathers in overlapping rows with a blue and violet sheen along each shaft; tiles."""
    rng = seeded('ws_feather')
    x, y = _grid(size)
    rows = 8
    row = np.floor(y * rows + 0.5)
    u = ((x * 6.0) + 0.5 * (row % 2)) % 1.0
    v = (y * rows + 0.5) % 1.0
    # each feather: a rounded end at the bottom of its cell, a shaft down its middle
    shaft = smoothstep(0.045, 0.0, np.abs(u - 0.5))
    round_end = smoothstep(0.0, 0.18, (1.0 - v) * 0.7 - 0.28 * (u - 0.5) ** 2 * 4.0 + 0.02)
    barbs = streaks(size, rng, size / 6.0, size / 30.0, axis='y')
    sheen = np.clip(0.5 + 0.5 * np.sin((u - 0.5) * 7.0 + v * 2.0), 0, 1)
    dark = np.array([0.045, 0.05, 0.07], dtype='f4')
    blue = np.array([0.10, 0.16, 0.34], dtype='f4')
    violet = np.array([0.20, 0.10, 0.30], dtype='f4')
    colour = dark + (blue * sheen[..., None] + violet * (1 - sheen)[..., None]) * (0.45 * smoothstep(0.1, 0.9, v))[..., None]
    colour = colour * (0.8 + 0.2 * barbs)[..., None]
    colour *= (0.55 + 0.45 * round_end)[..., None]
    colour += shaft[..., None] * 0.04
    height = 0.6 * v - 0.5 * (1 - round_end) + 0.3 * barbs + 0.4 * shaft
    return Picture(np.clip(colour, 0, 1), height, strength=0.6, ao=np.clip(0.5 + 0.5 * round_end, 0, 1), roughness=0.45, metallic=0.1)


def ws_scales(size: int) -> Picture:
    """Diamond-patterned snake scales, bottle green and black with a pale band, each scale ridged along its length; tiles."""
    rng = seeded('ws_scales')
    cells = size // 10
    sites = _sites(rng, max(8, cells // 2), 0.5)
    _, edge, _ = weighted_voronoi(size, sites)
    scale = smoothstep(0.0, size / 80.0 + 1.0, edge)
    x, y = _grid(size)
    diamond = 0.5 + 0.5 * np.sin(2 * math.pi * (x * 3.0 + y * 3.0)) * np.sin(2 * math.pi * (x * 3.0 - y * 3.0))
    tone = np.clip(diamond + 0.15 * fbm(size, rng, 2, 8, 1.0), 0, 1)
    colour = ramp(tone, [(0.0, (14, 22, 14)), (0.45, (28, 62, 34)), (0.8, (96, 112, 52)), (1.0, (150, 150, 90))])
    shade = (0.4 + 0.6 * scale) * (0.9 + 0.2 * streaks(size, rng, size / 4.0, size / 14.0, axis='y'))
    colour = colour * shade[..., None]
    return Picture(np.clip(colour, 0, 1), 0.7 * scale + 0.1 * tone, strength=1.0, ao=np.clip(0.4 + 0.6 * scale, 0, 1), roughness=0.38)


def ws_toad(size: int) -> Picture:
    """Moist olive and brown toad hide with raised warts and darker blotches; tiles."""
    rng = seeded('ws_toad')
    sites = _sites(rng, max(10, size // 14), 0.9)
    _, edge, _ = weighted_voronoi(size, sites)
    wart = smoothstep(0.0, size / 22.0, edge)
    blotch = fbm(size, rng, 2, 7, 1.0)
    tone = np.clip(0.5 + 0.3 * blotch + 0.2 * wart, 0, 1)
    colour = ramp(tone, [(0.0, (30, 24, 14)), (0.4, (74, 70, 32)), (0.75, (118, 108, 56)), (1.0, (150, 128, 74))])
    colour = colour * (0.65 + 0.35 * wart)[..., None]
    return Picture(np.clip(colour, 0, 1), wart + 0.2 * blotch, strength=1.1, ao=np.clip(0.45 + 0.55 * wart, 0, 1), roughness=0.22)


def ws_chitin(size: int) -> Picture:
    """Glossy near-black plates with rust-orange mottling, a spider's body; tiles."""
    rng = seeded('ws_chitin')
    sites = _sites(rng, max(6, size // 40), 0.7)
    _, edge, _ = weighted_voronoi(size, sites)
    plate = smoothstep(0.0, size / 60.0 + 1.0, edge)
    mottle = fbm(size, rng, 3, 14, 1.0)
    tone = np.clip(0.35 + 0.35 * mottle, 0, 1)
    colour = ramp(tone, [(0.0, (12, 8, 8)), (0.55, (34, 20, 16)), (1.0, (110, 52, 22))])
    hair = streaks(size, rng, size / 3.0, size / 28.0)
    colour = colour * (0.5 + 0.5 * plate)[..., None] + 0.04 * np.clip(hair, 0, 1)[..., None]
    return Picture(np.clip(colour, 0, 1), 0.5 * plate + 0.1 * hair, strength=0.7, ao=np.clip(0.5 + 0.5 * plate, 0, 1), roughness=0.3, metallic=0.1)


def ws_imp(size: int) -> Picture:
    """Leathery brick-red hide with wrinkles and a net of dark veins; tiles."""
    rng = seeded('ws_imp')
    sites = _sites(rng, max(6, size // 36), 0.9)
    _, edge, _ = weighted_voronoi(size, sites)
    vein = smoothstep(size / 90.0 + 0.5, 0.0, edge)
    wrinkle = streaks(size, rng, size / 5.0, size / 16.0) + 0.5 * fbm(size, rng, 4, 20, 0.9)
    tone = np.clip(0.5 + 0.25 * wrinkle, 0, 1)
    colour = ramp(tone, [(0.0, (46, 12, 14)), (0.5, (104, 30, 28)), (1.0, (156, 62, 44))])
    colour = colour * (1.0 - 0.45 * vein)[..., None] + vein[..., None] * np.array([0.1, 0.0, 0.04], dtype='f4')
    return Picture(np.clip(colour, 0, 1), 0.5 * wrinkle - 0.8 * vein, strength=0.9, ao=np.clip(1.0 - 0.4 * vein, 0, 1), roughness=0.55)


def ws_eyeball(size: int) -> Picture:
    """An eyeball over a sphere whose pole faces front: a yellowed white with red veins, an amber iris with a slit pupil.

    The picture is drawn once. Along u it goes round the pole and down v it runs from the back (top) to the front pole (bottom).
    """
    rng = seeded('ws_eyeball')
    x, y = _grid(size)
    angle = (1.0 - y) * math.pi
    azimuth = x * 2 * math.pi
    px, py = angle * np.cos(azimuth), angle * np.sin(azimuth)
    radius = angle
    streak = streaks(size, rng, size / 2.5, size / 30.0, axis='y')
    veins = 0.7 * smoothstep(0.9, 1.4, streak) * smoothstep(0.6, 1.2, radius)
    white = np.array([0.62, 0.56, 0.4], dtype='f4')
    colour = white[None, None] * (0.8 + 0.2 * fbm(size, rng, 3, 14, 1.0))[..., None]
    colour = colour * (1.0 - veins[..., None]) + np.array([0.55, 0.06, 0.05], dtype='f4') * veins[..., None]
    iris_r = 0.55
    iris = smoothstep(iris_r, iris_r - 0.05, radius)
    fibres = 0.5 + 0.5 * np.sin(azimuth * 40.0 + 3.0 * fbm(size, rng, 4, 30, 0.8))
    iris_colour = ramp(np.clip(radius / iris_r * 0.7 + 0.25 * fibres, 0, 1), [(0.0, (30, 14, 6)), (0.45, (190, 120, 30)), (0.9, (120, 60, 14)), (1.0, (30, 14, 6))])
    colour = colour * (1 - iris[..., None]) + iris_colour * iris[..., None]
    pupil = smoothstep(0.06, 0.03, np.abs(px)) * smoothstep(0.5, 0.42, np.abs(py))
    colour *= (1.0 - pupil)[..., None]
    return Picture(np.clip(colour, 0, 1), 0.3 * iris - 0.4 * veins + 0.2 * pupil, strength=0.4, ao=1.0, roughness=0.15 + 0.4 * (1 - iris), wrap=True)


def ws_jelly(size: int) -> Picture:
    """A glowing jellyfish bell: violet and sea-green ribs from the crown to the rim, dark between them, bright where the ribs cross a blotch.

    Drawn once over the bell; u goes round the bell and v runs from the rim (bottom) to the crown. It glows.
    """
    rng = seeded('ws_jelly')
    x, y = _grid(size)
    ribs = 0.5 + 0.5 * np.cos(x * 2 * math.pi * 14.0)
    ribs = smoothstep(0.55, 0.95, ribs)
    blotch = np.clip(0.5 + 0.45 * fbm(size, rng, 2, 10, 1.0), 0, 1)
    ring = smoothstep(0.82, 0.95, y) * 0.6
    glow = np.clip(0.18 + 0.7 * ribs * (0.5 + 0.5 * blotch) + 0.4 * ring + 0.1 * blotch, 0, 1)
    colour = ramp(glow, [(0.0, (8, 6, 22)), (0.4, (60, 30, 150)), (0.75, (50, 190, 170)), (1.0, (200, 255, 230))])
    colour = np.where((ribs < 0.15)[..., None], colour * 0.35, colour)
    emissive = colour * 0.9 * (ribs[..., None] * 0.8 + 0.2)
    return Picture(np.clip(colour, 0, 1), 0.4 * ribs, strength=0.3, ao=1.0, roughness=0.2, emissive=np.clip(emissive, 0, 1), wrap=True)



def wool(size: int, name: str, tone: tuple[int, int, int], *, stained: float = 0.5, weave: float = 28.0) -> Picture:
    """Coarse woven cloth in ``tone`` with a fuzz of loose fibre and dark stains from a floor and a table; tiles.

    ``weave`` is the number of threads across the tile and ``stained`` how much of it is stained.
    """
    rng = seeded(name)
    x, y = _grid(size)
    threads = 0.5 + 0.25 * np.sin(2 * math.pi * x * weave) * np.sin(2 * math.pi * y * weave) + 0.15 * np.sin(2 * math.pi * (x + y) * weave * 0.5)
    fuzz = fbm(size, rng, size / 12, size / 2, 0.3)
    patch = fbm(size, rng, 2, 7, 1.0)
    stain = smoothstep(0.9, 1.8, patch + 0.3 * fbm(size, rng, 6, 20, 1.0)) * stained * 0.6
    base = np.array(tone, dtype='f4') / 255.0
    colour = base[None, None] * (0.7 + 0.5 * threads + 0.08 * fuzz)[..., None]
    colour = colour * (1.0 - 0.6 * stain[..., None]) + stain[..., None] * np.array([0.05, 0.035, 0.02], dtype='f4') * 0.6
    return Picture(np.clip(colour, 0, 1), 0.6 * threads + 0.15 * fuzz, strength=0.5, ao=np.clip(0.6 + 0.4 * threads, 0, 1), roughness=1.0)


def ws_rug(size: int) -> Picture:
    """A woven floor rug drawn once on a square: bands of dark red, soot and old gold in a border round a field, worn through to the warp at the middle and stained along one edge."""
    rng = seeded('ws_rug')
    x, y = _grid(size)
    edge = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    bands = np.floor(edge * 14.0).astype(int)
    palette = np.array([(70, 14, 18), (26, 20, 20), (120, 90, 36), (70, 14, 18), (40, 28, 30), (96, 24, 22), (26, 20, 20)], dtype='f4') / 255.0
    colour = palette[np.minimum(bands, len(palette) - 1) % len(palette)]
    diamond = (np.abs(x - 0.5) + np.abs(y - 0.5)) * 6.0
    field = np.where(np.floor(diamond) % 2 == 0, 0.0, 1.0)
    inside = edge > 0.3
    colour = np.where(inside[..., None], palette[(field.astype(int) * 2 + 3) % len(palette)] * 1.0, colour)
    weave = 0.5 + 0.25 * np.sin(2 * math.pi * x * 90.0) * np.sin(2 * math.pi * y * 90.0)
    wear = smoothstep(0.35, 0.05, np.hypot(x - 0.5, y - 0.52) * 2.0) * (0.5 + 0.5 * fbm(size, rng, 3, 20, 1.0))
    stain = smoothstep(0.55, 0.25, np.hypot(x - 0.85, y - 0.2) * 2.0 + 0.2 * fbm(size, rng, 3, 14, 1.0))
    colour = colour * (0.7 + 0.5 * weave)[..., None]
    colour = colour * (1.0 - 0.45 * wear[..., None]) + wear[..., None] * np.array([0.22, 0.18, 0.12], dtype='f4') * 0.6
    colour = colour * (1.0 - 0.6 * stain[..., None])
    return Picture(np.clip(colour, 0, 1), 0.5 * weave - 0.5 * wear, strength=0.5, ao=0.95, roughness=1.0, wrap=False)


def ws_runestone(size: int) -> Picture:
    """A face of black stone, 0.2 m by 0.36 m, cut with four columns of seven runes that glow orange and green from inside."""
    rng = seeded('ws_runestone')
    stone = fbm(size, rng, 2, 40, 0.7)
    chip = fbm(size, rng, 20, 90, 0.2)
    colour = np.stack([0.05 + 0.02 * stone, 0.05 + 0.02 * stone, 0.06 + 0.02 * stone], axis=2) * (0.8 + 0.2 * chip[..., None])
    mask = Image.new('L', (size * 2, size * 2), 0)
    draw = ImageDraw.Draw(mask)
    for col in range(4):
        for row in range(7):
            x, y = size * 2 * (0.1 + 0.2 * col), size * 2 * (0.06 + 0.13 * row)
            index = int(rng.integers(0, 24))
            for stroke in rune_strokes(index):
                draw.line([(x + px * size * 0.15, y + py * size * 0.19) for px, py in stroke], fill=255, width=max(3, size // 60))
    lit = np.asarray(mask.resize((size, size), Image.Resampling.LANCZOS), dtype='f4') / 255.0
    hue = (np.arange(size, dtype='f4')[None, :] // (size // 4)) % 2
    glow = np.where(hue[..., None] > 0, np.array([0.35, 1.0, 0.4], dtype='f4'), np.array([1.0, 0.5, 0.1], dtype='f4'))
    emissive = glow * lit[..., None] * (0.7 + 0.3 * fbm(size, rng, 3, 14, 0.5)[..., None])
    colour = colour + 0.5 * emissive
    return Picture(np.clip(colour, 0, 1), -0.8 * lit + 0.15 * stone, strength=1.2, ao=0.95, roughness=0.7, emissive=np.clip(emissive, 0, 1), wrap=False)
