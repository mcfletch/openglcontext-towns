"""The cathedral's pictures: marble, the great doors bound with silver, the goddess carved over the doors, a band of leaves, a banner and the stained glass.

:mod:`~openglcontext_towns.heroes.artwork` makes an :class:`~openglcontext_towns.heroes.artwork.Art` of each entry of :data:`CATHEDRAL_SPECS` and draws it with the
painter of the same name in :data:`CATHEDRAL_PAINTERS`; a painter takes the picture's width in pixels and returns a
:class:`~openglcontext_towns.heroes.artwork_core.Picture`. The window pictures are in :mod:`~openglcontext_towns.heroes.artwork_windows` and the stone and cloth in
:mod:`~openglcontext_towns.heroes.artwork_marble`.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    Sketch,
    blur,
    cavity,
    fbm,
    mix,
    seeded,
    smoothstep,
    streaks,
)
from openglcontext_towns.heroes.artwork_lace import LACE_PAINTERS, LACE_SPECS
from openglcontext_towns.heroes.artwork_marble import (
    carpet_runner,
    glass_leaded,
    marble_floor,
    marble_white,
    vault_plaster,
)
from openglcontext_towns.heroes.artwork_windows import WINDOW_ASPECT, WINDOW_PAINTERS

__all__ = ['CATHEDRAL_SPECS', 'CATHEDRAL_PAINTERS', 'DOOR_LEAF_ASPECT', 'TYMPANUM_ASPECT', 'BANNER_ASPECT', 'spec']

Array = np.ndarray

#: Width over height of a leaf of the great doors (2.7 m by 8.6 m), of the carved tympanum (5.4 m by 3.0 m) and of a banner.
DOOR_LEAF_ASPECT = 2.7 / 8.6
TYMPANUM_ASPECT = 5.4 / 3.0
BANNER_ASPECT = 0.42


def spec(size: int, scale: float, *, tiled: bool, colour: tuple[int, int, int], **named: Any) -> dict[str, Any]:
    """The keywords of an :class:`~openglcontext_towns.heroes.artwork.Art`: its width in pixels, the metres a tile or the picture spans, whether it repeats, and its dominant colour."""
    return {'size': size, 'scale': scale, 'tiled': tiled, 'colour': colour, **named}


def _mask(size: tuple[int, int], draw: Callable[[ImageDraw.ImageDraw, float], None], ss: int = 2) -> Array:
    """A 0 to 1 mask of ``size`` (width, height) drawn by ``draw(pen, ss)`` at ``ss`` times the size and averaged down."""
    image = Image.new('L', (size[0] * ss, size[1] * ss), 0)
    draw(ImageDraw.Draw(image), ss)
    return np.asarray(image.resize(size, Image.Resampling.BOX), dtype='f4') / 255.0


def door_silver(size: int) -> Picture:
    """A leaf of the great doors, 2.7 m by 8.6 m: dark planks bound with silvery straps in nine bands, a stile down the middle, studs along every strap, scrolling leaves at the strap ends and her crescent and star at head height."""
    rng = seeded('door_silver')
    w, h = size, round(size / DOOR_LEAF_ASPECT)
    scale = h / 8.6

    def draw_straps(pen: ImageDraw.ImageDraw, ss: float) -> None:
        for k in range(9):
            y = (0.55 + k * 0.94) * scale * ss
            half = 0.085 * scale * ss
            pen.rectangle([0, y - half, w * ss, y + half], fill=255)
            for end, sign in ((0.0, 1.0), (w * ss, -1.0)):
                for reach, spread in ((0.35, 1.0), (0.2, 1.6)):
                    cx = end + sign * reach * scale * ss
                    pen.polygon([(cx - sign * 0.16 * scale * ss, y), (cx, y - spread * 0.16 * scale * ss), (cx + sign * 0.2 * scale * ss, y), (cx, y + spread * 0.16 * scale * ss)], fill=255)
        mid = w * ss / 2.0
        pen.rectangle([mid - 0.06 * scale * ss, 0, mid + 0.06 * scale * ss, h * ss], fill=255)
        # the crescent and star of the goddess at the height of a hand reaching up, in a medallion on the stile
        cy, r = 1.55 * scale * ss, 0.5 * scale * ss
        pen.ellipse([mid - r, cy - r, mid + r, cy + r], fill=255)
        pen.ellipse([mid - r * 0.86, cy - r * 0.86, mid + r * 0.86, cy + r * 0.86], fill=0)
        pen.ellipse([mid - r * 0.6, cy - r * 0.6, mid + r * 0.4, cy + r * 0.6], fill=255)
        pen.ellipse([mid - r * 0.36, cy - r * 0.5, mid + r * 0.62, cy + r * 0.5], fill=0)
        for a in range(8):
            ang = a * math.pi / 4
            pen.ellipse([mid + r * 0.16 * math.cos(ang) - 0.025 * scale * ss, cy + r * 0.16 * math.sin(ang) - 0.025 * scale * ss, mid + r * 0.16 * math.cos(ang) + 0.025 * scale * ss, cy + r * 0.16 * math.sin(ang) + 0.025 * scale * ss], fill=255)

    straps = _mask((w, h), draw_straps)

    def draw_studs(pen: ImageDraw.ImageDraw, ss: float) -> None:
        for k in range(9):
            y = (0.55 + k * 0.94) * scale * ss
            for i in range(11):
                x = (0.28 + i * (w / scale - 0.56) / 10.0) * scale * ss
                r = 0.034 * scale * ss
                pen.ellipse([x - r, y - r, x + r, y + r], fill=255)

    studs = _mask((w, h), draw_studs)
    v, u = np.mgrid[0:h, 0:w].astype('f4')
    planks = 4
    across = (u / w * planks) % 1.0
    plank = np.floor(u / w * planks).astype(int)
    grain = streaks((h, w), rng, 14.0, 1.6, 'y') * 0.5 + 0.5
    tone = (0.45 + 0.35 * grain) * rng.uniform(0.85, 1.1, planks)[plank]
    seam = np.minimum(across, 1 - across) * w / planks
    gap = smoothstep(0.5, 3.0, seam)
    wood = np.array([0.34, 0.22, 0.14], dtype='f4') * tone[..., None] * (0.6 + 0.4 * gap)[..., None]
    wear = np.exp(-(((u / w - 0.82) / 0.1) ** 2 + ((v / h - 0.5) / 0.2) ** 2)) + smoothstep(0.9, 1.0, v / h) * 0.5
    wood = wood * (1.0 - 0.25 * wear[..., None])
    silver = np.array([0.76, 0.8, 0.9], dtype='f4') * (0.9 + 0.12 * fbm((h, w), rng, 8.0, 80.0, 0.7))[..., None]
    silver = silver * (1.0 - 0.18 * np.clip(wear, 0, 1))[..., None]
    cover = np.clip(straps + studs, 0, 1)
    colour = mix(wood, silver, cover[..., None])
    height = 0.4 + 0.02 * grain + 0.2 * gap + 0.35 * straps + 0.2 * studs
    height = blur(height, 0.7, False)
    metal = np.clip(cover * 1.0, 0, 1)
    rough = mix(0.65, 0.28 + 0.2 * wear, metal)
    ao = cavity(height, w / 80.0, 2.0, False)
    return Picture(np.clip(colour * (0.6 + 0.4 * ao[..., None]), 0, 1), height, strength=1.2, ao=ao, roughness=rough, metallic=metal, wrap=False)


def _relief_goddess_mask(width: int, height: int) -> tuple[Array, Array, Array]:
    """The carved tympanum as three masks over ``width`` by ``height``: the figures, the boughs and the sky of her moon and stars, in picture heights with the middle at x = 0.9."""
    aspect = width / height
    sketch = Sketch(height, aspect, 2)
    cx = aspect / 2.0
    body, halo, boughs, sky = sketch.mask(), sketch.mask(), sketch.mask(), sketch.mask()
    # the goddess, standing, with the bough in one hand and the bow in the other
    sketch.polygon(body, [(cx - 0.05, 0.3), (cx + 0.05, 0.3), (cx + 0.075, 0.6), (cx + 0.12, 0.97), (cx - 0.12, 0.97), (cx - 0.075, 0.6)], smooth=False)
    sketch.ellipse(body, (cx, 0.2), 0.046, 0.062)
    sketch.ribbon(body, [(cx, 0.15), (cx - 0.07, 0.4), (cx - 0.1, 0.7)], 0.05)
    sketch.ribbon(body, [(cx, 0.15), (cx + 0.07, 0.4), (cx + 0.1, 0.7)], 0.05)
    sketch.polygon(body, [(cx - 0.04, 0.2), (cx - 0.11, 0.15), (cx - 0.04, 0.23)], smooth=False)
    sketch.polygon(body, [(cx + 0.04, 0.2), (cx + 0.11, 0.15), (cx + 0.04, 0.23)], smooth=False)
    sketch.ribbon(body, [(cx - 0.05, 0.34), (cx - 0.16, 0.45), (cx - 0.2, 0.3)], 0.035)
    sketch.ribbon(body, [(cx + 0.05, 0.34), (cx + 0.15, 0.45), (cx + 0.2, 0.5)], 0.035)
    sketch.ribbon(boughs, [(cx - 0.2, 0.3), (cx - 0.24, 0.2), (cx - 0.22, 0.1)], 0.012)
    sketch.ellipse(halo, (cx, 0.2), 0.11, 0.11)
    sketch.ellipse(halo, (cx, 0.2), 0.08, 0.08, 0)
    sketch.ribbon(boughs, [(cx + 0.22, 0.55), (cx + 0.26, 0.4), (cx + 0.24, 0.3), (cx + 0.2, 0.2)], 0.014)
    # the white deer at her feet, looking up at her, and the boughs rising on both sides
    sketch.ellipse(body, (cx - 0.42, 0.8), 0.09, 0.05)
    sketch.ribbon(body, [(cx - 0.34, 0.77), (cx - 0.3, 0.68), (cx - 0.28, 0.62)], 0.03)
    sketch.ellipse(body, (cx - 0.27, 0.6), 0.03, 0.02)
    for x in (-0.48, -0.44, -0.37, -0.34):
        sketch.ribbon(body, [(cx + x, 0.82), (cx + x, 0.97)], 0.014)
    for tip in ((-0.3, 0.46), (-0.22, 0.5), (-0.24, 0.42)):
        sketch.ribbon(boughs, [(cx - 0.27, 0.58), (cx + tip[0], tip[1])], 0.008)
    for side in (-1.0, 1.0):
        x0 = cx + side * 0.7
        path = [(x0, 0.98), (x0 + side * 0.04, 0.8), (x0 - side * 0.03, 0.62), (x0 + side * 0.04, 0.44), (x0 - side * 0.02, 0.28), (x0 + side * 0.02, 0.12)]
        sketch.ribbon(boughs, path, 0.014)
        for k, (px, py) in enumerate(path[1:]):
            d = 1.0 if k % 2 else -1.0
            sketch.polygon(boughs, [(px, py), (px + d * 0.05, py - 0.04), (px + d * 0.09, py - 0.01), (px + d * 0.05, py + 0.012)])
            sketch.polygon(boughs, [(px, py), (px - d * 0.04, py - 0.05), (px - d * 0.08, py - 0.03), (px - d * 0.04, py)])
    # her crescent moon and stars in the sky above the bough
    for mx, my, mr in ((cx - 0.55, 0.14, 0.06), (cx + 0.5, 0.12, 0.045)):
        sketch.ellipse(sky, (mx, my), mr, mr)
        sketch.ellipse(sky, (mx + mr * 0.45, my - mr * 0.1), mr * 0.82, mr * 0.82, 0)
    for sx, sy in ((cx - 0.38, 0.1), (cx + 0.35, 0.2), (cx - 0.4, 0.3), (cx + 0.45, 0.35), (cx - 0.7, 0.4), (cx + 0.68, 0.06)):
        r = 0.014
        sketch.polygon(sky, [(sx, sy - r * 1.6), (sx + r * 0.4, sy - r * 0.4), (sx + r * 1.6, sy), (sx + r * 0.4, sy + r * 0.4), (sx, sy + r * 1.6), (sx - r * 0.4, sy + r * 0.4), (sx - r * 1.6, sy), (sx - r * 0.4, sy - r * 0.4)], smooth=False)
    return sketch.field(body), np.maximum(sketch.field(boughs), 0.8 * sketch.field(halo)), sketch.field(sky)


def relief_goddess(size: int) -> Picture:
    """The tympanum over the great doors, 5.4 m by 3.0 m, carved in white marble: the goddess standing with a bough and a bow, a white deer looking up at her, boughs rising on either side, her moon and stars."""
    rng = seeded('relief_goddess')
    w, h = size, round(size / TYMPANUM_ASPECT)
    figures, boughs, sky = _relief_goddess_mask(w, h)
    field = 0.25 + 0.015 * fbm((h, w), rng, 6.0, 40.0, 0.8)
    height = field + 0.5 * blur(sky, 0.8, False) + 0.3 * blur(boughs, 0.8, False) + 0.55 * blur(figures, 1.0, False) * (1.0 + 0.2 * blur(figures, w / 40.0, False))
    height = blur(height, 0.6, False)
    ao = cavity(height, w / 70.0, 2.4, False)
    stone = np.array([0.93, 0.935, 0.95], dtype='f4')
    vein = np.clip(0.5 + 0.5 * fbm((h, w), rng, 2.0, 5.0, 1.0), 0, 1) * 0.04
    colour = stone[None, None, :] * (0.55 + 0.45 * ao)[..., None] - vein[..., None] * np.array([0.5, 0.3, 0.0], dtype='f4')
    colour = colour * (1.0 - 0.1 * (1.0 - smoothstep(0.2, 0.5, height)))[..., None]
    return Picture(np.clip(colour, 0, 1), height, strength=1.7, ao=ao, roughness=np.clip(0.38 + 0.2 * (1 - ao), 0.2, 0.9), wrap=False)


def relief_leaves(size: int) -> Picture:
    """A band of carved leaves on white marble, one tile a metre across and high: a wavy stem with a pair of leaves at each of four turns, a berry in every angle, repeating along the band."""
    rng = seeded('relief_leaves')
    sketch = Sketch(size, 1.0, 2)
    leaves, stems = sketch.mask(), sketch.mask()
    turns = 4
    for k in range(turns):
        x = (k + 0.5) / turns
        y = 0.5 + 0.18 * (1 if k % 2 else -1)
        for side in (-1.0, 1.0):
            for ox in (0.0, 1.0, -1.0):
                bx = x + ox
                sketch.polygon(leaves, [(bx, y), (bx + side * 0.07, y - 0.14), (bx + side * 0.15, y - 0.12), (bx + side * 0.19, y - 0.03), (bx + side * 0.1, y + 0.05), (bx + side * 0.03, y + 0.02)])
        for ox in (0.0, 1.0, -1.0):
            sketch.ellipse(leaves, (x + ox, y + 0.1), 0.022, 0.022)
    sketch.line(stems, [(x, 0.5 + 0.18 * math.sin(2 * math.pi * x * turns / 2.0)) for x in np.linspace(-0.25, 1.25, 120)], 0.022)
    leaf = sketch.field(leaves, 0.6)
    stem = sketch.field(stems, 0.6)
    # the picture must repeat along x: fold the overhanging copies in
    height = np.maximum(leaf, stem * 0.8)
    veins = np.abs(np.sin(streaks(size, rng, 40.0, 2.0, 'x') * 3.0)) * leaf
    height = blur(0.3 + 0.55 * height - 0.04 * veins, 0.8)
    ao = cavity(height, size / 60.0, 2.0)
    stone = np.array([0.93, 0.935, 0.95], dtype='f4') * (0.5 + 0.5 * ao)[..., None]
    return Picture(np.clip(stone, 0, 1), height, strength=1.5, ao=ao, roughness=np.clip(0.4 + 0.2 * (1 - ao), 0.2, 0.9))


def banner_moon(size: int) -> Picture:
    """A hanging of deep blue wool 1.2 m wide and 2.9 m high: a silver crescent over a star, a bough of silver leaves climbing both sides and a silver fringe along the foot."""
    rng = seeded('banner_moon')
    w, h = size, round(size / BANNER_ASPECT)
    scale = h / 2.9

    def draw(pen: ImageDraw.ImageDraw, ss: float) -> None:
        cx = w * ss / 2.0
        r = 0.34 * scale * ss
        cy = 0.9 * scale * ss
        pen.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        pen.ellipse([cx - r * 0.55, cy - r * 1.0, cx + r * 1.3, cy + r * 0.9], fill=0)
        sx, sy, sr = cx + r * 0.2, cy, 0.14 * scale * ss
        pen.polygon([(sx, sy - sr * 1.4), (sx + sr * 0.3, sy - sr * 0.3), (sx + sr * 1.4, sy), (sx + sr * 0.3, sy + sr * 0.3), (sx, sy + sr * 1.4), (sx - sr * 0.3, sy + sr * 0.3), (sx - sr * 1.4, sy), (sx - sr * 0.3, sy - sr * 0.3)], fill=255)
        for side in (-1.0, 1.0):
            x0 = cx + side * 0.47 * scale * ss
            for k in range(8):
                y = (1.5 + k * 0.17) * scale * ss
                pen.line([(x0, y + 0.17 * scale * ss), (x0, y)], fill=255, width=max(1, round(0.012 * scale * ss)))
                d = side * (1 if k % 2 else -1)
                pen.polygon([(x0, y), (x0 + d * 0.13 * scale * ss, y - 0.06 * scale * ss), (x0 + d * 0.1 * scale * ss, y + 0.03 * scale * ss)], fill=255)
        pen.rectangle([0, h * ss - 0.12 * scale * ss, w * ss, h * ss - 0.08 * scale * ss], fill=255)
        for i in range(int(w / (0.04 * scale))):
            x = (i + 0.5) * 0.04 * scale * ss
            pen.line([(x, h * ss - 0.08 * scale * ss), (x, h * ss)], fill=255, width=max(1, round(0.01 * scale * ss)))

    silver = _mask((w, h), draw)
    v, u = np.mgrid[0:h, 0:w].astype('f4')
    weave = 0.5 + 0.5 * np.sin(u * 1.6) * np.sin(v * 1.6)
    wool = np.array([0.07, 0.1, 0.27], dtype='f4') * (0.85 + 0.2 * weave + 0.1 * fbm((h, w), rng, 8.0, 80.0, 0.5))[..., None]
    colour = mix(wool, np.array([0.8, 0.84, 0.92], dtype='f4') * (0.9 + 0.1 * weave)[..., None], (0.95 * silver)[..., None])
    fade = 1.0 - 0.25 * smoothstep(0.7, 1.0, v / h) * (1.0 - silver)
    height = 0.2 * weave + 0.3 * silver
    return Picture(np.clip(colour * fade[..., None], 0, 1), blur(height, 0.5, False), strength=0.8, ao=1.0, roughness=np.clip(0.95 - 0.5 * silver, 0.3, 1.0), metallic=np.clip(silver * 0.8, 0, 1), wrap=False)


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
CATHEDRAL_SPECS: dict[str, dict[str, Any]] = {
    'marble_white': spec(1024, 3.0, tiled=True, colour=(225, 228, 238), roughness=1.0),
    'marble_floor': spec(1024, 3.0, tiled=True, colour=(215, 220, 232), roughness=1.0),
    'vault_plaster': spec(512, 2.0, tiled=True, colour=(160, 178, 208), roughness=1.0),
    'glass_leaded': spec(256, 0.5, tiled=True, colour=(14, 22, 32), roughness=1.0, metallic=1.0),
    'carpet_runner': spec(256, 2.4, tiled=True, colour=(30, 40, 90), roughness=1.0, double_sided=True),
    'door_silver': spec(512, 2.7, tiled=False, colour=(110, 112, 122), roughness=1.0, metallic=1.0, aspect=DOOR_LEAF_ASPECT, native=True),
    'relief_goddess': spec(1024, 5.4, tiled=False, colour=(228, 230, 238), roughness=1.0, aspect=TYMPANUM_ASPECT, native=True),
    'relief_leaves': spec(512, 1.0, tiled=True, colour=(228, 230, 238), roughness=1.0),
    'banner_moon': spec(256, 1.2, tiled=False, colour=(30, 40, 90), roughness=1.0, metallic=1.0, double_sided=True, aspect=BANNER_ASPECT, native=True),
    'glass_goddess': spec(288, 1.44, tiled=False, colour=(40, 60, 130), glows=True, roughness=1.0, aspect=WINDOW_ASPECT['goddess'], native=True),
    **LACE_SPECS,
    **{'glass_legend_' + name: spec(288, 1.44, tiled=False, colour=(40, 60, 130), glows=True, roughness=1.0, aspect=WINDOW_ASPECT['legend'], native=True) for name in ('moon', 'bough', 'deer', 'bow')},
    'glass_boughs': spec(256, 1.4, tiled=False, colour=(50, 100, 90), glows=True, roughness=1.0, aspect=WINDOW_ASPECT['boughs'], native=True),
    'glass_stars': spec(256, 2.0, tiled=False, colour=(30, 50, 120), glows=True, roughness=1.0, aspect=WINDOW_ASPECT['stars'], native=True),
    'glass_clerestory': spec(256, 2.4, tiled=False, colour=(150, 160, 190), glows=True, roughness=1.0, aspect=WINDOW_ASPECT['clerestory'], native=True),
    'glass_rose_goddess': spec(1024, 6.0, tiled=False, colour=(60, 70, 140), glows=True, roughness=1.0),
}

CATHEDRAL_SPECS.update({name + '_fine': dict(spec_) for name, spec_ in list(CATHEDRAL_SPECS.items()) if name.startswith('glass_') and name != 'glass_leaded'})

#: The function that draws each picture, taking its width in pixels.
CATHEDRAL_PAINTERS: dict[str, Callable[[int], Picture]] = {
    'marble_white': marble_white, 'marble_floor': marble_floor, 'vault_plaster': vault_plaster, 'glass_leaded': glass_leaded, 'carpet_runner': carpet_runner,
    'door_silver': door_silver, 'relief_goddess': relief_goddess, 'relief_leaves': relief_leaves, 'banner_moon': banner_moon, **WINDOW_PAINTERS, **LACE_PAINTERS,
}
