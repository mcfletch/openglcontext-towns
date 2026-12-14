"""The yard's pictures: textures drawn in code.

:mod:`~openglcontext_towns.heroes.artwork` makes an :class:`~openglcontext_towns.heroes.artwork.Art` of each entry of :data:`YARD_SPECS` and draws it with the
painter of the same name in :data:`YARD_PAINTERS`; a painter takes the picture's side in pixels and returns a
:class:`~openglcontext_towns.heroes.artwork_core.Picture`. The pictures are limewashed rubble for the close wall, tilled soil, savoy cabbage leaf,
three plumages of hen feather, the bark of an old apple tree, wicker and coiled straw.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    blur,
    cavity,
    fbm,
    mix,
    ramp,
    scatter_sites,
    seeded,
    smoothstep,
    streaks,
    weighted_voronoi,
)
from openglcontext_towns.heroes.artwork_rubble import rubble

__all__ = ['YARD_SPECS', 'YARD_PAINTERS']

Array = np.ndarray


def spec(size: int, scale: float, *, tiled: bool, colour: tuple[int, int, int], **named: Any) -> dict[str, Any]:
    """The keywords of an :class:`~openglcontext_towns.heroes.artwork.Art`: its side in pixels, the metres a tile or the picture spans, whether it repeats, and its dominant colour."""
    return {'size': size, 'scale': scale, 'tiled': tiled, 'colour': colour, **named}


def limewash(size: int) -> Picture:
    """Rubble wall under old lime wash, 2.4 m to the tile: the wash is thick in the hollows and between the stones, thin and rubbed through on the crowns, with long rain streaks."""
    rng = seeded('limewash')
    stone = rubble(size)
    colour = np.asarray(stone.colour, dtype='f4')
    height = np.asarray(stone.height, dtype='f4')
    ao = np.asarray(stone.ao, dtype='f4')
    worn = fbm(size, rng, 2, 9, 1.1)
    fine = fbm(size, rng, 10, 120, 0.8)
    rain = streaks(size, rng, 46.0, 2.4, 'y')
    # the wash stays in the hollows (low ao) and rubs off the crowns, more where the broad noise runs high
    cover = smoothstep(-0.2, 0.9, 1.35 + 0.45 * worn + 0.25 * fine + 1.1 * (1.0 - ao) - 0.25 * np.clip(rain, 0.0, 2.0))
    wash = np.array([0.86, 0.84, 0.77], dtype='f4') * (0.92 + 0.07 * fine[..., None]) * (1.0 - 0.07 * np.clip(rain, 0.0, 2.0))[..., None]
    streak_green = smoothstep(0.9, 1.9, rain)[..., None] * np.array([-0.05, -0.01, -0.07], dtype='f4')
    out = mix(colour * 0.85, wash + streak_green, (0.95 * cover)[..., None])
    soft = blur(height, size / 110.0)
    lumpy = mix(height, soft, cover) + 0.03 * fine * cover
    rough = np.clip(0.9 - 0.12 * cover + 0.05 * (1.0 - cover), 0.5, 1.0)
    return Picture(np.clip(out, 0, 1), lumpy, strength=0.8, ao=np.clip(0.5 + 0.5 * ao, 0, 1), roughness=rough)


def soil_furrow(size: int) -> Picture:
    """Tilled garden soil, 1.2 m to the tile, in four furrows that run up the picture, with clods, a few flints and the pale threads of roots."""
    rng = seeded('soil_furrow')
    x = np.linspace(0.0, 1.0, size, endpoint=False, dtype='f4')[None, :]
    wobble = 0.03 * fbm(size, rng, 2, 6, 1.2)
    ridge = 0.5 + 0.5 * np.cos(2 * np.pi * (x * 4.0 + wobble))
    clod = fbm(size, rng, 6, 90, 0.9)
    fine = fbm(size, rng, 40, 400, 0.5)
    height = 0.55 * ridge + 0.3 * smoothstep(-0.5, 1.2, clod) + 0.06 * fine
    damp = np.clip(0.6 - ridge * 0.5 + 0.25 * fbm(size, rng, 2, 10, 1.0), 0.0, 1.0)
    colour = ramp(np.clip(0.3 + 0.55 * height - 0.25 * damp, 0, 1), [(0.0, (30, 20, 12)), (0.4, (60, 42, 26)), (0.75, (96, 70, 46)), (1.0, (128, 98, 68))])
    flint = smoothstep(2.1, 2.6, fbm(size, rng, 30, 300, 0.2))[..., None]
    colour = mix(colour, np.array([0.55, 0.52, 0.45], dtype='f4'), 0.8 * flint)
    colour = colour * (0.9 + 0.1 * fine[..., None])
    return Picture(np.clip(colour, 0, 1), height + 0.25 * flint[..., 0], strength=1.2, ao=cavity(height, size / 60.0, 1.4), roughness=np.clip(0.95 - 0.25 * damp, 0.5, 1.0))


def cabbage_leaf(size: int) -> Picture:
    """Savoy cabbage leaf, 0.3 m to the tile: blue-green blisters between pale veins, darker in the folds and silvered with bloom on the crowns."""
    rng = seeded('cabbage_leaf')
    sites = scatter_sites(rng, list(rng.uniform(0.04, 0.07, 140)), gap=0.85, tries=60)
    _, edge, _ = weighted_voronoi(size, sites)
    blister = smoothstep(0.0, size / 26.0, edge)
    vein = 1.0 - smoothstep(0.0, size / 70.0, edge)
    broad = fbm(size, rng, 2, 8, 1.0)
    tone = np.clip(0.45 + 0.22 * blister + 0.3 * broad, 0, 1)
    colour = ramp(tone, [(0.0, (30, 52, 38)), (0.5, (72, 104, 70)), (0.85, (112, 144, 104)), (1.0, (150, 172, 140))])
    colour = mix(colour, np.array([0.7, 0.78, 0.6], dtype='f4'), 0.3 * vein[..., None])
    bloom = smoothstep(0.55, 1.0, blister) * (0.5 + 0.5 * fbm(size, rng, 8, 60, 0.6))
    colour = mix(colour, np.array([0.62, 0.7, 0.68], dtype='f4'), 0.22 * bloom[..., None])
    return Picture(np.clip(colour, 0, 1), 0.8 * blister + 0.2 * vein, strength=1.3, ao=np.clip(0.4 + 0.6 * blister, 0, 1), roughness=np.clip(0.6 - 0.15 * bloom, 0.3, 1.0))


def _feathers(size: int, name: str, base: tuple[int, int, int], lace: tuple[int, int, int], tip: tuple[int, int, int], speckle: float, tip_share: float) -> Picture:
    """Contour feathers in overlapping rows, 0.15 m to the tile: each a rounded end with a pale shaft and fine barbs, edged in ``lace`` and tipped in ``tip`` on a share of them."""
    rng = seeded(name)
    rows, columns = 8, 7
    y = (np.arange(size, dtype='f4') + 0.5)[:, None] / size * np.ones((1, size), dtype='f4')
    x = (np.arange(size, dtype='f4') + 0.5)[None, :] / size * np.ones((size, 1), dtype='f4')
    row = np.floor(y * rows + 0.5).astype(int)
    u = ((x * columns) + 0.5 * (row % 2)) % 1.0
    v = (y * rows + 0.5) % 1.0
    column = np.floor(x * columns + 0.5 * (row % 2)).astype(int) % columns
    ident = (row % rows) * columns + column
    across = np.abs(u - 0.5) * 2.0
    shaft = smoothstep(0.06, 0.0, np.abs(u - 0.5))
    round_end = smoothstep(0.0, 0.2, (1.0 - v) * 0.8 - 0.3 * across ** 2 + 0.03)
    barbs = streaks(size, rng, size / 7.0, size / 26.0, 'y')
    own = rng.uniform(0.82, 1.12, rows * columns)[ident % (rows * columns)]
    marked = (rng.uniform(0.0, 1.0, rows * columns)[ident % (rows * columns)] < tip_share).astype('f4')
    edge = smoothstep(0.55, 1.0, across * 0.6 + v * 0.55) * round_end
    dots = smoothstep(1.5, 2.3, fbm(size, rng, 40, 300, 0.3)) * speckle
    colour = np.array(base, dtype='f4') / 255.0 * own[..., None]
    colour = mix(colour, np.array(lace, dtype='f4') / 255.0, (0.8 * edge)[..., None])
    tipped = smoothstep(0.62, 0.9, v + 0.2 * (1.0 - across)) * marked
    colour = mix(colour, np.array(tip, dtype='f4') / 255.0, (0.9 * tipped + dots)[..., None].clip(0, 1))
    colour = colour * (0.82 + 0.18 * barbs)[..., None] * (0.5 + 0.5 * round_end)[..., None]
    colour = colour + shaft[..., None] * 0.05
    height = 0.6 * v - 0.5 * (1.0 - round_end) + 0.25 * barbs + 0.3 * shaft
    return Picture(np.clip(colour, 0, 1), height, strength=0.7, ao=np.clip(0.45 + 0.55 * round_end, 0, 1), roughness=0.62)


def bark_apple(size: int) -> Picture:
    """Old apple bark, 0.7 m to the tile: grey-brown plates split into long fissures that show orange-brown, with lichen in pale green and grey."""
    rng = seeded('bark_apple')
    along = streaks(size, rng, size / 9.0, size / 80.0, 'y')
    plates = streaks(size, rng, size / 18.0, size / 20.0, 'y')
    fine = fbm(size, rng, 30, 300, 0.6)
    ridge = smoothstep(-0.2, 0.9, along + 0.35 * plates)
    fissure = 1.0 - ridge
    colour = ramp(np.clip(0.2 + 0.7 * ridge + 0.08 * fine, 0, 1), [(0.0, (34, 20, 12)), (0.4, (78, 56, 40)), (0.75, (112, 96, 82)), (1.0, (142, 128, 112))])
    orange = smoothstep(0.55, 0.95, fissure)[..., None]
    colour = mix(colour, np.array([0.45, 0.24, 0.12], dtype='f4'), 0.35 * orange)
    lichen = smoothstep(0.9, 1.6, fbm(size, rng, 4, 40, 0.9) + 0.4 * fine) * ridge
    lichen_rgb = ramp(0.5 + 0.5 * fbm(size, rng, 20, 200, 0.5), [(0, (128, 142, 100)), (1, (168, 172, 140))])
    colour = mix(colour, lichen_rgb, (0.75 * lichen)[..., None])
    return Picture(np.clip(colour, 0, 1), 0.8 * ridge + 0.1 * fine, strength=1.5, ao=np.clip(0.3 + 0.7 * ridge, 0, 1), roughness=np.clip(0.9 - 0.15 * lichen, 0.5, 1.0))


def log_end(size: int) -> Picture:
    """The cut end of a split oak log, 0.22 m to the tile: tan wood in growth rings round a darker heart, radial checks, and a rim of grey bark."""
    rng = seeded('log_end')
    y, x = np.mgrid[0:size, 0:size].astype('f4')
    dx, dy = x / size - 0.5, y / size - 0.5
    warp = 0.02 * fbm(size, rng, 2, 6, 1.0)
    r = np.hypot(dx + warp, dy - warp) * 2.0
    rings = 0.5 + 0.5 * np.sin(r * 38.0 + 0.6 * fbm(size, rng, 2, 5, 1.2))
    angle = np.arctan2(dy, dx)
    checks = smoothstep(0.985, 1.0, np.abs(np.sin(angle * 2.5 + 0.15 * fbm(size, rng, 2, 4, 1.0)))) * smoothstep(0.2, 0.6, r) * (r < 0.9)
    wood = ramp(np.clip(0.4 + 0.5 * rings - 0.2 * (r < 0.15), 0, 1), [(0.0, (92, 62, 32)), (0.5, (160, 118, 72)), (1.0, (204, 164, 108))])
    wood = wood * (1.0 - 0.55 * checks)[..., None] * (0.92 + 0.08 * fbm(size, rng, 20, 200, 0.6)[..., None])
    bark = smoothstep(0.88, 0.96, r)[..., None]
    colour = mix(wood, np.array([0.2, 0.15, 0.11], dtype='f4'), bark)
    return Picture(np.clip(colour, 0, 1), 0.5 * rings - 0.7 * checks - 0.5 * bark[..., 0], strength=0.9, ao=np.clip(1.0 - 0.6 * checks, 0, 1), roughness=0.85)


def wicker(size: int) -> Picture:
    """Willow wicker, 0.3 m to the tile: split rods woven over and under upright stakes, each rod its own tan or brown."""
    rng = seeded('wicker')
    cells = 8
    x = (np.arange(size, dtype='f4') + 0.5)[None, :] / size * cells * np.ones((size, 1), dtype='f4') + 0.5
    y = (np.arange(size, dtype='f4') + 0.5)[:, None] / size * cells * np.ones((1, size), dtype='f4') + 0.5
    cx, cy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - cx, y - cy
    over = ((cx + cy) % 2).astype(bool)
    stake = np.abs(fx - 0.5) < 0.45
    rod = np.abs(fy - 0.5) < 0.45
    horizontal = np.where(over, rod, ~stake & rod)
    face = np.where(over, stake, ~rod & stake)
    shade_h = np.where(over, 1.0, 0.55)
    tone_h = rng.uniform(0.75, 1.1, cells)[cy % cells]
    tone_v = rng.uniform(0.75, 1.1, cells)[cx % cells]
    fibre = streaks(size, rng, size / 4.0, size / 40.0, 'x')
    rods = ramp(np.clip(0.5 + 0.25 * fibre, 0, 1), [(0, (118, 82, 44)), (1, (176, 138, 84))]) * (tone_h * shade_h)[..., None]
    stakes = ramp(np.clip(0.5 + 0.25 * fibre.T, 0, 1), [(0, (104, 70, 38)), (1, (160, 120, 72))]) * (tone_v * np.where(over, 1.0, 0.6))[..., None]
    colour = np.where(horizontal[..., None], rods, np.where(face[..., None], stakes, np.array([0.14, 0.1, 0.06], dtype='f4')))
    height = np.where(horizontal, np.where(over, 0.8, 0.45), np.where(face, np.where(over, 0.85, 0.5), 0.0))
    return Picture(np.clip(colour, 0, 1), height, strength=1.0, ao=np.clip(0.3 + 0.7 * (height > 0), 0, 1), roughness=0.8)


def skep_straw(size: int) -> Picture:
    """Coiled straw, 0.3 m to the tile: round coils lying side by side bound with a split bramble stitch running across them."""
    rng = seeded('skep_straw')
    coils = 7
    y = (np.arange(size, dtype='f4') + 0.5)[:, None] / size * coils * np.ones((1, size), dtype='f4')
    x = (np.arange(size, dtype='f4') + 0.5)[None, :] / size * np.ones((size, 1), dtype='f4')
    f = y % 1.0
    round_coil = np.sqrt(np.clip(1.0 - (2.0 * f - 1.0) ** 2, 0.0, 1.0))
    grain = streaks(size, rng, size / 3.0, size / 60.0, 'x')
    stitch_x = (x * 14.0 + 0.3 * np.floor(y)) % 1.0
    stitch = smoothstep(0.34, 0.2, np.abs(stitch_x - 0.5)) * smoothstep(0.0, 0.25, 1.0 - np.abs(2.0 * f - 1.0) ** 6)
    straw = ramp(np.clip(0.55 + 0.25 * grain + 0.2 * round_coil, 0, 1), [(0, (120, 90, 40)), (0.5, (190, 156, 80)), (1, (226, 196, 120))])
    colour = mix(straw, np.array([0.28, 0.17, 0.08], dtype='f4'), (0.8 * stitch)[..., None]) * (0.55 + 0.45 * round_coil)[..., None]
    return Picture(np.clip(colour, 0, 1), 0.7 * round_coil + 0.15 * stitch, strength=1.1, ao=np.clip(0.35 + 0.65 * round_coil, 0, 1), roughness=0.85)


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
YARD_SPECS: dict[str, dict[str, Any]] = {
    'limewash': spec(512, 2.4, tiled=True, colour=(214, 208, 190), metallic=0.0),
    'soil_furrow': spec(512, 1.2, tiled=True, colour=(80, 58, 36)),
    'cabbage_leaf': spec(256, 0.3, tiled=True, colour=(96, 130, 90)),
    'hen_white': spec(256, 0.15, tiled=True, colour=(226, 220, 206), roughness=0.62),
    'hen_brown': spec(256, 0.15, tiled=True, colour=(118, 58, 28), roughness=0.62),
    'hen_speckled': spec(256, 0.15, tiled=True, colour=(96, 76, 60), roughness=0.62),
    'bark_apple': spec(512, 0.7, tiled=True, colour=(100, 84, 70)),
    'log_end': spec(256, 0.22, tiled=True, colour=(170, 128, 80)),
    'wicker': spec(256, 0.16, tiled=True, colour=(150, 112, 66), double_sided=True),
    'skep_straw': spec(256, 0.3, tiled=True, colour=(190, 156, 80)),
}

#: The function that draws each picture, taking its side in pixels.
YARD_PAINTERS: dict[str, Callable[[int], Picture]] = {
    'limewash': limewash,
    'soil_furrow': soil_furrow,
    'cabbage_leaf': cabbage_leaf,
    'hen_white': partial(_feathers, name='hen_white', base=(236, 230, 216), lace=(190, 180, 160), tip=(250, 248, 240), speckle=0.0, tip_share=0.0),
    'hen_brown': partial(_feathers, name='hen_brown', base=(128, 60, 28), lace=(54, 26, 14), tip=(176, 110, 60), speckle=0.0, tip_share=0.25),
    'hen_speckled': partial(_feathers, name='hen_speckled', base=(84, 62, 48), lace=(38, 28, 22), tip=(236, 230, 216), speckle=0.35, tip_share=0.6),
    'bark_apple': bark_apple,
    'log_end': log_end,
    'wicker': wicker,
    'skep_straw': skep_straw,
}
