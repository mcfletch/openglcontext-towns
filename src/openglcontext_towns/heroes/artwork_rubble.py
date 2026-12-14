"""Rubble stone, the picture the close wall's limewash is laid over: rounded field stones of 5 to 40 cm in mortar, with lichen and damp."""
from __future__ import annotations

from functools import lru_cache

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
    weighted_voronoi,
)

__all__ = ['rubble']

Array = np.ndarray

_STONE_COLOURS = (
    ((128, 122, 112), 5), ((150, 142, 128), 4), ((158, 138, 98), 3), ((112, 92, 70), 3), ((132, 124, 116), 3),
    ((148, 96, 74), 1), ((96, 90, 84), 2),
)


def _stone_radii(rng: np.random.Generator) -> list[float]:
    """Radii in tile units for 2.4 m tiles: stones 5 to 40 cm across, the small ones many more than the large."""
    large = rng.uniform(0.07, 0.088, 12)
    middle = rng.uniform(0.04, 0.065, 40)
    small = rng.uniform(0.011, 0.034, 380)
    return [*large, *middle, *small]


@lru_cache(maxsize=4)
def _stone_fields(size: int) -> tuple[Array, Array, Array, Array, Array]:
    """Colour, height, mortar mask, moisture and lichen mask of the rubble wall, cached per size."""
    rng = seeded('fieldstone')
    sites = scatter_sites(rng, _stone_radii(rng), gap=0.9, tries=90)
    ident, edge, _ = weighted_voronoi(size, sites)
    # wobble the cell edges so the stones are not polygons
    yy, xx = np.mgrid[0:size, 0:size]
    reach = size / 1024.0
    sx = (xx + (7.0 * fbm(size, rng, 3, 14, 1.0) + 1.6 * fbm(size, rng, 18, 90, 0.8)) * reach).astype(int) % size
    sy = (yy + (7.0 * fbm(size, rng, 3, 14, 1.0) + 1.6 * fbm(size, rng, 18, 90, 0.8)) * reach).astype(int) % size
    ident = ident[sy, sx]
    edge = blur(edge[sy, sx], size / 400.0)
    count = len(sites)
    radius = (sites[:, 2] * size)[ident]
    # each stone is a dome: its height climbs from the rim to a crown
    palette = []
    for rgb, weight in _STONE_COLOURS:
        palette.extend([rgb] * weight)
    choice = rng.integers(0, len(palette), count)
    base = np.array([palette[i] for i in choice], dtype='f4') / 255.0
    tone = rng.uniform(0.86, 1.1, count).astype('f4')
    stone_rgb = (base * tone[:, None])[ident]
    gap = (2.0 + 1.6 * fbm(size, rng, 3, 40)) * size / 1024
    t = np.clip((edge - gap) / (0.5 * radius + 3.0), 0.0, 1.0)
    dome = np.sqrt(1.0 - (1.0 - t) ** 2)
    crown = rng.uniform(0.6, 1.0, count).astype('f4')[ident]
    fine = fbm(size, rng, 6, 220, 1.3)
    height = dome * crown + 0.03 * fine * dome
    mortar = 1.0 - smoothstep(gap - 0.5, gap + 1.5, edge)
    # grain and speckle inside each stone
    speck = fbm(size, rng, 40, 400, 0.4)
    broad = fbm(size, rng, 3, 20, 1.0)
    colour = stone_rgb * (1.0 + 0.07 * speck[..., None] + 0.10 * broad[..., None])
    # shading: darker toward the rim of each stone, as the sides turn from the light
    colour *= (0.62 + 0.38 * smoothstep(0.0, 0.7, t))[..., None]
    moisture = smoothstep(0.1, 0.9, 0.5 + 0.35 * fbm(size, rng, 2, 12, 1.5))
    lichen = smoothstep(0.7, 0.8, 0.5 + 0.2 * fbm(size, rng, 5, 60, 1.0) + 0.1 * fbm(size, rng, 30, 200, 0.5)) * (1.0 - mortar)
    lichen *= (t > 0.25)
    mortar_rgb = np.array([0.50, 0.46, 0.39], dtype='f4') * (0.75 + 0.25 * fbm(size, rng, 30, 300, 0.3)[..., None])
    colour = mix(colour, mortar_rgb, mortar[..., None])
    lichen_rgb = ramp(0.5 + 0.5 * fbm(size, rng, 20, 200, 0.5), [(0, (118, 128, 98)), (1, (150, 152, 120))])
    colour = mix(colour, lichen_rgb, 0.8 * lichen[..., None])
    colour *= (1.0 - 0.28 * moisture)[..., None] * np.array([1.0, 0.98, 0.95], dtype='f4')
    return colour.astype('f4'), height.astype('f4') * (1.0 - mortar) - 0.12 * mortar, mortar.astype('f4'), moisture.astype('f4'), lichen.astype('f4')


def rubble(size: int) -> Picture:
    """Rounded field stones of 5 to 40 cm laid in mortar, with lichen and damp, 2.4 m to the tile."""
    colour, height, mortar, moisture, lichen = _stone_fields(size)
    ao = cavity(height, size / 40.0, 1.6)
    colour = np.clip(colour * (0.55 + 0.45 * ao)[..., None] * 1.55, 0.0, 1.0)
    rough = np.clip(0.88 + 0.1 * mortar - 0.12 * moisture - 0.05 * lichen, 0.5, 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=1.0, ao=ao, roughness=rough)
