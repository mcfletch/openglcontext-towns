"""The surfaces of a burning fire: wood charred into cracked blocks, and a bed of coals and ash.

Both glow. The light map (``<name>_emi.png``) holds orange in the cracks and on the coals where the fire is hot, and black elsewhere.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Array,
    Picture,
    blur,
    fbm,
    mix,
    ramp,
    scatter_sites,
    seeded,
    smoothstep,
    weighted_voronoi,
)

__all__ = ['FIRE_SPECS', 'FIRE_PAINTERS', 'fire_charwood', 'fire_embers']

#: The colours of something glowing, from the dullest red to the hottest yellow.
_GLOW = ((0.0, (0, 0, 0)), (0.25, (110, 14, 0)), (0.55, (225, 66, 3)), (0.8, (255, 136, 20)), (1.0, (255, 214, 110)))


def _blocks(size: int, rng: np.random.Generator, count: int, radius: float, gap: float) -> tuple[Array, Array]:
    """Irregular blocks over the picture: each pixel's block, and how far it is inside a crack (1) or on a block's face (0)."""
    sites = scatter_sites(rng, list(rng.uniform(radius * 0.55, radius * 1.35, count)), gap=0.75)
    ident, edge, _ = weighted_voronoi(size, sites)
    ragged = edge + fbm(size, rng, 12, 90, 0.8) * size * 0.004
    return ident, 1.0 - smoothstep(size * gap * 0.4, size * gap * 1.6, ragged)


def fire_charwood(size: int) -> Picture:
    """Burnt wood, 0.4 m to the tile: black blocks checked across the grain, grey ash on their faces and fire down in the cracks."""
    rng = seeded('fire_charwood')
    ident, crack = _blocks(size, rng, 150, 0.048, 0.0052)
    tone = rng.uniform(0.6, 1.5, int(ident.max()) + 1)[ident]
    face = np.array([0.055, 0.047, 0.042], dtype='f4') * tone[..., None] * (1.0 + 0.2 * fbm(size, rng, 16, 120, 0.7)[..., None])
    ash = smoothstep(0.55, 1.6, fbm(size, rng, 5, 60, 0.8)) * (1.0 - crack)
    colour = mix(face, np.array([0.38, 0.36, 0.34], dtype='f4'), 0.8 * ash[..., None])
    colour = mix(colour, np.array([0.012, 0.008, 0.006], dtype='f4'), crack[..., None])
    hot = smoothstep(0.35, 1.5, fbm(size, rng, 2, 6, 1.2))
    heat = np.clip(crack * (0.12 + 1.2 * hot) + 0.55 * blur(crack, size * 0.008) * hot ** 2, 0.0, 1.0)
    emissive = ramp(heat, _GLOW)
    height = 0.75 - 0.55 * crack + 0.07 * fbm(size, rng, 10, 100, 0.8) + 0.05 * (tone - 1.0)
    return Picture(np.clip(colour, 0, 1), height, strength=1.6, ao=1.0 - 0.4 * crack, roughness=np.clip(0.75 + 0.2 * ash, 0, 1), emissive=emissive)


def fire_embers(size: int) -> Picture:
    """A bed of coals, 0.5 m to the tile: lumps glowing through, some black, some crusted over with pale ash."""
    rng = seeded('fire_embers')
    ident, crack = _blocks(size, rng, 260, 0.036, 0.008)
    burning = rng.uniform(0.0, 1.0, int(ident.max()) + 1)[ident] ** 1.6
    hot = smoothstep(-0.8, 0.9, fbm(size, rng, 2, 6, 1.2))
    mottle = np.clip(0.75 + 0.3 * fbm(size, rng, 14, 90, 0.7), 0.0, 1.4)
    heat = np.clip((np.maximum(crack, 0.95 * burning * mottle) * (0.35 + 0.8 * hot)), 0.0, 1.0)
    ash = smoothstep(0.15, 1.1, fbm(size, rng, 4, 60, 0.9)) * (1.0 - crack)
    heat = 0.88 * heat * (1.0 - 0.9 * ash)
    colour = mix(np.array([0.05, 0.035, 0.028], dtype='f4'), np.array([0.42, 0.39, 0.36], dtype='f4'), ash[..., None])
    colour = mix(colour, np.array([0.25, 0.06, 0.01], dtype='f4'), 0.6 * heat[..., None])
    height = 0.6 - 0.4 * crack + 0.08 * fbm(size, rng, 10, 80, 0.8)
    return Picture(np.clip(colour, 0, 1), height, strength=1.3, ao=1.0 - 0.3 * crack, roughness=0.95, emissive=ramp(heat, _GLOW))


FIRE_SPECS: dict[str, dict[str, Any]] = {
    'fire_charwood': {'size': 512, 'scale': 0.4, 'tiled': True, 'colour': (24, 20, 18), 'glows': True},
    'fire_embers': {'size': 512, 'scale': 0.5, 'tiled': True, 'colour': (70, 30, 14), 'glows': True},
}

FIRE_PAINTERS = {'fire_charwood': fire_charwood, 'fire_embers': fire_embers}
