"""Leather pictures: pebbled hide with a stitched seam, oiled and scuffed, in three dyes.

Each is a :class:`~openglcontext_towns.heroes.artwork_core.Picture` drawn from a fixed seed, tiling in 0.3 m squares.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    blur,
    fbm,
    mix,
    seeded,
    smoothstep,
    weighted_voronoi,
)

__all__ = ['leather', 'LEATHER_TONES']

#: The dyes of the leathers by name: a sun-browned oiled hide, a darker brown and a black that has worn brown at the edges.
LEATHER_TONES: dict[str, tuple[int, int, int]] = {
    'leather_stitched': (92, 56, 30),
    'leather_studded': (62, 38, 24),
    'leather_black': (26, 22, 20),
}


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
