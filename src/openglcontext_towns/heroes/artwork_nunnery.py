"""The nunnery's pictures: textures drawn in code.

:mod:`~openglcontext_towns.heroes.artwork` makes an :class:`~openglcontext_towns.heroes.artwork.Art` of each entry of :data:`NUNNERY_SPECS` and draws it with the
painter of the same name in :data:`NUNNERY_PAINTERS`; a painter takes the picture's side in pixels and returns a
:class:`~openglcontext_towns.heroes.artwork_core.Picture`.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from openglcontext_towns.heroes.artwork_core import (
    Picture,
    blur,
    cavity,
    fbm,
    mix,
    ramp,
    seeded,
    smoothstep,
    streaks,
)
from openglcontext_towns.heroes.artwork_surfaces import _plank_layout, oak_grain

__all__ = ['NUNNERY_SPECS', 'NUNNERY_PAINTERS']


def spec(size: int, scale: float, *, tiled: bool, colour: tuple[int, int, int], **named: Any) -> dict[str, Any]:
    """The keywords of an :class:`~openglcontext_towns.heroes.artwork.Art`: its side in pixels, the metres a tile or the picture spans, whether it repeats, and its dominant colour."""
    return {'size': size, 'scale': scale, 'tiled': tiled, 'colour': colour, **named}


def nun_limewash(size: int) -> Picture:
    """Limewash over plaster, 2.4 m to the tile: warm white laid on in broad diagonal brush strokes, trowel lumps under it, pinholes and a faint grey where damp has dried."""
    rng = seeded('nun_limewash')
    lumps = blur(fbm(size, rng, 2, 14, 1.5), 1.5)
    strokes = 0.7 * streaks(size, rng, 7.0, 1.6, 'x') + 0.5 * streaks(size, rng, 9.0, 2.2, 'y') + 0.25 * streaks(size, rng, 40.0, 6.0, 'x')
    tone = np.clip(0.6 + 0.2 * lumps + 0.1 * strokes + 0.02 * fbm(size, rng, 60, 400, 0.4), 0.0, 1.0)
    colour = ramp(tone, [(0.0, (178, 170, 150)), (0.5, (229, 223, 205)), (1.0, (248, 244, 232))])
    damp = smoothstep(0.55, 1.2, blur(fbm(size, rng, 1.5, 6, 1.5), 8.0) + 0.1 * fbm(size, rng, 6, 30, 1.0))
    colour = mix(colour, colour * np.array([0.86, 0.86, 0.83], dtype='f4'), (0.7 * damp)[..., None])
    pits = smoothstep(2.6, 3.2, fbm(size, rng, 80, 700, 0.1))
    colour = colour * (1.0 - 0.25 * pits[..., None])
    height = 0.45 + 0.04 * lumps + 0.03 * strokes - 0.06 * pits
    ao = cavity(height, size / 90.0, 1.5)
    return Picture(np.clip(colour * (0.8 + 0.2 * ao[..., None]), 0, 1), height, strength=0.12, ao=ao, roughness=0.92)


def nun_planks(size: int) -> Picture:
    """Boards of pale ash 22 cm wide scrubbed with sand until the grain stands in ridges, grey in the pores, dark in the gaps; 2.6 m to the tile."""
    rng = seeded('nun_planks')
    columns = 12
    scale = size / 1024
    plank, across, edge = _plank_layout(size, rng, columns, 'y')
    tone, ridges = oak_grain(size, rng, plank, across, 7.0, 'y')
    colour = ramp(np.clip(0.35 + 0.8 * tone, 0.0, 1.0), [(0.0, (120, 104, 84)), (0.5, (176, 160, 134)), (1.0, (214, 200, 172))])
    face = smoothstep(1.6 * scale, 5.0 * scale, edge)
    scrub = blur(streaks(size, rng, 30.0, 3.0, 'x'), 1.0)
    colour = colour * (1.0 + 0.07 * scrub[..., None])
    wear = smoothstep(0.1, 1.0, fbm(size, rng, 2, 8, 1.2))
    colour = mix(colour, colour * np.array([1.08, 1.06, 1.02], dtype='f4'), (0.6 * wear)[..., None])
    gap = np.array([0.16, 0.13, 0.1], dtype='f4') * (0.7 + 0.6 * fbm(size, rng, 6, 80, 0.3)[..., None])
    colour = mix(gap, colour, face[..., None])
    height = 0.45 * face + 0.1 * ridges + 0.05 * scrub
    ao = cavity(height, size / 80.0, 2.0)
    return Picture(np.clip(colour * (0.65 + 0.35 * ao[..., None]), 0, 1), height, strength=0.8, ao=ao, roughness=np.where(face > 0.5, 0.85, 1.0))


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
NUNNERY_SPECS: dict[str, dict[str, Any]] = {
    'nun_limewash': spec(512, 2.4, tiled=True, colour=(235, 228, 210), roughness=0.95),
    'nun_planks': spec(512, 2.6, tiled=True, colour=(176, 160, 134), roughness=0.85),
}

#: The function that draws each picture, taking its side in pixels.
NUNNERY_PAINTERS: dict[str, Callable[[int], Picture]] = {'nun_limewash': nun_limewash, 'nun_planks': nun_planks}
