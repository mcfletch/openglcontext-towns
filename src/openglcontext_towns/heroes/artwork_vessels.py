"""The liquids in the shop's bottles: four magical potions that glow in swirls, and a cloudy sediment-laden murk for the ordinary ones.

:mod:`~openglcontext_towns.heroes.artwork` makes an :class:`~openglcontext_towns.heroes.artwork.Art` of each entry of :data:`VESSEL_SPECS` and draws it with the painter of the
same name in :data:`VESSEL_PAINTERS`. A potion's picture carries its own light map (``<name>_emi.png``): the bright swirls glow at a quarter to three quarters of the
colour, the body between them stays dim, so a potion lit by a lantern reads as liquid and not as a lamp.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, seeded, smoothstep, streaks

__all__ = ['VESSEL_SPECS', 'VESSEL_PAINTERS', 'POTIONS']

#: The magical potions and their colours, 0 to 1.
POTIONS: dict[str, tuple[float, float, float]] = {
    'teal': (0.1, 0.75, 0.7), 'violet': (0.5, 0.2, 0.9), 'amber': (0.95, 0.6, 0.15), 'green': (0.3, 0.85, 0.3),
}


def _potion(size: int, name: str) -> Picture:
    """A potion: a dim body of the colour, with curling brighter swirls that give off light and a few motes."""
    rng = seeded('potion_' + name)
    colour = np.array(POTIONS[name], dtype='f4')
    warp = fbm(size, rng, 2, 6, 1.0)
    band = np.sin((np.arange(size, dtype='f4')[None, :] / size * 3.0 + 0.35 * warp) * 2.0 * np.pi + 2.0 * fbm(size, rng, 2, 8, 1.0))
    swirl = smoothstep(0.55, 1.0, band * 0.5 + 0.5 + 0.18 * fbm(size, rng, 4, 20, 1.0))
    mote = smoothstep(2.2, 3.0, fbm(size, rng, 10, 50, 0.4))
    body = 0.5 + 0.12 * fbm(size, rng, 2, 10, 1.0)
    shade = np.clip(body + 0.45 * swirl, 0.0, 1.0)
    diffuse = colour[None, None, :] * shade[..., None] + 0.12 * mote[..., None]
    glow = np.clip(0.22 + 0.7 * swirl + 0.8 * mote, 0.0, 1.0)[..., None] * colour[None, None, :] * 0.6
    return Picture(np.clip(diffuse, 0, 1), blur(0.5 + 0.1 * swirl, 0.8), strength=0.4, roughness=0.12, emissive=np.clip(glow, 0, 1))


def murk(size: int) -> Picture:
    """A cloudy liquid, a pale ground that a tint colours: soft clouds, a few drifting flecks and a faint streaking where it settles."""
    rng = seeded('liquid_murk')
    cloud = fbm(size, rng, 2, 8, 1.1)
    fleck = smoothstep(1.8, 2.6, fbm(size, rng, 12, 60, 0.3))
    settle = streaks(size, rng, 1.5, 10.0, 'x')
    shade = np.clip(0.62 + 0.14 * cloud + 0.05 * settle - 0.35 * fleck, 0.0, 1.0)
    colour = np.stack([shade, shade * 0.98, shade * 0.94], axis=2)
    return Picture(colour, blur(0.5 + 0.08 * cloud, 1.0), strength=0.3, roughness=0.2)


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
VESSEL_SPECS: dict[str, dict[str, Any]] = {
    **{'potion_' + name: {'size': 128, 'scale': 0.1, 'tiled': True, 'colour': tuple(int(c * 255) for c in rgb), 'glows': True, 'roughness': 0.12}
       for name, rgb in POTIONS.items()},
    'liquid_murk': {'size': 128, 'scale': 0.1, 'tiled': True, 'colour': (150, 150, 140), 'roughness': 0.2},
}

def _potion_painter(name: str) -> Callable[[int], Picture]:
    """The function that draws the potion ``name`` at a side in pixels."""
    return lambda size: _potion(size, name)


#: The function that draws each picture, taking its side in pixels.
VESSEL_PAINTERS: dict[str, Callable[[int], Picture]] = {
    **{'potion_' + name: _potion_painter(name) for name in POTIONS},
    'liquid_murk': murk,
}
