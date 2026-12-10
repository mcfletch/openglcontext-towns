"""Lace in stone: the elvish cathedral's pierced tracery, drawn as pictures.

A net of pointed leaf-shaped openings in thin bars of white marble is the pattern of all of it. :func:`lace_stone` carves it into a wall as relief with dark openings, :func:`lace_net`
is the same net as a cut-out to stand before glass, :func:`lace_fringe` a hanging fringe of cusped leaves for the head of an arch, and :func:`lace_dapple` the soft patches of light the
net lets through, laid on the floor.
"""
from __future__ import annotations

import numpy as np

from opengl_towns.heroes.artwork_core import Picture, blur, fbm, mix, seeded
from opengl_towns.heroes.artwork_marble import marble_white

__all__ = ['lace_stone', 'lace_net', 'lace_fringe', 'lace_dapple', 'leaf_net', 'LACE_SPECS', 'LACE_PAINTERS']

Array = np.ndarray


def leaf_net(size: int, columns: int, rows: int, bar: float, *, tendrils: bool = True) -> Array:
    """The stone of a net of pointed leaves, 1 on a bar and 0 in an opening, that repeats over the picture: ``columns`` by ``rows`` leaves, ``bar`` the bar's width as a share of a leaf's width.

    Rows alternate by half a leaf, so ``rows`` is even. Each opening is a pointed oval with a thin rib down its length and a ring at every place four bars meet.
    """
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    pitch_x, pitch_y = 1.0 / columns, 1.0 / rows
    row = np.floor(y / pitch_y).astype(int)
    shift = (row % 2) * pitch_x / 2.0
    u = ((x + shift) / pitch_x) % 1.0 - 0.5
    v = (y / pitch_y) % 1.0 - 0.5
    # a pointed oval: wide in the middle, a point at the top and the bottom
    half_width = 0.42 * (1.0 - np.abs(2.0 * v) ** 1.5)
    inside = (np.abs(u) < half_width - bar * 0.35) & (np.abs(v) < 0.5 - bar * 0.4)
    stone = ~inside
    if tendrils:
        rib = (np.abs(u) < bar * 0.12) & (np.abs(v) < 0.4)
        stone = stone | rib
        ring = np.hypot(u, v - 0.5) < bar * 1.1
        ring |= np.hypot(u, v + 0.5) < bar * 1.1
        stone = stone | ring
    return stone.astype('f4')


def _soft(mask: Array, sigma: float) -> Array:
    return np.clip(blur(mask, sigma), 0.0, 1.0)


def lace_stone(size: int) -> Picture:
    """White marble carved as lace, 1.8 m to the tile: a net of pointed leaf openings in thin raised bars, the openings dark blue-grey and deep, the bars polished and veined."""
    rng = seeded('lace_stone')
    base = marble_white(size)
    stone = _soft(leaf_net(size, 4, 4, 0.1), 1.0)
    shade = 0.66 + 0.34 * stone
    tint = np.array([0.55, 0.62, 0.8], dtype='f4')
    colour = base.colour * shade[..., None] + (1.0 - stone)[..., None] * tint * 0.22
    colour = colour * (0.97 + 0.03 * fbm(size, rng, 20.0, 120.0, 0.4)[..., None])
    height = 0.9 * stone + 0.02 * np.asarray(base.height)
    rough = np.clip(0.25 + 0.5 * (1.0 - stone), 0.15, 0.9)
    return Picture(np.clip(colour, 0, 1), height, strength=1.4, ao=0.5 + 0.5 * stone, roughness=rough)


def lace_net(size: int) -> Picture:
    """A net of marble bars, 0.9 m to the tile, with nothing between them, to stand before glass: bars 1.5 cm thick round pointed leaf openings 30 cm across."""
    stone = _soft(leaf_net(size, 4, 4, 0.05), 0.5)
    rng = seeded('lace_net')
    colour = np.array([0.93, 0.94, 0.97], dtype='f4') * (0.94 + 0.06 * fbm(size, rng, 6.0, 60.0, 0.6))[..., None]
    height = stone + 0.05 * fbm(size, rng, 4.0, 40.0, 0.6)
    return Picture(colour, height, strength=1.0, ao=1.0, roughness=0.3, alpha=(stone > 0.35).astype('f4'))


def lace_fringe(size: int) -> Picture:
    """The fringe that hangs in the head of an arch, one tile 1.2 m wide and 1.2 m deep: a bar along the top and four cusped leaves hanging from it, each a thin outline with a rib and a tendril at its tip."""
    y, x = np.mgrid[0:size, 0:size].astype('f4') / size
    top = y < 0.07
    stone = top.astype('f4')
    for k in range(4):
        cx = (k + 0.5) / 4.0
        u = (x - cx) / 0.115
        v = (y - 0.07) / 0.86
        width = np.clip(1.0 - np.maximum(v, 0.0) ** 1.4, 0.0, 1.0) * np.clip(np.sin(np.pi * np.clip(v * 1.15 + 0.08, 0.0, 1.0)) * 1.2, 0.0, 1.0) ** 0.7
        edge = np.abs(np.abs(u) - width)
        outline = (edge < 0.07) & (v >= 0.0) & (v <= 1.0) & (width > 0.02)
        rib = (np.abs(u) < 0.045) & (v >= 0.0) & (v < 0.8)
        tendril = (np.hypot(u - 0.0, v - 0.95) < 0.08) & (np.hypot(u, v - 0.95) > 0.04)
        stone = np.maximum(stone, (outline | rib | tendril).astype('f4'))
    stone = _soft(stone, 0.5)
    rng = seeded('lace_fringe')
    colour = np.array([0.94, 0.95, 0.98], dtype='f4') * (0.94 + 0.06 * fbm(size, rng, 6.0, 60.0, 0.6))[..., None]
    return Picture(colour, stone + 0.05 * fbm(size, rng, 4.0, 40.0, 0.6), strength=0.8, ao=1.0, roughness=0.3, alpha=(stone > 0.4).astype('f4'))


def lace_dapple(size: int) -> Picture:
    """Light that has passed through the net, laid on the floor: soft pale patches in the shape of the leaf openings, a cool white with a trace of green, rose and gold."""
    rng = seeded('lace_dapple')
    openings = 1.0 - leaf_net(size, 4, 4, 0.14, tendrils=False)
    patch = _soft(openings, size / 60.0)
    wobble = np.clip(0.6 + 0.5 * fbm(size, rng, 2.0, 8.0, 1.0), 0.0, 1.0)
    alpha = np.clip(patch * wobble, 0.0, 1.0)
    palette = np.array([0.88, 0.97, 0.95], dtype='f4')
    warm = mix(palette, np.array([1.0, 0.9, 0.78], dtype='f4'), np.clip(0.5 + 0.5 * fbm(size, rng, 1.0, 4.0, 1.0), 0, 1)[..., None])
    return Picture(warm, 0.05 * fbm(size, rng, 3.0, 30.0, 0.6), strength=0.6, ao=1.0, roughness=1.0, emissive=warm * alpha[..., None] * 0.8, alpha=alpha * 0.55, wrap=True)


def _spec(size: int, scale: float, **named: object) -> dict[str, object]:
    return {'size': size, 'scale': scale, **named}


#: What each picture is, as the keywords of :class:`~opengl_towns.heroes.artwork.Art`.
LACE_SPECS: dict[str, dict[str, object]] = {
    'lace_stone': _spec(1024, 1.8, tiled=True, colour=(205, 210, 225), roughness=1.0),
    'lace_net': _spec(512, 0.9, tiled=True, colour=(236, 238, 245), roughness=1.0, mask=True, double_sided=True),
    'lace_fringe': _spec(512, 1.2, tiled=False, colour=(236, 238, 245), roughness=1.0, mask=True, double_sided=True),
    'lace_dapple': _spec(256, 3.0, tiled=True, colour=(225, 245, 240), roughness=1.0, glows=True, alpha=0.99, double_sided=True),
}

#: The function that draws each picture, taking its side in pixels.
LACE_PAINTERS = {'lace_stone': lace_stone, 'lace_net': lace_net, 'lace_fringe': lace_fringe, 'lace_dapple': lace_dapple}
