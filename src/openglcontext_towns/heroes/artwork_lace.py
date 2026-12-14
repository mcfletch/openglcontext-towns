"""Lace in stone: the pictures of the elvish cathedral's carving and of the light that comes through its tracery.

:func:`lace_stone` is a wall carved in low relief with a lattice of ogee boughs and flowers, :func:`lace_net` a net of pointed leaf openings as a cut-out, for a lantern or
a window seen from far off, and :func:`lace_dapple` the soft patches of light the net lets through, laid on the floor.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from openglcontext_towns.heroes.artwork_core import Picture, blur, fbm, mix, seeded
from openglcontext_towns.heroes.artwork_marble import marble_white

__all__ = ['lace_stone', 'lace_net', 'lace_dapple', 'leaf_net', 'carved_lattice', 'LACE_SPECS', 'LACE_PAINTERS']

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


def carved_lattice(size: int, columns: int = 3, rows: int = 2) -> Array:
    """The raised lines of the wall's carving, 1 on a line and 0 on the ground, repeating over the picture: two sets of ogee boughs that part and
    meet, a six-petalled flower in each of the openings between them and a ring where they cross."""
    wide, high = size / columns, size / rows
    fine = 2
    canvas = Image.new('L', (size * fine, size * fine), 0)
    draw = ImageDraw.Draw(canvas)

    def line(points: Array, width: float) -> None:
        for dx in (-size, 0, size):
            for dy in (-size, 0, size):
                draw.line([((x + dx) * fine, (y + dy) * fine) for x, y in points], fill=255, width=max(1, int(width * size * fine)), joint='curve')

    t = np.linspace(0.0, 1.0, 97)
    for column in range(columns):
        x = column * wide
        for side in (-1.0, 1.0):
            # each bough swings half a cell to either side, so that neighbours meet at every other half row
            wave = x + side * wide / 4.0 * (1.0 - np.cos(2.0 * np.pi * t * rows))
            line(np.stack([wave, t * size], axis=1), 0.011)
            line(np.stack([wave + side * wide * 0.06, t * size], axis=1), 0.0045)
    for column in range(columns):
        for row in range(rows):
            for cx, cy in ((column * wide, (row + 0.5) * high), ((column + 0.5) * wide, row * high)):
                reach = min(wide, high) * 0.2
                for k in range(6):
                    a = np.pi / 2.0 + k * np.pi / 3.0
                    along = np.linspace(0.0, 1.0, 16)
                    for turn in (-1.0, 1.0):
                        out = along * reach
                        across = turn * np.sin(np.pi * along) * reach * 0.22
                        line(np.stack([cx + out * np.cos(a) - across * np.sin(a), cy + out * np.sin(a) + across * np.cos(a)], axis=1), 0.0045)
            ring = np.linspace(0.0, 2.0 * np.pi, 33)
            for cx, cy in ((column * wide, row * high), ((column + 0.5) * wide, (row + 0.5) * high)):
                line(np.stack([cx + 0.07 * wide * np.cos(ring), cy + 0.07 * wide * np.sin(ring)], axis=1), 0.006)
    return np.asarray(canvas.resize((size, size), Image.Resampling.LANCZOS), dtype='f4') / 255.0


def lace_stone(size: int) -> Picture:
    """White marble carved in low relief, 2.4 m to the tile: a lattice of ogee boughs and flowers raised and polished over a faintly blue ground."""
    rng = seeded('lace_stone')
    base = marble_white(size)
    raised = _soft(carved_lattice(size), size / 500.0)
    ground = np.array([0.95, 0.97, 1.0], dtype='f4')
    colour = base.colour * mix(ground * 0.98, np.array([1.04, 1.04, 1.04], dtype='f4'), raised[..., None])
    colour = colour * (0.98 + 0.02 * fbm(size, rng, 20.0, 120.0, 0.4)[..., None])
    height = 0.8 * raised + 0.05 * np.asarray(base.height)
    rough = np.clip(0.25 + 0.3 * (1.0 - raised), 0.15, 0.9)
    return Picture(np.clip(colour, 0, 1), height, strength=1.2, ao=0.86 + 0.14 * raised, roughness=rough)


def lace_net(size: int) -> Picture:
    """A net of marble bars, 0.9 m to the tile, with nothing between them, to stand before glass: bars 1.5 cm thick round pointed leaf openings 30 cm across."""
    stone = _soft(leaf_net(size, 4, 4, 0.05), 0.5)
    rng = seeded('lace_net')
    colour = np.array([0.93, 0.94, 0.97], dtype='f4') * (0.94 + 0.06 * fbm(size, rng, 6.0, 60.0, 0.6))[..., None]
    height = stone + 0.05 * fbm(size, rng, 4.0, 40.0, 0.6)
    return Picture(colour, height, strength=1.0, ao=1.0, roughness=0.3, alpha=(stone > 0.35).astype('f4'))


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


#: What each picture is, as the keywords of :class:`~openglcontext_towns.heroes.artwork.Art`.
LACE_SPECS: dict[str, dict[str, object]] = {
    'lace_stone': _spec(1024, 2.4, tiled=True, colour=(222, 226, 236), roughness=1.0),
    'lace_net': _spec(512, 0.9, tiled=True, colour=(236, 238, 245), roughness=1.0, mask=True, double_sided=True),
    'lace_dapple': _spec(256, 3.0, tiled=True, colour=(225, 245, 240), roughness=1.0, glows=True, alpha=0.99, double_sided=True),
}

#: The function that draws each picture, taking its side in pixels.
LACE_PAINTERS = {'lace_stone': lace_stone, 'lace_net': lace_net, 'lace_dapple': lace_dapple}
