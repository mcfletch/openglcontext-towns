"""Flames that move: particles the engine draws, tagged into a document as ``OGLC_hook`` nodes.

A flame is an upright sprite rising, shrinking, reddening and fading, many of them a second, each showing one of four tongues
from a sheet drawn here; sparks go up from a larger fire. The engine steps the emitters as they are drawn, one out of view not
at all and one small on screen less often.
"""
from __future__ import annotations

import base64
import functools
import io

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode
from PIL import Image

from openglcontext_towns.heroes.artwork_core import Array, fbm, ramp, seeded, smoothstep

__all__ = ['FLAME', 'SPARKS', 'PLUME_HEIGHT', 'flame_sheet', 'flame_sheet_png', 'flame_hook', 'flame_effects']

#: Pixels along each side of one tongue of flame on the sheet.
TONGUE = 128

#: The height in metres of a plume drawn at a scale of 1.
PLUME_HEIGHT = 0.5

FLAME: dict[str, object] = {
    'kind': 'fire', 'upright': True, 'sheetColumns': 2, 'sheetRows': 2, 'prewarm': 1.5, 'blending': 'additive',
    'rate': 24.0, 'maxParticles': 48, 'lifetime': 0.66, 'lifetimeVariation': 0.35,
    'speed': 0.25, 'speedVariation': 0.4, 'spread': 0.24, 'gravity': [0.0, 0.42, 0.0], 'drag': 0.8,
    'size': 0.36, 'endSize': 0.1, 'sizeVariation': 0.3, 'spin': 0.0, 'spinVariation': 0.0,
    'color': [1.0, 0.82, 0.66], 'endColor': [0.8, 0.24, 0.08], 'alpha': 0.55, 'endAlpha': 0.0,
}

SPARKS: dict[str, object] = {
    'kind': 'sparks', 'prewarm': 2.0,
    'rate': 5.0, 'maxParticles': 24, 'lifetime': 0.9, 'lifetimeVariation': 0.5,
    'speed': 0.45, 'speedVariation': 0.5, 'spread': 0.5, 'gravity': [0.0, 0.15, 0.0], 'drag': 0.7,
    'size': 0.016, 'endSize': 0.006, 'color': [1.0, 0.68, 0.25], 'endColor': [1.0, 0.25, 0.03],
}


def _tongue(rng: np.random.Generator) -> Array:
    """One tongue of flame as ``(TONGUE, TONGUE, 4)``, 0 to 1: broad and white-yellow low down, drawn out to a ragged red tip."""
    row, column = np.mgrid[0:TONGUE, 0:TONGUE].astype('f4') + 0.5
    across = column / TONGUE * 2.0 - 1.0
    up = 1.0 - row / TONGUE
    # the whole shape is pushed about by noise, more the higher it is
    sway = fbm(TONGUE, rng, 1.5, 7.0, 1.3)
    flicker = fbm(TONGUE, rng, 3.0, 18.0, 1.0)
    across = across + (0.16 * sway + 0.05 * flicker) * up + 0.18 * np.sin(up * rng.uniform(4.0, 7.0) + rng.uniform(0.0, 6.0)) * up ** 1.3
    rise = np.clip((up - 0.08) / 0.8, 0.0, 1.0)
    half = 0.5 * np.sin(np.pi * np.clip(rise * 0.78 + 0.16, 0.0, 1.0)) * (1.0 - rise) ** 0.45 + 1e-3
    body = np.clip(1.0 - (np.abs(across) / half) ** 2, 0.0, 1.0)
    # holes and licks in the upper part
    body = body - np.clip(fbm(TONGUE, rng, 3.0, 14.0, 0.9), 0.0, None) * 0.42 * rise
    heat = np.clip(body, 0.0, 1.0) * smoothstep(0.05, 0.2, up) * (1.0 - smoothstep(0.82, 0.93, up))
    margin = np.minimum(np.minimum(column, TONGUE - column), np.minimum(row, TONGUE - row))
    heat = heat * smoothstep(2.0, 10.0, margin)
    colour = ramp(np.clip(heat * (1.15 - 0.5 * rise), 0.0, 1.0),
                  ((0.0, (110, 10, 0)), (0.3, (215, 58, 2)), (0.55, (255, 128, 12)), (0.8, (255, 196, 64)), (1.0, (255, 240, 180))))
    return np.dstack([colour, smoothstep(0.0, 0.55, heat)])


@functools.cache
def flame_sheet_png() -> bytes:
    """Four tongues of flame, two by two, as a PNG."""
    rng = seeded('flame_sheet')
    cells = [_tongue(rng) for _ in range(4)]
    sheet = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
    stream = io.BytesIO()
    Image.fromarray((np.clip(sheet, 0.0, 1.0) * 255).round().astype(np.uint8)).save(stream, format='PNG', optimize=True)
    return stream.getvalue()


@functools.cache
def flame_sheet() -> str:
    """The sheet of tongues (:func:`flame_sheet_png`) as a ``data:image/png`` URI."""
    return 'data:image/png;base64,' + base64.b64encode(flame_sheet_png()).decode('ascii')


def flame_hook(height: float, seed: int, texture: str | None = None, **changes: object) -> dict[str, object]:
    """The ``OGLC_hook`` of a plume of flame ``height`` metres tall, its sheet ``texture`` (a file beside the document), or the
    sheet carried in the hook. ``changes`` are emitter fields that differ from :data:`FLAME`'s."""
    return {**FLAME, 'texture': texture or flame_sheet(), 'scale': height / PLUME_HEIGHT, 'seed': seed, **changes}


def flame_effects(name: str, position: tuple[float, float, float], height: float, seed: int = 1, *, sparks: bool = False,
                  texture: str | None = None, **changes: object) -> SceneNode:
    """The node ``<name>`` standing a plume of flame ``height`` metres tall at ``position``, with sparks over it where asked.
    Nothing walks into it."""
    children = [SceneNode(name='%s-flame' % name, hook=flame_hook(height, seed, texture, **changes))]
    if sparks:
        children.append(SceneNode(name='%s-sparks' % name, hook={**SPARKS, 'scale': max(height, 0.6), 'seed': seed + 1}))
    return SceneNode(name=name, translation=position, children=children, extras={'OGLC_collides': False})
