"""The flames of the shop's fires: particles the engine draws, tagged into the document as ``OGLC_hook`` nodes.

Each fire is three plumes of flame over its logs and a few sparks. A flame particle shows one of four tongues from a sheet drawn here
and carried in the document as a ``data:`` URI, rises, shrinks, reddens and fades.
"""
from __future__ import annotations

import base64
import functools
import io

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode
from PIL import Image

from openglcontext_towns.heroes.artwork_core import Array, fbm, ramp, seeded, smoothstep
from openglcontext_towns.heroes.model import quaternion_y

__all__ = ['FLAMES', 'flame_sheet', 'fire_effects']

#: Pixels along each side of one tongue of flame on the sheet.
TONGUE = 128

#: Where each plume stands in the fire's own frame (across the hearth, up, out), and how big it is.
FLAMES = (((-0.19, 0.23, 0.08), 0.9), ((0.01, 0.27, -0.01), 1.15), ((0.19, 0.22, 0.09), 0.85))

_FLAME = {
    'kind': 'fire', 'upright': True, 'sheetColumns': 2, 'sheetRows': 2, 'prewarm': 1.5, 'blending': 'additive',
    'rate': 24.0, 'maxParticles': 48, 'lifetime': 0.66, 'lifetimeVariation': 0.35,
    'speed': 0.25, 'speedVariation': 0.4, 'spread': 0.24, 'gravity': [0.0, 0.42, 0.0], 'drag': 0.8,
    'size': 0.36, 'endSize': 0.1, 'sizeVariation': 0.3, 'spin': 0.0, 'spinVariation': 0.0,
    'color': [1.0, 0.82, 0.66], 'endColor': [0.8, 0.24, 0.08], 'alpha': 0.55, 'endAlpha': 0.0,
}

_SPARKS = {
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
def flame_sheet() -> str:
    """Four tongues of flame, two by two, as a ``data:image/png`` URI."""
    rng = seeded('flame_sheet')
    cells = [_tongue(rng) for _ in range(4)]
    sheet = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
    stream = io.BytesIO()
    Image.fromarray((np.clip(sheet, 0.0, 1.0) * 255).round().astype(np.uint8)).save(stream, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def _scaled(hook: dict[str, object], size: float, seed: int) -> dict[str, object]:
    return {**hook, 'scale': size, 'seed': seed}


def fire_effects(name: str, position: tuple[float, float, float], yaw: float) -> SceneNode:
    """The node ``<name>-flames`` that stands the flames and sparks over a fire placed at ``position`` turned ``yaw``."""
    emitters = [SceneNode(name='%s-flame-%d' % (name, k), translation=at, hook=_scaled({**_FLAME, 'texture': flame_sheet()}, size, 11 + k))
                for k, (at, size) in enumerate(FLAMES)]
    emitters.append(SceneNode(name='%s-sparks' % name, translation=(0.0, 0.26, 0.0), hook=_scaled(_SPARKS, 1.0, 29)))
    return SceneNode(name='%s-flames' % name, translation=position, rotation=quaternion_y(yaw), children=emitters, extras={'OGLC_collides': False})
