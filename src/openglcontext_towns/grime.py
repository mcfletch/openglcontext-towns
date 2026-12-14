"""Soot and squalor on what is not a building: the ground, the streets and the cloth of the stalls.

A building carries its own (``Weathering.squalor`` and ``Weathering.soot``, so that a building is built once for each setting). The ground,
the cobbles and kerbs of the ways and the awnings and sails are made in the tile, so the tile applies them to their vertex colours at
the end: at darkness 1 the ground is a third as bright and a stall's cloth is dark and brown, and squalor browns the ground with mud.
Lamps and glass are left alone.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from opengl_extrusions import Mesh

__all__ = ['grime_mesh', 'GROUND', 'CLOTH']

#: The materials of the ground and the ways, which soot darkens and squalor browns.
GROUND = ('ground_', 'cobble', 'dirt_', 'flagstone', 'stone_dark', 'mud', 'grass')
#: The cloth of stalls and awnings, which soot darkens and dusts.
CLOTH = ('awning_', 'sail', 'curtain')
MUD = np.array([0.50, 0.38, 0.27])
DUST = np.array([0.62, 0.55, 0.45])


def grime_mesh(mesh: Mesh, squalor: float, darkness: float) -> Mesh:
    """``mesh`` with its ground and cloth darkened by ``darkness`` and its ground browned by ``squalor``, each 0 to 1; the same mesh at 0 and 0."""
    if squalor <= 0.0 and darkness <= 0.0:
        return mesh
    black = 1.0 - 0.67 * darkness
    primitives = []
    for primitive in mesh.primitives:
        name = primitive.extras['material']
        colours = primitive.attributes.get('COLOR_0')
        if colours is None or not len(colours):
            primitives.append(primitive)
            continue
        if name.startswith(GROUND):
            tint = (1.0 + 0.6 * squalor * (MUD / MUD.max() - 1.0)) * black
        elif name.startswith(CLOTH) and darkness > 0.0:
            tint = (1.0 + darkness * (DUST - 1.0)) * (1.0 - 0.4 * darkness)
        else:
            primitives.append(primitive)
            continue
        shaded = np.array(colours, dtype='f4')
        shaded[:, :3] = shaded[:, :3] * tint.astype('f4') if isinstance(tint, np.ndarray) else shaded[:, :3] * np.float32(tint)
        primitives.append(replace(primitive, attributes={**primitive.attributes, 'COLOR_0': shaded}))
    return Mesh(primitives, mesh.name, mesh.materials)
