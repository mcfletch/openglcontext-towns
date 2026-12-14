"""The light of a town's lamps and lit windows, baked into the vertex colours of what stands near them.

The engine lights a frame with eight lamps at most, and a night street has dozens in view. A tile is lit once, when it is made:
each vertex is brightened by the lamps within reach of it, by the cosine of the angle between its normal and the lamp, and by a falloff
that reaches zero at the lamp's radius, in the lamp's warm colour. The scene's own night light (the sky, the moon) lights the rest, so a
wall with no lamp near is as dark as the hour makes it and one beside a lamp is lit. The light is the same from every side a surface is
seen from: it has no shadow and no highlight.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from opengl_extrusions import Mesh, Primitive

__all__ = ['Emitter', 'LAMP', 'WINDOW', 'light_mesh', 'UNLIT']


@dataclass(frozen=True)
class Emitter:
    """A point that lights what is near it: where it is (x, y, z), its colour, its power (1 is a street lamp) and its reach in metres."""

    position: tuple[float, float, float]
    colour: tuple[float, float, float]
    power: float
    radius: float


#: A lamp on a street, and the lit windows of a house, as templates: ``replace(LAMP, position=...)``.
LAMP = Emitter((0.0, 0.0, 0.0), (1.0, 0.66, 0.32), 1.0, 15.0)
WINDOW = Emitter((0.0, 0.0, 0.0), (1.0, 0.72, 0.42), 0.5, 9.0)

#: How much a lamp of power 1 adds to a surface at a distance of nothing, as a multiple of what the surface was, and how far from the
#: lamp the light has fallen to half of that and more (metres); the light then falls with the square of the distance.
GAIN = 5.0
SOFTEN = 2.4
#: Materials that are light or water already, which a lamp does not light again.
UNLIT = frozenset({'light_pool', 'water', 'glass'})


def light_mesh(mesh: Mesh, emitters: Sequence[Emitter]) -> Mesh:
    """``mesh`` with the light of ``emitters`` in its vertex colours; the mesh itself where there are none."""
    if not emitters:
        return mesh
    sources = np.array([e.position for e in emitters], dtype='f8')
    reach = np.array([e.radius for e in emitters], dtype='f8')
    colours = np.array([e.colour for e in emitters], dtype='f8') * np.array([e.power for e in emitters], dtype='f8')[:, None]
    primitives: list[Primitive] = []
    for primitive in mesh.primitives:
        if primitive.extras.get('material') in UNLIT or 'NORMAL' not in primitive.attributes:
            primitives.append(primitive)
            continue
        positions = primitive.attributes['POSITION'].astype('f8')
        normals = primitive.attributes['NORMAL'].astype('f8')
        low, high = positions.min(axis=0), positions.max(axis=0)
        added = np.zeros((len(positions), 3))
        for k in range(len(sources)):
            nearest = np.clip(sources[k], low, high)
            if float(np.linalg.norm(nearest - sources[k])) >= reach[k]:
                continue
            offset = sources[k] - positions
            distance = np.linalg.norm(offset, axis=1)
            near = np.flatnonzero(distance < reach[k])
            if not len(near):
                continue
            d = distance[near]
            facing = np.clip(np.einsum('ij,ij->i', normals[near], offset[near]) / np.maximum(d, 1e-6), 0.0, 1.0)
            fall = (1.0 - (d / reach[k]) ** 2) ** 2 / (1.0 + (d / SOFTEN) ** 2)
            added[near] += colours[k] * (facing * fall)[:, None]
        if not added.any():
            primitives.append(primitive)
            continue
        base = primitive.attributes['COLOR_0'] if 'COLOR_0' in primitive.attributes else np.ones((len(positions), 4), dtype='f4')
        lit = base.astype('f8').copy()
        lit[:, :3] *= 1.0 + GAIN * added
        attributes = dict(primitive.attributes)
        attributes['COLOR_0'] = lit.astype('f4')
        primitives.append(Primitive(attributes, primitive.indices, primitive.mode, primitive.material, dict(primitive.extras)))
    return Mesh(primitives, mesh.name, mesh.materials)
