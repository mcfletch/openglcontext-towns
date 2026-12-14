"""Far levels of detail: everything but the painted walls and the roofs drawn as vertex colours on one primitive.

A tile of the town draws one primitive for each picture it uses, several dozen of them, and the engine pays for each primitive a
viewer draws whatever its size. Past the near levels the oak, iron, stone, glass, paving and plants are a few pixels each, and a
house is a painted wall and a roof. :func:`flatten_far` keeps the materials named by ``keep`` (their name begins with one of the
prefixes) and joins every other primitive into one, ``FLAT``, each vertex carrying its material's average colour; the painted
ground blocks carry the colour of the picture at the vertex, so the patchwork of the ground survives.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
from opengl_extrusions import Mesh, Primitive
from PIL import Image

from openglcontext_towns.consolidate import effective_tint
from openglcontext_towns.materials import Material, MaterialLibrary

__all__ = ['FLAT', 'flatten_far', 'PAINTED']

#: The material the joined primitive wears: plain white, its colour in the vertices.
FLAT = 'far_flat'
#: Materials whose name begins so are painted per vertex from their picture, not by its mean.
PAINTED = ('ground_',)

_PICTURES: dict[Path, np.ndarray] = {}
_MEANS: dict[Path, np.ndarray] = {}


def _linear(stored: np.ndarray) -> np.ndarray:
    """sRGB values in 0 to 1 as linear light, the space a vertex colour is in."""
    return np.where(stored <= 0.04045, stored / 12.92, ((stored + 0.055) / 1.055) ** 2.4)


def _picture(path: Path) -> np.ndarray:
    """A picture as float RGB rows in linear light, reduced to at most 256 on a side."""
    if path not in _PICTURES:
        with Image.open(path) as image:
            image = image.convert('RGB')
            image.thumbnail((256, 256), Image.Resampling.BOX)
            _PICTURES[path] = _linear(np.asarray(image, dtype='f4') / 255.0).astype('f4')
    return _PICTURES[path]


def _mean_linear(path: Path) -> np.ndarray:
    """The average colour of a picture in linear light: a texture is stored as sRGB and a vertex colour is linear, so the mean is taken
    after the conversion, and a mid grey of 0.5 stored is 0.21 here."""
    if path not in _MEANS:
        _MEANS[path] = _picture(path).reshape(-1, 3).astype('f8').mean(axis=0)
    return _MEANS[path]


def _colours(primitive: Primitive, material: Material, library: MaterialLibrary) -> np.ndarray:
    """One RGB colour for each vertex of ``primitive``: its material seen from far off."""
    count = len(primitive.positions)
    tint = np.asarray(effective_tint(material, library), dtype='f4')
    if material.texture is None:
        return np.tile(tint, (count, 1))
    path = library.colour_path(material)
    if not path.exists():
        return np.tile(tint, (count, 1))
    if material.name.startswith(PAINTED):
        picture = _picture(path)
        uv = primitive.attributes['TEXCOORD_0']
        rows = np.clip(np.floor(uv[:, 1] * picture.shape[0]).astype(int), 0, picture.shape[0] - 1)
        cols = np.clip(np.floor(uv[:, 0] * picture.shape[1]).astype(int), 0, picture.shape[1] - 1)
        return picture[rows, cols] * tint
    return (_mean_linear(path) * tint).astype('f4')[None, :].repeat(count, axis=0)


def flatten_far(mesh: Mesh, library: MaterialLibrary, keep: Sequence[str]) -> Mesh:
    """``mesh`` with every primitive whose material does not begin with a prefix in ``keep`` joined into one, vertex colours in place of its pictures."""
    if FLAT not in library:
        library.add(Material(FLAT, plain_roughness=0.9, plain_metallic=0.0))
    kept: list[Primitive] = []
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ('POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT', 'COLOR_0')}
    indices: list[np.ndarray] = []
    count = 0
    for primitive in mesh.primitives:
        name = primitive.extras['material']
        if name.startswith(tuple(keep)):
            kept.append(primitive)
            continue
        material = library[name]
        colours = _colours(primitive, material, library)
        existing = primitive.attributes['COLOR_0'] if 'COLOR_0' in primitive.attributes else np.ones((len(primitive.positions), 4), dtype='f4')
        parts['COLOR_0'].append(np.concatenate([colours * existing[:, :3], existing[:, 3:4]], axis=1).astype('f4'))
        for k in ('POSITION', 'NORMAL', 'TANGENT'):
            parts[k].append(primitive.attributes[k])
        parts['TEXCOORD_0'].append(np.zeros((len(primitive.positions), 2), dtype='f4'))
        indices.append((primitive.indices if primitive.indices is not None else np.arange(len(primitive.positions))).astype('u4') + np.uint32(count))
        count += len(primitive.positions)
    primitives = list(kept)
    if indices:
        primitives.append(Primitive({k: np.concatenate(v) for k, v in parts.items()}, np.concatenate(indices), material=len(primitives),
                                    extras={'material': FLAT}))
    materials = [{'name': p.extras['material']} for p in primitives]
    primitives = [replace(p, material=k) if hasattr(p, '__dataclass_fields__') else p for k, p in enumerate(primitives)]
    return Mesh(primitives, mesh.name, materials)
