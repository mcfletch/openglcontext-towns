"""Operations on built models: the mirror image of a model, for the half of a symmetrical building that is not its own copy turned round, the part
of a model that meets a test, and the merging of several placed models into one.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from opengl_extrusions import Mesh, Primitive

from openglcontext_towns.heroes.model import Model

__all__ = ['mirror_model', 'selected_model', 'merged_model']

#: A model where it is placed: the model, its position and its turn about +y in radians.
Placed = tuple[Model, Sequence[float], float]


def _mirrored(primitive: Primitive) -> Primitive:
    """The primitive reflected across the plane ``x = 0``: positions, normals and tangents mirrored and every triangle's winding reversed."""
    attributes = {}
    for key, value in primitive.attributes.items():
        array = np.array(value, dtype='f4')
        if key in ('NORMAL', 'TANGENT'):
            array[:, 0] *= -1.0
        if key == 'TANGENT':
            array[:, 3] *= -1.0
        attributes[key] = array
    positions = np.array(primitive.positions, dtype='f4')
    positions[:, 0] *= -1.0
    triangles = np.asarray(primitive.indices).reshape(-1, 3)
    flipped = triangles[:, [0, 2, 1]].reshape(-1)
    return Primitive({**attributes, 'POSITION': positions}, flipped, material=primitive.material, extras=primitive.extras)


def mirror_model(model: Model, name: str | None = None) -> Model:
    """``model`` reflected across ``x = 0``, a model of its own with the same levels of detail."""
    levels = [Mesh([_mirrored(p) for p in level.primitives], level.name, list(level.materials)) for level in model.levels]
    return Model(name or model.name + '-mirrored', levels)


def selected_model(model: Model, keep: Callable[[np.ndarray], np.ndarray], name: str) -> Model:
    """The triangles of the finest level of ``model`` that ``keep`` chooses, as a model of one level.

    ``keep`` is given the corners of a primitive's triangles as an ``(n, 3, 3)`` array and answers ``n`` booleans.
    """
    primitives: list[Primitive] = []
    for primitive in model.levels[0].primitives:
        triangles = np.asarray(primitive.indices, dtype='u4').reshape(-1, 3)
        chosen = triangles[keep(np.asarray(primitive.positions, dtype='f8')[triangles])]
        if not len(chosen):
            continue
        used, indices = np.unique(chosen, return_inverse=True)
        attributes = {key: np.asarray(value, dtype='f4')[used] for key, value in primitive.attributes.items()}
        primitives.append(Primitive(attributes, indices.reshape(-1).astype('u4'), material=len(primitives), extras=primitive.extras))
    return Model(name, [Mesh(primitives, name, [{'name': p.extras['material']} for p in primitives])])


def _moved(primitive: Primitive, position: Sequence[float], yaw: float) -> dict[str, np.ndarray]:
    """The primitive's attributes turned ``yaw`` radians about +y and moved to ``position``."""
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype='f4')
    out = {}
    for key, value in primitive.attributes.items():
        array = np.array(value, dtype='f4')
        if key in ('POSITION', 'NORMAL', 'TANGENT'):
            array[:, :3] = array[:, :3] @ turn.T
        if key == 'POSITION':
            array += np.asarray(position, dtype='f4')
        out[key] = array
    return out


def merged_model(name: str, placements: Sequence[Placed], *, level: int = 0, material: str | None = None) -> Model:
    """One level of each placed model, joined into a model of one level with a primitive for each material.

    The result is drawn at the origin. ``level`` is the level of detail taken from each model (``-1`` is the coarsest). ``material`` dresses every
    triangle alike, which makes one primitive of the whole: for geometry whose looks do not matter, such as a shadow caster.
    """
    gathered: dict[str, list[tuple[dict[str, np.ndarray], np.ndarray]]] = {}
    for model, position, yaw in placements:
        for primitive in model.levels[level].primitives:
            dressed = material or primitive.extras['material']
            gathered.setdefault(dressed, []).append((_moved(primitive, position, yaw), np.asarray(primitive.indices, dtype='u4').reshape(-1)))
    primitives = []
    for slot, (dressed, parts) in enumerate(gathered.items()):
        offsets = np.cumsum([0] + [len(attributes['POSITION']) for attributes, _ in parts[:-1]])
        shared = set.intersection(*(set(attributes) for attributes, _ in parts))
        attributes = {key: np.concatenate([a[key] for a, _ in parts]) for key in parts[0][0] if key in shared}
        indices = np.concatenate([index + np.uint32(offset) for (_, index), offset in zip(parts, offsets, strict=True)])
        primitives.append(Primitive(attributes, indices, material=slot, extras={'material': dressed}))
    return Model(name, [Mesh(primitives, name, [{'name': dressed} for dressed in gathered])])
