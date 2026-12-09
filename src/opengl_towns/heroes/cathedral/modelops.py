"""Operations on built models: the mirror image of a model, for the half of a symmetrical building that is not its own copy turned round."""
from __future__ import annotations

import numpy as np
from opengl_extrusions import Mesh, Primitive

from opengl_towns.heroes.model import Model

__all__ = ['mirror_model']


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
