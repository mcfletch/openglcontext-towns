"""A model built once at several levels of detail, and the glTF nodes that place it.

A :class:`Model` is a furnishing, a prop or a part of a building: a function that draws into a
:class:`~opengl_towns.frame.Frame` at the origin, run once for each level of detail it offers. The
meshes it makes are written once and every node that places the model shares them, so forty trestle
tables are one mesh, three levels of it, and forty small nodes.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from opengl_extrusions import Mesh
from OpenGLContext.loaders.gltf.writer import SceneNode
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from opengl_towns.engine import MaterialCache, scene_nodes
from opengl_towns.frame import Frame
from opengl_towns.materials import MaterialLibrary
from opengl_towns.meshbuilder import MeshBuilder

__all__ = ['Model', 'build_model', 'placed', 'quaternion_y', 'mesh_primitives']

#: What a model's builder is given: the frame to draw in (its ``detail`` is the level being made).
Builder = Callable[[Frame], None]


@dataclass
class Model:
    """A thing built at ``len(levels)`` levels of detail, finest first, in its own frame (origin on the floor, front toward +z)."""

    name: str
    levels: list[Mesh]
    #: Each level's primitives as the engine draws them, made once per document by :meth:`primitives`.
    _drawn: dict[int, list[PBRMesh]] = field(default_factory=dict, repr=False)

    def triangles(self, level: int = 0) -> int:
        """How many triangles the level ``level`` holds."""
        return sum(len(p.indices) for p in self.levels[min(level, len(self.levels) - 1)].primitives) // 3

    def primitives(self, cache: MaterialCache, level: int = 0) -> list[PBRMesh]:
        """The engine meshes of one level, one for each material, shared by every node that places the model."""
        level = min(level, len(self.levels) - 1)
        if level not in self._drawn:
            self._drawn[level] = mesh_primitives(self.levels[level], cache)
        return self._drawn[level]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The lowest and highest corner of the finest level."""
        points = np.concatenate([np.asarray(p.positions) for p in self.levels[0].primitives])
        return points.min(axis=0), points.max(axis=0)


def mesh_primitives(mesh: Mesh, cache: MaterialCache) -> list[PBRMesh]:
    """The engine meshes of ``mesh``: one for each material, with the material's appearance."""
    return [node.mesh for node in scene_nodes(mesh, cache) if isinstance(node.mesh, PBRMesh)]


def build_model(library: MaterialLibrary, name: str, builder: Builder, *, levels: Sequence[int] = (0, 1, 2),
                cell: float = 0.75) -> Model:
    """Run ``builder`` once for each detail in ``levels``; the meshes are the model's levels, finest first.

    Detail 0 draws everything. Higher numbers leave out what cannot be seen from further away, and a
    builder says which by reading ``frame.detail``; a builder that ignores it yields levels that repeat.
    """
    made = []
    for detail in levels:
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=cell)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
        builder(frame)
        made.append(mesh.mesh(name))
    return Model(name, made)


def quaternion_y(angle: float) -> tuple[float, float, float, float]:
    """The xyzw quaternion for a turn of ``angle`` radians about +Y."""
    half = angle / 2.0
    return (0.0, float(np.sin(half)), 0.0, float(np.cos(half)))


def placed(model: Model, cache: MaterialCache, position: Sequence[float], yaw: float = 0.0, *, name: str | None = None,
           coverage: Sequence[float] | None = None, scale: float = 1.0, extras: dict[str, Any] | None = None
           ) -> list[SceneNode]:
    """The nodes that place ``model`` at ``position`` turned ``yaw`` radians: one node for each level, finest first.

    The first node carries the placement and the levels follow it with no placement of their own, the
    form :meth:`OpenGLContext.loaders.gltf.writer.GLTFWriter.add_lod` writes as ``MSFT_lod``.
    ``coverage`` is the share of the window's height at which each level takes over, as
    ``MSFT_screencoverage``; a one-level model returns one node.
    """
    nodes = [SceneNode(mesh=model.primitives(cache, level), name=name or model.name,
                       **({'translation': tuple(float(v) for v in position), 'rotation': quaternion_y(yaw),
                           'scale': (scale, scale, scale), 'extras': extras} if level == 0 else {}))
             for level in range(len(model.levels))]
    return nodes
