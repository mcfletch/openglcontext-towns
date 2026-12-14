"""A model built once at several levels of detail, and the glTF nodes that place it.

A :class:`Model` is a furnishing, a prop or a part of a building: a function that draws into a
:class:`~openglcontext_towns.frame.Frame` at the origin, run once for each level of detail it offers. The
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

from openglcontext_towns.engine import MaterialCache, scene_nodes
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder

__all__ = ['Model', 'build_model', 'placed', 'part_nodes', 'quaternion_y', 'mesh_primitives', 'FURNISHING_COVERAGE']

#: What a model's builder is given: the frame to draw in (its ``detail`` is the level being made).
Builder = Callable[[Frame], None]


@dataclass
class Model:
    """A thing built at ``len(levels)`` levels of detail, finest first, in its own frame (origin on the floor, front toward +z)."""

    name: str
    levels: list[Mesh]
    #: Each level's primitives as the engine draws them, made once per document by :meth:`primitives`.
    _drawn: dict[int, list[PBRMesh]] = field(default_factory=dict, repr=False)
    #: The parts that move on their own, by name: models whose origin is the pivot (see :meth:`~openglcontext_towns.frame.Frame.split`).
    parts: dict[str, Model] = field(default_factory=dict)
    #: Each part's pivot in this model's frame.
    pivots: dict[str, tuple[float, ...]] = field(default_factory=dict)

    def triangles(self, level: int = 0) -> int:
        """How many triangles the level ``level`` holds, with those of its parts."""
        return self.body_triangles(level) + sum(part.triangles(level) for part in self.parts.values())

    def body_triangles(self, level: int = 0) -> int:
        """How many triangles the level ``level`` holds without its parts."""
        return sum(int(np.asarray(p.indices).size) for p in self.levels[min(level, len(self.levels) - 1)].primitives) // 3

    def primitives(self, cache: MaterialCache, level: int = 0) -> list[PBRMesh]:
        """The engine meshes of one level, one for each material, shared by every node that places the model."""
        level = min(level, len(self.levels) - 1)
        if level not in self._drawn:
            self._drawn[level] = mesh_primitives(self.levels[level], cache)
        return self._drawn[level]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The lowest and highest corner of the finest level, with the parts at rest at their pivots."""
        points = [np.asarray(p.positions) for p in self.levels[0].primitives]
        points += [np.asarray(p.positions) + np.asarray(self.pivots[key]) for key, part in self.parts.items() for p in part.levels[0].primitives]
        every = np.concatenate(points)
        return every.min(axis=0), every.max(axis=0)


def mesh_primitives(mesh: Mesh, cache: MaterialCache) -> list[PBRMesh]:
    """The engine meshes of ``mesh``: one for each material, with the material's appearance."""
    return [node.mesh for node in scene_nodes(mesh, cache) if isinstance(node.mesh, PBRMesh)]


def build_model(library: MaterialLibrary, name: str, builder: Builder, *, levels: Sequence[int] = (0, 1, 2),
                cell: float | Sequence[float] = 0.75, weathering: Callable[[], Weathering | None] | None = None) -> Model:
    """Run ``builder`` once for each detail in ``levels``; the meshes are the model's levels, finest first.

    Detail 0 draws everything. Higher numbers leave out what cannot be seen from further away, and a
    builder says which by reading ``frame.detail``; a builder that ignores it yields levels that repeat.
    ``weathering`` makes the :class:`~openglcontext_towns.frame.Weathering` each level is built under (a new one for each, so every
    level ages alike). ``cell`` is the largest cell a displaced face is cut into, in metres: one figure, or one for each
    level, since a far level need not follow the wobble of a wall.
    """
    made = []
    part_levels: dict[str, dict[int, Mesh]] = {}
    pivots: dict[str, tuple[float, ...]] = {}
    cells = [float(cell)] * len(levels) if isinstance(cell, (int, float)) else list(cell)
    for level, (detail, cell_size) in enumerate(zip(levels, cells)):
        mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=cell_size)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, weathering() if weathering is not None else None, detail=detail)
        frame.parts = {}
        with frame.active():
            builder(frame)
        made.append(mesh.mesh(name))
        for part, (part_mesh, pivot) in frame.parts.items():
            part_mesh.flush_colors()
            part_levels.setdefault(part, {})[level] = part_mesh.mesh('%s/%s' % (name, part))
            pivots[part] = pivot
    # a part the builder leaves out of a level has nothing there: it is not drawn from that far
    parts = {part: Model('%s/%s' % (name, part), [found.get(k) or Mesh([], '%s/%s' % (name, part)) for k in range(len(made))]) for part, found in part_levels.items()}
    return Model(name, made, parts=parts, pivots=pivots)


def quaternion_y(angle: float) -> tuple[float, float, float, float]:
    """The xyzw quaternion for a turn of ``angle`` radians about +Y."""
    half = angle / 2.0
    return (0.0, float(np.sin(half)), 0.0, float(np.cos(half)))


#: The share of the window's height at which each level of a furnishing takes over, from the finest: a table is
#: its finest level up to about 18 m and its coarsest from about 45 m, at the engine's default field of view.
FURNISHING_COVERAGE = (0.12, 0.04, 0.0)


def placed(model: Model, cache: MaterialCache, position: Sequence[float], yaw: float = 0.0, *, name: str | None = None,
           coverage: Sequence[float] | None = None, scale: float = 1.0, extras: dict[str, Any] | None = None) -> SceneNode:
    """The node that places ``model`` at ``position`` turned ``yaw`` radians, carrying the model's coarser levels as its ``MSFT_lod`` alternatives.

    ``coverage`` is the share of the window's height at which each level takes over, one figure for each
    level, as ``MSFT_screencoverage``; the default suits a piece of furniture.
    """
    levels = [SceneNode(mesh=model.primitives(cache, level) or None, name='%s-L%d' % (name or model.name, level))
              for level in range(len(model.levels))]
    figures = list(coverage if coverage is not None else FURNISHING_COVERAGE[:len(levels)])
    if len(figures) != len(levels):
        figures = [0.5 ** (k + 1) for k in range(len(levels) - 1)] + [0.0]
    return SceneNode(mesh=levels[0].mesh, name=name or model.name, translation=tuple(float(v) for v in position),
                     rotation=quaternion_y(yaw), scale=(scale, scale, scale) if scale != 1.0 else None, extras=extras,
                     lod=levels[1:], lod_coverage=figures if len(levels) > 1 else None)


def part_nodes(model: Model, cache: MaterialCache, name: str) -> list[SceneNode]:
    """The nodes that place ``model``'s moving parts, each at its pivot in the model's frame and named ``<name>-<part>``.

    They are the children of the node that places the model. A part does not collide: it moves, and the collision mesh is made from the rest pose.
    """
    return [placed(part, cache, model.pivots[key], 0.0, name='%s-%s' % (name, key), extras={'OGLC_collides': False}) for key, part in model.parts.items()]
