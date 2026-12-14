"""Broadleaf trees from the engine forest demo's maple meshes, placed as ordinary mesh geometry."""
from __future__ import annotations

import importlib.util
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder

__all__ = ['TreeCatalogue', 'Tree', 'trees_directory', 'place_tree']

#: The four maple meshes of the forest demo, 1 m tall, trunk on the origin.
MAPLES = 4


@dataclass(frozen=True)
class Tree:
    """A tree model one unit tall with its trunk on the origin: the wood and the leaf cards, and the names of their materials."""

    bark: Primitive
    leaves: Primitive
    bark_material: str = 'tree_maple_bark'
    leaf_material: str = 'tree_maple_leaves'


def trees_directory() -> Path | None:
    """The folder holding ``maple0.npz`` and its pictures: ``$OPENGLCONTEXT_TOWNS_TREES``, else the forest demo's assets."""
    env = os.environ.get('OPENGLCONTEXT_TOWNS_TREES')
    if env:
        return Path(env)
    spec = importlib.util.find_spec('openglcontext_forest_demo')
    if spec is not None and spec.submodule_search_locations:
        folder = Path(next(iter(spec.submodule_search_locations))) / 'assets'
        if (folder / 'maple0.npz').is_file():
            return folder
    return None


class TreeCatalogue:
    """The maples found under a folder, with bark and leaf pictures registered as materials, or the ``trees`` given.

    The catalogue is empty when no folder holds them, and callers then build a simple lump of
    foliage instead. ``trees`` are models whose materials are already in the library; the folder is then not read.
    """

    BARK = 'tree_maple_bark'
    LEAVES = 'tree_maple_leaves'

    def __init__(self, library: MaterialLibrary, directory: Path | None = None, trees: Sequence[Tree] | None = None) -> None:
        self.trees: list[Tree] = []
        if trees is not None:
            self.trees.extend(trees)
            return
        folder = directory if directory is not None else trees_directory()
        if folder is None or not (folder / 'maple0.npz').is_file():
            return
        for stem, source in ((self.BARK, 'maple_bark.png'), (self.LEAVES, 'maple_leaves.png')):
            target = library.textures / (stem + '_diff.png')
            if not target.exists():
                library.textures.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix('.part')
                partial.write_bytes((folder / source).read_bytes())
                partial.replace(target)
        library.add(Material(self.BARK, texture=self.BARK, scale=1.0, metallic=0.0, roughness=0.95))
        library.add(Material(self.LEAVES, texture=self.LEAVES, mask=True, double_sided=True, metallic=0.0, roughness=0.9))
        for k in range(MAPLES):
            data = np.load(folder / ('maple%d.npz' % k))
            self.trees.append(Tree(self._primitive(data, 'b', self.BARK), self._primitive(data, 'c', self.LEAVES)))

    @staticmethod
    def _primitive(data: np.lib.npyio.NpzFile, prefix: str, material: str) -> Primitive:
        attributes = {'POSITION': data[prefix + 'P'].astype('f4'), 'NORMAL': data[prefix + 'N'].astype('f4'),
                      'TEXCOORD_0': data[prefix + 'U'].astype('f4')}
        return Primitive(attributes, data[prefix + 'I'].astype('u4'), material=0, extras={'material': material})

    def __bool__(self) -> bool:
        return bool(self.trees)

    def __len__(self) -> int:
        return len(self.trees)


def place_tree(mesh: MeshBuilder, catalogue: TreeCatalogue, kind: int, x: float, y: float, z: float, yaw: float,
               height: float) -> None:
    """The ``kind``-th maple, ``height`` metres tall, standing at (x, y, z)."""
    tree = catalogue.trees[kind % len(catalogue.trees)]
    c, s = math.cos(yaw) * height, math.sin(yaw) * height
    matrix = np.array([[c, 0.0, s, x], [0.0, height, 0.0, y], [-s, 0.0, c, z], [0.0, 0.0, 0.0, 1.0]])
    mesh.add_primitive(tree.bark_material, tree.bark, matrix)
    mesh.add_primitive(tree.leaf_material, tree.leaves, matrix)
