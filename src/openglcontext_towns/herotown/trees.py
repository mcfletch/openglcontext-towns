"""The trees of the clumps: maples, firs and oaks from the forest demo's assets, each at its own height, with a cheap stand-in at a distance."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from opengl_extrusions import Primitive
from OpenGLContext import atomicfiles

from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.trees import TreeCatalogue, trees_directory

__all__ = ['HeroTrees', 'SPECIES_MODELS']

#: The models each species draws from: ``(file, bark keys prefix, leaf keys prefix, bark picture, leaf picture)``.
SPECIES_MODELS: dict[str, tuple[tuple[str, str, str, str, str], ...]] = {
    'maple': tuple(('maple%d.npz' % k, 'b', 'c', 'maple_bark.png', 'maple_leaves.png') for k in range(4)),
    'fir': (('fir.npz', 'o', 'b', 'fir_bark.png', 'fir_branch.png'),),
    'oak': (('real6.npz', 'o', 'b', 'real_br6.png', 'real_lf6.png'),),
}


#: The grass pictures the forest demo draws, as cards.
CARDS = ('grass_medium_01_large_a_card.png', 'grass_medium_01_large_c_card.png', 'grass_medium_02_b_card.png', 'grass_medium_02_d_card.png')


#: The pictures of the maples' leaves and of the grass are dark green; these factors bring them up to the level of the fir's.
LEAF_TINT = {'maple': (1.9, 1.9, 1.9), 'oak': (1.4, 1.4, 1.4)}
CARD_TINT = (1.9, 1.9, 1.9)
#: Light the side of a leaf card away from the sun still shows, so that foliage in shade is dark green and not black.
SHADE_FLOOR = (0.035, 0.055, 0.02)


@dataclass(frozen=True)
class _Model:
    bark: Primitive
    leaves: Primitive
    bark_material: str
    leaf_material: str
    height: float


def _install(source: Path, library: MaterialLibrary, name: str) -> None:
    """Copy the picture ``source`` into the library's textures as the diffuse map of material ``name``, if it is not there."""
    target = library.textures / (name + '_diff.png')
    if not target.exists():
        library.textures.mkdir(parents=True, exist_ok=True)
        atomicfiles.copy_file(str(source), str(target))


class HeroTrees:
    """The tree models of the clumps, loaded from the forest demo's assets (``$OPENGLCONTEXT_TOWNS_TREES`` names another folder).

    ``place`` draws one at its height; ``place_far`` draws the stand-in used from walking distance outward: a trunk and a few crossed
    leaf cards, a tenth of the triangles of the model.
    """

    def __init__(self, library: MaterialLibrary, directory: Path | None = None) -> None:
        self.models: dict[str, list[_Model]] = {}
        #: Materials of the grass cards that stand between and under the trees.
        self.cards: list[str] = []
        folder = directory if directory is not None else trees_directory()
        if folder is None:
            return
        for picture in CARDS:
            if (folder / picture).is_file():
                name = 'hero_' + picture.rsplit('.', 1)[0]
                _install(folder / picture, library, name)
                library.add(Material(name, texture=name, mask=True, double_sided=True, metallic=0.0, roughness=0.9, tint=CARD_TINT, emissive=SHADE_FLOOR))
                self.cards.append(name)
        for species, entries in SPECIES_MODELS.items():
            for file, bark_keys, leaf_keys, bark_picture, leaf_picture in entries:
                if not (folder / file).is_file() or not (folder / bark_picture).is_file() or not (folder / leaf_picture).is_file():
                    continue
                stem = file.split('.')[0]
                bark_name, leaf_name = 'hero_%s_bark' % stem, 'hero_%s_leaves' % stem
                for name, picture in ((bark_name, bark_picture), (leaf_name, leaf_picture)):
                    _install(folder / picture, library, name)
                library.add(Material(bark_name, texture=bark_name, scale=1.0, metallic=0.0, roughness=0.95))
                library.add(Material(leaf_name, texture=leaf_name, mask=True, double_sided=True, metallic=0.0, roughness=0.9, tint=LEAF_TINT.get(species, (1.0, 1.0, 1.0)), emissive=SHADE_FLOOR))
                data = np.load(folder / file)
                bark = TreeCatalogue._primitive(data, bark_keys, bark_name)
                leaves = TreeCatalogue._primitive(data, leaf_keys, leaf_name)
                top = float(max(bark.attributes['POSITION'][:, 1].max(), leaves.attributes['POSITION'][:, 1].max()))
                self.models.setdefault(species, []).append(_Model(bark, leaves, bark_name, leaf_name, top))

    def __bool__(self) -> bool:
        return bool(self.models)

    def species(self) -> list[str]:
        return sorted(self.models)

    def place(self, mesh: MeshBuilder, species: str, x: float, y: float, z: float, yaw: float, height: float, variant: int = 0) -> None:
        """The ``variant``-th model of ``species``, ``height`` metres tall, standing at (x, y, z); a species the assets lack is drawn as a maple."""
        models = self.models.get(species) or self.models.get('maple') or []
        if not models:
            return
        model = models[variant % len(models)]
        scale = height / model.height
        c, s = math.cos(yaw) * scale, math.sin(yaw) * scale
        matrix = np.array([[c, 0.0, s, x], [0.0, scale, 0.0, y], [-s, 0.0, c, z], [0.0, 0.0, 0.0, 1.0]])
        mesh.add_primitive(model.bark_material, model.bark, matrix)
        mesh.add_primitive(model.leaf_material, model.leaves, matrix)

    def place_far(self, mesh: MeshBuilder, species: str, x: float, y: float, z: float, yaw: float, height: float, stream: Stream,
                  variant: int = 0) -> None:
        """A stand-in for the tree: three crossed leaf cards cut from the model's own leaf picture on a thin trunk."""
        models = self.models.get(species) or self.models.get('maple') or []
        if not models:
            return
        model = models[variant % len(models)]
        radius = height * (0.22 if species == 'fir' else 0.32)
        base = height * (0.28 if species != 'fir' else 0.12)
        trunk = height * 0.012
        mesh.color = None
        for k in range(3):
            a = yaw + k * math.pi / 3.0
            ux, uz = math.cos(a) * radius, math.sin(a) * radius
            mesh.quad(model.leaf_material, (x - ux, y + base, z - uz), (x + ux, y + base, z + uz), (x + ux, y + height, z + uz), (x - ux, y + height, z - uz),
                      cell=40.0, uv=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        for a in (0.0, math.pi / 2):
            ux, uz = math.cos(a + yaw) * trunk, math.sin(a + yaw) * trunk
            mesh.quad(model.bark_material, (x - ux, y, z - uz), (x + ux, y, z + uz), (x + ux, y + base + height * 0.2, z + uz), (x - ux, y + base + height * 0.2, z - uz),
                      cell=40.0, uv=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    def tufts(self, mesh: MeshBuilder, height: Callable[[float, float], object], cx: float, cz: float, reach: float,
              bounds: tuple[float, float, float, float], stream: Stream, *, count: int = 30) -> None:
        """``count`` tufts of grass on the ground within ``reach`` metres of (cx, cz): two crossed cards each, a metre wide."""
        if not self.cards:
            return
        x0, z0, x1, z1 = bounds
        saved = mesh.color
        mesh.color = None
        for k in range(count):
            s = stream.child('tuft', k)
            a, r = s.uniform(0.0, math.tau), reach * math.sqrt(s.uniform(0.0, 1.0))
            x, z = cx + math.cos(a) * r, cz + math.sin(a) * r
            if not (x0 <= x < x1 and z0 <= z < z1):
                continue
            y = float(height(x, z))  # type: ignore[arg-type]
            name = s.choice(self.cards)
            size = s.uniform(0.7, 1.3)
            yaw = s.uniform(0.0, math.pi)
            for q in (0.0, math.pi / 2):
                ux, uz = math.cos(yaw + q) * size * 0.5, math.sin(yaw + q) * size * 0.5
                mesh.quad(name, (x - ux, y, z - uz), (x + ux, y, z + uz), (x + ux, y + size * 0.8, z + uz), (x - ux, y + size * 0.8, z - uz),
                          cell=40.0, uv=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], shade=(0.0, 1.0, 0.0))
        mesh.color = saved
