"""The trees of the clumps: maples, spruces and oaks grown by ``openglcontext-trees``, each at its own height and at three levels of detail.

The models are data of this package (``herotown/data/trees/``, written by ``tools/hero_trees.py``): for each tree a near mesh, a
walking-distance mesh, its bark and leaf pictures and a picture of the whole tree that stands in for it far away. The grass the clumps
stand in is drawn from the forest demo's grass cards.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from opengl_extrusions import Primitive
from OpenGLContext import atomicfiles
from PIL import Image

from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.trees import Tree, TreeCatalogue, trees_directory

__all__ = ['HeroTrees', 'TREES_DIRECTORY', 'GRASS_CARDS', 'missing_grass_cards']

#: The folder of the shipped tree models.
TREES_DIRECTORY = Path(__file__).resolve().parent / 'data' / 'trees'

#: The grass pictures of the forest demo that the meadow is drawn from, with the height in metres of a tuft of each and its share of the tufts.
GRASS_CARDS = {
    'grass_medium_01_large_a_card.png': (0.45, 0.44), 'grass_medium_01_large_c_card.png': (0.45, 0.44),
    'grass_medium_02_b_card.png': (0.6, 0.06), 'grass_medium_02_d_card.png': (0.55, 0.06),
}

def missing_grass_cards(folder: Path | None) -> list[str]:
    """The pictures of :data:`GRASS_CARDS` that ``folder`` does not hold; all of them where there is no folder."""
    return [picture for picture in GRASS_CARDS if folder is None or not (folder / picture).is_file()]


#: The leaf pictures are dark green and the town's light is low; these factors bring a species' leaves, and the picture of the whole tree
#: that stands in for it, up to a green that reads in sun and in shade.
LEAF_TINT = {'maple': (1.7, 1.7, 1.7), 'oak': (1.9, 1.9, 1.9), 'fir': (5.6, 5.6, 5.6)}
CARD_TINT = {'maple': (1.7, 1.7, 1.7), 'oak': (1.8, 1.8, 1.8), 'fir': (2.8, 2.8, 2.8)}
GRASS_TINT = (2.0, 2.3, 1.8)
#: Light the side of a leaf card away from the sun still shows, so that foliage in shade is dark green and not black.
#: Bark is painted dark brown.
BARK_TINT = (1.7, 1.7, 1.7)
SHADE_FLOOR = (0.035, 0.055, 0.02)
#: The levels of detail of a tree mesh: 0 within 70 m, 1 to 200 m, and 2 beyond, the whole-tree picture on crossed cards.
NEAR, WALKING, FAR = 0, 1, 2
#: The far side of a card is drawn this far, in metres, in front of the near side, so the two never fight for the same depth.
BACK_OFFSET = 0.01
#: A tree is set this far into the ground, in metres, below the lowest ground under the foot of its trunk.
SINK = 0.06


@dataclass(frozen=True)
class _Model:
    """One tree: its meshes at the near and walking levels, the materials, and the picture that stands in for it far away."""

    bark: tuple[Primitive, Primitive]
    leaves: tuple[Primitive, Primitive]
    bark_material: str
    leaf_material: str
    card_material: str
    #: The picture of the whole tree is this many times as wide as it is tall.
    card_aspect: float
    #: How far the wood at the foot of the trunk reaches from its axis, as a share of the tree's height.
    foot: float


def _install(source: Path, library: MaterialLibrary, name: str) -> None:
    """Copy the picture ``source`` into the library's textures as the diffuse map of material ``name``, if it is not there."""
    target = library.textures / (name + '_diff.png')
    if not target.exists():
        library.textures.mkdir(parents=True, exist_ok=True)
        atomicfiles.copy_file(str(source), str(target))


def _primitive(data: np.lib.npyio.NpzFile, prefix: str, material: str) -> Primitive:
    attributes = {'POSITION': data[prefix + 'P'].astype('f4'), 'NORMAL': data[prefix + 'N'].astype('f4'),
                  'TEXCOORD_0': data[prefix + 'U'].astype('f4')}
    return Primitive(attributes, data[prefix + 'I'].astype('u4'), material=0, extras={'material': material})


class HeroTrees:
    """The tree models of the clumps, read from the shipped data folder (or from ``directory``, which has the same layout).

    ``place`` draws one at its height as a mesh of the near or the walking level; ``place_far`` draws the stand-in used beyond walking
    distance, crossed cards of the picture of the whole tree; ``plant`` chooses by level and sets the tree on the ground. ``tufts``
    draws grass cards at given places.
    """

    def __init__(self, library: MaterialLibrary, directory: Path | None = None) -> None:
        self.models: dict[str, list[_Model]] = {}
        #: Materials of the grass cards, by picture, with the height of a tuft and its share.
        self.cards: dict[str, tuple[float, float, float]] = {}
        folder = directory if directory is not None else TREES_DIRECTORY
        manifest = folder / 'trees.json'
        if manifest.is_file():
            self._load_trees(library, folder, json.loads(manifest.read_text(encoding='utf-8')))
        grass = trees_directory()
        if grass is not None:
            self._load_grass(library, grass)

    def _load_grass(self, library: MaterialLibrary, folder: Path) -> None:
        for picture, (height, share) in GRASS_CARDS.items():
            if not (folder / picture).is_file():
                continue
            name = 'hero_' + picture.rsplit('.', 1)[0]
            _install(folder / picture, library, name)
            library.add(Material(name, texture=name, mask=True, metallic=0.0, roughness=0.9, tint=GRASS_TINT, emissive=SHADE_FLOOR))
            with Image.open(folder / picture) as image:
                aspect = image.width / image.height
            self.cards[name] = (height, share, aspect)

    def _load_trees(self, library: MaterialLibrary, folder: Path, manifest: dict[str, list[dict[str, object]]]) -> None:
        for species, records in manifest.items():
            for record in records:
                stem = str(record['stem'])
                bark_name, leaf_name, card_name = ('hero_%s_%s' % (stem, part) for part in ('bark', 'leaves', 'card'))
                for name, picture in ((bark_name, '_bark.png'), (leaf_name, '_leaf.png'), (card_name, '_card.png')):
                    _install(folder / (stem + picture), library, name)
                library.add(Material(bark_name, texture=bark_name, scale=1.0, metallic=0.0, roughness=0.95, tint=BARK_TINT))
                library.add(Material(leaf_name, texture=leaf_name, mask=True, metallic=0.0, roughness=0.9,
                                     tint=LEAF_TINT.get(species, (1.0, 1.0, 1.0)), emissive=SHADE_FLOOR))
                library.add(Material(card_name, texture=card_name, mask=True, metallic=0.0, roughness=0.9,
                                     tint=CARD_TINT.get(species, (1.0, 1.0, 1.0)), emissive=SHADE_FLOOR))
                near, walking = np.load(folder / (stem + '.npz')), np.load(folder / (stem + '_walk.npz'))
                bark = (_primitive(near, 'o', bark_name), _primitive(walking, 'o', bark_name))
                leaves = (_primitive(near, 'b', leaf_name), _primitive(walking, 'b', leaf_name))
                wood = bark[0].attributes['POSITION']
                low = wood[wood[:, 1] <= wood[:, 1].min() + 0.03]
                self.models.setdefault(species, []).append(_Model(
                    bark, leaves, bark_name, leaf_name, card_name, float(record['cardWidth']), float(np.hypot(low[:, 0], low[:, 2]).max())))

    def __bool__(self) -> bool:
        return bool(self.models)

    def species(self) -> list[str]:
        return sorted(self.models)

    def catalogue(self, library: MaterialLibrary) -> TreeCatalogue:
        """The broadleaf models (maples and oaks, near level) as the catalogue the village's yards and squares plant their trees from."""
        models = [m for species in ('maple', 'oak') for m in self.models.get(species, [])]
        return TreeCatalogue(library, trees=[Tree(m.bark[0], m.leaves[0], m.bark_material, m.leaf_material) for m in models])

    def boundary(self, mesh: MeshBuilder, ground: Callable[[np.ndarray, np.ndarray], object], x: float, z: float, stream: Stream,
                 detail: int) -> None:
        """A broadleaf tree 6 to 11 m tall standing in a hedgerow at (x, z), as the mesh of ``detail`` (0 near, 1 walking)."""
        species = 'oak' if stream.chance(0.4) and self.models.get('oak') else 'maple'
        self.plant(mesh, ground, species, x, z, stream.uniform(0.0, math.tau), stream.uniform(6.0, 11.0), stream.integer(0, 1000), detail)

    def _model(self, species: str, variant: int) -> _Model | None:
        models = self.models.get(species) or self.models.get('maple') or []
        return models[variant % len(models)] if models else None

    def plant(self, mesh: MeshBuilder, ground: Callable[[np.ndarray, np.ndarray], object], species: str, x: float, z: float, yaw: float,
              height: float, variant: int, level: int) -> None:
        """A tree ``height`` metres tall at (x, z), drawn at ``level`` (0 near, 1 walking, 2 far) and sunk so its foot is under the ground.

        ``ground(x, z)`` gives the height of the ground at arrays of points; the lowest of it under the foot of the trunk and at the
        centre sets the base.
        """
        model = self._model(species, variant)
        if model is None:
            return
        reach = model.foot * height
        turns = np.array([0.0, math.pi / 2, math.pi, 3 * math.pi / 2])
        heights = np.asarray(ground(np.concatenate([[x], x + np.cos(turns) * reach]), np.concatenate([[z], z + np.sin(turns) * reach])))
        y = float(heights.min()) - SINK
        if level >= FAR:
            self.place_far(mesh, species, x, y, z, yaw, height, variant)
        else:
            self.place(mesh, species, x, y, z, yaw, height, variant, level)

    def place(self, mesh: MeshBuilder, species: str, x: float, y: float, z: float, yaw: float, height: float, variant: int = 0,
              level: int = NEAR) -> None:
        """The ``variant``-th model of ``species``, ``height`` metres tall, standing at (x, y, z), as the mesh of ``level`` (0 or 1)."""
        model = self._model(species, variant)
        if model is None:
            return
        scale = height
        c, s = math.cos(yaw) * scale, math.sin(yaw) * scale
        matrix = np.array([[c, 0.0, s, x], [0.0, scale, 0.0, y], [-s, 0.0, c, z], [0.0, 0.0, 0.0, 1.0]])
        which = 0 if level <= NEAR else 1
        mesh.add_primitive(model.bark_material, model.bark[which], matrix)
        mesh.add_primitive(model.leaf_material, model.leaves[which], matrix)

    def place_far(self, mesh: MeshBuilder, species: str, x: float, y: float, z: float, yaw: float, height: float, variant: int = 0) -> None:
        """Three crossed cards, each with a back as well as a front, each the picture of the whole tree, as wide as the picture is for ``height``."""
        model = self._model(species, variant)
        if model is None:
            return
        half = height * model.card_aspect / 2.0
        saved = mesh.color
        mesh.color = None
        for k in range(3):
            a = yaw + k * math.pi / 3.0
            ux, uz = math.cos(a) * half, math.sin(a) * half
            # one quad for each side, both shaded as if facing up: a double-sided material would light the far side as if facing down
            behind = (math.sin(a) * BACK_OFFSET * 5.0, 0.0, -math.cos(a) * BACK_OFFSET * 5.0)
            lower_left, lower_right = (x - ux, y, z - uz), (x + ux, y, z + uz)
            upper_right, upper_left = (x + ux, y + height, z + uz), (x - ux, y + height, z - uz)
            mesh.quad(model.card_material, lower_left, lower_right, upper_right, upper_left,
                      cell=40.0, uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)], shade=(0.0, 1.0, 0.0))
            mesh.quad(model.card_material, *(tuple(c + d for c, d in zip(p, behind, strict=True)) for p in (lower_right, lower_left, upper_left, upper_right)),
                      cell=40.0, uv=[(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)], shade=(0.0, 1.0, 0.0))
        mesh.color = saved

    def tufts(self, mesh: MeshBuilder, x: np.ndarray, y: np.ndarray, z: np.ndarray, scale: np.ndarray, yaw: np.ndarray, pick: np.ndarray) -> None:
        """A tuft of grass at each (x, y, z): two crossed cards, ``scale`` times the picture's own height, turned by ``yaw``.

        ``pick`` in [0, 1) chooses the picture by the shares in :data:`GRASS_CARDS`. Each card has a front and a back, the back a centimetre behind the front, both lit as facing up, so a tuft is as bright from behind as from the front: eight triangles.
        """
        if not self.cards or not len(x):
            return
        names = list(self.cards)
        shares = np.cumsum([self.cards[n][1] for n in names])
        choice = np.minimum(np.searchsorted(shares / shares[-1], pick, side='right'), len(names) - 1)
        for index, name in enumerate(names):
            chosen = choice == index
            if not chosen.any():
                continue
            height, _, aspect = self.cards[name]
            tall = height * scale[chosen]
            half = tall * aspect / 2.0
            count = int(chosen.sum())
            corners = np.empty((count, 2, 2, 4, 3))
            for q, turn in enumerate((0.0, math.pi / 2)):
                angle = yaw[chosen] + turn
                dx, dz = np.cos(angle) * half, np.sin(angle) * half
                px, py, pz = x[chosen], y[chosen], z[chosen]
                lower_left, lower_right = np.stack([px - dx, py, pz - dz], axis=1), np.stack([px + dx, py, pz + dz], axis=1)
                upper_right, upper_left = np.stack([px + dx, py + tall, pz + dz], axis=1), np.stack([px - dx, py + tall, pz - dz], axis=1)
                behind = np.stack([np.sin(angle) * BACK_OFFSET, np.zeros(count), -np.cos(angle) * BACK_OFFSET], axis=1)
                corners[:, q, 0] = np.stack([lower_left, lower_right, upper_right, upper_left], axis=1)
                corners[:, q, 1] = np.stack([lower_right, lower_left, upper_left, upper_right], axis=1) + behind[:, None, :]
            positions = corners.reshape(-1, 3).astype('f4')
            both = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0)]   # v down the picture
            uv = np.tile(np.array(both, dtype='f4'), (count * 2, 1))
            normals = np.tile(np.array([0.0, 1.0, 0.0], dtype='f4'), (len(positions), 1))
            base = (np.arange(count * 4, dtype='u4') * 4)[:, None]
            indices = (base + np.array([0, 1, 2, 0, 2, 3], dtype='u4')[None, :]).reshape(-1)
            mesh.add_primitive(name, Primitive({'POSITION': positions, 'NORMAL': normals, 'TEXCOORD_0': uv}, indices, material=0, extras={'material': name}))
