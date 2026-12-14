"""Plants from the engine's baked cover species: crossed alpha cards with the species' own pictures."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

__all__ = ['Species', 'PlantCatalogue', 'plants_directory', 'place_plant']


@dataclass(frozen=True)
class Species:
    """One baked plant picture: its material, its height in metres and its picture's width over height."""

    name: str
    group: str
    material: str
    height: float
    aspect: float


def plants_directory() -> Path:
    """Where ``oglc-bake-plants`` output is looked for: ``$OPENGLCONTEXT_TOWNS_PLANTS`` or the user cache."""
    env = os.environ.get('OPENGLCONTEXT_TOWNS_PLANTS')
    if env:
        return Path(env)
    base = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    return base / 'openglcontext_towns' / 'plants'


class PlantCatalogue:
    """The species found under a plants directory, with their pictures registered as materials.

    Each group is a subfolder (``shrubs``, ``flowers``) holding the ``cover.json`` the baker writes
    and the card pictures it names. A catalogue over a folder with nothing in it is empty, and
    ``species(group)`` is then an empty list.
    """

    def __init__(self, library: MaterialLibrary, directory: Path | None = None, *, per_group: int = 3) -> None:
        self.library = library
        #: How many species of each group are drawn: every species is a material a tile pays for, so a group of twenty is
        #: thinned to a spread of this many. 0 keeps them all.
        self.per_group = per_group
        self.directory = directory or plants_directory()
        self._groups: dict[str, list[Species]] = {}
        if self.directory.is_dir():
            for sub in sorted(self.directory.iterdir()):
                if (sub / 'cover.json').is_file():
                    self._groups[sub.name.rstrip('s')] = self._read(sub)

    def _read(self, folder: Path) -> list[Species]:
        out: list[Species] = []
        document = json.loads((folder / 'cover.json').read_text())
        for entry in document.get('species', []):
            card = folder / entry['card']
            if not card.is_file():
                continue
            stem = 'card_' + card.stem
            target = self.library.textures / (stem + '_diff.png')
            if not target.exists():
                self.library.textures.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix('.part')
                partial.write_bytes(card.read_bytes())
                partial.replace(target)
            with Image.open(card) as image:
                aspect = image.width / image.height
            if stem not in self.library:
                self.library.add(Material(stem, texture=stem, mask=True, double_sided=True, metallic=0.0, roughness=0.9))
            out.append(Species(entry['name'], folder.name.rstrip('s'), stem, float(entry['height']), aspect))
        return out

    def species(self, group: str) -> list[Species]:
        found = self._groups.get(group, [])
        if self.per_group <= 0 or len(found) <= self.per_group:
            return found
        step = len(found) / self.per_group
        return [found[int(k * step)] for k in range(self.per_group)]

    def __bool__(self) -> bool:
        return any(self._groups.values())


def place_plant(mesh: MeshBuilder, species: Species, x: float, y: float, z: float, stream: Stream, *,
                scale: float = 1.0, cards: int = 3) -> None:
    """``cards`` upright cards crossing at the stem, ``species.height * scale`` tall."""
    h = species.height * scale
    half = h * species.aspect / 2
    yaw = stream.uniform(0.0, math.pi)
    for k in range(cards):
        a = yaw + k * math.pi / cards
        dx, dz = math.cos(a) * half, math.sin(a) * half
        mesh.quad(species.material, np.array([x - dx, y, z - dz]), np.array([x + dx, y, z + dz]),
                  np.array([x + dx, y + h, z + dz]), np.array([x - dx, y + h, z - dz]),
                  uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)], cell=10.0)
