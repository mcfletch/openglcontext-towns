"""Plants and trees read from baked species folders and placed as ordinary mesh geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plants import PlantCatalogue, place_plant
from openglcontext_towns.rng import Stream
from openglcontext_towns.trees import TreeCatalogue, place_tree


def make_shrubs(folder: Path) -> Path:
    group = folder / 'shrubs'
    group.mkdir(parents=True)
    Image.new('RGBA', (80, 100), (30, 90, 30, 255)).save(group / 'bush_a_card.png')
    (group / 'cover.json').write_text(json.dumps(
        {'species': [{'name': 'bush_a', 'card': 'bush_a_card.png', 'height': 1.5, 'cardWidth': 1.0}]}))
    return folder


def test_catalogue_reads_species_and_registers_masked_materials(library, tmp_path: Path) -> None:
    catalogue = PlantCatalogue(library, make_shrubs(tmp_path / 'plants'))
    (species,) = catalogue.species('shrub')
    assert species.height == 1.5 and abs(species.aspect - 0.8) < 1e-6
    assert library[species.material].mask and library[species.material].double_sided
    assert catalogue.species('flower') == []


def test_catalogue_over_a_missing_folder_is_empty(library, tmp_path: Path) -> None:
    catalogue = PlantCatalogue(library, tmp_path / 'nothing')
    assert not catalogue


def test_plant_is_crossed_cards_of_the_species_height(library, tmp_path: Path) -> None:
    catalogue = PlantCatalogue(library, make_shrubs(tmp_path / 'plants'))
    mesh = MeshBuilder(library)
    place_plant(mesh, catalogue.species('shrub')[0], 2.0, 1.0, 3.0, Stream(1, 'p'), scale=2.0)
    pos = np.concatenate([p.positions for p in mesh.mesh().primitives])
    assert abs(pos[:, 1].min() - 1.0) < 1e-6 and abs(pos[:, 1].max() - 4.0) < 1e-5
    assert np.abs(pos[:, [0, 2]] - np.array([2.0, 3.0])).max() < 1.3


def test_trees_are_empty_without_their_meshes(library, tmp_path: Path) -> None:
    assert not TreeCatalogue(library, tmp_path)


def test_tree_stands_on_its_ground_at_its_height(library, tmp_path: Path) -> None:
    folder = tmp_path / 'assets'
    folder.mkdir()
    for name in ('maple_bark.png', 'maple_leaves.png'):
        Image.new('RGBA', (8, 8), (90, 70, 40, 255)).save(folder / name)
    trunk = np.array([[-0.1, 0, 0], [0.1, 0, 0], [0.0, 1.0, 0.1]], dtype='f4')
    for k in range(4):
        np.savez(folder / ('maple%d.npz' % k), bP=trunk, bN=np.tile([0, 0, 1.0], (3, 1)).astype('f4'),
                 bU=np.zeros((3, 2), 'f4'), bI=np.array([0, 1, 2], 'u4'),
                 cP=trunk, cN=np.tile([0, 0, 1.0], (3, 1)).astype('f4'), cU=np.zeros((3, 2), 'f4'), cI=np.array([0, 1, 2], 'u4'))
    catalogue = TreeCatalogue(library, folder)
    assert len(catalogue) == 4
    mesh = MeshBuilder(library)
    place_tree(mesh, catalogue, 1, 5.0, 2.0, -3.0, 0.7, 8.0)
    pos = np.concatenate([p.positions for p in mesh.mesh().primitives])
    assert abs(pos[:, 1].min() - 2.0) < 1e-5 and abs(pos[:, 1].max() - 10.0) < 1e-4
