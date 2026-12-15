"""The clump trees: each model is one tree (wood in one piece, leaves beside it, foot on the ground) at every level, in the triangle budget
of its level, and the leaf and grass materials are bright enough not to draw as black silhouettes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.herotown import treeaudit
from openglcontext_towns.herotown.trees import HeroTrees
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.trees import trees_directory

#: Triangles of a model at each level of detail: a mesh of 5 000 to 8 000 for a walker nearby, and one of 800 to 1 500 beyond 70 m.
BUDGET = ((4000, 8000), (800, 1500))


def _brightness(library: MaterialLibrary, name: str) -> float:
    """Mean of the red, green and blue of the opaque pixels of material ``name``'s picture, times its tint, on a 0 to 255 scale."""
    material = library[name]
    picture = np.asarray(Image.open(library.textures / (material.texture + '_diff.png')).convert('RGBA'), dtype='f8')
    opaque = picture[..., 3] > 128
    return float(picture[opaque][:, :3].mean() * np.mean(material.tint))


#: The least mean of red, green and blue, on a 0 to 255 scale, that a leaf, whole-tree or grass picture has after its material's tint.
BRIGHTEST_DARK = 45.0


def test_every_leaf_tree_and_grass_material_is_bright_enough_not_to_draw_black(tmp_path: Path) -> None:
    library = MaterialLibrary(tmp_path)
    trees = HeroTrees(library)
    names = [n for n in library._materials if n.endswith(('_leaves', '_card'))] + list(trees.cards)
    assert len(names) >= 8 * 2
    for name in names:
        assert _brightness(library, name) >= BRIGHTEST_DARK, name


@pytest.fixture(scope='module')
def tree_library(tmp_path_factory: pytest.TempPathFactory) -> MaterialLibrary:
    return MaterialLibrary(tmp_path_factory.mktemp('textures'))


@pytest.fixture(scope='module')
def trees(tree_library: MaterialLibrary) -> HeroTrees:
    return HeroTrees(tree_library)


def _levels(trees: HeroTrees):  # type: ignore[no-untyped-def]
    for species in trees.species():
        for k, model in enumerate(trees.models[species]):
            for level in (0, 1):
                yield '%s%d level %d' % (species, k, level), level, model.bark[level], model.leaves[level]


def test_every_species_has_models(tmp_path: Path) -> None:
    trees = HeroTrees(MaterialLibrary(tmp_path))
    assert set(trees.species()) == {'maple', 'fir', 'oak'}
    assert all(len(models) >= 2 for models in trees.models.values())


def test_every_model_and_level_is_one_tree_standing_on_the_ground(trees: HeroTrees) -> None:
    for label, level, bark, leaves in _levels(trees):
        assert treeaudit.problems(bark.positions, bark.indices, leaves.positions, leaves.indices, level) == [], label


def test_every_level_has_its_triangles(trees: HeroTrees) -> None:
    for label, level, bark, leaves in _levels(trees):
        low, high = BUDGET[level]
        assert low <= (len(bark.indices) + len(leaves.indices)) // 3 <= high, label


@pytest.mark.parametrize(('file', 'bark', 'leaves'), [('maple0', 'b', 'c'), ('maple1', 'b', 'c'), ('maple2', 'b', 'c'), ('maple3', 'b', 'c'),
                                                    ('fir', 'o', 'b'), ('real6', 'o', 'b')])
def test_the_audit_finds_something_wrong_with_every_forest_demo_model(file: str, bark: str, leaves: str) -> None:
    folder = trees_directory()
    if folder is None:
        pytest.skip('the forest demo assets are not installed')
    data = np.load(folder / (file + '.npz'))
    assert treeaudit.problems(data[bark + 'P'], data[bark + 'I'], data[leaves + 'P'], data[leaves + 'I'], 0)


def test_wood_pieces_counts_a_branch_that_does_not_reach_the_trunk() -> None:
    trunk = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype='f8')
    branch = trunk + np.array([5.0, 0.0, 0.0])
    positions = np.vstack([trunk, branch])
    indices = np.array([0, 1, 2, 1, 3, 2, 4, 5, 6, 5, 7, 6])
    assert treeaudit.wood_pieces(positions, indices, 0.5) == 2
    assert treeaudit.wood_pieces(positions, indices, 4.5) == 1


def test_a_tree_on_a_slope_stands_with_its_foot_below_the_ground_on_every_side(trees: HeroTrees, tree_library: MaterialLibrary) -> None:
    def slope(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 0.4 * x

    mesh = MeshBuilder({n: tree_library[n] for n in tree_library._materials}, cell=1.0)
    trees.plant(mesh, slope, 'oak', 10.0, 0.0, 0.0, 12.0, 0, 0)
    model = trees.models['oak'][0]
    wood = next(p for p, m in zip(mesh.mesh().primitives, mesh.mesh().materials, strict=True) if m['name'] == model.bark_material).positions
    foot = wood[wood[:, 1] <= wood[:, 1].min() + 0.01]
    assert np.all(foot[:, 1] < 0.4 * foot[:, 0] - 0.01), 'the whole foot is under the ground it spans'


def test_a_tuft_has_a_front_and_a_back_to_each_card_that_do_not_share_depth(trees: HeroTrees, tree_library: MaterialLibrary) -> None:
    mesh = MeshBuilder({n: tree_library[n] for n in tree_library._materials}, cell=1.0)
    one = np.array([1.0])
    trees.tufts(mesh, np.array([5.0]), np.array([2.0]), np.array([3.0]), one, np.array([0.0]), np.array([0.1]))
    built = mesh.mesh()
    primitive = built.primitives[0]
    assert len(primitive.indices) // 3 == 8, 'two crossed cards of a front and a back, two triangles each'
    positions = primitive.positions.astype('f8')
    assert np.allclose(primitive.attributes['NORMAL'], [0.0, 1.0, 0.0]), 'every side is lit as facing up'
    # the card along x: its front quad and its back quad are different planes, a centimetre apart
    along_x = positions[:8]
    assert sorted(set(np.round(along_x[:, 2] - 3.0, 4))) == [-0.01, 0.0]


def test_the_catalogue_for_the_villages_yards_holds_the_broadleaf_models_under_their_own_materials(trees: HeroTrees, tree_library: MaterialLibrary) -> None:
    from openglcontext_towns.trees import place_tree

    catalogue = trees.catalogue(tree_library)
    assert len(catalogue) == len(trees.models['maple']) + len(trees.models['oak'])
    mesh = MeshBuilder({n: tree_library[n] for n in tree_library._materials}, cell=1.0)
    place_tree(mesh, catalogue, 0, 0.0, 0.0, 0.0, 0.0, 9.0)
    assert {m['name'] for m in mesh.mesh().materials} == {catalogue.trees[0].bark_material, catalogue.trees[0].leaf_material}


def test_a_hedgerow_tree_is_a_grown_tree_of_six_to_eleven_metres(trees: HeroTrees, tree_library: MaterialLibrary) -> None:
    from openglcontext_towns.rng import Stream

    mesh = MeshBuilder({n: tree_library[n] for n in tree_library._materials}, cell=1.0)
    for k in range(12):
        trees.boundary(mesh, lambda x, z: np.zeros_like(x), 3.0 * k, 0.0, Stream(7, 'hedge', k), k % 2)
    built = mesh.mesh()
    assert all(m['name'].startswith('hero_') for m in built.materials)
    # the wood of a model is one unit tall and its leaves rise to 1.2 above the tips of the branches
    top = max(float(p.positions[:, 1].max()) for p, m in zip(built.primitives, built.materials, strict=True) if m['name'].endswith('_bark'))
    assert 6.0 * 0.95 <= top <= 11.0


def _picture_stands(mesh: MeshBuilder, material: str) -> bool:
    """Whether every card of ``material`` has the top of its picture (v 0, as glTF has it) at the top of the card."""
    arrays = mesh.mesh('cards').primitives[[p.extras['material'] for p in mesh.mesh('cards').primitives].index(material)]
    heights = arrays.attributes['POSITION'][:, 1].reshape(-1, 4)
    v = arrays.attributes['TEXCOORD_0'][:, 1].reshape(-1, 4)
    return bool(np.all((heights > heights.mean(axis=1, keepdims=True)) == (v < 0.5)))


def test_the_far_stand_in_of_a_tree_and_a_tuft_of_grass_stand_the_right_way_up(trees: HeroTrees, tree_library: MaterialLibrary) -> None:
    materials = {name: tree_library[name] for name in tree_library._materials}
    species = trees.species()[0]
    mesh = MeshBuilder(materials, cell=40.0)
    trees.place_far(mesh, species, 0.0, 0.0, 0.0, 0.3, 10.0)
    assert _picture_stands(mesh, trees.models[species][0].card_material)
    if trees.cards:
        mesh = MeshBuilder(materials, cell=40.0)
        one = np.zeros(1)
        trees.tufts(mesh, one, one, one, np.ones(1), one, one)
        assert _picture_stands(mesh, next(iter(trees.cards)))
