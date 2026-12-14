"""The generated statues of the elvish cathedral: their surfaces, their marble, the pieces made of them and where each style puts them."""
from __future__ import annotations

from importlib.resources import files

import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral.layout import church_layout
from openglcontext_towns.heroes.cathedral.nunnery_layout import nunnery_layout
from openglcontext_towns.heroes.cathedral.nunnery_plan import NunneryPlan
from openglcontext_towns.heroes.cathedral.pieces import CATHEDRAL_PIECES, piece_model, register_pieces
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.statuary import statue_levels, veins
from openglcontext_towns.heroes.cathedral.style import ELVISH, GOTHIC

register_pieces()

LEVELS = {'goddess': (50000, 10000, 1600, 600), 'priestess': (12000, 3000, 600), 'acolyte': (12000, 3000, 600), 'stag': (12000, 3000, 600)}


@pytest.mark.parametrize('name', sorted(LEVELS))
class TestEachSurface:
    def test_it_has_its_levels_at_their_triangle_counts(self, name):
        counts = [len(s.triangles) for s in statue_levels(name)]
        assert len(counts) == len(LEVELS[name])
        for count, wanted in zip(counts, LEVELS[name]):
            assert 0.97 * wanted <= count <= wanted, counts

    def test_it_stands_on_the_ground_and_is_centred(self, name):
        for surface in statue_levels(name):
            low, high = surface.positions.min(0), surface.positions.max(0)
            height = high[1] - low[1]
            assert abs(low[1]) < 0.02 * height
            assert np.all(np.abs((low + high)[[0, 2]] / 2.0) < 0.08 * height)

    def test_its_triangles_name_its_own_vertices(self, name):
        for surface in statue_levels(name):
            assert surface.triangles.min() >= 0 and surface.triangles.max() < len(surface.positions)
            assert np.allclose(np.linalg.norm(surface.normals(), axis=1), 1.0, atol=1e-3)


def test_each_figure_is_one_glb_and_nothing_else_is_stored_beside_it():
    folder = files('openglcontext_towns.heroes.cathedral.statuary')
    assert {entry.name for entry in folder.iterdir() if entry.is_file() and not entry.name.endswith(('.py', '.pyc'))} == {n + '.glb' for n in LEVELS}


@pytest.mark.parametrize('name', sorted(LEVELS))
def test_a_figure_is_a_standard_gltf_whose_levels_are_msft_lod_alternatives(name):
    pygltflib = pytest.importorskip('pygltflib')
    document = pygltflib.GLTF2().load_from_bytes((files('openglcontext_towns.heroes.cathedral.statuary') / (name + '.glb')).read_bytes())
    roots = [document.nodes[i] for i in document.scenes[0].nodes]
    assert [node.name for node in roots] == [name]
    assert len(roots[0].extensions['MSFT_lod']['ids']) == len(LEVELS[name]) - 1
    assert document.meshes[roots[0].mesh].primitives[0].attributes.NORMAL is not None


class TestTheMarble:
    def test_the_stone_is_white_with_a_few_blue_veins(self):
        points = np.random.default_rng(3).uniform(-2.0, 2.0, (20000, 3))
        colour = veins(points)
        assert colour.shape == (20000, 4) and np.all(colour[:, 3] == 1.0)
        assert colour[:, :3].mean() > 0.93 and colour[:, :3].min() > 0.5
        veined = colour[:, 0] < 0.9
        assert 0.005 < veined.mean() < 0.2
        assert np.all(colour[veined, 2] > colour[veined, 0])

    def test_the_veins_are_the_same_every_time(self):
        points = np.random.default_rng(4).uniform(-1.0, 1.0, (50, 3))
        assert np.array_equal(veins(points), veins(points))


class TestWhichStatuesEachStyleHas:
    def test_the_elvish_church_has_the_generated_goddess_her_two_attendants_and_a_stag(self):
        placed = church_layout(CathedralPlan(style='elvish'))
        named = {p.name for p in placed if p.node.startswith('statue')}
        assert named == {'elf_statue_goddess_high', 'elf_statue_goddess_small', 'elf_statue_priestess', 'elf_statue_acolyte', 'elf_statue_stag'}

    def test_the_gothic_church_keeps_its_own(self):
        named = {p.name for p in church_layout(CathedralPlan()) if p.node.startswith('statue')}
        assert named == {'cath_statue_goddess_high', 'statue_goddess_small', 'cath_statue_attendant'}
        assert GOTHIC.beast is None and ELVISH.beast == 'elf_statue_stag'

    def test_the_stag_stands_beside_the_goddess_and_clear_of_her_plinth(self):
        placed = {p.node: p for p in church_layout(CathedralPlan(style='elvish'))}
        goddess, stag = placed['statue-goddess-high'], placed['statue-stag']
        gap = abs(goddess.x - stag.x) - (CATHEDRAL_PIECES[goddess.name].size[0] + CATHEDRAL_PIECES[stag.name].size[0]) / 2.0
        assert gap > 0.05 and stag.y == goddess.y

    def test_the_oratory_niche_takes_the_style_s_small_statue(self):
        assert any(p.name == 'elf_statue_goddess_small' for p in nunnery_layout(NunneryPlan(), statue=ELVISH.statue_small))
        assert any(p.name == 'statue_goddess_small' for p in nunnery_layout(NunneryPlan()))

    def test_the_elvish_small_statue_fits_where_the_gothic_one_does(self):
        gothic, elvish = (CATHEDRAL_PIECES[s.statue_small].size for s in (GOTHIC, ELVISH))
        assert all(e <= g * 1.05 for e, g in zip(elvish, gothic))


class TestThePieces:
    def test_the_great_statue_is_the_goddess_mesh_on_a_plinth(self, hero_lib):
        model = piece_model(hero_lib, 'elf_statue_goddess_high')
        assert [model.triangles(k) > n for k, n in enumerate((49000, 9700, 1550))] == [True] * 3
        assert 'marble_figure' in {p.extras['material'] for p in model.levels[0].primitives}

    def test_the_figure_stands_on_the_plinth_and_not_in_it(self, hero_lib):
        model = piece_model(hero_lib, 'elf_statue_goddess_high')
        figure = next(p for p in model.levels[0].primitives if p.extras['material'] == 'marble_figure')
        stone = np.concatenate([np.asarray(p.positions) for p in model.levels[0].primitives if p.extras['material'] != 'marble_figure'])
        assert np.asarray(figure.positions)[:, 1].min() == pytest.approx(stone[:, 1].max(), abs=0.03)

    def test_the_small_statue_is_the_same_figure_a_level_coarser(self, hero_lib):
        assert piece_model(hero_lib, 'elf_statue_goddess_small').triangles(0) < 11000
