"""The shop's organic models: the stored meshes and skins, their materials, and how they are placed."""
from __future__ import annotations

import math
import runpy
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings_shop import shop_model
from openglcontext_towns.heroes.furnishings_workshop import WORKSHOP_PIECES, workshop_model
from openglcontext_towns.heroes.garden_plants import GARDEN_MODELS
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.organics import (
    FAR,
    LOOKS,
    ORGANICS,
    VARIANTS,
    load_organic,
    organic_materials,
    place_organic,
    stored,
)
from openglcontext_towns.materials import Material


def placed_model(library, name, *, at=(0.0, 0.0, 0.0), **keywords):
    return build_model(library, 'probe', lambda f: place_organic(f, name, at, **keywords))


def points(model, level=0):
    return np.concatenate([np.asarray(p.positions) for p in model.levels[level].primitives])


def materials(model, level=0):
    return {p.extras['material'] for p in model.levels[level].primitives}


@pytest.mark.parametrize('name', stored())
class TestTheStoredModels:
    def test_its_finest_level_is_textured_and_its_far_levels_are_coloured_by_vertex(self, name):
        stored = load_organic(name)
        fine, *far = stored.levels
        assert fine.uvs is not None and fine.uvs.min() >= 0.0 and fine.uvs.max() <= 1.0
        assert len(far) == 2
        for level in far:
            assert level.uvs is None and level.colours is not None and len(level.colours) == len(level.positions)
            assert level.colours.min() >= 0.0 and level.colours.max() <= 1.0

    def test_each_level_has_fewer_triangles_than_the_one_before(self, name):
        counts = [len(level.triangles) for level in load_organic(name).levels]
        assert counts[0] <= 5200 and counts[1] <= counts[0] // 2 and counts[2] <= counts[1]

    def test_it_stands_on_its_origin_with_its_largest_dimension_one(self, name):
        p = load_organic(name).levels[0].positions
        low, high = p.min(axis=0), p.max(axis=0)
        assert (high - low).max() == pytest.approx(1.0, abs=0.01)
        assert low[1] == pytest.approx(0.0, abs=0.01)
        assert np.abs((low + high)[[0, 2]] / 2).max() < 0.02

    def test_its_triangles_index_its_vertices_and_its_normals_are_unit(self, name):
        for level in load_organic(name).levels:
            assert level.triangles.max() < len(level.positions)
            assert np.linalg.norm(level.normals, axis=1) == pytest.approx(1.0, abs=0.01)

    def test_the_library_draws_it_with_its_own_skin(self, name, hero_lib):
        material = hero_lib['org_' + name]
        assert material.texture == 'organic_' + name and material.metallic == 0.0
        assert hero_lib.colour_path(material).stat().st_size > 1000


def test_every_stored_mesh_has_a_look():
    assert set(stored()) <= set(LOOKS)


def test_each_model_is_one_glb_with_its_skin_inside():
    folder = files('openglcontext_towns.heroes.organics')
    assert {entry.name for entry in folder.iterdir() if entry.is_file() and not entry.name.endswith(('.py', '.pyc'))} == {n + '.glb' for n in stored()}
    for name in stored():
        assert load_organic(name).skin[:3] == b'\xff\xd8\xff'


@pytest.mark.parametrize('name', stored())
def test_a_stored_model_is_a_standard_gltf_of_three_levels(name):
    pygltflib = pytest.importorskip('pygltflib')
    document = pygltflib.GLTF2().load_from_bytes((files('openglcontext_towns.heroes.organics') / (name + '.glb')).read_bytes())
    roots = [document.nodes[i] for i in document.scenes[0].nodes]
    assert [node.name for node in roots] == [name]
    assert len(roots[0].extensions['MSFT_lod']['ids']) == 2
    assert len(document.images) == 1 and document.images[0].mimeType == 'image/jpeg'
    assert document.materials[document.meshes[roots[0].mesh].primitives[0].material].pbrMetallicRoughness.baseColorTexture is not None


def test_every_look_is_a_model_the_maker_describes():
    source = Path(__file__).parents[2] / 'tools' / 'organics' / 'subjects.py'
    assert set(runpy.run_path(str(source))['SUBJECTS']) == set(LOOKS)


def test_a_surface_the_reduction_stalls_on_still_comes_down_to_a_few_triangles(monkeypatch):
    for module in ('opengl_decimate', 'xatlas', 'pygltflib', 'scipy'):
        pytest.importorskip(module)
    tools = Path(__file__).parents[2] / 'tools' / 'organics'
    monkeypatch.syspath_prepend(str(tools))
    clustered = runpy.run_path(str(tools / 'make.py'))['clustered']
    rng = np.random.default_rng(1)
    positions = rng.random((900, 3))
    merged, faces = clustered(positions, np.arange(900).reshape(-1, 3), 20)
    # eight cells hold eight vertices, which make at most 56 different triangles
    assert 0 < len(faces) <= 56 and faces.max() < len(merged)


def test_the_materials_are_one_per_stored_model_one_per_variant_of_one_and_one_for_the_distance():
    variants = {name for name, (source, _) in VARIANTS.items() if source in stored()}
    assert {m.name for m in organic_materials()} == {'org_' + n for n in stored()} | variants | {FAR}


class TestPlacing:
    def test_a_height_sets_how_tall_it_stands_on_the_point(self, hero_lib):
        p = points(placed_model(hero_lib, 'imp', at=(1.0, 2.0, 3.0), height=0.3))
        assert p[:, 1].min() == pytest.approx(2.0, abs=1e-4) and p[:, 1].max() == pytest.approx(2.3, abs=1e-4)
        assert (p.max(axis=0) + p.min(axis=0))[[0, 2]] / 2 == pytest.approx([1.0, 3.0], abs=1e-4)

    def test_hung_from_a_point_it_reaches_down_from_it(self, hero_lib):
        p = points(placed_model(hero_lib, 'raven', at=(0.0, 1.5, 0.0), height=0.2, anchor='top'))
        assert p[:, 1].max() == pytest.approx(1.5, abs=1e-4) and p[:, 1].min() == pytest.approx(1.3, abs=1e-4)

    def test_centred_on_a_point_it_surrounds_it(self, hero_lib):
        p = points(placed_model(hero_lib, 'rat', at=(0.0, 0.5, 0.0), length=0.05, anchor='centre'))
        assert (p.max(axis=0) + p.min(axis=0)) / 2 == pytest.approx([0.0, 0.5, 0.0], abs=1e-4)
        assert (p.max(axis=0) - p.min(axis=0)).max() == pytest.approx(0.05, abs=1e-4)

    def test_a_width_sets_how_wide_it_is(self, hero_lib):
        p = points(placed_model(hero_lib, 'raven', width=0.2))
        assert np.ptp(p[:, 0]) == pytest.approx(0.2, abs=1e-4)

    def test_a_quarter_turn_swaps_its_width_and_depth(self, hero_lib):
        straight = np.ptp(points(placed_model(hero_lib, 'rat', length=0.2)), axis=0)
        turned = np.ptp(points(placed_model(hero_lib, 'rat', length=0.2, yaw=math.pi / 2)), axis=0)
        assert turned[[0, 2]] == pytest.approx(straight[[2, 0]], abs=1e-4)

    def test_a_pitched_model_still_rests_on_the_point(self, hero_lib):
        p = points(placed_model(hero_lib, 'rat_up', at=(0.0, 1.0, 0.0), height=0.2, pitch=0.5, roll=0.3))
        assert p[:, 1].min() == pytest.approx(1.0, abs=1e-4)

    def test_near_it_wears_its_skin_and_far_off_its_vertex_colours(self, hero_lib):
        model = placed_model(hero_lib, 'imp', height=0.3)
        assert materials(model, 0) == {'org_imp'}
        assert materials(model, 1) == materials(model, 2) == {FAR}
        assert model.triangles(0) > model.triangles(1) > model.triangles(2)
        colours = np.asarray(model.levels[1].primitives[0].attributes['COLOR_0'])
        assert colours[:, 0].mean() > colours[:, 2].mean()  # the imp is red

    def test_a_variant_s_tint_follows_it_into_the_distance(self, hero_lib, monkeypatch):
        tint = (0.75, 0.6, 0.45)
        monkeypatch.setitem(VARIANTS, 'org_rat_dried', ('rat', tint))
        hero_lib.add(Material('org_rat_dried', texture='organic_rat', tint=tint, roughness=0.8, metallic=0.0))
        plain = placed_model(hero_lib, 'rat', length=0.1)
        dried = placed_model(hero_lib, 'rat', length=0.1, material='org_rat_dried')
        assert materials(dried) == {'org_rat_dried'}
        colour = lambda model: np.asarray(model.levels[1].primitives[0].attributes['COLOR_0'])[:, :3].mean(axis=0)  # noqa: E731 two uses beside it
        assert colour(dried) == pytest.approx(colour(plain) * np.asarray(tint), rel=0.01)

    @pytest.mark.parametrize('size', [{}, {'height': 0.1, 'length': 0.1}, {'height': 0.0}, {'height': -1.0}])
    def test_it_takes_exactly_one_size_greater_than_nothing(self, hero_lib, size):
        with pytest.raises(ValueError, match='size'):
            placed_model(hero_lib, 'imp', **size)


#: The furnishings that hold a stored model, and which.
WORN_BY = {
    'ws_cage_imp': {'imp'}, 'ws_cage_rats': {'rat', 'rat_up'}, 'ws_cage_raven': {'raven'}, 'ws_cages_stack': {'rat'}, 'stuffed_raven': {'raven'},
}


@pytest.mark.parametrize('piece', sorted(WORN_BY))
def test_a_furnishing_draws_its_creature_from_the_stored_model(hero_lib, piece):
    model = workshop_model(hero_lib, piece) if piece in WORKSHOP_PIECES else shop_model(hero_lib, piece)
    worn = {m for part in (model, *model.parts.values()) for p in part.levels[0].primitives for m in [p.extras['material']] if m.startswith('org_')}
    assert {VARIANTS[m][0] if m in VARIANTS else m.removeprefix('org_') for m in worn} == WORN_BY[piece]


def test_every_stored_model_the_trades_do_not_place_is_used_somewhere():
    from openglcontext_towns.herotown.animals import BREEDS
    livestock = {breed.model for breed in BREEDS.values()}  # the hero town's pens place these
    assert set().union(*WORN_BY.values()) == set(stored()) - set(ORGANICS) - livestock - set(GARDEN_MODELS)
