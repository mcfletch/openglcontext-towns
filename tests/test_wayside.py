"""Wayside pieces: the registry, each piece's size, determinism and materials, and placing a piece in a frame."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from openglcontext_towns.components import ComponentCache
from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder, rotation_y
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside import SITINGS, VARIANTS, WAYSIDE, kinds, place_wayside
from openglcontext_towns.wayside_registry import wayside as register

NAMES = kinds()
#: Materials that are plain colours by design: dark, or coloured, never a grey standing in for a texture.
TEXTURED_PREFIXES = ('stone', 'oak', 'thatch', 'roof', 'flagstone', 'cobble', 'door', 'brick', 'gravel', 'plaster')


@pytest.fixture(scope='module')
def materials(library):
    return {n: library[n] for n in library._materials}


class Built:
    """What a piece builds at one detail from one stream: triangles by material, as arrays."""

    def __init__(self, mesh: MeshBuilder) -> None:
        self.chunks = {name: batch.arrays() for name, batch in mesh.chunks.items() if batch.count}
        self.triangles = mesh.triangle_count()
        self.points = np.concatenate([a['positions'] for a in self.chunks.values()])

    def digest(self) -> bytes:
        return b''.join(self.chunks[name]['positions'].tobytes() + self.chunks[name]['indices'].tobytes() for name in sorted(self.chunks))


@pytest.fixture(scope='module')
def build(materials):
    """``build(name, detail, variant)``: the piece built once in a frame of its own, kept for the other tests of the module."""
    kept: dict[tuple[str, int, int], Built] = {}

    def make(name: str, detail: int = 0, variant: int = 0) -> Built:
        key = (name, detail, variant)
        if key not in kept:
            mesh = MeshBuilder(materials, cell=1.0)
            WAYSIDE[name].build(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), Stream('wayside', name, variant))
            kept[key] = Built(mesh)
        return kept[key]

    return make


def test_at_least_24_kinds_are_registered() -> None:
    assert len(NAMES) >= 24
    assert sorted(WAYSIDE) == NAMES
    for required in ('wyvern_bones', 'grave_markers', 'imperial_milestone', 'dovecote', 'scarecrow', 'hay_wagon', 'shepherds_hut'):
        assert required in WAYSIDE


def test_every_kind_has_a_reason_and_a_siting_from_the_allowed_set() -> None:
    for name, piece in WAYSIDE.items():
        assert piece.name == name
        assert piece.siting in SITINGS, name
        assert piece.reason.endswith('.') and len(piece.reason.split()) >= 10, name
        assert piece.radius > 0.5 and piece.triangles > 0, name
    assert {piece.siting for piece in WAYSIDE.values()} >= {'hilltop', 'crossroads', 'roadside', 'field', 'edge-of-wood', 'yard', 'village', 'gate'}


def test_kinds_filters_by_siting_and_rejects_an_unknown_one() -> None:
    crossroads = kinds('crossroads')
    assert crossroads and set(crossroads) < set(NAMES)
    assert all(WAYSIDE[name].siting == 'crossroads' for name in crossroads)
    assert sorted(set().union(*(kinds(siting) for siting in SITINGS))) == NAMES
    with pytest.raises(ValueError, match='siting'):
        kinds('moon')


def test_registering_rejects_a_bad_siting_and_a_second_piece_of_a_name() -> None:
    with pytest.raises(ValueError, match='siting'):
        register('nowhere_piece', radius=1.0, reason='x', siting='orbit')
    with pytest.raises(ValueError, match='twice'):
        register('scarecrow', radius=1.0, reason='x', siting='field')(lambda frame, stream: None)


@pytest.mark.parametrize('name', NAMES)
def test_a_piece_builds_within_its_triangle_budget_and_coarsens_with_distance(build, name: str) -> None:
    piece = WAYSIDE[name]
    near, mid, far = build(name, 0), build(name, 1), build(name, 2)
    assert 300 <= near.triangles <= min(piece.triangles, 3500), (name, near.triangles, piece.triangles)
    assert mid.triangles > 0 and far.triangles > 0
    assert far.triangles <= mid.triangles <= near.triangles, (name, near.triangles, mid.triangles, far.triangles)
    assert far.triangles < near.triangles or name == 'stone_cairn', name


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('variant', range(VARIANTS))
def test_a_piece_lies_inside_its_radius_and_stands_on_the_ground(build, name: str, variant: int) -> None:
    piece = WAYSIDE[name]
    for detail in (0, 2):
        points = build(name, detail, variant).points
        reach = float(np.hypot(points[:, 0], points[:, 2]).max())
        assert reach <= piece.radius + 0.3, (name, detail, reach, piece.radius)
        assert float(points[:, 1].min()) >= -0.6, (name, detail, float(points[:, 1].min()))
    points = build(name, 0, variant).points
    assert float(np.hypot(points[:, 0], points[:, 2]).max()) >= 0.4 * piece.radius, 'the declared radius is far larger than the piece: ' + name
    assert 0.1 < float(points[:, 1].max()) < 7.0, name


@pytest.mark.parametrize('name', NAMES)
def test_the_same_stream_gives_identical_triangles(materials, name: str) -> None:
    def once() -> bytes:
        mesh = MeshBuilder(materials, cell=1.0)
        WAYSIDE[name].build(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), Stream('wayside', name, 1))
        return Built(mesh).digest()

    assert once() == once()


def test_another_seed_gives_different_triangles_for_most_kinds(build) -> None:
    different = [name for name in NAMES if build(name, 0, 0).digest() != build(name, 0, 1).digest()]
    assert len(different) >= 20, sorted(set(NAMES) - set(different))


@pytest.mark.parametrize('name', NAMES)
def test_every_material_a_piece_uses_is_in_the_library_and_textured_where_it_should_be(build, library, name: str) -> None:
    used = set(build(name, 0).chunks)
    assert used
    for material in used:
        assert material in library, (name, material)
        entry = library[material]
        if material.startswith(TEXTURED_PREFIXES):
            assert entry.texture is not None, (name, material)
        if entry.texture is None and not material.startswith('clump_'):
            tint = np.asarray(entry.tint)
            grey = float(tint.max() - tint.min()) < 0.04 and 0.15 < float(tint.mean()) < 0.85
            assert not grey, (name, material, 'a flat grey')


def test_the_stone_and_wood_of_pieces_wear_texture_maps(build, library) -> None:
    textured = set()
    for name in NAMES:
        textured |= {m for m in build(name, 0).chunks if library[m].texture is not None}
    assert {'stone_blocks', 'stone_warm', 'oak_dark', 'oak_weathered', 'thatch_gold', 'roof_planks', 'grass'} <= textured


def feature_cloud(points: np.ndarray) -> np.ndarray:
    return points[np.lexsort(points.T)]


def frame_with_cache(materials) -> tuple[MeshBuilder, Frame]:
    mesh = MeshBuilder(materials, cell=1.0, components=ComponentCache(materials))
    return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)


def stream_choosing(variant: int, *address: object) -> Stream:
    """A stream that :func:`place_wayside` reads as ``variant``, found by trying addresses."""
    for k in range(200):
        if Stream(*address, k).integer(0, VARIANTS - 1) == variant:
            return Stream(*address, k)
    raise AssertionError('no stream found for variant %d' % variant)


@pytest.mark.parametrize('yaw', [0.0, 0.9, -2.2])
def test_place_wayside_moves_and_turns_a_piece(materials, build, yaw: float) -> None:
    name = 'shepherds_hut'
    variant = Stream('probe').integer(0, VARIANTS - 1)
    base = build(name, 0, variant).points
    centre = base.mean(axis=0)
    assert math.hypot(centre[0], centre[2]) > 0.3, 'the hut is off-centre, so a turn moves its middle'
    mesh, frame = frame_with_cache(materials)
    place_wayside(frame, name, 12.0, -7.0, yaw, Stream('probe'), ground=1.5)
    placed = np.concatenate([a['positions'] for a in (b.arrays() for b in mesh.chunks.values() if b.count)])
    expected = base @ rotation_y(yaw).T + np.array([12.0, 1.5, -7.0])
    assert placed.shape == expected.shape
    assert np.allclose(feature_cloud(placed), feature_cloud(expected), atol=2e-3)
    assert np.allclose(placed.mean(axis=0), expected.mean(axis=0), atol=2e-3)


def test_place_wayside_puts_a_milestones_top_over_its_spot(materials) -> None:
    mesh, frame = frame_with_cache(materials)
    place_wayside(frame, 'imperial_milestone', 30.0, 20.0, 1.0, Stream(5, 'm'), ground=2.0)
    points = np.concatenate([b.arrays()['positions'] for b in mesh.chunks.values() if b.count])
    top = points[points[:, 1] > 2.0 + 1.0]
    assert len(top) >= 4
    assert abs(float(top[:, 0].mean()) - 30.0) < 0.15 and abs(float(top[:, 2].mean()) - 20.0) < 0.15
    assert 1.1 < float(points[:, 1].max()) - 2.0 < 1.4, 'a milestone is about 1.2 m tall'


def test_place_wayside_in_a_mesh_without_a_cache_draws_the_same_piece(materials) -> None:
    cached_mesh, cached = frame_with_cache(materials)
    plain_mesh = MeshBuilder(materials, cell=1.0)
    plain = Frame(plain_mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    for frame in (cached, plain):
        place_wayside(frame, 'scarecrow', 3.0, 4.0, 0.4, Stream('same'))
    assert np.allclose(feature_cloud(Built(cached_mesh).points), feature_cloud(Built(plain_mesh).points), atol=2e-3)


def test_a_piece_placed_twice_with_one_variant_is_built_once(materials, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    original = WAYSIDE['scarecrow']

    def counting(frame: Frame, stream: Stream) -> None:
        calls.append(1)
        original.build(frame, stream)

    monkeypatch.setitem(WAYSIDE, 'scarecrow', dataclasses.replace(original, build=counting))
    mesh, frame = frame_with_cache(materials)
    first, second = stream_choosing(1, 'twice'), stream_choosing(1, 'again')
    place_wayside(frame, 'scarecrow', 0.0, 0.0, 0.0, first)
    place_wayside(frame, 'scarecrow', 9.0, 3.0, 2.0, second)
    assert len(calls) == 1
    points = np.concatenate([b.arrays()['positions'] for b in mesh.chunks.values() if b.count])
    assert float(points[:, 0].min()) < 1.0 and float(points[:, 0].max()) > 8.0, 'both placements are in the mesh'
    place_wayside(frame, 'scarecrow', -9.0, 0.0, 0.0, stream_choosing(2, 'other'))
    assert len(calls) == 2, 'another variant is another build'


def test_place_wayside_names_the_kinds_when_asked_for_an_unknown_one(materials) -> None:
    _mesh, frame = frame_with_cache(materials)
    with pytest.raises(KeyError, match='scarecrow'):
        place_wayside(frame, 'gazebo', 0.0, 0.0, 0.0, Stream(1))


ORGANIC_SKINS = {'wyvern_bones': 'org_wyvern_skeleton', 'gatepost_eagle': 'org_eagle_finial'}


@pytest.mark.parametrize('name', sorted(ORGANIC_SKINS))
def test_a_library_without_the_organic_skins_gets_stand_ins_built_from_the_kit(build, name: str) -> None:
    assert not [m for m in build(name, 0).chunks if m.startswith('org_')]


@pytest.mark.parametrize('name', sorted(ORGANIC_SKINS))
def test_stored_organic_models_are_drawn_where_the_library_carries_their_skins(hero_lib, name: str) -> None:
    from openglcontext_towns.heroes.organics import stored
    assert ORGANIC_SKINS[name].removeprefix('org_') in stored()
    materials = {n: hero_lib[n] for n in hero_lib._materials}
    piece = WAYSIDE[name]
    results = []
    for detail in (0, 1, 2):
        mesh = MeshBuilder(materials, cell=1.0)
        piece.build(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), Stream('wayside', name, 0))
        results.append(Built(mesh))
    near, mid, far = results
    assert ORGANIC_SKINS[name] in near.chunks
    assert 300 <= near.triangles <= min(piece.triangles, 3500)
    assert far.triangles <= mid.triangles <= near.triangles and far.triangles > 0
    for result in results:
        assert float(np.hypot(result.points[:, 0], result.points[:, 2]).max()) <= piece.radius + 0.3
        assert float(result.points[:, 1].min()) >= -0.6
    assert set(near.chunks) <= set(materials)
