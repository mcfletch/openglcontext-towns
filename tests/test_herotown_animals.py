"""The livestock of the hero town: the stored animal models and where they stand in the pens and farmyards."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.geometry import points_in_polygon
from openglcontext_towns.heroes.organics import load_organic, stored
from openglcontext_towns.herotown.animals import (
    BREEDS,
    Placed,
    draw,
    furniture,
    gate_side,
    livestock_materials,
    stock,
    wallow,
    yard_stock,
)
from openglcontext_towns.herotown.layout import HeroLayout, Placement, build_layout
from openglcontext_towns.herotown.village import Pen, Slot, pens_of
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder

#: The height in metres each animal stands once placed, and the length from nose to tail the model has at that height.
HEIGHTS = {'sheep': 0.7, 'pig': 0.8, 'cow': 1.4, 'hen': 0.35}
LENGTHS = {'sheep': (0.6, 1.1), 'pig': (0.8, 1.3), 'cow': (1.7, 2.6), 'hen': (0.22, 0.45)}


@pytest.fixture(scope='module')
def layout() -> HeroLayout:
    return build_layout(7)


def flat(x: float, z: float) -> float:
    return 2.0


def sloped(x: float, z: float) -> float:
    return 2.0 + 0.03 * x - 0.02 * z


def pen_of(kind: str, width: float = 11.0, depth: float = 9.0, at: tuple[float, float] = (30.0, 140.0), turn: float = 0.3) -> Pen:
    corners = np.array([(-width / 2, -depth / 2), (width / 2, -depth / 2), (width / 2, depth / 2), (-width / 2, depth / 2)])
    c, s = math.cos(turn), math.sin(turn)
    return Pen('test-pen', kind, corners @ np.array([[c, s], [-s, c]]) + np.array(at), -2.9)


class TestTheStoredModels:
    @pytest.mark.parametrize('name', sorted(HEIGHTS))
    def test_it_is_stored_with_three_levels(self, name: str) -> None:
        assert name in stored()
        model = load_organic(name)
        assert len(model.levels) == 3
        assert model.levels[0].uvs is not None and model.skin[:3] == b'\xff\xd8\xff'

    @pytest.mark.parametrize('name', sorted(HEIGHTS))
    def test_it_stands_on_four_legs_at_its_height_and_length(self, name: str) -> None:
        extent = load_organic(name).extent
        scale = HEIGHTS[name] / extent[1]
        low, high = LENGTHS[name]
        assert low <= extent[2] * scale <= high
        # it faces +z: its length lies along z, not across x
        assert extent[2] > extent[0]

    @pytest.mark.parametrize(('name', 'limit'), [('sheep', 1500), ('pig', 1500), ('cow', 2500), ('hen', 600)])
    def test_its_finest_level_is_within_the_triangle_budget(self, name: str, limit: int) -> None:
        assert len(load_organic(name).levels[0].triangles) <= limit

    @pytest.mark.parametrize('name', sorted(HEIGHTS))
    def test_its_head_is_toward_plus_z(self, name: str) -> None:
        # the head end is the one whose top is higher over the first fifth of the length
        p = load_organic(name).levels[0].positions
        z = p[:, 2]
        front, back = p[z > z.max() - 0.2, 1].max(), p[z < z.min() + 0.2, 1].max()
        assert front >= back - 0.02

    def test_every_breed_names_a_stored_model(self) -> None:
        assert {b.model for b in BREEDS.values()} <= set(stored())


class TestAPen:
    def test_the_kinds_run_from_the_largest_pen_down_and_round_again(self) -> None:
        sizes = (7.0, 12.0, 9.0, 10.0, 8.0, 11.0)
        slots = [Slot(f'p{k}', 'pen', 10.0 * k, 0.0, (0.0, 1.0), w, w * 0.8, 0.2, 0.5, 'back-w') for k, w in enumerate(sizes)]
        pens = pens_of([*slots, Slot('h', 'house', 0.0, 50.0, (0.0, 1.0), 9.0, 9.0, 0.2, 0.5, 'back-w')], 7)
        assert [p.id for p in pens] == [s.id for s in slots]
        by_size = [p.kind for _, p in sorted(zip(sizes, pens), key=lambda pair: -pair[0])]
        assert by_size == ['cattle', 'sheep', 'pigs', 'hens', 'cattle', 'sheep']

    def test_the_kinds_are_the_same_for_the_same_seed(self) -> None:
        slots = [Slot(f'p{k}', 'pen', 10.0 * k, 0.0, (0.0, 1.0), 9.0, 8.0, 0.2, 0.5, 'back-w') for k in range(4)]
        assert [p.kind for p in pens_of(slots, 7)] == [p.kind for p in pens_of(slots, 7)]
        assert sorted(p.kind for p in pens_of(slots, 3)) == ['cattle', 'hens', 'pigs', 'sheep']

    def test_every_pen_of_the_village_is_of_a_kind_that_has_a_breed(self, layout: HeroLayout) -> None:
        assert layout.pens
        assert {p.kind for p in layout.pens} <= set(BREEDS)

    @pytest.mark.parametrize('kind', sorted(BREEDS))
    def test_animals_stand_inside_the_fence_clear_of_the_trough_and_hay(self, kind: str) -> None:
        pen = pen_of(kind)
        placed = stock(pen, 7, flat)
        assert placed
        breed = BREEDS[kind]
        for a in placed:
            assert points_in_polygon(np.array([[a.x, a.z]]), pen.polygon)[0]
            for fx, fz, r in furniture(pen):
                assert math.hypot(a.x - fx, a.z - fz) >= r + breed.radius - 1e-9

    @pytest.mark.parametrize('kind', sorted(BREEDS))
    def test_animals_keep_off_the_fence_line(self, kind: str) -> None:
        pen = pen_of(kind)
        for a in stock(pen, 7, flat):
            for i in range(4):
                p, q = pen.polygon[i], pen.polygon[(i + 1) % 4]
                along = (q - p) / np.linalg.norm(q - p)
                offset = np.array([a.x, a.z]) - p
                across = abs(float(along[0] * offset[1] - along[1] * offset[0]))
                assert across >= BREEDS[kind].radius + 0.3

    @pytest.mark.parametrize('kind', sorted(BREEDS))
    def test_animals_do_not_overlap_one_another(self, kind: str) -> None:
        placed = stock(pen_of(kind), 7, flat)
        for i, a in enumerate(placed):
            for b in placed[i + 1:]:
                if kind == 'pigs' and a is placed[0]:
                    continue
                assert math.hypot(a.x - b.x, a.z - b.z) >= 2 * BREEDS[kind].radius - 1e-9

    @pytest.mark.parametrize('kind', sorted(BREEDS))
    def test_the_animals_of_a_kind_are_all_one_model_at_about_its_height(self, kind: str) -> None:
        breed = BREEDS[kind]
        for a in stock(pen_of(kind), 7, flat):
            assert a.model == breed.model
            assert breed.height * 0.9 <= a.height <= breed.height * 1.1

    def test_the_count_follows_the_kind_and_the_size_of_the_pen(self) -> None:
        sizes = {kind: [len(stock(pen_of(kind, w, d), 7, flat)) for w, d in ((8.0, 7.0), (11.0, 9.0), (16.0, 14.0))] for kind in BREEDS}
        for kind, counts in sizes.items():
            breed = BREEDS[kind]
            assert all(breed.fewest <= n <= breed.most for n in counts), (kind, counts)
            assert counts == sorted(counts)
        assert sizes['sheep'][1] >= 3 and 2 <= sizes['pigs'][1] <= 4 and sizes['cattle'][-1] == 2 and sizes['hens'][1] >= 4

    def test_the_animals_of_the_village_pens(self, layout: HeroLayout) -> None:
        for pen in layout.pens:
            placed = stock(pen, 7, flat)
            breed = BREEDS[pen.kind]
            assert breed.fewest <= len(placed) <= breed.most
            assert all(points_in_polygon(np.array([[a.x, a.z]]), pen.polygon)[0] for a in placed)

    def test_the_same_seed_gives_the_same_animals_and_another_gives_others(self) -> None:
        pen = pen_of('sheep')
        assert stock(pen, 7, flat) == stock(pen, 7, flat)
        assert stock(pen, 7, flat) != stock(pen, 8, flat)

    def test_they_stand_on_the_ground_at_their_own_position(self) -> None:
        for kind in BREEDS:
            for a in stock(pen_of(kind), 7, sloped):
                assert a.y == pytest.approx(sloped(a.x, a.z))

    def test_the_animals_face_every_way(self) -> None:
        yaws = [a.yaw for a in stock(pen_of('hens', 16.0, 14.0), 7, flat)]
        assert len({round(y, 3) for y in yaws}) == len(yaws) and max(yaws) - min(yaws) > 2.0
        assert all(0.0 <= y < math.tau for y in yaws)

    def test_one_pig_is_in_the_wallow_and_only_a_pigs_pen_has_one(self) -> None:
        pen = pen_of('pigs')
        mud = wallow(pen)
        assert mud is not None
        placed = stock(pen, 7, flat)
        assert sum(math.hypot(a.x - mud[0], a.z - mud[1]) <= mud[2] for a in placed) >= 1
        assert all(wallow(pen_of(k)) is None for k in ('sheep', 'cattle', 'hens'))

    def test_the_wallow_is_inside_the_fence_and_off_the_trough_and_hay(self) -> None:
        pen = pen_of('pigs')
        mud = wallow(pen)
        assert mud is not None
        assert points_in_polygon(np.array([[mud[0], mud[1]]]), pen.polygon)[0]
        for fx, fz, r in furniture(pen):
            assert math.hypot(mud[0] - fx, mud[1] - fz) >= r + mud[2] * 0.5

    def test_nothing_stands_in_the_gateway(self) -> None:
        pen = pen_of('cattle')
        side = gate_side(pen)
        gate = (pen.polygon[side] + pen.polygon[(side + 1) % 4]) / 2.0
        for a in stock(pen, 7, flat):
            assert math.hypot(a.x - gate[0], a.z - gate[1]) > 1.5

    def test_a_pen_too_small_for_its_animals_holds_fewer_and_does_not_fail(self) -> None:
        assert len(stock(pen_of('cattle', 4.0, 4.0), 7, flat)) <= BREEDS['cattle'].most


class TestTheFarmyards:
    def yards(self, layout: HeroLayout) -> list[Placement]:
        return [p for p in layout.features if p.kind in ('dung_heap', 'wood_stack')]

    def test_hens_gather_at_the_dung_heaps_and_wood_stacks(self, layout: HeroLayout) -> None:
        placed = yard_stock(layout.features, 7, flat)
        yards = self.yards(layout)
        assert len(yards) >= 2
        assert Counter(a.model for a in placed)['hen'] >= len(yards)
        for a in placed:
            assert min(math.hypot(a.x - p.x, a.z - p.z) for p in yards) < 5.0

    def test_no_animal_stands_in_a_yard_piece(self, layout: HeroLayout) -> None:
        for a in yard_stock(layout.features, 7, flat):
            assert all(math.hypot(a.x - p.x, a.z - p.z) >= 1.4 for p in self.yards(layout))

    def test_it_is_deterministic_and_stands_on_the_ground(self, layout: HeroLayout) -> None:
        first = yard_stock(layout.features, 7, sloped)
        assert first == yard_stock(layout.features, 7, sloped)
        assert all(a.y == pytest.approx(sloped(a.x, a.z)) for a in first)

    def test_a_yard_keeps_its_animals_whatever_else_is_in_the_list(self, layout: HeroLayout) -> None:
        for piece in self.yards(layout):
            alone = yard_stock([piece], 7, flat)
            assert alone and set(alone) <= set(yard_stock(layout.features, 7, flat))
            assert alone == yard_stock([Placement('signpost', 0.0, 0.0, 0.0), piece], 7, flat)

    def test_other_pieces_gather_nothing(self) -> None:
        assert yard_stock([Placement('signpost', 0.0, 0.0, 0.0), Placement('beehive_row', 5.0, 5.0, 0.0)], 7, flat) == ()

    def test_a_placed_animal_is_a_value(self) -> None:
        assert Placed('hen', 1.0, 2.0, 3.0, 0.5, 0.35) == Placed('hen', 1.0, 2.0, 3.0, 0.5, 0.35)


class TestDrawing:
    @pytest.fixture
    def materials(self, textures: Path) -> dict[str, Material]:
        return {m.name: m for m in livestock_materials(textures)}

    def drawn(self, materials: dict[str, Material], placed: list[Placed], detail: int, origin: float = 0.0) -> dict[str, np.ndarray]:
        mesh = MeshBuilder(materials)
        draw(Frame(mesh, (0.0, origin, 0.0), 0.0, None, detail=detail), placed, origin)
        return {p.extras['material']: np.asarray(p.attributes['POSITION']) for p in mesh.mesh().primitives}

    def test_the_materials_are_a_skin_for_each_breed_and_the_far_material(self, materials: dict[str, Material]) -> None:
        assert set(materials) == {'org_sheep', 'org_pig', 'org_hen', 'org_cow', 'org_far'}

    def test_the_skins_are_written_where_the_materials_read_them(self, textures: Path, materials: dict[str, Material]) -> None:
        for model in ('sheep', 'pig', 'hen', 'cow'):
            assert (textures / ('organic_%s_diff.jpg' % model)).stat().st_size > 1000

    def test_the_nearest_detail_wears_the_skin_and_the_others_the_shared_material(self, materials: dict[str, Material]) -> None:
        one = [Placed('sheep', 1.0, 2.0, 3.0, 0.0, 0.7)]
        assert set(self.drawn(materials, one, 0)) == {'org_sheep'}
        assert set(self.drawn(materials, one, 1)) == {'org_far'}
        assert set(self.drawn(materials, one, 2)) == {'org_far'}

    def test_each_detail_draws_fewer_triangles(self, materials: dict[str, Material]) -> None:
        counts = []
        for detail in range(3):
            mesh = MeshBuilder(materials)
            draw(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), [Placed('cow', 0.0, 0.0, 0.0, 0.0, 1.4)])
            counts.append(sum(len(p.indices) // 3 for p in mesh.mesh().primitives))
        assert counts[0] > counts[1] > counts[2] > 0

    def test_hens_are_not_drawn_at_the_farthest_detail(self, materials: dict[str, Material]) -> None:
        hens = [Placed('hen', 0.0, 0.0, 0.0, 0.0, 0.35)]
        assert self.drawn(materials, hens, 1) and not self.drawn(materials, hens, 2)

    def test_the_feet_stand_on_the_ground_and_the_height_is_the_breed_s(self, materials: dict[str, Material]) -> None:
        for model, height in HEIGHTS.items():
            points = self.drawn(materials, [Placed(model, 4.0, 5.5, -3.0, 1.0, height)], 0, origin=5.0)['org_' + model]
            assert points[:, 1].min() == pytest.approx(5.5, abs=0.01)
            assert np.ptp(points[:, 1]) == pytest.approx(height, abs=0.01)
            assert points[:, 0].mean() == pytest.approx(4.0, abs=0.3) and points[:, 2].mean() == pytest.approx(-3.0, abs=0.3)
