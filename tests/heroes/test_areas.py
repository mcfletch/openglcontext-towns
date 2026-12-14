"""The interior divided into areas: what each holds, and that between them they hold all of it."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.tavern.annex import Annex
from openglcontext_towns.heroes.tavern.areas import AREAS, SHELL_CUT, UPPER_ROOMS, area_of, shell_models
from openglcontext_towns.heroes.tavern.build import _weathering
from openglcontext_towns.heroes.tavern.layout import Placement, layout
from openglcontext_towns.heroes.tavern.plan import ROOM_ROLES, TavernPlan
from openglcontext_towns.heroes.tavern.rooms import room_span
from openglcontext_towns.heroes.tavern.tower import _arcs_between
from tests.heroes.test_walkways import crossed

PLAN = TavernPlan()


@pytest.fixture(scope='module')
def shells(hero_lib):
    return shell_models(hero_lib, PLAN, seed=7, weathering=_weathering(7, 0.7))


@pytest.fixture(scope='module')
def straight(hero_lib):
    """The shells with no weathering, so a point on the plan is the same point of the building."""
    return shell_models(hero_lib, PLAN, seed=7, weathering=lambda: None)


def corners(model, level=0):
    return np.concatenate([p.positions[p.triangles] for p in model.levels[level].primitives])


def interior(placements):
    return [p for p in placements if p.room != 'outside']


class TestWhereAFurnishingBelongs:
    def test_the_upper_rooms_are_named_in_the_order_of_the_partitions(self):
        assert len(UPPER_ROOMS) == len(ROOM_ROLES)
        assert UPPER_ROOMS[ROOM_ROLES.index('family')] == 'family' and UPPER_ROOMS[ROOM_ROLES.index('landing')] == 'staff'

    def test_every_furnishing_indoors_has_an_area(self):
        assert {area_of(p, PLAN) for p in interior(layout(PLAN))} <= set(AREAS)

    def test_an_upper_room_s_furnishings_stand_between_its_partitions(self):
        for item in layout(PLAN):
            if item.room != 'upstairs':
                continue
            k = UPPER_ROOMS.index(area_of(item, PLAN))
            start, end = room_span(PLAN, k)
            assert (math.atan2(item.x, item.z) - start) % (2.0 * math.pi) <= end - start, item

    def test_every_upper_room_is_furnished(self):
        held = {area_of(p, PLAN) for p in layout(PLAN) if p.room == 'upstairs'}
        assert held == set(UPPER_ROOMS)

    def test_the_common_room_the_kitchen_the_alcoves_and_the_gallery_are_the_hall(self):
        for room in ('common', 'kitchen', 'alcove', 'gallery', 'torch'):
            assert {area_of(p, PLAN) for p in layout(PLAN) if p.room == room} == {'hall'}, room

    def test_each_private_room_of_the_annex_holds_its_own_furniture(self):
        assert area_of(Placement('chest', 15.0, 0.0, 3.0, room='annex'), PLAN) == 'annex-north'
        assert area_of(Placement('chest', 15.0, 0.0, -3.0, room='annex'), PLAN) == 'annex-south'

    def test_a_furnishing_out_of_doors_has_none(self):
        with pytest.raises(ValueError, match='outside'):
            area_of(Placement('chest', 30.0, 0.0, 3.0, room='outside'), PLAN)


class TestWhatBelongsToTheHallStaysInIt:
    def test_nothing_of_the_hall_comes_up_through_the_floor_above(self, hero_lib):
        models = {}
        for item in layout(PLAN):
            if item.room == 'outside' or area_of(item, PLAN) != 'hall':
                continue
            model = models.setdefault(item.name, furnishing_model(hero_lib, item.name))
            assert item.y + model.bounds()[1][1] < PLAN.ceiling, item


class TestTheShellOfEachArea:
    def test_every_area_that_is_built_of_walls_has_a_shell_at_two_levels(self, shells):
        assert set(shells) == set(AREAS) - {'annex-north', 'annex-south'}
        assert all(len(model.levels) == 2 for model in shells.values())

    def test_the_hall_stays_under_the_upper_floor(self, shells):
        assert corners(shells['hall'])[..., 1].max() <= SHELL_CUT + 1e-4

    @pytest.mark.parametrize('k', range(len(UPPER_ROOMS)))
    def test_an_upper_room_stays_above_the_boards_and_between_its_partitions(self, shells, k):
        triangles = corners(shells[UPPER_ROOMS[k]])
        assert triangles[..., 1].min() >= SHELL_CUT - 0.05
        middle = triangles.mean(axis=1)
        start, end = room_span(PLAN, k)
        turned = (np.arctan2(middle[:, 0], middle[:, 2]) - start) % (2.0 * math.pi)
        assert np.all((turned <= end - start + 1e-4) | (turned >= 2.0 * math.pi - 1e-4))

    @pytest.mark.parametrize('k', range(len(UPPER_ROOMS)))
    def test_an_upper_room_has_its_floor_its_ceiling_and_its_share_of_the_stack(self, shells, k):
        triangles = corners(shells[UPPER_ROOMS[k]])
        heights = triangles[..., 1].mean(axis=1)
        radius = np.hypot(triangles[..., 0].mean(axis=1), triangles[..., 2].mean(axis=1))
        assert np.any((np.abs(heights - PLAN.upper_floor) < 0.1) & (radius > 3.0))
        assert np.any(heights > PLAN.upper_floor + 3.8)
        assert np.any((radius < 1.65) & (heights > PLAN.upper_floor + 1.0))

    def test_the_annex_is_the_annex_and_the_passage_to_it(self, shells):
        assert corners(shells['annex'])[..., 0].min() > PLAN.r_in - 0.1
        assert corners(shells['annex'])[..., 1].max() < 3.0

    @pytest.mark.parametrize('side', [-1.0, 1.0])
    def test_the_sides_of_the_passage_through_the_wall_are_drawn_with_the_annex(self, shells, side):
        """A private room looks through its door onto them, and is not drawn the whole hall for it."""
        start, end = np.array([10.6, 1.2, 0.0]), np.array([10.6, 1.2, side * 0.9])
        assert len(crossed(corners(shells['annex']), start, end))
        assert not len(crossed(corners(shells['hall']), start, end))

    def test_the_stairs_in_the_wall_are_in_the_wall(self, shells):
        for name in ('mural-stair', 'secret'):
            triangles = corners(shells[name])
            assert np.hypot(triangles[..., 0], triangles[..., 2]).min() > PLAN.r_in - 0.2, name

    def test_the_coarse_level_is_lighter_than_the_fine(self, shells):
        total = [sum(model.triangles(level) for model in shells.values()) for level in (0, 1)]
        assert total[1] < total[0]


class TestNothingIsSeenFromOneAreaIntoAnotherThroughAHole:
    @pytest.mark.parametrize('x, z', [(0.0, -1.15), (0.0, 1.15), (0.5, -1.05), (-0.5, 1.05)])
    def test_the_foot_of_the_chimney_stack_is_closed(self, shells, x, z):
        """Looking up past the edge of the hearth's breast meets stone, and not the hollow of the stack and the rooms behind it."""
        met = crossed(corners(shells['hall']), np.array([x, 3.2, z]), np.array([x, 3.7, z]))
        assert len(met) and 3.2 + met[0] == pytest.approx(3.5, abs=0.1)

    @pytest.mark.parametrize('arc', range(len(_arcs_between(PLAN.survivors))))
    @pytest.mark.parametrize('end', [0, 1])
    def test_a_window_seat_is_closed_at_its_ends_where_the_old_stone_stands(self, shells, arc, end):
        """Looking along the recess meets stone, and not the back of the old wall with the hall seen through it."""
        angle = _arcs_between(PLAN.survivors)[arc][end]
        into = 1.0 if end == 0 else -1.0
        triangles = np.concatenate([corners(shells[room]) for room in UPPER_ROOMS])
        for radius in (9.75, 10.4, 11.0):
            for y in (8.4, 9.5, 10.8):
                start, past = polar(radius, angle + into * 0.04, y), polar(radius, angle - into * 0.04, y)
                assert len(crossed(triangles, start, past)), (math.degrees(angle), radius, y)

    @pytest.mark.parametrize('side', [-1.0, 1.0])
    @pytest.mark.parametrize('y', [0.4, 1.4, 2.6])
    def test_a_corridor_wall_of_the_annex_reaches_the_tower(self, shells, side, y):
        """A private room does not look into the corridor, and from there into the hall, past the end of its wall."""
        triangles = corners(shells['annex'])
        face = math.sqrt(PLAN.outer_radius(y) ** 2 - Annex.corridor ** 2)
        for x in np.arange(face + 0.02, 12.0, 0.04):
            assert len(crossed(triangles, np.array([x, y, side * 0.6]), np.array([x, y, side * 1.0]))), round(float(x), 2)

    @pytest.mark.parametrize('inset', [-0.008, 0.02])
    def test_the_upper_floor_leaves_no_gap_at_the_foot_of_the_wall(self, straight, inset):
        """The floor's edge and the wall's are made of chords of different lengths; looking down between them does not meet the hall."""
        triangles = np.concatenate([corners(straight[room]) for room in UPPER_ROOMS])
        y = PLAN.upper_floor
        gaps = [degrees for degrees in np.arange(-180.0, 180.0, 0.7)
                if not len(crossed(triangles, polar(PLAN.r_in + inset, math.radians(degrees), y + 0.03),
                                   polar(PLAN.r_in + inset, math.radians(degrees), y - 0.03)))]
        assert not gaps

    @pytest.mark.parametrize('inset', [-0.008, 0.02])
    def test_the_ceiling_of_the_common_room_leaves_no_gap_at_the_head_of_the_wall(self, straight, inset):
        triangles = corners(straight['hall'])
        y = PLAN.ceiling
        gaps = [degrees for degrees in np.arange(-180.0, 180.0, 0.7)
                if not len(crossed(triangles, polar(PLAN.r_in + inset, math.radians(degrees), y - 0.03),
                                   polar(PLAN.r_in + inset, math.radians(degrees), y + 0.03)))]
        assert not gaps
