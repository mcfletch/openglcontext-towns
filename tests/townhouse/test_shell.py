"""The shell: what the exterior of a house says about its inside, in the building's own coordinates."""
import pytest

from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.shell import WALL, interior_house, shell_of


@pytest.fixture(scope='module')
def shell(spec, town, library):
    return shell_of(spec, town.seed, library)


class TestRect:
    def test_measures(self):
        r = Rect(1.0, -3.0, 4.0, -1.0)
        assert (r.width, r.depth, r.area, r.centre) == (3.0, 2.0, 6.0, (2.5, -2.0))

    def test_touching_rects_do_not_overlap(self):
        assert not Rect(0, 0, 1, 1).overlaps(Rect(1, 0, 2, 1))
        assert Rect(0, 0, 1, 1).overlaps(Rect(0.9, 0, 2, 1))
        assert Rect(0, 0, 1, 1).overlaps(Rect(1.05, 0, 2, 1), margin=0.1)

    def test_subtracting_a_hole_leaves_the_rest_in_rectangles(self):
        whole, hole = Rect(0, 0, 10, 8), Rect(0, 0, 3, 4)
        left = whole.without(hole)
        assert sum(r.area for r in left) == pytest.approx(80 - 12)
        assert not any(r.overlaps(hole) for r in left)

    def test_subtracting_what_does_not_meet_it_leaves_it_whole(self):
        assert Rect(0, 0, 1, 1).without(Rect(5, 5, 6, 6)) == [Rect(0, 0, 1, 1)]


class TestShell:
    def test_there_is_a_storey_for_each_of_the_house(self, shell, spec):
        assert [s.index for s in shell.storeys] == list(range(len(spec.house.storeys)))

    def test_the_rooms_stand_inside_the_walls(self, shell, spec):
        ground = shell.storeys[0]
        assert ground.inner.x0 == pytest.approx(WALL)
        assert ground.inner.x1 == pytest.approx(spec.house.width - WALL)
        assert ground.inner.z0 == pytest.approx(-spec.house.depth + WALL)
        assert ground.inner.z1 == pytest.approx(-WALL)

    def test_a_jettied_storey_is_deeper(self, shell, spec):
        assert shell.storeys[1].inner.depth == pytest.approx(shell.storeys[0].inner.depth + spec.house.jetty[1])

    def test_each_floor_is_above_the_one_below_and_has_room_to_stand(self, shell):
        for lower, upper in zip(shell.storeys, shell.storeys[1:]):
            assert upper.floor > lower.ceiling
        for storey in shell.storeys:
            assert storey.headroom >= 1.95

    def test_the_front_door_is_on_the_ground_floor_front(self, shell):
        door = shell.front_door
        assert door is not None and door.side == 'F' and 0.0 < door.lo < door.hi < shell.width

    def test_openings_are_along_their_walls_in_building_coordinates(self, shell):
        for storey in shell.storeys:
            for a in storey.apertures:
                low, high = (0.0, shell.width) if a.side in 'FB' else (-shell.depth, storey.front)
                assert low - 1e-6 <= a.lo < a.hi <= high + 1e-6, a
                assert 0.0 <= a.sill < a.head <= storey.height

    def test_a_side_chimney_is_known_by_its_side(self, shell, spec):
        assert spec.house.chimney == 'side'
        assert shell.chimney_side in ('L', 'R')


@pytest.fixture(scope='module')
def winged(town):
    return next(b for b in town.buildings if b.kind == 'house' and b.house.cross_wing > 0 and b.house.cross_wing_proj >= 0.8)


class TestCrossWing:
    def test_a_house_without_a_wing_has_none(self, shell):
        assert shell.wing is None and shell.wing_proj == 0.0

    def test_the_shell_is_the_main_blocks_with_its_front_wall_at_zero(self, winged, town, library):
        shell = shell_of(winged, town.seed, library)
        assert shell.depth == pytest.approx(interior_house(winged.house).depth - winged.house.cross_wing_proj)
        assert shell.storeys[0].inner.z1 == pytest.approx(-WALL)

    def test_the_wing_stands_within_the_front_and_out_by_its_projection(self, winged, town, library):
        shell = shell_of(winged, town.seed, library)
        assert shell.wing_proj == winged.house.cross_wing_proj
        assert shell.wing is not None and 0.0 <= shell.wing[0] < shell.wing[1] <= shell.width + 0.1

    def test_the_main_block_has_no_windows_on_the_side_the_wing_covers(self, winged, town, library):
        shell = shell_of(winged, town.seed, library)
        side = 'L' if winged.house.cross_wing_side < 0 else 'R'
        assert not [a for s in shell.storeys for a in s.on(side)]


class TestInteriorHouse:
    def test_every_storey_is_at_least_2_5_m(self, town):
        low = [b for b in town.buildings if any(h < 2.5 for h in b.house.storeys)]
        assert low
        for b in low[:40]:
            assert all(h >= 2.5 for h in interior_house(b.house).storeys), b.id

    def test_a_storey_of_2_5_m_or_more_is_as_it_was(self, town):
        tall = next(b for b in town.buildings if all(h >= 2.5 for h in b.house.storeys))
        assert interior_house(tall.house).storeys == tall.house.storeys

    def test_the_back_door_is_left_out_on_request(self, town):
        both = next(b for b in town.buildings if b.house.back_door and len(b.house.storeys) > 1)
        assert interior_house(both.house).back_door
        assert not interior_house(both.house, back_door=False).back_door

    def test_a_shell_built_without_the_back_door_has_no_door_on_the_back_wall(self, town, library):
        spec = town.building('p3e09aa4d76ef')
        with_door = shell_of(spec, town.seed, library)
        without = shell_of(spec, town.seed, library, back_door=False)
        assert [a for a in with_door.storeys[0].on('B') if a.kind == 'door']
        assert without.no_back_door and not with_door.no_back_door
        assert not [a for a in without.storeys[0].on('B') if a.kind == 'door']
