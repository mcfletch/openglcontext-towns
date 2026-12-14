"""The floor as a grid: where a body fits, what it can reach and the way there."""
from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.walkgrid import BODY, WalkGrid

ROOM = Rect(0.0, 0.0, 4.0, 3.0)


def test_a_body_stands_clear_of_the_walls():
    grid = WalkGrid(ROOM)
    assert grid.free(2.0, 1.5)
    assert not grid.free(BODY / 2, 1.5)


def test_a_wall_across_the_room_cuts_it_in_two():
    grid = WalkGrid(ROOM)
    grid.block(Rect(1.9, 0.0, 2.1, 3.0))
    reach = grid.reach((0.8, 1.5))
    assert reach.has(0.8, 1.5) and not reach.has(3.2, 1.5)


def test_a_gap_a_body_fits_through_lets_it_pass_and_a_narrower_one_does_not():
    for gap, passes in ((0.9, True), (0.5, False)):
        grid = WalkGrid(ROOM)
        grid.block(Rect(1.9, 0.0, 2.1, 1.5 - gap / 2))
        grid.block(Rect(1.9, 1.5 + gap / 2, 2.1, 3.0))
        assert grid.reach((0.8, 1.5)).has(3.2, 1.5) is passes, gap


def test_the_way_goes_round_what_is_in_it():
    grid = WalkGrid(ROOM)
    grid.block(Rect(1.8, 0.0, 2.2, 2.0))
    way = grid.reach((0.8, 0.8)).way_to(3.2, 0.8)
    assert way is not None and way[-1] == (3.2, 0.8)
    assert max(z for _, z in way) > 2.0 + BODY - 0.1


def test_no_way_to_a_cut_off_place():
    grid = WalkGrid(ROOM)
    grid.block(Rect(1.9, 0.0, 2.1, 3.0))
    assert grid.reach((0.8, 1.5)).way_to(3.2, 1.5) is None


def test_reached_floor_is_measured_by_rectangle():
    reach = WalkGrid(ROOM).reach((2.0, 1.5))
    assert reach.area(ROOM) > 4.0
    assert reach.area(Rect(10.0, 10.0, 11.0, 11.0)) == 0.0
