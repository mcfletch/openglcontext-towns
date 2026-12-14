"""The half-turn stair as arithmetic: its steps, the way up it, and the headroom over every step."""
import math
from dataclasses import replace

import pytest

from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.stairs import COMPACT, MAX_GOING, STANDARD, Stair, headroom, run_for

RISES = (2.70, 2.30)


def stair(heading='+x', mirrored=False, shape=STANDARD):
    run = run_for(RISES, shape)
    length, width = run + shape.landing, 2 * shape.flight + shape.gap
    sizes = (length, width) if heading in ('+x', '-x') else (width, length)
    return Stair(Rect(1.0, -4.0, 1.0 + sizes[0], -4.0 + sizes[1]), heading, mirrored, shape, run)


@pytest.mark.parametrize('rise', [2.0, 2.3, 2.7, 3.05, 3.4])
@pytest.mark.parametrize('shape', [STANDARD, COMPACT])
def test_no_step_is_higher_than_a_walker_takes(rise, shape):
    s = Stair(Rect(0, 0, 4, 2), '+x', False, shape, run_for((rise,), shape))
    flights = s.flights(rise)
    heights = [0.0, *(t.top for t in flights.up), flights.landing.top, *(t.top for t in flights.down), rise]
    steps = [b - a for a, b in zip(heights, heights[1:])]
    assert all(0.1 < step <= shape.max_rise + 1e-9 for step in steps), steps


@pytest.mark.parametrize('heading', ['+x', '-x', '+z', '-z'])
@pytest.mark.parametrize('mirrored', [False, True])
def test_every_part_is_inside_the_footprint(heading, mirrored):
    s = stair(heading, mirrored)
    flights = s.flights(2.7)
    for tread in (*flights.up, flights.landing, *flights.down):
        assert s.rect.holds(tread.rect(s), slack=1e-6), tread


@pytest.mark.parametrize('heading', ['+x', '-x', '+z', '-z'])
@pytest.mark.parametrize('mirrored', [False, True])
def test_the_approach_lies_before_the_entry_and_off_the_stair(heading, mirrored):
    s = stair(heading, mirrored)
    assert not s.approach.overlaps(s.rect)
    assert s.approach.overlaps(s.rect, margin=0.01)
    for lane in ('up', 'down'):
        x, z = s.entry(lane)
        assert s.approach.contains(x, z)


def test_the_two_flights_are_side_by_side(  ):
    s = stair()
    up, down = s.lane('up'), s.lane('down')
    assert up[1] <= down[0] or down[1] <= up[0]
    assert s.lane('up') == stair(mirrored=True).lane('down')


def test_the_way_up_starts_before_the_stair_and_ends_a_storey_higher():
    s = stair()
    way = s.way_up(2.7)
    assert way[0][2] == 0.0 and way[-1][2] == pytest.approx(2.7)
    assert s.approach.contains(*way[0][:2]) and s.approach.contains(*way[-1][:2])
    assert [p[2] for p in way] == sorted(p[2] for p in way)


def test_a_flight_above_leaves_headroom():
    s = stair()
    assert headroom(s, rises=(2.70, 2.30), ceiling_above_top=2.14) >= 1.75


def test_a_very_low_top_storey_is_found_short_of_headroom():
    s = stair()
    assert headroom(s, rises=(2.70,), ceiling_above_top=1.5) < 1.75


def test_deeper_treads_keep_the_floor_above_off_the_steps_below():
    """Over a tall storey a low one takes fewer steps; deepened to fill the run, its floor does not reach out over the flight below."""
    rises = (3.0, 2.4, 2.4)
    run = run_for(rises, STANDARD)
    classic = Stair(Rect(0.0, 0.0, run + STANDARD.landing, STANDARD.width), '+x', False, STANDARD, run)
    deeper = replace(classic, spread=1.0)
    assert classic.flights(2.4).start > 0.2
    assert deeper.flights(2.4).start < 0.01
    assert all(t.u1 - t.u0 <= MAX_GOING + 1e-9 for t in (*deeper.flights(2.4).up, *deeper.flights(2.4).down))
    assert headroom(classic, rises, 2.3) < 1.75 <= headroom(deeper, rises, 2.3)


def test_treads_are_no_shallower_than_the_shape_asks():
    s = Stair(Rect(0.0, 0.0, 4.0, 2.0), '+x', False, STANDARD, run_for((2.9, 2.3), STANDARD), spread=1.0)
    for rise in (2.9, 2.3):
        f = s.flights(rise)
        assert all(t.u1 - t.u0 >= STANDARD.going - 1e-9 for t in (*f.up, *f.down))


def test_a_walker_is_stopped_by_steps_overhead_beside_its_feet_not_only_above_them():
    """The head leads the feet and the body is 0.6 m across: a flight overhead just behind the walker counts."""
    rises = (2.7, 2.3)
    run = run_for(rises, STANDARD)
    s = Stair(Rect(0.0, 0.0, run + STANDARD.landing, STANDARD.width), '+x', False, STANDARD, run, spread=1.0)
    overlap_only = min(rises[0] + a.top - 0.2 - t.top for t in s.flights(rises[0]).down for a in s.flights(rises[1]).down
                       if a.u0 < t.u1 and t.u0 < a.u1)
    assert headroom(s, rises, 2.34) < overlap_only - 0.1


def test_the_hole_in_the_floor_above_is_the_stair_less_the_lips_a_walker_stands_on():
    s = stair()
    lips = s.lips(below=2.30, above=2.70)
    assert all(s.rect.holds(lip) for lip in lips)
    # a flight of very few steps stops short of the entry end, whatever the depth of its treads
    shorter = s.lips(below=1.4, above=None)
    assert shorter and all(lip.area > 0 for lip in shorter)
    assert math.isclose(sum(lip.area for lip in s.lips(below=2.70, above=2.70)), 0.0, abs_tol=1e-9)


@pytest.mark.parametrize('heading', ['+x', '-x', '+z', '-z'])
@pytest.mark.parametrize('mirrored', [False, True])
def test_the_rails_take_the_floor_round_the_sides_and_the_far_end(heading, mirrored):
    s = stair(heading, mirrored)
    assert s.railed.holds(s.rect_of(0.0, s.length, 0.0, s.shape.width))
    assert math.isclose(s.railed.area, (s.length + 0.1) * (s.shape.width + 0.2))


@pytest.mark.parametrize('heading', ['+x', '-x', '+z', '-z'])
@pytest.mark.parametrize('mirrored', [False, True])
def test_the_near_end_posts_stand_beside_the_arriving_flight_and_across_the_climbing_half_of_the_top_floor(heading, mirrored):
    s = stair(heading, mirrored)
    end = s.rect_of(-0.1, 0.0, -0.1, s.shape.width + 0.1)

    def side_of(rect):
        """The flight whose middle the rect's own middle is nearer to."""
        mid = rect.centre
        return min(('up', 'down'), key=lambda which: math.dist(mid, s.point(-0.05, s.middle(which))))

    corner, = s.near_rails(top=False)
    assert end.holds(corner) and not corner.overlaps(s.rect)
    assert side_of(corner) == 'down'
    top = s.near_rails(top=True)
    assert len(top) == 2 and top[0] == corner
    assert end.holds(top[1]) and side_of(top[1]) == 'up'
    assert not top[0].overlaps(top[1])
