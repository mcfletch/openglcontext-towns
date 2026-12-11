"""The half-turn stair as arithmetic: its steps, the way up it, and the headroom over every step."""
import math

import pytest

from opengl_towns.townhouse.rect import Rect
from opengl_towns.townhouse.stairs import COMPACT, STANDARD, Stair, headroom, run_for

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
    assert headroom(s, rises=(2.70, 2.30), ceiling_above_top=2.14) >= 1.9


def test_a_very_low_top_storey_is_found_short_of_headroom():
    s = stair()
    assert headroom(s, rises=(2.70,), ceiling_above_top=1.5) < 1.9


def test_the_floor_where_the_next_stair_begins_is_over_the_steps_below_it():
    """A tall storey under a low one: the lower flight starts well before the upper, whose floor then roofs its first steps."""
    rises = (2.85, 2.35)
    run = run_for(rises, COMPACT)
    s = Stair(Rect(0.0, 0.0, run + COMPACT.landing, COMPACT.width), '+x', False, COMPACT, run)
    assert s.flights(2.35).start > 0.4
    assert headroom(s, rises=rises, ceiling_above_top=2.2) < 1.9


def test_the_hole_in_the_floor_above_is_the_stair_less_the_lips_a_walker_stands_on():
    s = stair()
    lips = s.lips(below=2.30, above=2.70)
    # the lower flight arrives short of the entry when it is shorter than the footprint was made for
    assert all(s.rect.holds(lip) for lip in lips)
    shorter = s.lips(below=2.30, above=None)
    assert shorter and all(lip.area > 0 for lip in shorter)
    assert math.isclose(sum(lip.area for lip in s.lips(below=2.70, above=2.70)), 0.0, abs_tol=1e-9)
