"""The newel stair as arithmetic: its treads wound round a post, the way up them and the headroom over them."""
import math

import pytest

from openglcontext_towns.townhouse.floorplan import LEAST_HEADROOM
from openglcontext_towns.townhouse.newel import APPROACH, Newel, newel_risers
from openglcontext_towns.townhouse.rect import Rect

RISES = (2.70, 2.40)


def newel(side='F', sense=1, size=1.6):
    return Newel(Rect(1.0, -4.0, 1.0 + size, -4.0 + size), side, sense)


def area(points):
    return abs(sum(x0 * z1 - x1 * z0 for (x0, z0), (x1, z1) in zip(points, points[1:] + points[:1]))) / 2.0


@pytest.mark.parametrize('rise', [2.1, 2.5, 2.7, 3.2])
def test_no_step_is_higher_than_a_walker_takes(rise):
    count, step = newel(size=1.6).steps(rise)
    assert step <= 0.2 + 1e-9 and math.isclose(count * step, rise)
    assert count == newel_risers(rise)


@pytest.mark.parametrize('side', 'FBLR')
@pytest.mark.parametrize('sense', [1, -1])
def test_the_treads_wind_once_round_the_post_and_end_level_with_the_floor_above(side, sense):
    s = newel(side, sense)
    treads = s.treads(2.7)
    assert treads[0].t0 == 0.0 and math.isclose(treads[-1].t1, 2 * math.pi)
    assert all(math.isclose(a.t1, b.t0) for a, b in zip(treads, treads[1:]))
    assert [round(t.top, 6) for t in treads] == [round((k + 1) * 2.7 / len(treads), 6) for k in range(len(treads))]
    assert math.isclose(treads[-1].top, 2.7)


@pytest.mark.parametrize('side', 'FBLR')
@pytest.mark.parametrize('sense', [1, -1])
def test_the_treads_fill_the_square_but_for_the_hub(side, sense):
    s = newel(side, sense)
    treads = s.treads(2.7)
    outlines = [s.outline(t.t0, t.t1) for t in treads]
    assert all(s.rect.grown(1e-6).contains(x, z) for outline in outlines for x, z in outline)
    hub = 0.5 * 0.09 ** 2 * 2 * math.pi
    assert math.isclose(sum(area(o) for o in outlines), s.rect.area, rel_tol=0.01), hub


@pytest.mark.parametrize('side', 'FBLR')
def test_the_approach_lies_against_the_side_the_walker_comes_from(side):
    s = newel(side)
    assert s.approach.depth * s.approach.width == pytest.approx(s.size * APPROACH)
    assert s.approach.clipped(s.rect) is None and s.approach.overlaps(s.rect, margin=1e-6)
    assert s.approach.contains(*s.entry('up')) and s.entry('up') == s.entry('down')


@pytest.mark.parametrize('side', 'FBLR')
@pytest.mark.parametrize('sense', [1, -1])
def test_the_way_up_starts_in_the_approach_climbs_a_step_at_a_time_and_ends_in_it_a_storey_higher(side, sense):
    s = newel(side, sense)
    path = s.way_up(2.7)
    assert path[0][:2] == s.entry('up') and path[0][2] == 0.0
    assert path[-1][:2] == s.entry('down') and path[-1][2] == 2.7
    heights = [h for _, _, h in path[1:-1]]
    assert all(b > a for a, b in zip(heights, heights[1:])) and math.isclose(heights[-1], 2.7)
    ring = [math.dist((x, z), s.centre) for x, z, _ in path[1:-1]]
    assert all(math.isclose(r, s.radius) for r in ring)
    chords = [math.dist(a[:2], b[:2]) for a, b in zip(path[1:-1], path[2:-1])]
    assert min(chords) > 0.15 and max(chords) < 0.3


def test_the_two_senses_wind_opposite_ways_from_the_same_side():
    left, right = newel('F', 1), newel('F', -1)
    (lx, lz, _), (rx, rz, _) = left.way_up(2.7)[1], right.way_up(2.7)[1]
    assert lz == pytest.approx(rz) and lx - left.centre[0] == pytest.approx(-(rx - right.centre[0]))


def test_the_corners_of_the_square_fall_a_quarter_turn_apart():
    corners = newel().corners(0.0, 2 * math.pi)
    assert len(corners) == 4 and [round(b - a, 6) for a, b in zip(corners, corners[1:])] == [round(math.pi / 2, 6)] * 3


@pytest.mark.parametrize('rises, size, least', [((3.0, 2.5), 1.6, LEAST_HEADROOM), ((3.0, 2.6, 2.6), 1.6, LEAST_HEADROOM)])
def test_a_flight_in_an_ordinary_house_leaves_headroom(rises, size, least):
    assert newel(size=size).headroom(rises, 2.2) >= least


def test_a_very_low_storey_is_found_short_of_headroom():
    assert newel().headroom((2.0, 2.0), 1.9) < LEAST_HEADROOM


def test_storeys_of_2_5_m_one_above_another_leave_a_walker_short_of_headroom():
    assert newel().headroom((2.5, 2.5), 2.2) < LEAST_HEADROOM
