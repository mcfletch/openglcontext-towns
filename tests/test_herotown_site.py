"""The hero town's land: rolling hills, the tavern's hill with three cliffs and one way up, the palisade ring, the well."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage

from openglcontext_towns.geometry import area, points_in_polygon
from openglcontext_towns.herotown.network import hill_clearance
from openglcontext_towns.herotown.site import (
    GATE,
    PLATFORM_CENTRE,
    PLATFORM_HALF,
    TOP_RISE,
    WELL,
    Site,
    make_site,
)

MAX_SLOPE = math.tan(math.radians(50.0))


@pytest.fixture(scope='module')
def site() -> Site:
    return make_site(7)


def _grid(step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(-130.0, 131.0, step)
    z = np.arange(-110.0, 110.0, step)
    xx, zz = np.meshgrid(x, z)
    return x, z, xx, zz


def test_platform_is_level_at_the_tavern_height(site: Site) -> None:
    _, _, xx, zz = _grid(2.0)
    on = site.hill.on_platform(xx, zz) & (site.hill.platform.signed_distance(xx, zz) < -1.0)
    assert on.sum() > 1000
    heights = site.hill.height(xx, zz)[on]
    assert np.ptp(heights) < 1e-6
    assert heights[0] == pytest.approx(site.top)
    assert site.top - float(site.calmed.height(np.array([0.0]), np.array([0.0]))[0]) == pytest.approx(TOP_RISE)


@pytest.mark.parametrize('step', [1.0, 0.5])
def test_exactly_one_walkable_way_up(site: Site, step: float) -> None:
    x, z, xx, zz = _grid(step)
    height = site.hill.height(xx, zz)
    gz, gx = np.gradient(height, step)
    walkable = np.hypot(gx, gz) <= MAX_SLOPE
    platform = site.hill.on_platform(xx, zz)
    top = platform & ~ndimage.binary_dilation(~platform, iterations=2)
    start = (int(np.searchsorted(z, 105.0)), int(np.searchsorted(x, 20.0)))
    for blocked, expect in ((np.zeros_like(platform), True), (site.hill.on_causeway(xx, zz), False)):
        labels, _ = ndimage.label(walkable & ~blocked)
        reached = (top & (labels == labels[start])).any()
        assert reached == expect


def test_causeway_is_a_steep_road_a_person_walks(site: Site) -> None:
    hill = site.hill
    assert 0.04 < hill.grade < 0.2      # up to one in five: the way up a stronghold
    path = np.asarray(hill.causeway.points)
    along = np.linspace(0.0, 1.0, 400)
    idx = along * (len(path) - 1)
    x = np.interp(idx, np.arange(len(path)), path[:, 0])
    z = np.interp(idx, np.arange(len(path)), path[:, 1])
    level = hill.height(x, z)
    run = np.hypot(np.diff(x), np.diff(z))
    assert (np.abs(np.diff(level)) / run).max() < 0.25


@pytest.mark.parametrize('bearing', [90.0, 180.0, 270.0])
def test_three_faces_are_cliffs(site: Site, bearing: float) -> None:
    """Walking out from the platform on the west, north and east, the ground falls at least 4 m inside 3 m: the cliffs are 3.8 to 5.4 m high."""
    a = math.radians(bearing)
    cx, cz = PLATFORM_CENTRE
    direction = np.array([math.sin(a), math.cos(a)])
    # a point on the platform's edge along that bearing
    edge = None
    for r in np.arange(10.0, 80.0, 0.25):
        p = np.array([cx, cz]) + direction * r
        if site.hill.platform.signed_distance(np.array([p[0]]), np.array([p[1]]))[0] >= 0.0:
            edge = p
            break
    assert edge is not None
    out = np.array([edge + direction * d for d in np.linspace(0.0, 3.0, 13)])
    h = site.hill.height(out[:, 0], out[:, 1])
    assert h[0] - h[-1] > 4.0


def test_the_far_side_of_each_cliff_is_ground(site: Site) -> None:
    kinds = site.hill.kind_at(np.array([0.0, 0.0, 0.0]), np.array([-60.0, 40.0, -20.0]))
    assert len(kinds) == 3


def test_rolling_hills_are_five_to_ten_metres(site: Site) -> None:
    """Over windows of 200 m outside the village, the mean spread from lowest to highest ground is 5 to 10 m."""
    spans = []
    for cx in range(-480, 481, 120):
        for cz in range(-400, 561, 120):
            if math.hypot(cx, cz - 28.0) < 330.0:
                continue
            g = np.arange(-100.0, 101.0, 10.0)
            xx, zz = np.meshgrid(cx + g, cz + g)
            h = site.hill.height(xx, zz)
            spans.append(float(np.ptp(h)))
    assert 5.0 <= float(np.mean(spans)) <= 10.0
    assert min(spans) > 1.5


def test_no_water_anywhere(site: Site) -> None:
    xx, zz = np.meshgrid(np.arange(-500.0, 501.0, 25.0), np.arange(-500.0, 501.0, 25.0))
    assert not np.asarray(site.hill.water(xx, zz)).any()


def test_palisade_ring_encloses_the_village_and_the_gate_is_on_it(site: Site) -> None:
    assert 25000.0 < area(site.ring) < 60000.0
    assert points_in_polygon(np.array([WELL]), site.ring).all()
    assert points_in_polygon(np.array([[0.0, PLATFORM_CENTRE[1]]]), site.ring).all()
    middle = (site.ring[0] + site.ring[1]) / 2.0
    assert np.allclose(middle, GATE, atol=0.05)
    assert np.allclose(site.gate, GATE)


def test_the_ring_keeps_the_hill_and_every_lane_inside(site: Site) -> None:
    edge, normals = site.hill.platform.contour(4.0)
    reach = edge + normals * hill_clearance(site.hill)
    assert points_in_polygon(reach, site.ring).all()
    for lane in site.lanes:
        assert points_in_polygon(lane.points[1:], site.ring).all(), lane.id


def test_the_ring_is_the_same_for_the_same_seed(site: Site) -> None:
    assert np.array_equal(make_site(7).ring, site.ring)


def test_a_fitted_ring_stands_round_the_plots_and_is_smaller_than_the_room_for_them(site: Site) -> None:
    plots = [np.array([[x, z], [x + 8.0, z], [x + 8.0, z + 10.0], [x, z + 10.0]]) for x, z in ((-50.0, 60.0), (44.0, 70.0), (-6.0, 135.0))]
    fitted = site.fitted(plots)
    assert area(fitted.ring) < area(site.ring)
    for plot in plots:
        assert points_in_polygon(plot, fitted.ring).all()
    assert np.allclose((fitted.ring[0] + fitted.ring[1]) / 2.0, GATE, atol=0.05)


def test_one_well_at_the_middle_of_the_village(site: Site) -> None:
    assert tuple(site.well) == WELL
    assert PLATFORM_CENTRE[1] + PLATFORM_HALF[1] < WELL[1] < GATE[1]
