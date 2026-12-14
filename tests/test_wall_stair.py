"""Steps up the inner face of the town wall where a road ends at it."""
from __future__ import annotations

import numpy as np
import pytest

from openglcontext_towns.fortifications import wall_stair
from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town

from .test_town import small_plan

#: The wall runs along x at z = 0 with the town on the negative side; a road comes from -z and ends at the wall, whose inner face is 1.1 m in.
TIP = np.array([0.0, 0.0])
HEADING = np.array([0.0, 1.0])
FACE = -1.1


def built(library, *, side: int = 1, top: float = 7.0, flat: float = 0.0) -> np.ndarray:
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)
    wall_stair(frame, TIP, HEADING, base=flat, top=flat + top, side=side)
    return np.concatenate([p.positions for p in mesh.mesh().primitives])


def test_the_flight_climbs_from_the_ground_to_the_wall_walk(library) -> None:
    pts = built(library)
    flight = pts[(pts[:, 2] >= FACE - 1.25) & (pts[:, 2] <= FACE + 0.01)]               # between the wall and the parapet
    assert float(flight[:, 1].max()) == pytest.approx(7.0, abs=0.05)
    assert float(pts[:, 1].min()) > -0.5
    assert float(pts[:, 1].max()) < 8.3                                                  # the parapet stands a hand rail above the walk


def test_the_flight_stands_against_the_inner_face_and_never_in_the_wall(library) -> None:
    pts = built(library)
    assert float(pts[:, 2].max()) <= FACE + 0.1
    assert float(pts[:, 2].min()) > FACE - 5.2


def test_the_flight_runs_along_the_wall_to_one_side_by_the_length_its_rise_needs(library) -> None:
    right, left = built(library, side=1), built(library, side=-1)
    assert float(right[:, 0].min()) > -2.1 and 9.0 < float(right[:, 0].max()) < 16.0
    assert float(left[:, 0].max()) < 2.1 and -16.0 < float(left[:, 0].min()) < -9.0


def test_the_treads_rise_by_no_more_than_a_stride_each(library) -> None:
    pts = built(library)
    treads = np.unique(np.round(pts[(pts[:, 2] < FACE - 0.1) & (pts[:, 0] > 2.0) & (pts[:, 1] > 0.1) & (pts[:, 1] < 7.5), 1], 2))
    assert len(treads) >= 30 and float(np.diff(treads).max()) <= 0.215


def test_a_landing_joins_the_flight_to_the_end_of_the_road(library) -> None:
    pts = built(library)
    low = pts[(pts[:, 1] > 0.0) & (pts[:, 1] < 0.4)]
    assert float(low[:, 2].min()) < FACE - 4.5                                       # the landing reaches back toward the road's end
    assert float(low[:, 0].min()) <= -1.9 and float(low[:, 0].max()) >= 1.9           # and lies across the road's end


def test_the_flight_follows_ground_that_has_risen(library) -> None:
    low, high = built(library, flat=0.0), built(library, flat=3.0)
    assert float(high[:, 1].max()) - float(low[:, 1].max()) == pytest.approx(3.0, abs=0.05)


@pytest.fixture(scope='module')
def geometry(library) -> TownGeometry:
    return TownGeometry(Town(small_plan(), RollingTerrain(3, relief=4.0)), library)


def test_the_wall_gets_a_flight_of_steps_where_each_road_stops_at_it(geometry: TownGeometry, library) -> None:
    ends = geometry.town.streets.wall_ends
    assert len(ends) >= 2
    mesh = MeshBuilder({n: library[n] for n in library._materials}, cell=40.0)
    bounds = (-300.0, -300.0, 300.0, 300.0)
    geometry.wall(mesh, bounds, 0)
    pts = np.concatenate([p.positions for p in mesh.mesh().primitives if p.extras['material'] == 'stone_step'])
    for tip, _heading in ends:
        near = pts[np.hypot(pts[:, 0] - tip[0], pts[:, 2] - tip[1]) < 14.0]
        ground = float(geometry.height(tip[0], tip[1]))
        assert len(near) > 40 and float(near[:, 1].max()) > ground + 6.0
