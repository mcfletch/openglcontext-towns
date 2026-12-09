"""The trim of the rooms: where a run of moulding may go, what a face of the wall looks at, and what the finished room is made of."""
import math

import numpy as np
import pytest

from opengl_towns.frame import Frame
from opengl_towns.heroes.masonry import TAU, Gap
from opengl_towns.heroes.tavern.framing import _runs, timbered_face
from opengl_towns.heroes.tavern.inside import wall_gaps
from opengl_towns.heroes.tavern.inside_trim import inner_wall, trim_shell, wall_arcs
from opengl_towns.heroes.tavern.plan import TavernPlan
from opengl_towns.meshbuilder import MeshBuilder
from opengl_towns.parts import Opening, WallFrame
from opengl_towns.rng import Stream


@pytest.fixture
def frame(hero_lib):
    return Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)


def count(frame, material):
    batch = frame.mesh.chunks.get(material)
    return 0 if batch is None else sum(len(i) for i in batch.indices) // 3


class TestRuns:
    def test_a_skirting_stops_either_side_of_a_door(self):
        runs = _runs(6.0, [Opening(2.0, 0.0, 3.0, 2.0, 'door')], 0.0)
        assert runs == [(0.0, pytest.approx(1.84)), (pytest.approx(3.16), 6.0)]

    def test_a_dado_rail_runs_past_a_door_that_stands_below_it_only_if_it_is_not_there(self):
        assert _runs(6.0, [Opening(2.0, 0.0, 3.0, 0.9, 'door')], 1.0) == [(0.0, 6.0)]

    def test_a_wall_with_no_openings_is_one_run(self):
        assert _runs(5.0, [], 0.0) == [(0.0, 5.0)]


class TestWallArcs:
    def test_the_arcs_are_what_the_gaps_leave(self):
        gaps = [Gap(1.0, 1.5, 0.0, 2.0), Gap(3.0, 3.4, 0.0, 2.0)]
        arcs = wall_arcs(gaps, 1.0)
        assert arcs == [(0.0, 1.0), (1.5, 3.0), (3.4, TAU)]

    def test_a_gap_that_starts_above_the_height_does_not_break_the_run(self):
        assert wall_arcs([Gap(1.0, 1.5, 3.0, 4.0)], 1.0) == [(0.0, TAU)]

    def test_a_gap_across_the_seam_is_cut_in_two(self):
        arcs = wall_arcs([Gap(-0.2, 0.2, 0.0, 2.0)], 1.0)
        assert arcs[0][0] == pytest.approx(0.2) and arcs[-1][1] == pytest.approx(TAU - 0.2)

    def test_every_arc_of_the_tavern_lies_between_its_openings(self):
        plan = TavernPlan()
        gaps = wall_gaps(plan)
        for a0, a1 in wall_arcs(gaps, 1.05):
            middle = (a0 + a1) / 2.0
            assert not any(g.y0 < 1.05 and g.a0 % TAU < middle < g.a1 % TAU for g in gaps if g.a0 % TAU < g.a1 % TAU)


class TestInnerWall:
    def test_the_frame_looks_toward_the_axis(self):
        plan = TavernPlan()
        for angle in (0.0, 1.0, -2.5):
            wall = inner_wall(plan, angle, 0.1, 0.0)
            toward_axis = -np.array([math.sin(angle), 0.0, math.cos(angle)])
            assert float(np.dot(wall.normal, toward_axis)) > 0.99


class TestTimberedFace:
    def test_a_face_has_timbers_and_a_trim_at_foot_and_head(self, frame):
        wall = WallFrame((0.0, 0.0, 0.0), (1, 0, 0))
        timbered_face(frame, wall, 6.0, 2.8, [Opening(2.0, 0.0, 3.0, 2.05, 'door')], Stream(1, 'x'))
        assert count(frame, 'oak_dark') > 200 and count(frame, 'plaster_cream') > 0

    def test_the_massing_level_draws_no_trim(self, hero_lib):
        small = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}), (0.0, 0.0, 0.0), 0.0, None, detail=2)
        wall = WallFrame((0.0, 0.0, 0.0), (1, 0, 0))
        timbered_face(small, wall, 6.0, 2.8, [], Stream(1, 'x'))
        full = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}), (0.0, 0.0, 0.0), 0.0, None)
        timbered_face(full, wall, 6.0, 2.8, [], Stream(1, 'x'))
        assert small.mesh.triangle_count() < full.mesh.triangle_count()


class TestTheFinishedRoom:
    def test_the_common_room_wears_carved_frieze_and_oak(self, frame):
        plan = TavernPlan()
        trim_shell(frame, plan, wall_gaps(plan))
        assert count(frame, 'relief_band') > 100 and count(frame, 'oak_dark') > 2000

    def test_the_trim_is_lighter_at_the_medium_level(self, hero_lib):
        plan = TavernPlan()
        counts = []
        for detail in (0, 1):
            f = Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}), (0.0, 0.0, 0.0), 0.0, None, detail=detail)
            trim_shell(f, plan, wall_gaps(plan))
            counts.append(f.mesh.triangle_count())
        assert counts[1] < counts[0]
