"""The trim of the rooms: where a run of moulding may go, what a face of the wall looks at, and what the finished room is made of."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import TAU, Gap
from openglcontext_towns.heroes.tavern.framing import _runs, timbered_face
from openglcontext_towns.heroes.tavern.inside import _ceiling, _gallery, wall_gaps
from openglcontext_towns.heroes.tavern.inside_trim import column_braces, inner_wall, trim_shell, wall_arcs
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import Opening, WallFrame
from openglcontext_towns.rng import Stream


@pytest.fixture
def frame(hero_lib):
    return Frame(MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=50.0), (0.0, 0.0, 0.0), 0.0, None)


def count(frame, material):
    batch = frame.mesh.chunks.get(material)
    return 0 if batch is None else sum(len(i) for i in batch.indices) // 3


def surfaces_over(frame, x, z):
    """The heights at which the drawn triangles cross the vertical line through ``(x, z)``."""
    heights = []
    for batch in frame.mesh.chunks.values():
        corners = np.concatenate(batch.positions)[np.concatenate(batch.indices).reshape(-1, 3)]
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        ab, ac = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]]
        det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        flat = np.abs(det) > 1e-9
        d = np.array([x, z]) - a[flat][:, [0, 2]]
        u = (d[:, 0] * ac[flat, 1] - d[:, 1] * ac[flat, 0]) / det[flat]
        v = (ab[flat, 0] * d[:, 1] - ab[flat, 1] * d[:, 0]) / det[flat]
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        heights.extend(a[flat, 1][inside] + u[inside] * (b - a)[flat, 1][inside] + v[inside] * (c - a)[flat, 1][inside])
    return np.array(heights)


class TestBraces:
    def test_every_brace_reaches_the_timber_it_carries(self, frame):
        plan = TavernPlan()
        _ceiling(frame, plan, Stream(7, 'ceiling'))
        _gallery(frame, plan, Stream(7, 'gallery'))
        short = []
        for brace in column_braces(plan):
            x, y, z = brace.head
            gap = float(np.min(np.abs(surfaces_over(frame, x, z) - y)))
            if gap > 0.02:
                short.append((round(float(math.hypot(x, z)), 2), round(float(y), 2), round(gap, 2)))
        assert not short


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
