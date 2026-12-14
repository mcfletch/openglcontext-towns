"""The outside of the Wyvern's Nest: its trim at the three levels of detail, the string course, the eaves, the casings and the triangle budgets."""
import math

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.tavern import annex, upstairs
from openglcontext_towns.heroes.tavern.annex_inside import inner_windows
from openglcontext_towns.heroes.tavern.exterior_trim import (
    CASING,
    arc_run,
    bracket,
    moulding,
    path_run,
    quoin_corner,
    spans_outside,
)
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.heroes.tavern.tower import _dormer, build_exterior, roof_profile
from openglcontext_towns.heroes.trim import STRING_COURSE
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

PLAN = TavernPlan()
#: Triangles at each level; at level 0 some 45,000 of them are the stones of the ground storey in relief.
BUDGET = (120_000, 30_000, 4_500)


def make_frame(lib, detail):
    return Frame(MeshBuilder({n: lib[n] for n in lib._materials}, cell=1.0), (0.0, 0.0, 0.0), 0.0, None, detail=detail)


def build(lib, detail):
    frame = make_frame(lib, detail)
    build_exterior(frame, PLAN, Stream(7, 'ext'))
    annex.build_annex_exterior(frame, Stream(7, 'annex'))
    return frame


def triangles(frame, material):
    """The corners of each triangle drawn in ``material``, shaped (n, 3, 3)."""
    if material not in frame.mesh.chunks:
        return np.zeros((0, 3, 3))
    batch = frame.mesh.chunks[material]
    positions = np.concatenate(batch.positions)
    return positions[np.concatenate(batch.indices).reshape(-1, 3)]


def count(frame):
    return sum(len(np.concatenate(b.indices)) // 3 for b in frame.mesh.chunks.values())


@pytest.fixture(scope='module')
def frames(hero_lib):
    return [build(hero_lib, level) for level in range(3)]


class TestBudget:
    def test_each_level_is_within_its_budget(self, frames):
        for frame, limit in zip(frames, BUDGET):
            assert count(frame) < limit

    def test_each_level_has_fewer_triangles_than_the_one_before(self, frames):
        counts = [count(f) for f in frames]
        assert counts[0] > counts[1] > counts[2]

    def test_no_triangle_has_zero_area(self, frames):
        for level, frame in enumerate(frames):
            for material in frame.mesh.chunks:
                corners = triangles(frame, material)
                area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
                assert not np.any(area < 1e-9), (level, material, int(np.sum(area < 1e-9)))


class TestStringCourse:
    def test_a_ring_of_stone_stands_off_the_wall_at_the_top_of_the_stone(self, frames):
        r = PLAN.outer_radius(PLAN.stone_top)
        for level in range(3):
            corners = triangles(frames[level], 'stone_warm').reshape(-1, 3)
            radius = np.hypot(corners[:, 0], corners[:, 2])
            on = (radius > r + 0.05) & (radius < r + 0.3) & (corners[:, 1] > PLAN.stone_top - 1e-6) & (corners[:, 1] < PLAN.stone_top + 0.3 + 1e-6)
            angles = np.degrees(np.arctan2(corners[on, 0], corners[on, 2]))
            sectors = {int((a % 360.0) // 15.0) for a in angles}
            assert len(sectors) == 24, (level, sorted(sectors))

    def test_the_course_projects_the_depth_of_its_profile(self, frames):
        r = PLAN.outer_radius(PLAN.stone_top)
        corners = triangles(frames[0], 'stone_warm').reshape(-1, 3)
        radius = np.hypot(corners[:, 0], corners[:, 2])
        band = (corners[:, 1] > PLAN.stone_top - 1e-6) & (corners[:, 1] < PLAN.stone_top + 0.3 + 1e-6)
        assert radius[band].max() >= r + STRING_COURSE[3][0] - 0.01

    def test_a_drip_course_runs_under_each_broken_top(self, frames):
        r = PLAN.outer_radius(PLAN.stone_top)
        corners = triangles(frames[0], 'stone_warm').reshape(-1, 3)
        radius = np.hypot(corners[:, 0], corners[:, 2])
        drip = (corners[:, 1] > PLAN.stone_top + 2.09) & (corners[:, 1] < PLAN.stone_top + 2.2) & (radius > r + 0.05)
        angles = np.degrees(np.arctan2(corners[drip, 0], corners[drip, 2]))
        for a0, a1 in PLAN.survivors:
            middle = math.degrees((a0 + a1) / 2)
            assert np.any(np.abs(angles - middle) < 4.0)


class TestEaves:
    def test_the_roof_edge_has_a_fascia(self, frames):
        r_edge = roof_profile(PLAN)[0][0]
        for level in range(3):
            corners = triangles(frames[level], 'oak_dark').reshape(-1, 3)
            radius = np.hypot(corners[:, 0], corners[:, 2])
            on = (radius > r_edge + 0.01) & (corners[:, 1] > PLAN.eaves - 0.5) & (corners[:, 1] < PLAN.eaves + 0.1)
            angles = {int((a % 360.0) // 30.0) for a in np.degrees(np.arctan2(corners[on, 0], corners[on, 2]))}
            assert len(angles) == 12, level

    def test_the_fascia_stands_at_the_edge_of_the_slates(self, frames):
        corners = triangles(frames[0], 'oak_dark').reshape(-1, 3)
        radius = np.hypot(corners[:, 0], corners[:, 2])
        fascia = (corners[:, 1] > PLAN.eaves - 0.4) & (corners[:, 1] < PLAN.eaves + 0.1) & (radius > roof_profile(PLAN)[0][0] - 0.1)
        assert radius[fascia].max() == pytest.approx(roof_profile(PLAN)[0][0] + 0.03, abs=0.03)

    def test_rafter_ends_ring_the_soffit(self, frames):
        corners = triangles(frames[0], 'oak_dark').reshape(-1, 3)
        radius = np.hypot(corners[:, 0], corners[:, 2])
        tails = (radius > 11.7) & (radius < 12.9) & (corners[:, 1] > PLAN.eaves - 0.31) & (corners[:, 1] < PLAN.eaves - 0.17)
        sectors = {int((a % 360.0) // 3.0) for a in np.degrees(np.arctan2(corners[tails, 0], corners[tails, 2]))}
        assert len(sectors) == 120

    def test_the_gutter_is_lead_outside_the_fascia(self, frames):
        corners = triangles(frames[0], 'lead').reshape(-1, 3)
        radius = np.hypot(corners[:, 0], corners[:, 2])
        assert np.sum((radius > roof_profile(PLAN)[0][0] + 0.05) & (corners[:, 1] > PLAN.eaves - 0.4) & (corners[:, 1] < PLAN.eaves)) > 500

    def test_the_finest_level_has_pots_and_the_coarser_ones_do_not(self, frames):
        in_stack = [np.sum(triangles(f, 'clay_pot').reshape(-1, 3)[:, 1] > PLAN.eaves + 9.2) for f in frames]
        assert in_stack[0] > 0 and in_stack[1] == 0 and in_stack[2] == 0


class TestCasings:
    def test_every_glazed_casement_is_cased(self, frames):
        glass = triangles(frames[0], 'glass_clear')
        quads = glass.reshape(-1, 6, 3)
        casing = triangles(frames[0], 'oak_mid').reshape(-1, 3, 3).mean(axis=1)
        assert len(quads) >= 20
        for quad in quads:
            low, high = quad.reshape(-1, 3).min(axis=0) - 0.4, quad.reshape(-1, 3).max(axis=0) + 0.4
            near = np.all((casing >= low) & (casing <= high), axis=1)
            assert np.sum(near) >= 40, (low, high)

    def test_a_casing_is_a_mitred_frame_round_the_opening(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        from openglcontext_towns.parts import WallFrame
        wall = WallFrame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        from openglcontext_towns.heroes.tavern.exterior_trim import case
        case(frame, 'oak_mid', wall, 0.0, 0.0, 1.0, 1.5, CASING)
        corners = triangles(frame, 'oak_mid').reshape(-1, 3)
        assert corners[:, 0].min() == pytest.approx(-0.18) and corners[:, 0].max() == pytest.approx(1.18)
        assert corners[:, 1].min() == pytest.approx(-0.18) and corners[:, 1].max() == pytest.approx(1.68)
        assert corners[:, 2].max() == pytest.approx(CASING[-3][0])


class TestMouldings:
    def test_a_swept_section_faces_away_from_its_inside(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        arc_run(frame, 'oak_dark', 5.0, 2.0, [(0.0, 0.0), (0.1, 0.0), (0.1, 0.2), (0.0, 0.2)], step=math.radians(10.0))
        corners = triangles(frame, 'oak_dark')
        centroid = corners.mean(axis=1)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        # a face of this ring is outward of the ring's own middle line, which is at radius 5.05
        radial = np.hypot(centroid[:, 0], centroid[:, 2])
        out = np.stack([centroid[:, 0], np.zeros(len(centroid)), centroid[:, 2]], axis=1) / radial[:, None]
        front = radial > 5.09
        assert np.all(np.sum(normal[front] * out[front], axis=1) > 0)
        assert np.all(np.sum(normal[radial < 5.01] * out[radial < 5.01], axis=1) < 0)

    def test_a_concave_profile_still_faces_outward(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        notch = [(0.0, 0.0), (0.04, 0.0), (0.04, 0.2), (0.07, 0.23), (0.07, 0.26), (0.0, 0.26)]
        moulding(frame, 'oak_dark', [np.array([0.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])], [np.array([0.0, 0.0, 1.0])] * 2,
                 [np.array([0.0, 1.0, 0.0])] * 2, notch)
        corners = triangles(frame, 'oak_dark')
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        # the face at out = 0.04 between along 0 and 0.2 looks along +z
        front = np.all(np.isclose(corners[..., 2], 0.04), axis=1)
        assert np.any(front) and np.all(normal[front, 2] > 0)

    def test_the_ends_of_an_open_run_are_closed(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        moulding(frame, 'oak_dark', [np.array([0.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])], [np.array([0.0, 0.0, 1.0])] * 2,
                 [np.array([0.0, 1.0, 0.0])] * 2, [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)])
        corners = triangles(frame, 'oak_dark')
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        ends = np.all(np.isclose(corners[..., 0], 2.0), axis=1)
        assert np.any(ends) and np.all(normal[ends, 0] > 0)
        starts = np.all(np.isclose(corners[..., 0], 0.0), axis=1)
        assert np.any(starts) and np.all(normal[starts, 0] < 0)

    def test_a_path_run_mitres_a_corner_to_the_full_profile_depth(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        path_run(frame, 'oak_dark', [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0)], 0.0, [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)])
        corners = triangles(frame, 'oak_dark').reshape(-1, 3)
        assert corners[:, 0].max() == pytest.approx(1.1) and corners[:, 2].max() == pytest.approx(1.1)

    def test_a_bracket_fills_the_corner_between_a_post_and_a_beam(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        bracket(frame, 'oak_dark', (0.0, 3.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5, 0.4, 0.1)
        corners = triangles(frame, 'oak_dark').reshape(-1, 3)
        assert corners[:, 0].min() == pytest.approx(0.0) and corners[:, 0].max() == pytest.approx(0.5)
        assert corners[:, 1].min() == pytest.approx(2.6) and corners[:, 1].max() == pytest.approx(3.0)
        assert corners[:, 2].max() == pytest.approx(0.05) and corners[:, 2].min() == pytest.approx(-0.05)

    def test_quoins_alternate_which_face_they_run_long_on(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        quoin_corner(frame, 'stone_warm', (0.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.0, 1.44, course=0.36)
        corners = triangles(frame, 'stone_warm')
        assert corners[..., 1].max() == pytest.approx(1.44, abs=0.02)
        reach = corners[..., 0].min(), corners[..., 2].min()
        assert reach[0] == pytest.approx(-0.55) and reach[1] == pytest.approx(-0.55)

    def test_spans_outside_cuts_the_skipped_arcs_out(self):
        assert spans_outside((-3.0, 3.0), [(-1.0, 1.0)]) == [(-3.0, -1.0), (1.0, 3.0)]
        assert spans_outside((0.0, 4.0), [(1.0, 2.0), (3.0, 5.0)]) == [(0.0, 1.0), (2.0, 3.0)]


class TestDormers:
    def test_each_cheek_wall_is_drawn_from_outside_and_from_the_roof_space(self, hero_lib):
        frame = make_frame(hero_lib, 0)
        _dormer(frame, PLAN, 0.0)
        corners = triangles(frame, 'plaster_cream')
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        side = np.abs(normals[:, 0]) > 0.99
        for sign in (-1.0, 1.0):
            on_that_side = side & (np.sign(corners[:, :, 0].mean(axis=1)) == sign)
            assert np.any(on_that_side & (normals[:, 0] * sign > 0)), sign
            assert np.any(on_that_side & (normals[:, 0] * sign < 0)), sign


class TestWindowsMatchInside:
    @staticmethod
    def vertices(frame, material):
        batch = frame.mesh.chunks[material]
        return {tuple(np.round(p, 3)) for p in np.concatenate(batch.positions)}

    def test_each_timber_bay_window_is_lined_through_from_the_room_to_its_glass(self, hero_lib):
        outside = make_frame(hero_lib, 0)
        build_exterior(outside, PLAN, Stream(7, 'ext'))
        glass = [p for p in np.concatenate(outside.mesh.chunks['glass_clear'].positions) if 7.4 < p[1] < 9.6]
        room = make_frame(hero_lib, 0)
        upstairs.build_upstairs(room, PLAN, Stream(7, 'up'))
        lining = self.vertices(room, 'plaster_cream')
        assert len(glass) >= 6 * 4
        assert [p for p in glass if tuple(np.round(p, 3)) not in lining] == []

    @pytest.mark.parametrize('face', ['north', 'south'])
    def test_the_annex_room_windows_stand_where_the_outer_ones_do(self, face):
        x0, x1 = 12.0, annex.Annex.x1 - 0.45
        for (lo, hi), window in zip(annex.lower_window_spans(face), sorted(inner_windows(face, x0, x1), key=lambda o: o.s0 if face == 'south' else -o.s1)):
            span = (x0 + window.s0, x0 + window.s1) if face == 'south' else (x1 - window.s1, x1 - window.s0)
            assert span == pytest.approx((lo, hi))
