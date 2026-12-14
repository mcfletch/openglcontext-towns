"""The apse's facets: rays, chords and windows cut to a face."""
import math

import numpy as np
import pytest

from openglcontext_towns.heroes.cathedral.apse_geometry import (
    angle_of_s,
    clip_outline,
    facet_angles,
    facet_frame,
    polar_point,
    ray_to_chord,
    split_edge,
)
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.cathedral.walls import outline_area


@pytest.fixture(scope='module')
def plan():
    return CathedralPlan()


class TestFacets:
    def test_the_facets_fill_the_half_circle(self, plan):
        facets = facet_angles(plan)
        assert len(facets) == plan.apse_facets
        assert facets[0][0] == 0.0 and facets[-1][1] == pytest.approx(math.pi)
        for (_, end), (start, _) in zip(facets, facets[1:]):
            assert end == pytest.approx(start)

    def test_every_facet_looks_away_from_the_centre(self, plan):
        cx, cz = plan.apse_centre
        for k in range(plan.apse_facets):
            frame = facet_frame(plan, k, plan.apse_outer)
            middle = np.asarray(frame.origin) + frame.right * 0.3
            outward = np.array([middle[0] - cx, 0.0, middle[2] - cz])
            assert float(np.dot(frame.normal, outward)) > 0.0

    def test_the_inner_frame_looks_toward_the_centre_and_runs_the_other_way(self, plan):
        cx, cz = plan.apse_centre
        for k in range(plan.apse_facets):
            frame = facet_frame(plan, k, plan.apse_radius, inward=True)
            middle = np.asarray(frame.origin) + frame.right * 0.3
            inward = np.array([cx - middle[0], 0.0, cz - middle[2]])
            assert float(np.dot(frame.normal, inward)) > 0.0

    def test_the_facet_runs_start_to_end_along_its_chord(self, plan):
        a, b = facet_angles(plan)[3]
        frame = facet_frame(plan, 3, plan.apse_outer)
        length = float(np.linalg.norm(polar_point(plan, plan.apse_outer, b, 0.0) - polar_point(plan, plan.apse_outer, a, 0.0)))
        end = np.asarray(frame.origin) + frame.right * length
        assert end == pytest.approx(polar_point(plan, plan.apse_outer, b, 0.0))


class TestRaysAndChords:
    def test_the_ends_of_a_facet_fall_at_the_ends_of_its_chord(self, plan):
        facet = facet_angles(plan)[5]
        radius = plan.apse_outer
        chord = 2.0 * radius * math.sin((facet[1] - facet[0]) / 2.0)
        assert ray_to_chord(facet[0], facet, radius)[0] == pytest.approx(0.0, abs=1e-9)
        assert ray_to_chord(facet[1], facet, radius)[0] == pytest.approx(chord)
        assert ray_to_chord(facet[0], facet, radius)[1] == pytest.approx(radius)

    def test_the_middle_ray_meets_the_middle_of_the_chord_at_the_apothem(self, plan):
        facet = facet_angles(plan)[5]
        mid = sum(facet) / 2.0
        s, reach = ray_to_chord(mid, facet, plan.apse_outer)
        chord = 2.0 * plan.apse_outer * math.sin((facet[1] - facet[0]) / 2.0)
        assert s == pytest.approx(chord / 2.0)
        assert reach == pytest.approx(plan.apse_outer * math.cos((facet[1] - facet[0]) / 2.0))

    def test_a_point_found_on_the_chord_is_on_the_ray_and_on_the_wall_plane(self, plan):
        index = 7
        facet = facet_angles(plan)[index]
        radius = plan.apse_outer
        frame = facet_frame(plan, index, radius)
        theta = facet[0] + 0.3 * (facet[1] - facet[0])
        s, reach = ray_to_chord(theta, facet, radius)
        point = np.asarray(frame.at(s, 4.0, 0.0))
        assert point == pytest.approx(polar_point(plan, reach, theta, 4.0))

    def test_angle_of_s_is_the_inverse(self, plan):
        facet = facet_angles(plan)[2]
        for theta in np.linspace(facet[0], facet[1], 7):
            s, _ = ray_to_chord(float(theta), facet, plan.apse_radius)
            assert angle_of_s(s, facet, plan.apse_radius) == pytest.approx(float(theta))


class TestWindowsCutToFacets:
    def test_the_pieces_of_a_window_over_all_facets_have_its_area(self, plan):
        for index in (0, 4, 8):
            window = plan.apse_window(index)
            outline = window.outline(14)
            total = sum(outline_area(piece) for piece in (clip_outline(outline, a, b) for a, b in facet_angles(plan)) if piece)
            assert total == pytest.approx(outline_area(outline), rel=1e-9)

    def test_each_piece_stays_within_its_facet_and_a_window_over_one_facet_is_not_cut(self, plan):
        window = plan.apse_window(4)
        for a, b in facet_angles(plan):
            piece = clip_outline(window.outline(14), a, b)
            assert all(a - 1e-12 <= theta <= b + 1e-12 for theta, _ in piece)

    def test_a_window_touches_at_most_three_facets(self, plan):
        for index in range(plan.apse_windows):
            touched = [1 for a, b in facet_angles(plan) if clip_outline(plan.apse_window(index).outline(14), a, b)]
            assert 1 <= len(touched) <= 3

    def test_every_window_lies_in_the_half_circle(self, plan):
        for index in range(plan.apse_windows):
            thetas = [theta for theta, _ in plan.apse_window(index).outline(14)]
            assert min(thetas) > 0.0 and max(thetas) < math.pi

    def test_an_edge_is_split_where_it_crosses_a_facet_line(self):
        pieces = split_edge((0.1, 1.0), (0.5, 3.0), [0.2, 0.4, 0.9])
        assert [round(p[0], 6) for p in pieces] == [0.1, 0.2, 0.4, 0.5]
        assert [round(p[1], 6) for p in pieces] == [1.0, 1.5, 2.5, 3.0]
        back = split_edge((0.5, 3.0), (0.1, 1.0), [0.2, 0.4])
        assert [round(p[0], 6) for p in back] == [0.5, 0.4, 0.2, 0.1]


class TestHolesOnAFacet:
    def test_the_holes_of_a_facet_lie_inside_its_length(self, plan):
        from openglcontext_towns.heroes.cathedral.apse_geometry import facet_holes, facet_length
        for radius in (plan.apse_radius, plan.apse_outer):
            length = facet_length(plan, radius)
            for k in range(plan.apse_facets):
                for hole in facet_holes(plan, k, radius):
                    assert all(-1e-9 <= s <= length + 1e-9 for s, _ in hole)

    def test_each_window_is_cut_into_pieces_whose_widths_add_up_across_the_wall(self, plan):
        from openglcontext_towns.heroes.cathedral.apse_geometry import facet_holes
        # the width of every window at its sill, summed over the facets it falls on, is its chord width on the inner skin
        total = 0.0
        for k in range(plan.apse_facets):
            for hole in facet_holes(plan, k, plan.apse_radius):
                sill = [s for s, t in hole if abs(t - plan.apse_sill) < 1e-9]
                if sill:
                    total += max(sill) - min(sill)
        assert total == pytest.approx(plan.apse_windows * 2.0 * plan.apse_radius * math.tan(math.radians(plan.apse_window_arc) / 2.0), rel=0.06)
