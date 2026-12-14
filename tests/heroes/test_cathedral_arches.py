"""The cathedral's arches and ribbed vault as arithmetic."""
import math

import pytest

from openglcontext_towns.heroes.cathedral.arches import SHARP, Arch, Vault, half_circle_angles


class TestAnArch:
    def test_it_springs_at_the_springing_line_and_crowns_at_the_rise(self):
        arch = Arch(1.0, 4.0, 5.0, 3.0)
        assert arch.height(-1.0) == pytest.approx(5.0)
        assert arch.height(3.0) == pytest.approx(5.0)
        assert arch.height(1.0) == pytest.approx(8.0) == pytest.approx(arch.crown)

    def test_it_is_symmetric_about_its_centre(self):
        arch = Arch(0.5, 3.0, 2.0, 2.5)
        for d in (0.1, 0.7, 1.2, 1.49):
            assert arch.height(0.5 - d) == pytest.approx(arch.height(0.5 + d))

    def test_the_height_outside_the_span_is_the_springing_height(self):
        arch = Arch(0.0, 2.0, 3.0, 1.0)
        assert arch.height(5.0) == 3.0 and arch.height(-5.0) == 3.0

    def test_the_jambs_leave_the_springing_nearly_vertically(self):
        arch = Arch(0.0, 4.0, 0.0, 3.0)
        assert arch.height(-2.0 + 0.01) > 0.2

    def test_the_head_is_a_blunt_point_between_the_lancet_and_the_semi_ellipse(self):
        assert 1.0 < SHARP < 2.0
        lancet, ellipse = Arch(0.0, 4.0, 0.0, 3.0, 1.0), Arch(0.0, 4.0, 0.0, 3.0, 2.0)
        ours = Arch(0.0, 4.0, 0.0, 3.0)
        assert ellipse.height(1.0) > ours.height(1.0) > lancet.height(1.0)

    def test_half_width_is_the_inverse_of_height(self):
        arch = Arch(0.0, 4.2, 4.5, 2.7)
        for y in (4.6, 5.5, 6.3, 7.0, 7.19):
            assert arch.height(arch.half_width(y)) == pytest.approx(y, abs=1e-9)

    def test_the_opening_is_full_width_below_the_springing_and_closed_at_the_crown(self):
        arch = Arch(0.0, 4.2, 4.5, 2.7)
        assert arch.half_width(0.0) == pytest.approx(2.1)
        assert arch.half_width(arch.crown) == 0.0

    def test_the_points_run_left_to_right_from_spring_to_spring_over_the_crown(self):
        arch = Arch(2.0, 4.0, 1.0, 3.0)
        points = arch.points(10)
        assert len(points) == 21
        assert points[0] == pytest.approx((0.0, 1.0)) and points[-1] == pytest.approx((4.0, 1.0))
        assert points[10] == pytest.approx((2.0, 4.0))
        xs = [x for x, _ in points]
        assert xs == sorted(xs)
        for x, y in points:
            assert arch.height(x) == pytest.approx(y, abs=1e-9)

    def test_a_larger_arch_round_it_encloses_it_at_every_height(self):
        arch = Arch(0.0, 4.0, 2.0, 3.0)
        bigger = arch.offset(0.3)
        for y in (2.0, 3.0, 4.0, 4.9):
            assert bigger.half_width(y) > arch.half_width(y)
        assert bigger.crown > arch.crown

    def test_aspect_grows_with_the_rise(self):
        assert Arch(0.0, 4.0, 0.0, 2.0).aspect() == pytest.approx(1.0)
        assert Arch(0.0, 4.0, 0.0, 5.0).aspect() > 2.0


@pytest.fixture(scope='module')
def vault():
    return Vault(width=10.0, length=5.4, spring=17.0, rise=6.0)


class TestTheVault:
    def test_the_boss_is_the_crown(self, vault):
        assert vault.height(0.0, 0.0) == pytest.approx(23.0) == pytest.approx(vault.crown)

    def test_the_corners_are_at_the_springing_line(self, vault):
        assert vault.height(5.0, 2.7) == pytest.approx(17.0)

    def test_the_webs_stand_over_both_arches(self, vault):
        for x, z in ((1.0, 0.5), (3.0, 1.0), (4.5, 2.0), (0.0, 2.0)):
            assert vault.height(x, z) >= vault.transverse.height(x) - 1e-12
            assert vault.height(x, z) >= vault.wall.height(z) - 1e-12

    def test_the_wall_ribs_are_the_edges_of_the_surface(self, vault):
        for z in (0.0, 0.9, 2.0):
            assert vault.height(5.0, z) == pytest.approx(vault.wall.height(z))
        for x in (0.0, 2.0, 4.0):
            assert vault.height(x, 2.7) == pytest.approx(vault.transverse.height(x))

    def test_the_groin_runs_from_the_corner_to_the_boss_on_both_arches(self, vault):
        groin = vault.groin(12)
        x0, y0, z0 = groin[0]
        assert (x0, z0) == pytest.approx((0.0, 0.0), abs=1e-9)
        assert groin[0][1] == pytest.approx(23.0)
        x1, y1, z1 = groin[-1]
        assert (x1, y1, z1) == pytest.approx((5.0, 17.0, 2.7))
        for x, y, z in groin:
            assert vault.transverse.height(x) == pytest.approx(y, abs=1e-9)
            assert vault.wall.height(z) == pytest.approx(y, abs=1e-9)

    def test_the_groin_descends_monotonically_and_its_slope_is_never_overhanging(self, vault):
        groin = vault.groin(12)
        ys = [y for _, y, _ in groin]
        assert ys == sorted(ys, reverse=True)
        assert all(x1 >= x0 - 1e-12 and z1 >= z0 - 1e-12 for (x0, _, z0), (x1, _, z1) in zip(groin, groin[1:]))


class TestTheApse:
    def test_the_ranges_fill_the_half_circle_exactly(self):
        ranges = half_circle_angles(9)
        assert len(ranges) == 9
        assert ranges[0][0] == 0.0 and ranges[-1][1] == pytest.approx(math.pi)
        for (_, end), (start, _) in zip(ranges, ranges[1:]):
            assert end == pytest.approx(start)
        assert {round(b - a, 9) for a, b in ranges} == {round(math.pi / 9, 9)}
