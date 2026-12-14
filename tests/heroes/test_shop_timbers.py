"""The ceiling's timbers as arithmetic: nothing runs through the stack, the trimmers frame it, every joist has a bearing."""
import pytest

from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.timbers import (
    COLLAR,
    HEADER,
    JOIST,
    PLATE,
    TRIMMER,
    ceiling_timbers,
    wall_plates,
)


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def shop(plan):
    return (plan.inner_left, plan.inner_right, plan.shop_back, -plan.front_stone)


def overlap(a, b, gap=1e-6):
    return a[0] < b[1] - gap and b[0] < a[1] - gap and a[2] < b[3] - gap and b[2] < a[3] - gap


class TestAroundTheStack:
    def test_no_timber_runs_through_the_stack_or_its_collar(self, plan, shop):
        x0, x1, z0, z1 = plan.breast
        collar = (x0, x1 + COLLAR, z0 - COLLAR, z1 + COLLAR)
        for t in ceiling_timbers(*shop, stack=plan.breast):
            assert not overlap(t.footprint, collar), (t.kind, t.a, t.b)

    def test_the_old_ceiling_had_joists_through_the_stack(self, plan, shop):
        x0, x1, z0, z1 = plan.breast
        crossing = [t for t in ceiling_timbers(*shop) if t.kind == 'joist' and overlap(t.footprint, (x0, x1, z0, z1))]
        assert crossing

    def test_each_side_of_the_stack_has_a_doubled_trimmer_touching_the_collar(self, plan, shop):
        x0, x1, z0, z1 = plan.breast
        trimmers = sorted((t for t in ceiling_timbers(*shop, stack=plan.breast) if t.kind == 'trimmer'), key=lambda t: t.a[1])
        assert len(trimmers) == 4
        assert trimmers[1].a[1] + TRIMMER[0] / 2.0 == pytest.approx(z0 - COLLAR)
        assert trimmers[2].a[1] - TRIMMER[0] / 2.0 == pytest.approx(z1 + COLLAR)
        assert trimmers[1].a[1] - trimmers[0].a[1] == pytest.approx(TRIMMER[0])

    def test_the_trimmers_run_the_room_and_the_header_joins_them_across_the_stacks_front(self, plan, shop):
        x0, x1, z0, z1 = plan.breast
        timbers = ceiling_timbers(*shop, stack=plan.breast)
        header = next(t for t in timbers if t.kind == 'header')
        trimmers = [t for t in timbers if t.kind == 'trimmer']
        assert header.a[0] == pytest.approx(x1 + COLLAR + HEADER[0] / 2.0)
        assert header.a[1] == pytest.approx(z0 - COLLAR) and header.b[1] == pytest.approx(z1 + COLLAR)
        assert all(t.a[0] == shop[0] and t.b[0] == shop[1] for t in trimmers)

    def test_a_joist_between_the_trimmers_starts_at_the_header(self, plan, shop):
        x0, x1, z0, z1 = plan.breast
        tails = [t for t in ceiling_timbers(*shop, stack=plan.breast) if t.kind == 'tail']
        assert tails
        for t in tails:
            assert t.a[0] == pytest.approx(x1 + COLLAR + HEADER[0])
            assert z0 - COLLAR - 2 * TRIMMER[0] < t.a[1] < z1 + COLLAR + 2 * TRIMMER[0]

    def test_no_two_timbers_of_the_ceiling_overlap_but_the_summer_beam_and_what_it_carries(self, plan, shop):
        timbers = [t for t in ceiling_timbers(*shop, stack=plan.breast) if t.kind != 'summer']
        for i, a in enumerate(timbers):
            for b in timbers[i + 1:]:
                assert not overlap(a.footprint, b.footprint), (a.kind, a.a, b.kind, b.a)

    def test_every_timber_is_inside_the_room(self, plan, shop):
        x0, x1, z0, z1 = shop
        for t in ceiling_timbers(*shop, stack=plan.breast):
            fx0, fx1, fz0, fz1 = t.footprint
            assert x0 - 1e-9 <= fx0 and fx1 <= x1 + 1e-9 and z0 - 1e-9 <= fz0 and fz1 <= z1 + 1e-9, (t.kind, t.a)

    def test_the_joists_beyond_the_trimmers_run_the_whole_room(self, plan, shop):
        joists = [t for t in ceiling_timbers(*shop, stack=plan.breast) if t.kind == 'joist']
        assert len(joists) >= 2
        assert all(t.a[0] == shop[0] and t.b[0] == shop[1] for t in joists)

    def test_a_hole_stops_the_joists_that_cross_it(self, plan):
        hole = plan.stairwell
        store = (plan.inner_left, plan.inner_right, plan.inner_rear, plan.partition_z[1])
        for t in ceiling_timbers(*store, spacing=1.3, hole=hole):
            if hole[2] - 0.15 < t.a[1] < hole[3] + 0.15:
                assert t.b[0] == pytest.approx(hole[0])

    def test_without_a_stack_every_joist_runs_wall_to_wall(self, shop):
        joists = [t for t in ceiling_timbers(*shop) if t.kind == 'joist']
        assert len(joists) == 5
        assert all(t.kind != 'trimmer' for t in ceiling_timbers(*shop))


class TestTheBearings:
    def test_each_party_wall_has_a_plate_under_the_joists_ends(self, plan, shop):
        plates = wall_plates(*shop, stack=plan.breast)
        assert any(p.x0 == shop[0] for p in plates) and any(p.x1 == shop[1] for p in plates)
        for p in plates:
            assert p.x1 - p.x0 == pytest.approx(PLATE[0])
            assert p.drop == pytest.approx(0.1 + JOIST[1] / 2.0)

    def test_the_left_plate_stops_at_the_collar_and_never_meets_the_stack(self, plan, shop):
        x0, x1, z0, z1 = plan.breast
        left = [p for p in wall_plates(*shop, stack=plan.breast) if p.x0 == shop[0]]
        assert len(left) == 2
        for p in left:
            assert not overlap((p.x0, p.x1, p.z0, p.z1), (x0, x1, z0, z1))

    def test_every_joist_that_meets_a_party_wall_lies_on_a_plate(self, plan, shop):
        plates = wall_plates(*shop, stack=plan.breast)
        for t in ceiling_timbers(*shop, stack=plan.breast):
            if t.kind not in ('joist', 'trimmer'):
                continue
            z = t.a[1]
            assert any(p.x0 == shop[0] and p.z0 - 1e-9 <= z <= p.z1 + 1e-9 for p in plates), (t.kind, z)
            assert any(p.x1 == shop[1] and p.z0 - 1e-9 <= z <= p.z1 + 1e-9 for p in plates)
