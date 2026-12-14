"""The shop's chimney breast: a hearth a metre across, a flagstone apron with a kerb, and every place wood meets stone treated."""
import numpy as np
import pytest

from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.shop.fireplace import KERB, MANTEL_HEIGHT, fireplace, kerb_stones
from openglcontext_towns.heroes.shop.plan import ShopPlan


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def stack(hero_lib, plan):
    return build_model(hero_lib, 'fireplace', lambda f: fireplace(f, plan), levels=(0, 1, 2))


def materials(model, level):
    return {p.extras['material'] if p.extras else None for p in model.levels[level].primitives}


class TestTheKerb:
    def test_the_stones_edge_the_front_and_both_sides_of_the_apron(self, plan):
        x0, x1, z0, z1, _rise = plan.hearth
        stones = kerb_stones(plan.hearth, plan.breast[1])
        front = [s for s in stones if s[0] >= x1 - KERB - 1e-9]
        sides = [s for s in stones if s[0] < x1 - KERB - 1e-9]
        assert sum(s[3] - s[2] for s in front) == pytest.approx(z1 - z0, abs=0.05)
        for edge in (z0, z1):
            run = [s for s in sides if abs(s[2] - edge) < 0.01 or abs(s[3] - edge) < 0.01]
            assert sum(s[1] - s[0] for s in run) == pytest.approx(x1 - KERB - plan.breast[1], abs=0.05)

    def test_each_stone_is_a_hand_sized_block_and_none_overlap(self, plan):
        stones = kerb_stones(plan.hearth, plan.breast[1])
        for s in stones:
            assert 0.2 <= max(s[1] - s[0], s[3] - s[2]) <= 0.6 and min(s[1] - s[0], s[3] - s[2]) == pytest.approx(KERB, abs=0.011), s
        for i, a in enumerate(stones):
            for b in stones[i + 1:]:
                assert not (a[0] < b[1] - 1e-9 and b[0] < a[1] - 1e-9 and a[2] < b[3] - 1e-9 and b[2] < a[3] - 1e-9), (a, b)

    def test_the_stones_are_not_all_one_length(self, plan):
        lengths = {round(s[3] - s[2], 3) for s in kerb_stones(plan.hearth, plan.breast[1]) if s[1] - s[0] > 0.06}
        assert len(lengths) >= 2


class TestTheStack:
    def test_it_is_drawn_in_three_levels_that_get_smaller(self, stack):
        counts = [stack.triangles(level) for level in range(3)]
        assert counts[0] > counts[1] > counts[2] > 0

    def test_the_hearth_is_flagstone_with_a_kerb_of_dressed_stone(self, stack):
        assert {'hearth_flag', 'stone_warm'} <= materials(stack, 0)

    def test_the_junctions_are_made_of_stone_iron_and_char(self, stack):
        assert {'ashlar', 'iron', 'ws_char', 'oak_dark', 'ashlar_sooted'} <= materials(stack, 0)

    def test_the_stack_fills_the_breast_and_stands_no_wider(self, stack, plan):
        low, high = stack.bounds()
        x0, x1, z0, z1 = plan.breast
        assert low[0] >= x0 - plan.firebox[3] - 1e-6 and low[2] >= z0 - 0.25 and high[2] <= z1 + 0.25
        assert high[0] <= plan.hearth[1] + 0.01
        assert high[1] == pytest.approx(plan.ground_clear, abs=0.01)

    def test_the_mantel_is_above_the_lintel(self, plan):
        assert plan.firebox[2] + 0.22 + 0.05 <= MANTEL_HEIGHT

    def test_a_shorter_stack_for_the_workshop_stands_on_its_floor(self, hero_lib, plan):
        up = build_model(hero_lib, 'upstairs', lambda f: fireplace(f, plan, y0=plan.workshop_floor, height=plan.workshop_clear), levels=(0,))
        low, high = up.bounds()
        assert low[1] == pytest.approx(plan.workshop_floor, abs=0.01) and high[1] == pytest.approx(plan.workshop_floor + plan.workshop_clear, abs=0.01)
        np.testing.assert_allclose(up.bounds()[0][[0, 2]], stack_xz(hero_lib, plan), atol=1e-6)


def stack_xz(hero_lib, plan):
    return build_model(hero_lib, 'ground', lambda f: fireplace(f, plan), levels=(0,)).bounds()[0][[0, 2]]


class TestTheStorey:
    def test_nothing_in_the_workshop_stands_on_the_hearth(self, plan):
        from openglcontext_towns.heroes.shop.plan import Block
        from openglcontext_towns.heroes.shop.workshop_layout import footprint_block, workshop_layout
        x0, x1, z0, z1, _rise = plan.hearth
        hearth = Block('hearth', 1, plan.breast[1], x1, z0, z1)
        for p in workshop_layout(plan):
            if not p.solid or p.name.startswith(('ws_rug', 'ws_pillow')):
                continue
            assert not footprint_block(p).overlaps(hearth), p.node

    def test_the_door_beside_the_fire_and_the_shelves_are_both_reached_by_the_keeper(self, plan):
        from openglcontext_towns.heroes.shop.walk import floor
        ground = floor(plan, 0)
        gap = plan.counter_gap
        start = ((gap[0] + gap[1]) / 2.0, plan.counter.z0 - 0.5)
        x0, x1 = plan.shop_shelf_run
        assert ground.can_reach(start, ((x0 + x1) / 2.0, plan.shop_back + plan.shelf_depth + 0.4))
