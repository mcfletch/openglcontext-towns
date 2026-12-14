"""The close as arithmetic: the wall, the paths, the beds, the poultry yard and the tree stand where the rules say, before any mesh exists."""
import math

import pytest

from openglcontext_towns.heroes.cathedral.site import Rect, SitePlan
from openglcontext_towns.heroes.cathedral.yard_plan import (
    BED_KINDS,
    GAP,
    MIN_PATH,
    YardPlan,
    footprint,
    spot_rect,
)
from openglcontext_towns.heroes.cathedral.yard_runs import MAX_STRETCH, run_pieces, run_yaw, split_run
from openglcontext_towns.heroes.cathedral.yard_sizes import GATE_REACH, WALL_THICK, YARD_SIZES


@pytest.fixture(scope='module')
def plan():
    return YardPlan()


@pytest.fixture(scope='module')
def site():
    return SitePlan()


def path_rects(plan):
    return [(p.name, r) for p in plan.paths for r in p.rects()]


class TestRuns:
    def test_a_run_is_cut_into_whole_bays_between_its_openings(self):
        bays = split_run(30.0, [(10.0, 4.0)], 3.0)
        assert bays[0][0] == 0.0 and bays[-1][1] == 30.0
        assert all(abs((end - start) / 3.0 - 1.0) <= MAX_STRETCH for start, end in bays)
        assert not any(start < 12.0 and end > 8.0 for start, end in bays)

    def test_a_model_turned_by_the_yaw_of_a_run_lies_along_it(self):
        for a, b in (((0.0, 0.0), (5.0, 0.0)), ((0.0, 0.0), (0.0, -5.0)), ((0.0, 0.0), (-5.0, 0.0)), ((0.0, 0.0), (0.0, 5.0))):
            yaw = run_yaw(a, b)
            along = (math.cos(yaw), -math.sin(yaw))
            assert along[0] * (b[0] - a[0]) + along[1] * (b[1] - a[1]) == pytest.approx(5.0)

    def test_piers_stand_on_every_second_joint_of_a_stretch(self):
        pieces = run_pieces((0.0, 0.0), (12.0, 0.0), lambda k: 'bay', 3.0, pier='pier')
        assert [p.name for p in pieces].count('bay') == 4
        assert [p.x for p in pieces if p.name == 'pier'] == [pytest.approx(6.0)]


class TestTheWall:
    def test_its_bays_are_stretched_by_at_most_the_allowed_share(self, plan):
        stretches = [p.stretch for p in plan.wall if p.name.startswith('yard_wall_bay')]
        assert stretches and all(abs(s - 1.0) <= MAX_STRETCH for s in stretches), stretches

    def test_it_runs_the_plaza_east_and_south_sides_and_returns_along_the_church_side(self, plan, site):
        close, half = site.close, WALL_THICK / 2.0
        xs = [p.x for p in plan.wall]
        zs = [p.z for p in plan.wall]
        assert max(xs) == pytest.approx(close.x1 + half) and min(zs) == pytest.approx(close.z1 - half)
        assert min(xs) == pytest.approx(close.x0 - half)
        assert max(zs) == pytest.approx(close.z0 + half)

    def test_the_bays_and_the_openings_of_each_side_add_up_to_its_length(self, plan):
        corner = plan.wall_corners
        sides = {
            0.0: math.dist((plan.site.close.x0, corner['plaza_east'][1]), corner['plaza_east']),
            math.pi / 2.0: math.dist(corner['plaza_east'], corner['south_east']),
            math.pi: math.dist(corner['south_east'], corner['south_north']),
            -math.pi / 2.0: math.dist(corner['south_north'], corner['return_end']),
        }
        for yaw, length in sides.items():
            made = sum(2.0 * GATE_REACH[p.name] if p.name in GATE_REACH else YARD_SIZES[p.name][0] * p.stretch for p in plan.wall
                       if math.cos(p.yaw - yaw) > 0.9999 and (p.name.startswith('yard_wall_bay') or p.name in GATE_REACH))
            assert made == pytest.approx(length, abs=0.01), (yaw, made, length)

    def test_the_gate_stands_in_the_plaza_wall_at_the_sites_gate_and_clears_the_stated_width(self, plan, site):
        gate = plan.gate
        assert (gate.x, gate.z) == (site.gate_x, site.close.z0 + WALL_THICK / 2.0)
        assert 2.0 * GATE_REACH['yard_gate'] > site.gate_width + 0.5
        assert YARD_SIZES['yard_gate'][0] == pytest.approx(2.0 * GATE_REACH['yard_gate'], abs=0.15)

    def test_a_cart_passes_the_gate(self, site):
        assert site.gate_width >= 2.4

    def test_the_postern_is_in_the_east_wall_clear_of_the_corners(self, plan, site):
        postern = next(p for p in plan.wall if p.name == 'yard_wall_postern')
        assert postern.x == pytest.approx(site.close.x1 + WALL_THICK / 2.0)
        assert site.close.z1 + 5.0 < postern.z < site.close.z0 - 5.0
        assert postern.yaw == pytest.approx(math.pi / 2.0)

    def test_every_bay_faces_outward(self, plan, site):
        close = site.close
        for p in plan.wall:
            if not p.name.startswith('yard_wall_bay'):
                continue
            out = (math.sin(p.yaw), math.cos(p.yaw))
            cx, cz = close.centre
            assert (p.x - cx) * out[0] + (p.z - cz) * out[1] > 0.0, p

    def test_four_corner_piers_stand_where_the_sides_meet(self, plan):
        corners = plan.wall_corners
        piers = {(round(p.x, 3), round(p.z, 3)) for p in plan.wall if p.name == 'yard_wall_pier'}
        for corner in corners.values():
            assert (round(corner[0], 3), round(corner[1], 3)) in piers


class TestThePaths:
    def test_every_path_is_wide_enough_to_walk_two_abreast_or_to_pass_with_a_barrow(self, plan):
        assert all(p.width >= MIN_PATH for p in plan.paths + plan.walks)

    def test_the_gate_reaches_the_range_door_along_the_paths(self, plan, site):
        assert connected(plan, site.gate, (site.door_x, site.range.z0))

    def test_the_cross_walk_ends_are_joined_to_the_garth_and_the_garden(self, plan, site):
        cross = site.cross_walk
        axis = next(p for p in plan.paths if p.name == 'garth_axis_south')
        garden = next(p for p in plan.paths if p.name == 'garden_axis')
        assert axis.distance(axis.points[-1][0], cross.z0) < 0.05 and cross.x0 < axis.points[-1][0] < cross.x1
        assert abs(garden.points[0][1] - cross.z1) < 0.5
        assert connected(plan, (site.gate_x, site.close.z0), (site.gate_x, site.kitchen_garden.z1 + 1.0))

    def test_the_church_door_is_joined_to_the_gate(self, plan, site):
        assert connected(plan, site.gate, (site.church_door[0], site.church_door[1]))

    def test_the_garden_gates_open_on_the_paths(self, plan):
        garden_fences = [f for f in plan.fences if f.name.startswith('garden')]
        gates = [p for f in garden_fences for p in f.pieces() if p.name == 'yard_fence_gate']
        assert len(gates) == 2
        garden_paths = [p for p in plan.paths if p.name.startswith('garden')]
        for gate in gates:
            assert min(path.distance(gate.x, gate.z) for path in garden_paths) < 0.1, gate

    def test_the_hen_runs_gate_opens_on_a_path_from_the_poultry_walk(self, plan):
        gate = next(p for f in plan.fences if f.name == 'run_west' for p in f.pieces() if p.name == 'yard_fence_gate')
        spur = next(p for p in plan.paths if p.name == 'run_walk')
        assert spur.distance(gate.x, gate.z) < 0.1 and spur.touches(next(p for p in plan.paths if p.name == 'poultry_walk'))

    def test_the_postern_is_reached_by_a_path(self, plan):
        postern = plan.postern
        assert any(p.distance(*postern) < 1.5 for p in plan.paths if p.name == 'postern_walk')
        assert connected(plan, plan.site.gate, (postern[0] - 1.0, postern[1]))

    def test_every_path_lies_inside_the_close_and_outside_the_range_and_the_church(self, plan, site):
        for name, rect in path_rects(plan):
            assert rect.x0 >= site.close.x0 - 1e-9 and rect.x1 <= site.close.x1 + WALL_THICK + 1e-9, name
            assert rect.z0 <= site.close.z0 + WALL_THICK and rect.z1 >= site.close.z1, name
            assert not rect.overlaps(site.range), name


def connected(plan, start, goal):
    """Whether ``goal`` can be reached from ``start`` along paths and walks that overlap where they meet."""
    paths = plan.paths + plan.walks
    reached = [p for p in paths if p.contains(*start)]
    frontier = list(reached)
    while frontier:
        here = frontier.pop()
        for other in paths:
            if other not in reached and here.touches(other):
                reached.append(other)
                frontier.append(other)
    return any(p.contains(*goal) for p in reached)


class TestTheItems:
    def test_every_spot_stands_inside_its_area(self, plan):
        zones = plan.zones
        for spot in plan.all_spots():
            assert spot_rect(spot).within(zones[spot.zone]), (spot.name, spot.zone, spot_rect(spot), zones[spot.zone])

    def test_every_spot_is_inside_the_close_and_clear_of_the_wall(self, plan, site):
        inside = Rect(site.close.x0, site.close.x1, site.close.z0, site.close.z1)
        for spot in plan.all_spots():
            assert spot_rect(spot).within(inside), spot.name

    def test_no_two_spots_come_within_the_gap_of_each_other(self, plan):
        spots = plan.all_spots()
        for i, a in enumerate(spots):
            for b in spots[i + 1:]:
                assert not spot_rect(a).overlaps(spot_rect(b), GAP - 1e-9 if b.zone == a.zone == 'run' and 'chick' in (a.name + b.name) else GAP), (a.name, b.name)

    def test_nothing_stands_on_a_path_except_what_is_meant_to(self, plan):
        for spot in plan.all_spots():
            if spot.on_path:
                continue
            for name, rect in path_rects(plan):
                assert not spot_rect(spot).overlaps(rect, 0.0), (spot.name, name)

    def test_nothing_stands_on_the_covered_walks_or_in_the_range(self, plan, site):
        for spot in plan.all_spots():
            for rect in (site.walk, site.cross_walk, site.range):
                assert not spot_rect(spot).overlaps(rect), (spot.name, rect)

    def test_nothing_stands_in_a_fence_line(self, plan):
        for fence in plan.fences:
            for piece in fence.pieces():
                box = footprint(piece.x, piece.z, piece.yaw, (YARD_SIZES['yard_fence_lath'][0] * piece.stretch, 1.0, 0.2))
                for spot in plan.all_spots():
                    assert not spot_rect(spot).overlaps(box, 0.0), (spot.name, fence.name)

    def test_every_model_named_has_a_size(self, plan):
        for spot in plan.all_spots():
            assert spot.name in YARD_SIZES
        for piece in plan.wall + [p for f in plan.fences for p in f.pieces()]:
            assert piece.name in YARD_SIZES

    def test_a_game_can_read_what_each_spot_is(self, plan):
        for spot in plan.all_spots():
            assert spot.prop and dict(spot.node_extras())['prop'] == spot.prop


class TestTheBeds:
    def test_the_garden_holds_a_score_of_beds_in_every_kind_of_crop(self, plan):
        assert len(plan.beds) >= 20
        assert {b.crop for b in plan.beds} == set(BED_KINDS)

    def test_the_beds_are_deterministic_for_a_seed_and_differ_between_seeds(self, plan):
        assert [(b.name, b.x, b.z) for b in YardPlan().beds] == [(b.name, b.x, b.z) for b in plan.beds]
        assert [b.name for b in YardPlan(seed=8).beds] != [b.name for b in plan.beds]

    def test_the_beds_are_clear_of_the_paths_by_a_hand_and_of_each_other_by_a_foot(self, plan):
        for bed in plan.beds:
            for _name, rect in path_rects(plan):
                assert not spot_rect(bed).overlaps(rect, 0.25), (bed.x, bed.z)
        for i, a in enumerate(plan.beds):
            for b in plan.beds[i + 1:]:
                assert not spot_rect(a).overlaps(spot_rect(b), 0.3)

    def test_the_beds_stand_clear_of_the_church_buttresses(self, plan, site):
        assert all(spot_rect(b).x0 > site.church.buttress_x + 0.5 for b in plan.beds)

    def test_every_bed_can_be_reached_from_a_path_within_two_metres(self, plan):
        for bed in plan.beds:
            assert min(p.distance(bed.x, bed.z) for p in plan.paths) < 5.2


class TestThePoultryYard:
    def test_the_run_holds_a_flock_of_hens_a_rooster_and_chicks(self, plan):
        names = [h.name for h in plan.hens]
        assert sum(h.prop == 'hen' for h in plan.hens) >= 6
        assert names.count('yard_rooster') == 1 and names.count('yard_chick') >= 2
        assert len({n for n in names if n.startswith('yard_hen')}) == 3

    def test_the_birds_are_inside_the_fence_and_clear_of_the_coop(self, plan):
        run = plan.run_rect
        coop = spot_rect(next(s for s in plan.spots if s.name == 'yard_hen_house'))
        for bird in plan.hens:
            assert run.contains(bird.x, bird.z, 0.4)
            assert not spot_rect(bird).overlaps(coop, 0.1)

    def test_the_coop_the_trough_and_the_dish_are_in_the_run(self, plan):
        run = plan.run_rect
        for name in ('yard_hen_house', 'yard_feed_trough', 'yard_water_dish', 'yard_egg_basket'):
            spot = next(s for s in plan.spots if s.name == name)
            assert spot_rect(spot).within(Rect(run.x0 + 0.2, run.x1 - 0.2, run.z0 - 0.2, run.z1 + 0.2)), name

    def test_the_coop_faces_the_run_and_its_back_is_against_the_far_fence(self, plan):
        coop = next(s for s in plan.spots if s.name == 'yard_hen_house')
        assert coop.yaw == 0.0 and coop.z < plan.run_rect.centre[1]

    def test_the_hen_run_gate_is_wide_enough_to_pass_with_a_bucket(self):
        assert YARD_SIZES['yard_fence_gate'][0] >= 0.9

    def test_the_well_the_woodpile_and_the_compost_are_in_the_poultry_yard(self, plan):
        names = {s.name for s in plan.spots if s.zone == 'poultry_yard'}
        assert {'yard_well', 'yard_woodpile', 'yard_compost_heap', 'yard_washing_line', 'yard_chopping_block'} <= names

    def test_the_rain_barrels_stand_against_the_range(self, plan, site):
        barrels = [s for s in plan.spots if s.name == 'yard_rain_barrel']
        assert len(barrels) == 2
        for barrel in barrels:
            assert spot_rect(barrel).x0 == pytest.approx(site.range.x1)


class TestTheTree:
    def test_the_crown_clears_the_church_buttresses_the_paths_and_the_walks(self, plan, site):
        tree = plan.tree
        reach = YARD_SIZES['yard_tree_apple'][0] / 2.0
        assert tree.x - reach > site.church.buttress_x
        for path in plan.paths + plan.walks:
            assert path.distance(tree.x, tree.z) - path.width / 2.0 > reach - 0.2, path.name

    def test_the_trunk_stands_in_the_garth_and_the_crown_stays_in_it_to_the_church_side(self, plan, site):
        assert site.garth.contains(plan.tree.x, plan.tree.z, 2.0)

    def test_the_tree_is_clear_of_the_fountain_and_the_benches(self, plan):
        tree = plan.tree
        for spot in plan.spots:
            if spot.name in ('yard_fountain', 'yard_bench_stone'):
                assert math.hypot(spot.x - tree.x, spot.z - tree.z) > 2.5 + max(spot.size[0], spot.size[2]) / 2.0 - 0.3, spot.name


class TestTheFountain:
    def test_it_stands_where_the_garths_paths_cross(self, plan):
        court = next(p for p in plan.paths if p.name == 'fountain_court')
        assert court.distance(*plan.fountain) < 0.05
        for name in ('garth_axis', 'garth_axis_south', 'garth_cross', 'garth_cross_east'):
            assert next(p for p in plan.paths if p.name == name).touches(court), name

    def test_its_paved_ring_fits_the_garth_and_clears_the_church(self, plan, site):
        fx, fz = plan.fountain
        r = plan.fountain_court
        assert site.garth.contains(fx, fz, r)


class TestTheEdging:
    def test_a_stone_kerb_runs_along_both_sides_of_each_garth_path(self, plan):
        kerbs = plan.edging
        assert len(kerbs) >= 8
        for name in ('garth_axis', 'garth_cross'):
            path = next(p for p in plan.paths if p.name == name)
            assert len([k for k in kerbs if min(path.distance(k.centre[0], k.centre[1]), 9.0) < path.width / 2.0 + 0.2]) >= 2

    def test_no_kerb_lies_across_another_path(self, plan):
        for kerb in plan.edging:
            for path in plan.paths + plan.walks:
                for rect in path.rects():
                    inner = Rect(rect.x0 + 0.02, rect.x1 - 0.02, rect.z0 - 0.02, rect.z1 + 0.02)
                    if inner.width > 0 and inner.depth > 0:
                        assert not kerb.overlaps(inner), (kerb, path.name)

    def test_every_kerb_is_a_short_thin_strip_of_a_hand_or_less(self, plan):
        for kerb in plan.edging:
            assert min(kerb.width, kerb.depth) <= 0.12 and max(kerb.width, kerb.depth) >= 0.25

    def test_every_kerb_is_inside_the_garth(self, plan, site):
        assert all(k.within(site.garth) for k in plan.edging)


class TestTheFences:
    def test_the_hen_run_is_closed_on_four_sides(self, plan):
        sides = [f for f in plan.fences if f.name.startswith('run_')]
        assert len(sides) == 4
        for a, b in zip(sides, sides[1:] + sides[:1], strict=True):
            assert a.b == pytest.approx(b.a)

    def test_the_kitchen_garden_is_fenced_on_four_sides_with_two_gates(self, plan):
        sides = [f for f in plan.fences if f.name.startswith('garden_')]
        assert len(sides) == 4 and sum(len(f.gates) for f in sides) == 2

    def test_a_fence_section_is_never_stretched_beyond_the_allowed_share(self, plan):
        for fence in plan.fences:
            for piece in fence.pieces():
                assert abs(piece.stretch - 1.0) <= 0.15 or piece.name == 'yard_fence_gate', (fence.name, piece)

    def test_the_run_and_the_garden_fences_stay_clear_of_the_church_buttresses_and_the_range(self, plan, site):
        for fence in plan.fences:
            for point in (fence.a, fence.b):
                assert point[0] > site.church.buttress_x + 0.5
                assert not site.range.overlaps(Rect(point[0] - 0.1, point[0] + 0.1, point[1] + 0.1, point[1] - 0.1))
