"""The bakery's props: the oven's mouth is open onto glowing embers, the shelves and racks list surfaces that exist, the counter is flat at 0.95 m and the rest are what they say."""
import numpy as np
import pytest

from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.trades import bakery

_BUILT = {}


def built(library, name):
    if name not in _BUILT:
        _BUILT[name] = furnishing_model(library, name)
    return _BUILT[name]


def triangles(model, level=0, *materials):
    """The corners (n, 3, 3) of the triangles of ``model`` at ``level``, only those drawn in ``materials`` when any are named."""
    corners = []
    for primitive in model.levels[level].primitives:
        if materials and primitive.extras['material'] not in materials:
            continue
        p = np.asarray(primitive.positions)
        corners.append(p[np.asarray(primitive.indices).reshape(-1, 3)])
    return np.concatenate(corners) if corners else np.zeros((0, 3, 3))


def points(model, *materials, level=0):
    return triangles(model, level, *materials).reshape(-1, 3)


def normals(corners):
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def first_hit(corners, origin, direction):
    """The distance along the ray to the nearest triangle it crosses (either side), or ``inf``."""
    origin, direction = np.asarray(origin, dtype='f8'), np.asarray(direction, dtype='f8')
    edge1, edge2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    h = np.cross(direction, edge2)
    det = np.einsum('ij,ij->i', edge1, h)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - corners[:, 0]
    u = np.einsum('ij,ij->i', s, h) * inv
    q = np.cross(s, edge1)
    v = (q @ direction) * inv
    t = np.einsum('ij,ij->i', edge2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    return float(t[hit].min()) if hit.any() else float('inf')


def top_coverage(model, y, rect, tolerance=0.003):
    """The share of the rectangle ``(x0, z0, x1, z1)`` covered by upward faces at height ``y``."""
    corners = triangles(model)
    n = normals(corners)
    area = np.linalg.norm(n, axis=1) / 2
    up = (n[:, 1] / np.maximum(np.linalg.norm(n, axis=1), 1e-12) > 0.99) & (np.abs(corners[..., 1] - y).max(axis=1) <= tolerance)
    centre = corners.mean(axis=1)
    x0, z0, x1, z1 = rect
    inside = (centre[:, 0] >= x0) & (centre[:, 0] <= x1) & (centre[:, 2] >= z0) & (centre[:, 2] <= z1)
    return float(area[up & inside].sum() / ((x1 - x0) * (z1 - z0)))


class TestRegistry:
    def test_every_prop_the_module_lists_is_registered(self):
        assert bakery.PIECES and all(name in FURNISHINGS for name in bakery.PIECES)

    def test_the_trade_has_the_props_it_needs(self):
        needed = {'oven', 'woodstack', 'trough', 'flour_bins', 'flour_sacks', 'counter', 'shelves', 'rack', 'boards', 'table'}
        assert needed <= {name.removeprefix('bakery_') for name in bakery.PIECES}


class TestOven:
    def test_the_mouth_is_open_onto_the_chamber(self, hero_lib):
        corners = triangles(built(hero_lib, 'bakery_oven'))
        through_mouth = first_hit(corners, (0.0, 1.2, 0.95), (0.0, 0.0, -1.0))
        # the first thing met through the mouth is the back of the chamber, 0.75 m behind the face
        assert 1.1 < through_mouth < 1.4

    def test_the_masonry_either_side_of_the_mouth_is_solid(self, hero_lib):
        corners = triangles(built(hero_lib, 'bakery_oven'))
        assert first_hit(corners, (0.5, 1.2, 0.95), (0.0, 0.0, -1.0)) < 0.5

    def test_embers_glow_on_the_floor_of_the_chamber(self, hero_lib):
        model = built(hero_lib, 'bakery_oven')
        embers = points(model, 'embers')
        assert len(embers) > 20 and embers[:, 1].max() < 1.1 and np.all(np.abs(embers[:, 0]) < 0.3)

    def test_the_dome_is_brick_and_the_stack_is_sooted_brick(self, hero_lib):
        model = built(hero_lib, 'bakery_oven')
        dome, stack = points(model, 'brick_oven'), points(model, 'brick_sooted')
        assert dome[:, 1].max() > 1.65 and stack[:, 1].max() > 2.3

    def test_nothing_is_behind_the_wall_the_oven_stands_against(self, hero_lib):
        low, _ = built(hero_lib, 'bakery_oven').bounds()
        assert low[2] >= -0.98

    def test_the_peel_stands_with_its_top_against_the_back_wall(self, hero_lib):
        wood = points(built(hero_lib, 'bakery_oven'), 'oak_mid')
        high, low = wood[wood[:, 1] > 2.3], wood[wood[:, 1] < 1.1]
        assert len(high) and high[:, 2].mean() < low[low[:, 1] > 0.9][:, 2].mean() - 0.1

    def test_the_iron_door_leans_against_the_face_beside_the_mouth(self, hero_lib):
        iron = points(built(hero_lib, 'bakery_oven'), 'iron_forged')
        assert iron[:, 0].max() < -0.3 and iron[iron[:, 1] > 1.4][:, 2].mean() < iron[iron[:, 1] < 1.1][:, 2].mean()

    def test_the_stack_stands_above_the_mouth(self, hero_lib):
        model = built(hero_lib, 'bakery_oven')
        _, high = model.bounds()
        assert high[1] > 2.6 and abs(points(model, 'terracotta')[:, 0].mean()) < 0.05


class TestWoodstack:
    def test_the_log_ends_face_the_front(self, hero_lib):
        corners = triangles(built(hero_lib, 'bakery_woodstack'), 0, 'oak_mid', 'oak_weathered', 'oak_dark')
        n = normals(corners)
        front = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12) > 0.99
        assert np.linalg.norm(n[front], axis=1).sum() / 2 > 0.3

    def test_the_rick_is_a_metre_high_between_two_stakes(self, hero_lib):
        model = built(hero_lib, 'bakery_woodstack')
        _, high = model.bounds()
        logs = points(model, 'oak_weathered', 'oak_mid')
        assert high[1] >= 1.1 and logs[:, 1].max() > 0.9 and np.ptp(logs[:, 0]) > 1.0


class TestTrough:
    def test_the_rim_is_at_the_height_of_a_baker_s_hands(self, hero_lib):
        wood = points(built(hero_lib, 'bakery_trough'), 'oak_dark', 'oak_mid')
        assert 0.89 <= wood[:, 1].max() <= 0.93

    def test_the_cloth_covers_only_the_right_half_and_hangs_over_the_rims(self, hero_lib):
        cloth = points(built(hero_lib, 'bakery_trough'), 'cloth_fine_linen')
        assert cloth[:, 0].min() > 0.0 and cloth[:, 1].max() > 0.92 and cloth[:, 1].min() < 0.82
        assert np.abs(cloth[:, 2]).max() > 0.3

    def test_dough_lies_in_the_left_half_below_the_rim(self, hero_lib):
        dough = points(built(hero_lib, 'bakery_trough'), 'dough')
        assert dough[:, 0].min() < -0.5 and dough[:, 1].max() < 0.91 and dough[:, 1].min() >= 0.7

    def test_the_trestles_hold_it_off_the_floor(self, hero_lib):
        wood = points(built(hero_lib, 'bakery_trough'), 'oak_dark')
        assert wood[:, 1].min() == pytest.approx(0.0, abs=0.005)


class TestFlourBins:
    def test_one_lid_stands_open_with_flour_and_a_scoop_in_the_bin(self, hero_lib):
        model = built(hero_lib, 'bakery_flour_bins')
        flour = points(model, 'dust')
        assert flour[:, 0].min() > 0.0 and flour[:, 1].max() < 0.8
        lid = points(model, 'oak_mid')
        assert lid[lid[:, 0] > 0][:, 1].max() > 1.2 and lid[lid[:, 0] < 0][:, 1].max() < 0.9

    def test_the_bins_are_strapped_with_iron(self, hero_lib):
        iron = points(built(hero_lib, 'bakery_flour_bins'), 'iron_forged')
        assert len(np.unique(np.round(iron[:, 1], 2))) >= 4


class TestSacks:
    def test_the_sacks_stand_on_a_pallet(self, hero_lib):
        model = built(hero_lib, 'bakery_flour_sacks')
        assert points(model, 'burlap_fine')[:, 1].min() == pytest.approx(0.1, abs=0.01)
        assert points(model, 'oak_weathered', 'oak_dark')[:, 1].min() == pytest.approx(0.0, abs=0.005)

    def test_four_sacks_fill_the_pallet_in_two_rows(self, hero_lib):
        burlap = points(built(hero_lib, 'bakery_flour_sacks'), 'burlap_fine')
        top = burlap[burlap[:, 1] > 0.5]
        assert top[:, 2].min() < -0.1 and (burlap[burlap[:, 2] > 0.1][:, 1].max() < 0.7)
        assert np.ptp(burlap[:, 0]) > 0.8


class TestCounter:
    def test_the_top_is_flat_at_95_centimetres(self, hero_lib):
        model = built(hero_lib, 'bakery_counter')
        assert top_coverage(model, 0.95, (-1.25, -0.3, 1.25, 0.3)) > 0.9

    def test_nothing_stands_above_the_top(self, hero_lib):
        _, high = built(hero_lib, 'bakery_counter').bounds()
        assert high[1] == pytest.approx(0.95, abs=0.002)

    def test_three_drawers_have_brass_pulls_at_three_heights(self, hero_lib):
        brass = points(built(hero_lib, 'bakery_counter'), 'brass')
        heights = np.sort(np.unique(np.round(brass[:, 1], 3)))
        pulls = 1 + int((np.diff(heights) > 0.1).sum())
        assert pulls == 3 and brass[:, 0].min() > 0.7 and brass[:, 2].min() > 0.29


class TestShelves:
    @pytest.mark.parametrize('name', sorted(bakery.SHELVES))
    def test_the_listed_surfaces_are_within_the_footprint(self, name):
        width, _height, depth = FURNISHINGS[name].size
        for y, x0, z0, x1, z1 in bakery.SHELVES[name]:
            assert x0 < x1 and z0 < z1 and -width / 2 <= x0 and x1 <= width / 2 and -depth / 2 <= z0 and z1 <= depth / 2 and y > 0.2

    def test_each_shelf_of_the_loaf_shelves_is_a_board_at_its_listed_height(self, hero_lib):
        model = built(hero_lib, 'bakery_shelves')
        for y, x0, z0, x1, z1 in bakery.SHELVES['bakery_shelves']:
            assert top_coverage(model, y, (x0, z0, x1, z1)) > 0.9, y

    def test_each_rack_shelf_is_a_run_of_slats_at_its_listed_height(self, hero_lib):
        model = built(hero_lib, 'bakery_rack')
        for y, x0, z0, x1, z1 in bakery.SHELVES['bakery_rack']:
            assert 0.4 < top_coverage(model, y, (x0, z0, x1, z1)) < 0.8, y

    @pytest.mark.parametrize('name', sorted(bakery.SHELVES))
    def test_a_loaf_fits_between_one_shelf_and_the_next(self, name):
        heights = [r[0] for r in bakery.SHELVES[name]]
        assert min(b - a for a, b in zip(heights, heights[1:], strict=False)) >= 0.33

    def test_the_shelves_hold_the_goods_the_scatter_places_on_them(self, hero_lib):
        from openglcontext_towns.heroes.trades import scatter_goods
        from openglcontext_towns.rng import Stream
        y, x0, z0, x1, z1 = bakery.SHELVES['bakery_shelves'][0]
        placed = scatter_goods('bakery', (x0, z0, x1, z1), Stream('shelf'), 0.5, arrangement='rows')
        assert len(placed) >= 6 and all(x0 <= p.x <= x1 and z0 <= p.z <= z1 for p in placed)


class TestRack:
    def test_it_runs_on_four_wheels(self, hero_lib):
        iron = points(built(hero_lib, 'bakery_rack'), 'iron_forged')
        feet = iron[iron[:, 1] < 0.1]
        assert {(bool(x > 0), bool(z > 0)) for x, z in feet[:, [0, 2]]} == {(False, False), (False, True), (True, False), (True, True)}

    def test_each_shelf_has_slats_spaced_for_air(self, hero_lib):
        corners = triangles(built(hero_lib, 'bakery_rack'), 0, 'oak_weathered')
        top = corners[np.abs(corners[..., 1] - 0.38).max(axis=1) < 0.003]
        assert len(np.unique(np.round(top[:, :, 0].mean(axis=1), 2))) >= 10


class TestBoards:
    def test_the_stack_of_boards_leans_toward_the_wall(self, hero_lib):
        wood = points(built(hero_lib, 'bakery_boards'), 'oak_mid', 'oak_weathered')
        leaning = wood[wood[:, 0] > 0.3]
        assert leaning[leaning[:, 1] > 1.0][:, 2].mean() < leaning[leaning[:, 1] < 0.2][:, 2].mean() - 0.1

    def test_the_stand_carries_a_floured_board(self, hero_lib):
        model = built(hero_lib, 'bakery_boards')
        flour = points(model, 'dust')
        assert flour[:, 1].min() == pytest.approx(0.82, abs=0.01) and top_coverage(model, 0.82, (-0.9, -0.2, 0.2, 0.2)) > 0.5


class TestTable:
    def test_the_top_is_at_84_centimetres_and_the_pin_lies_on_it(self, hero_lib):
        model = built(hero_lib, 'bakery_table')
        assert top_coverage(model, 0.84, (-0.7, -0.35, 0.7, 0.35)) > 0.7
        pin = points(model, 'oak_mid')
        pin = pin[(pin[:, 1] > 0.84) & (np.abs(pin[:, 2] - 0.12) < 0.04)]
        assert len(pin) and pin[:, 1].min() >= 0.84 - 0.003 and pin[:, 1].max() < 0.92

    def test_the_scraper_has_a_steel_blade_flat_on_the_top(self, hero_lib):
        blade = points(built(hero_lib, 'bakery_table'), 'steel_bright')
        assert blade[:, 1].min() == pytest.approx(0.84, abs=0.004) and np.ptp(blade[:, 0]) > 0.12


@pytest.mark.parametrize('name', sorted(bakery.PIECES))
def test_every_prop_is_drawn_at_three_levels_each_smaller_than_the_last(hero_lib, name):
    model = built(hero_lib, name)
    counts = [model.triangles(level) for level in range(3)]
    assert counts[0] > counts[1] > counts[2] > 0 and counts[2] < 100 and counts[1] <= 0.65 * counts[0], counts
