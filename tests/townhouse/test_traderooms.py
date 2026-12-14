"""The ground floors of trade shops and taverns: each trade's recipe, the rules that place it and what the planned houses come out with."""
import math

import pytest

from openglcontext_towns.biography import TAVERN_FOOTPRINT
from openglcontext_towns.townhouse.assemble import trade_views
from openglcontext_towns.townhouse.choose import pick
from openglcontext_towns.townhouse.floorplan import COOK_REACH, PlanError, plan_house
from openglcontext_towns.townhouse.footprints import SIZES, footprint
from openglcontext_towns.townhouse.furnish import furnish, furnished_grid
from openglcontext_towns.townhouse.furnisher import OPEN_SILLS
from openglcontext_towns.townhouse.survey import examine
from openglcontext_towns.townhouse.taverns import LODGING, TAVERN, lodging_recipe, tavern_recipe
from openglcontext_towns.townhouse.traderooms import (
    RECIPES,
    SEATS,
    Want,
    _Fill,
    floor_material,
    recipe_for,
    surfaces,
    zones,
)

from .test_furnish import check

TRADES = ('smithy', 'bakery', 'butcher', 'chandler', 'potter', 'draper')


@pytest.fixture(scope='module')
def houses(town, hero_lib):
    """The planned houses of each trade in the town as ``(spec, plan, furnished)``."""
    found: dict[str, list] = {trade: [] for trade in (*TRADES, 'tavern')}
    for b in town.buildings:
        if b.house.trade not in found:
            continue
        try:
            plan = plan_house(b, town.seed, hero_lib)
        except PlanError:
            continue
        found[b.house.trade].append((b, plan, furnish(b, plan, town.seed)))
    return found


def test_every_trade_of_the_kit_has_a_recipe():
    assert set(RECIPES) == set(TRADES)
    assert all(RECIPES[trade].trade == trade for trade in TRADES)


@pytest.mark.parametrize('recipe', [*RECIPES.values(), TAVERN, LODGING], ids=lambda r: r.trade)
def test_a_recipe_asks_only_for_pieces_with_a_footprint(recipe):
    for want in recipe.wants:
        assert want.pieces, want
        for name in want.pieces:
            assert name in SIZES, (recipe.trade, name)


@pytest.mark.parametrize('recipe', [*RECIPES.values(), TAVERN], ids=lambda r: r.trade)
def test_a_recipe_has_a_counter_or_a_bar_and_a_place_to_work(recipe):
    tags = {want.tag for want in recipe.wants}
    assert tags & {'counter', 'bar'}
    assert recipe.work


def test_a_want_names_a_known_way_of_placing_and_a_known_zone():
    ways = {'wall', 'window', 'hearth', 'beside', 'open', 'top', 'hung', 'above'}
    for recipe in (*RECIPES.values(), TAVERN, LODGING):
        for want in recipe.wants:
            assert isinstance(want, Want)
            assert want.place in ways, (recipe.trade, want)
            assert want.zone in ('front', 'work', 'any'), (recipe.trade, want)


def test_recipes_are_found_by_the_trade_of_a_house(houses):
    for trade in TRADES:
        spec = houses[trade][0][0]
        assert recipe_for(spec) is RECIPES[trade]
        assert tavern_recipe(spec) is None and lodging_recipe(spec) is None
    tavern = houses['tavern'][0][0]
    assert recipe_for(tavern) is None
    assert tavern_recipe(tavern) is TAVERN and lodging_recipe(tavern) is LODGING


def test_a_house_with_no_trade_has_no_recipe(town):
    plain = next(b for b in town.buildings if not b.house.trade)
    assert recipe_for(plain) is None and tavern_recipe(plain) is None and lodging_recipe(plain) is None


def test_the_front_zone_is_the_strip_along_the_street_wall(houses):
    spec, plan, _ = houses['bakery'][0]
    rooms = plan.rooms_on(0)
    parts = zones(rooms)
    room, strip = parts['front'][0]
    assert room is rooms[0]
    assert strip.z1 == pytest.approx(room.rect.z1) and 1.5 - 1e-9 <= strip.depth <= 2.1 + 1e-9
    assert all(r.x0 >= room.rect.x0 - 1e-9 and r.x1 <= room.rect.x1 + 1e-9 for _, r in parts['front'][:1])
    assert set(parts) == {'front', 'work', 'any'}
    assert parts['any'] == [(r, r.rect) for r in rooms]


def test_the_work_zone_falls_back_to_the_entry_room_when_the_floor_is_one_room(houses):
    for _, plan, _ in houses['smithy']:
        rooms = plan.rooms_on(0)
        if len(rooms) == 1:
            parts = zones(rooms)
            assert parts['work'][0][0] is rooms[0]
            return
    pytest.skip('no one-room smithy in this town')


def test_a_trade_counter_has_tops_that_carry_goods_and_a_plain_table_has_one_flat_top():
    assert surfaces('shop_counter')
    (flat,) = surfaces('trestle_table')
    assert flat.y > 0.5
    x0, z0, x1, z1 = flat.rect
    assert x0 < x1 and z0 < z1


@pytest.mark.parametrize('trade', TRADES)
def test_the_planned_shops_of_a_trade_are_furnished_by_its_recipe_and_walkable(houses, trade):
    planned = houses[trade]
    assert planned, trade
    for spec, plan, done in planned:
        check(plan, done)
        tags = dict(done.tags)
        assert 'counter' in tags or 'work' in tags, spec.id
    counters = sum('counter' in dict(done.tags) for _, _, done in planned)
    works = sum('work' in dict(done.tags) for _, _, done in planned)
    assert counters >= 0.8 * len(planned), (trade, counters, len(planned))
    assert works >= 0.8 * len(planned), (trade, works, len(planned))


@pytest.mark.parametrize('trade', TRADES)
def test_the_work_piece_is_the_trades_own(houses, trade):
    spec, plan, done = houses[trade][0]
    tags = dict(done.tags)
    if 'work' in tags:
        assert tags['work'].name in {name for want in RECIPES[trade].wants for name in want.pieces}
        assert tags['work'].how == 'floor'


@pytest.mark.parametrize('trade', TRADES)
def test_a_shops_counter_stands_where_a_customer_reaches_it(houses, trade):
    for spec, plan, done in houses[trade]:
        counter = dict(done.tags).get('counter')
        if counter is None:
            continue
        grid = furnished_grid(plan, done, 0)
        reach = grid.reach(plan.entry(0))
        near = footprint(counter.name, counter.x, counter.z, counter.yaw, counter.scale).grown(1.2)
        assert reach.points(near), (spec.id, counter)


@pytest.mark.parametrize('trade', TRADES)
def test_goods_lie_on_the_pieces_of_the_shop(houses, trade):
    for _, _, done in houses[trade]:
        goods = [p for p in done.placements if p.name.startswith('good_') and p.room.startswith('ground')]
        assert all(p.how == 'top' and p.y > 0.3 for p in goods)
        if goods:
            return
    pytest.fail(f'no {trade} shop shows goods')


def test_the_upper_floors_of_a_shop_are_an_ordinary_dwelling(houses):
    for trade in TRADES:
        for _, plan, done in houses[trade]:
            upper = {r.id for r in plan.rooms if r.storey > 0}
            assert not {p.name for p in done.placements if p.room in upper} & {name for want in RECIPES[trade].wants for name in want.pieces
                                                                              if name.startswith(trade + '_')}


@pytest.mark.parametrize('trade', ['smithy', 'bakery'])
def test_a_hearth_trade_takes_the_fireplace_for_its_forge_or_oven(houses, trade):
    taken = [done.hearth_taken for _, _, done in houses[trade]]
    assert sum(taken) >= 0.8 * len(taken), (sum(taken), len(taken))
    wanted = {name for want in RECIPES[trade].wants for name in want.pieces}
    for _, _, done in houses[trade]:
        if done.hearth_taken:
            assert dict(done.tags)['work'].name in wanted


def test_a_trade_lays_its_own_floor_on_the_ground_floor_only(houses):
    spec, plan, _ = houses['smithy'][0]
    ground, upper = plan.rooms_on(0)[0], next(r for r in plan.rooms if r.storey > 0)
    assert floor_material(spec, ground) == RECIPES['smithy'].floor and RECIPES['smithy'].floor
    assert floor_material(spec, upper) is None
    plain = houses['tavern'][0][0]
    assert floor_material(plain, plan.rooms_on(0)[0]) is None


def test_the_shop_views_look_at_the_counter_and_the_work(houses):
    spec, plan, done = houses['bakery'][0]
    views = {v.name: v for v in trade_views(plan, done, [])}
    tags = dict(done.tags)
    assert 'shopfront' in views and 'counter' in tags
    target = views['shopfront'].target
    assert math.dist((target[0], target[2]), (tags['counter'].x, tags['counter'].z)) < 1e-6
    if 'work' in tags:
        work = views['workshop']
        assert math.dist((work.target[0], work.target[2]), (tags['work'].x, tags['work'].z)) < 1e-6
        eye = (work.eye[0], work.eye[2])
        grid = furnished_grid(plan, done, 0)
        assert grid.reach(plan.entry(0)).has(*eye, within=0.2)


def test_the_workshop_view_stands_clear_of_the_doors_and_the_stair(houses):
    for trade in TRADES:
        for spec, plan, done in houses[trade][:6]:
            view = next((v for v in trade_views(plan, done, []) if v.name == 'workshop'), None)
            if view is None:
                continue
            storey = plan.shell.storeys[0]
            eye = (view.eye[0], view.eye[2])
            for a in storey.apertures:
                if a.kind in ('door', 'arch_way'):
                    assert not plan.door_zone(storey, a).contains(*eye), (spec.id, a)
            if plan.stair is not None:
                assert not plan.stair.railed.contains(*eye), spec.id


def test_a_shop_hatch_is_a_window_to_the_furnisher_and_a_door_to_nobody():
    assert 'shop' in OPEN_SILLS and 'door' not in OPEN_SILLS


# Taverns


def test_a_tavern_has_a_bar_and_tables_with_seats(houses):
    taverns = houses['tavern']
    bars = [(spec, plan, done) for spec, plan, done in taverns if 'bar' in dict(done.tags)]
    assert len(bars) >= 0.9 * len(taverns), (len(bars), len(taverns))
    tabled = seated = 0
    for _, plan, done in bars:
        check(plan, done)
        names = [p.name for p in done.placements if p.room.startswith('ground')]
        has_table = any(n in ('trestle_table', 'round_table') for n in names)
        tabled += has_table
        seated += has_table and sum(SEATS.get(n, 0) for n in names) >= 2
    assert tabled >= 0.9 * len(bars), (tabled, len(bars))
    assert seated >= 0.7 * len(bars), (seated, len(bars))


def test_a_house_is_a_tavern_only_where_its_floor_can_seat_a_table(town):
    taverns = [b for b in town.buildings if b.house.trade == 'tavern']
    assert taverns
    assert all(b.house.width * b.house.depth >= TAVERN_FOOTPRINT for b in taverns)


def test_a_group_that_seats_nobody_is_taken_back(houses):
    spec, plan, _ = houses['tavern'][0]
    from openglcontext_towns.townhouse.furnisher import Furnisher
    f = Furnisher(plan, spec, 0)
    fill = _Fill(f, plan.rooms_on(0), TAVERN)
    start = fill.state()
    fill.run()
    assert fill.tags and f.placements
    fill.restore(start)
    assert not fill.tags and not f.placements and not fill.missed and not f.floors[0].taken


@pytest.mark.parametrize('trade', ['bakery', 'smithy'])
def test_the_stair_of_a_hearth_trade_keeps_off_the_floor_its_oven_stands_on(houses, trade):
    roomy = [plan for _, plan, _ in houses[trade] if plan.hearth is not None and plan.hearth.reach > COOK_REACH]
    assert len(roomy) >= 0.7 * len(houses[trade]), (len(roomy), len(houses[trade]))
    for plan in roomy:
        if plan.stair is not None:
            assert not plan.stair.approach.overlaps(plan.hearth.front)
            assert not plan.stair.rect.overlaps(plan.hearth.front)


def test_a_taverns_bar_is_a_long_counter_with_shelves_and_kegs_behind_it(houses):
    for _, _, done in houses['tavern']:
        bar = dict(done.tags).get('bar')
        if bar is None:
            continue
        assert bar.name in ('shop_counter_long', 'shop_counter')
        names = {p.name for p in done.placements if p.room.startswith('ground')}
        assert names & {'barrel_big', 'keg_on_cradle', 'cask_rack', 'bottle_rack', 'shelf_jars'}
        return
    pytest.fail('no tavern has a bar')


def test_a_tavern_takes_its_upper_rooms_for_lodging(houses):
    beds = {'bed_plain', 'bed_double', 'bed_fine', 'pallet_straw', 'trundle_bed'}
    let = 0
    for _, plan, done in houses['tavern']:
        upper = [r for r in plan.rooms if r.storey > 0 and r.kind in ('bedchamber', 'garret')]
        if upper and any(p.name in beds for p in done.placements if p.room in {r.id for r in upper}):
            let += 1
    assert let >= 1


@pytest.mark.parametrize('trade', [*TRADES, 'tavern'])
def test_the_shops_pass_the_walk_survey(town, hero_lib, houses, trade):
    for spec, _, _ in houses[trade]:
        assert examine(spec, town.seed, hero_lib).outcome == 'walkable', spec.id


@pytest.mark.parametrize('trade', [*TRADES, 'tavern'])
def test_a_house_of_a_trade_is_picked_by_name(town, hero_lib, trade):
    spec = pick(town, 0, hero_lib, trade)
    assert spec.house.trade == trade
    assert pick(town, 0, hero_lib, trade).id == spec.id


def test_a_trade_the_town_does_not_have_is_an_error(town, hero_lib):
    with pytest.raises(PlanError):
        pick(town, 0, hero_lib, 'cooper')
