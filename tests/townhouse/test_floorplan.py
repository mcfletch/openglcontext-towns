"""The floor planner, on the demonstration house and on a spread of the town's houses."""
import pytest

from openglcontext_towns.townhouse.floorplan import (
    DOORSTEP,
    LEAST_HEADROOM,
    PlanError,
    TooTight,
    door_landing,
    front_door_leaf,
    plan_floors,
    plan_house,
)
from openglcontext_towns.townhouse.newel import NEWEL_SIZE, Newel
from openglcontext_towns.townhouse.shell import shell_of
from openglcontext_towns.townhouse.stairs import headroom


@pytest.fixture(scope='module')
def plan(town, spec, hero_lib):
    return plan_floors(spec, shell_of(spec, town.seed, hero_lib))


@pytest.fixture(scope='module')
def sample(town, hero_lib):
    """Every twentieth building of the town, planned; the ones that cannot be are given as their reason."""
    found = []
    for b in town.buildings[::20]:
        try:
            found.append((b, plan_floors(b, shell_of(b, town.seed, hero_lib))))
        except PlanError as err:
            found.append((b, err))
    return found


def check(plan):
    """What every plan holds to."""
    shell = plan.shell
    if len(shell.storeys) > 1:
        assert plan.stair is not None
        rises = [b.floor - a.floor for a, b in zip(shell.storeys, shell.storeys[1:])]
        top = shell.storeys[-1]
        if isinstance(plan.stair, Newel):
            assert plan.stair.headroom(rises, top.ceiling - top.floor) >= LEAST_HEADROOM
        else:
            assert headroom(plan.stair, rises, top.ceiling - top.floor) >= LEAST_HEADROOM
        assert shell.storeys[0].inner.holds(plan.stair.rect)
        leaf = front_door_leaf(shell)
        assert leaf is None or not plan.stair.railed.overlaps(leaf)
    for storey in shell.storeys:
        rooms = plan.rooms_on(storey.index)
        assert rooms, storey.index
        reach = plan.grid(storey.index).reach(plan.entry(storey.index))
        for room in rooms:
            assert reach.area(room.rect) >= 0.8, (room.id, reach.area(room.rect))
        if plan.stair is not None:
            for lane in ('up', 'down'):
                assert reach.has(*plan.stair.entry(lane), within=0.15), (storey.index, lane)
        for partition in plan.partitions_on(storey.index):
            for side in partition.ends():
                for a in storey.on(side):
                    # the walls of a carriage passage stand at the edges of its arches
                    if a.kind != 'arch_way':
                        assert not a.lo - 0.1 < partition.at < a.hi + 0.1, (side, a)
            if plan.stair is not None:
                assert partition.door is None or not partition.doorway().overlaps(plan.stair.rect)
                assert not partition.footprint().overlaps(plan.stair.approach)
        for a in storey.apertures:
            if a.kind == 'door':
                assert reach.has(*door_landing(storey, a), within=0.15), a


def test_the_demonstration_house_has_a_plan(plan):
    check(plan)


def test_it_has_a_kitchen_with_the_hearth_on_the_ground_and_a_bed_above(plan):
    kitchen = next(r for r in plan.rooms_on(0) if r.kind == 'kitchen')
    assert plan.hearth is not None and plan.hearth.side == plan.shell.chimney_side
    assert kitchen.rect.overlaps(plan.hearth.rect, margin=0.2)
    assert any(r.kind == 'bedchamber' for r in plan.rooms if r.storey > 0)


def test_room_names_are_unique(plan):
    assert len({r.id for r in plan.rooms}) == len(plan.rooms)


def test_the_stair_keeps_off_the_hearth(plan):
    assert not plan.stair.rect.overlaps(plan.hearth.rect, margin=0.3)


def test_every_planned_house_holds_to_the_rules(sample):
    for b, plan in sample:
        if not isinstance(plan, PlanError):
            try:
                check(plan)
            except AssertionError as err:
                raise AssertionError(f'{b.id}: {err}') from err


def test_most_houses_can_be_planned(sample):
    failed = [(b.id, str(p)) for b, p in sample if isinstance(p, PlanError)]
    assert len(failed) <= len(sample) / 3, failed


def test_the_hearth_keeps_clear_of_the_doors(town, hero_lib):
    """A fireplace beside the front door puts its hood where a walker comes in."""
    spec = town.building('pe31a0be0fdf0')
    plan = plan_floors(spec, shell_of(spec, town.seed, hero_lib))
    ground = plan.shell.storeys[0]
    for a in ground.apertures:
        if a.kind == 'door' and plan.hearth is not None:
            assert not plan.door_zone(ground, a).overlaps(plan.hearth.rect), a
    assert plan.grid(0).free(*plan.entry(0))


@pytest.mark.parametrize('building, storeys', [
    ('p68bd64d7b218', 2),
    ('p4ffcc21153c6', 2),
    ('p52605bb82b09', 3),
    ('p02a7d8ce061e', 3),
])
def test_a_house_too_small_for_the_half_turn_stair_has_a_newel_stair(town, hero_lib, building, storeys):
    plan = plan_house(town.building(building), town.seed, hero_lib)
    assert isinstance(plan.stair, Newel) and plan.stair.size == NEWEL_SIZE
    assert len(plan.shell.storeys) == storeys
    check(plan)


@pytest.mark.parametrize('building', ['p3e09aa4d76ef', 'p0d15453b92b4'])
def test_a_house_too_narrow_for_a_stair_and_two_doors_is_planned_without_the_back_door(town, hero_lib, building):
    spec = town.building(building)
    with pytest.raises(TooTight):
        plan_floors(spec, shell_of(spec, town.seed, hero_lib))
    plan = plan_house(spec, town.seed, hero_lib)
    assert plan.shell.no_back_door
    assert not [a for a in plan.shell.storeys[0].on('B') if a.kind not in ('window', 'oriel')]
    check(plan)


def test_a_house_with_a_door_in_each_wall_keeps_its_back_door_where_it_is_planned_with_it(town, hero_lib, spec):
    plan = plan_house(spec, town.seed, hero_lib)
    assert not plan.shell.no_back_door
    assert plan.shell.storeys[0].on('B')


def test_a_house_with_no_plan_for_another_reason_is_not_built_twice(town, hero_lib):
    with pytest.raises(PlanError) as err:
        plan_house(town.building('p0028f81ac8b5'), town.seed, hero_lib)
    assert not isinstance(err.value, TooTight)


@pytest.mark.parametrize('building', ['p44a213c3264c', 'p22074deaf4b7'])
def test_a_house_whose_ground_floor_stands_behind_an_arcade_is_planned_from_its_door(town, hero_lib, building):
    plan = plan_house(town.building(building), town.seed, hero_lib)
    ground = plan.shell.storeys[0]
    assert ground.front < -1.0
    x, z = plan.entry(0)
    assert z == pytest.approx(ground.inner.z1 - DOORSTEP)
    leaf = front_door_leaf(plan.shell)
    assert leaf is not None and leaf.z1 == pytest.approx(ground.front) and leaf.z0 == pytest.approx(ground.front - 1.12)
    assert plan.grid(0).free(x, z)
    check(plan)


def test_a_hovel_gives_up_its_fireplace_where_the_front_door_cannot_be_reached_round_it(town, hero_lib):
    spec = town.building('p756452690c9f')
    shell = shell_of(spec, town.seed, hero_lib)
    assert shell.chimney_side is not None
    plan = plan_floors(spec, shell)
    assert plan.hearth is None and plan.stair is None
    check(plan)


def test_a_shops_hatch_keeps_no_floor_before_it_for_the_stair_or_the_hearth(town, hero_lib):
    from openglcontext_towns.townhouse.floorplan import door_zone
    from openglcontext_towns.townhouse.shell import OPEN_SILLS

    assert 'shop' in OPEN_SILLS and 'door' not in OPEN_SILLS
    over = hatches = 0
    for b in town.buildings:
        if b.kind != 'shop':
            continue
        try:
            plan = plan_house(b, town.seed, hero_lib)
        except PlanError:
            continue
        ground = plan.shell.storeys[0]
        for a in ground.apertures:
            if a.kind != 'shop':
                continue
            hatches += 1
            zone = door_zone(ground, a)
            over += (plan.stair is not None and plan.stair.railed.overlaps(zone)) or (plan.hearth is not None and plan.hearth.rect.overlaps(zone))
        check(plan)
    assert hatches
    assert over > 0, (over, hatches)
