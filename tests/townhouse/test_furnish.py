"""The furnisher: what each room gets, and that nothing it places is in the way."""
import pytest

from openglcontext_towns.townhouse.floorplan import PlanError, plan_floors
from openglcontext_towns.townhouse.footprints import footprint, size_of
from openglcontext_towns.townhouse.furnish import furnish, wing_furnished
from openglcontext_towns.townhouse.furnisher import OPEN_SILLS
from openglcontext_towns.townhouse.shell import shell_of

BEDS = {'bed_plain', 'bed_double', 'bed_fine', 'pallet_straw', 'trundle_bed'}


@pytest.fixture(scope='module')
def plan(town, spec, hero_lib):
    return plan_floors(spec, shell_of(spec, town.seed, hero_lib))


@pytest.fixture(scope='module')
def done(town, spec, plan):
    return furnish(spec, plan, town.seed)


@pytest.fixture(scope='module')
def sample(town, hero_lib):
    found = []
    for b in town.buildings[::20]:
        try:
            plan = plan_floors(b, shell_of(b, town.seed, hero_lib))
        except PlanError:
            continue
        found.append((b, plan, furnish(b, plan, town.seed)))
    return found


def check(plan, done):
    """What every furnished house holds to, and its cross wing's rooms, which are furnished as a house of their own."""
    own = [p for p in done.placements if not p.room.startswith('wing-')]
    solid = [p for p in own if p.solid]
    for storey in plan.shell.storeys:
        rooms = {r.id: r for r in plan.rooms_on(storey.index)}
        here = [p for p in solid if p.room in rooms]
        rects = [(p, footprint(p.name, p.x, p.z, p.yaw, p.scale)) for p in here]
        for i, (p, r) in enumerate(rects):
            assert rooms[p.room].rect.holds(r), p
            for q, s in rects[i + 1:]:
                assert not r.overlaps(s), (p, q)
            if plan.stair is not None:
                assert not r.overlaps(plan.stair.rect) and not r.overlaps(plan.stair.approach), p
            for partition in plan.partitions_on(storey.index):
                if partition.door is not None:
                    assert not r.overlaps(partition.doorway(0.6)) and not r.overlaps(partition.leaf()), p
            for a in storey.apertures:
                if a.kind not in OPEN_SILLS:
                    assert not r.overlaps(plan.door_zone(storey, a)), (p, a)
                    continue
                inner = storey.inner
                away = {'F': inner.z1 - r.z1, 'B': r.z0 - inner.z0, 'L': r.x0 - inner.x0, 'R': inner.x1 - r.x1}[a.side]
                lo, hi = (r.x0, r.x1) if a.side in 'FB' else (r.z0, r.z1)
                if away < 0.25 and lo < a.hi and hi > a.lo:
                    top = size_of(p.name, p.scale)[4]
                    assert top <= a.sill - (storey.floor - storey.base) + 0.12, (p, a)
        grid = plan.grid(storey.index)
        for _, r in rects:
            grid.block(r)
        reach = grid.reach(plan.entry(storey.index))
        for room in rooms.values():
            assert reach.area(room.rect) >= 0.5, (room.id, reach.area(room.rect))
        if plan.stair is not None:
            for lane in ('up', 'down'):
                assert reach.has(*plan.stair.entry(lane), within=0.15), (storey.index, lane)
    for p in own:
        storey = plan.shell.storeys[next(r.storey for r in plan.rooms if r.id == p.room)]
        assert p.y + size_of(p.name, p.scale)[4] <= storey.ceiling + 0.02, p
    if plan.wing is not None:
        check(plan.wing, wing_furnished(plan, done))


def test_the_demonstration_house_is_furnished_and_walkable(plan, done):
    check(plan, done)


def test_every_room_has_things_in_it_and_a_light(plan, done):
    for room in plan.rooms:
        assert len([p for p in done.placements if p.room == room.id]) >= 3, room.id
        assert any(light.room == room.id for light in done.lights), room.id


def test_a_kitchen_has_a_table_and_fire_irons_and_a_bedchamber_a_bed(plan, done):
    names = {r.id: {p.name for p in done.placements if p.room == r.id} for r in plan.rooms}
    for room in plan.rooms:
        if room.kind == 'kitchen':
            assert names[room.id] & {'trestle_table', 'round_table', 'prep_table'}
            assert 'firedogs' in names[room.id]
        if room.kind == 'bedchamber':
            assert names[room.id] & BEDS


def test_there_is_a_firelight_in_the_hearth(plan, done):
    assert any(plan.hearth.rect.grown(0.1).contains(light.x, light.z) and light.y < 1.2 for light in done.lights)


def test_the_same_house_is_furnished_the_same_way(town, spec, plan, done):
    assert furnish(spec, plan, town.seed) == done


def test_every_house_of_the_sample_is_walkable_once_furnished(sample):
    for b, plan, done in sample:
        try:
            check(plan, done)
        except AssertionError as err:
            raise AssertionError(f'{b.id}: {err}') from err
