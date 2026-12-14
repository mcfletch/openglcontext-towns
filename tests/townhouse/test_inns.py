"""Inns: the carriage passage through the ground floor, the rooms beside it and the guest rooms above."""
import pytest

pytest.importorskip('pyjoltphysics')

from openglcontext_towns.townhouse.assemble import build_townhouse  # noqa: E402 after the engine's physics is known to be there
from openglcontext_towns.townhouse.floorplan import PlanError, plan_house  # noqa: E402
from openglcontext_towns.townhouse.footprints import footprint  # noqa: E402
from openglcontext_towns.townhouse.furnish import furnish  # noqa: E402
from openglcontext_towns.townhouse.walkcheck import walk_house  # noqa: E402

from .test_furnish import check  # noqa: E402

INN = 'p1c79828b0ce2'


@pytest.fixture(scope='module')
def archways(town):
    return [b for b in town.buildings if b.kind == 'inn' and b.house.arch is not None]


@pytest.fixture(scope='module')
def inns(town, hero_lib, archways):
    found = []
    for b in archways:
        try:
            plan = plan_house(b, town.seed, hero_lib)
        except PlanError:
            continue
        found.append((b, plan, furnish(b, plan, town.seed)))
    return found


def test_most_inns_with_a_carriage_arch_have_a_plan(archways, inns):
    assert archways
    assert len(inns) >= 0.8 * len(archways), (len(inns), len(archways))


def test_the_passage_is_a_clear_room_from_arch_to_arch(inns):
    for spec, plan, done in inns:
        passage = next(r for r in plan.rooms_on(0) if r.kind == 'passage')
        ground = plan.shell.storeys[0]
        arch = next(a for a in ground.on('F') if a.kind == 'arch_way')
        assert (passage.rect.x0, passage.rect.x1) == pytest.approx((arch.lo, arch.hi))
        assert (passage.rect.z0, passage.rect.z1) == pytest.approx((ground.inner.z0, ground.inner.z1))
        storey = {r.id: r.storey for r in plan.rooms}
        for p in done.placements:
            if p.solid and storey[p.room] == 0:
                assert not footprint(p.name, p.x, p.z, p.yaw, p.scale).overlaps(passage.rect), (spec.id, p)
        if plan.stair is not None:
            assert not plan.stair.railed.overlaps(passage.rect)


def test_each_ground_floor_room_has_a_door_from_the_passage(inns):
    for spec, plan, _ in inns:
        rooms = [r for r in plan.rooms_on(0) if r.kind != 'passage']
        passage = next(r for r in plan.rooms_on(0) if r.kind == 'passage')
        assert {r.kind for r in rooms} >= {'taproom'}
        for room in rooms:
            doors = [p for p, _ in plan.walls_of(room) if p.door is not None and any(q is p for q, _ in plan.walls_of(passage))]
            assert doors, (spec.id, room.id)


def test_every_guest_room_has_a_door_onto_the_gallery(inns):
    for spec, plan, _ in inns:
        for storey in range(1, len(plan.shell.storeys)):
            rooms = plan.rooms_on(storey)
            gallery = [r for r in rooms if r.kind == 'gallery']
            guests = [r for r in rooms if r.kind == 'guest']
            if not guests:
                assert [r.kind for r in rooms] == ['garret'], (spec.id, storey)
                continue
            assert len(gallery) == 1
            shared = {id(p) for p, _ in plan.walls_of(gallery[0])}
            for room in guests:
                assert any(p.door is not None and id(p) in shared for p, _ in plan.walls_of(room)), (spec.id, room.id)


def test_a_furnished_inn_holds_to_the_rules_of_every_house(inns):
    for _, plan, done in inns[:12]:
        check(plan, done)


def test_an_inn_has_a_taproom_with_a_bar_and_beds_above(inns):
    barred = beds = 0
    for _, _, done in inns:
        barred += 'bar' in dict(done.tags)
        beds += sum(1 for p in done.placements if p.room.startswith(('first-guest', 'second-garret')) and 'bed' in p.name or p.name == 'pallet_straw')
    assert barred >= 0.8 * len(inns), (barred, len(inns))
    assert beds >= 2 * len(inns)


#: An inn whose barrels stood in the arch, one whose outside stair crossed it, and one that is the same plan in the breton town, whose
#: newel stair is climbed on a line other than the first.
WALKED = [('fantasy', INN), ('fantasy', 'p3289809895a4'), ('fantasy', 'p618904f4b26f'), ('breton', 'p43da23ba8d68')]


@pytest.mark.parametrize(('style', 'inn'), WALKED)
def test_the_passage_is_walked_from_the_street_to_the_yard_and_every_room_of_the_inn(style, inn, hero_lib, tmp_path):
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.town import Town

    town = Town(sample_plan(style=style))
    house = build_townhouse(town.building(inn), hero_lib, town.seed)
    path = tmp_path / 'inn.glb'
    house.write(path)
    walk = walk_house(path, house.plan, house.furnished)
    assert walk.ok, walk.report()
    arrived = {leg.name for leg in walk.legs}
    assert {room.id for room in house.plan.rooms} <= arrived
    assert 'through the carriage passage to the yard' in arrived
