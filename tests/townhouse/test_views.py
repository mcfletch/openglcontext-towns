"""The cameras the document carries."""
import pytest

from opengl_towns.townhouse.assemble import build_townhouse, views_of
from opengl_towns.townhouse.floorplan import plan_floors
from opengl_towns.townhouse.footprints import footprint
from opengl_towns.townhouse.furnish import furnish
from opengl_towns.townhouse.shell import shell_of


@pytest.fixture(scope='module')
def house(town, spec, hero_lib):
    plan = plan_floors(spec, shell_of(spec, town.seed, hero_lib))
    furnished = furnish(spec, plan, town.seed)
    return plan, furnished, {v.name: v for v in views_of(plan, furnished)}


def test_every_room_has_a_camera(house):
    plan, _, views = house
    assert {'street', 'door', 'stair'} | {r.id for r in plan.rooms} <= set(views)


def test_no_room_camera_stands_against_a_piece_of_furniture(house):
    plan, furnished, views = house
    for room in plan.rooms:
        x, _, z = views[room.id].eye
        near = [p.name for p in furnished.placements if p.room == room.id and p.how == 'floor'
                and footprint(p.name, p.x, p.z, p.yaw, p.scale).grown(0.4).contains(x, z)]
        assert not near, (room.id, near)


def test_the_stair_is_one_mesh_so_each_rooms_lights_reach_all_of_it(town, spec, hero_lib):
    """A light of a zone reaches a whole mesh, so the underside of an upper flight is lit from the room below it."""
    house = build_townhouse(spec, hero_lib, town.seed)
    assert [n.name for n in house.nodes if n.name.startswith('stair')] == ['stair']


def test_no_camera_stands_against_a_partition_or_under_a_wall_shelf(town, hero_lib):
    """A shop of the town whose top floor is two narrow rooms."""
    building = town.building('p81453ce3030d')
    plan = plan_floors(building, shell_of(building, town.seed, hero_lib))
    furnished = furnish(building, plan, town.seed)
    views = {v.name: v for v in views_of(plan, furnished)}
    for room in plan.rooms:
        x, _, z = views[room.id].eye
        partition = plan.partition_on(room.storey)
        if partition is not None:
            assert not partition.footprint().grown(0.4).contains(x, z), (room.id, x, z)
        near = [p.name for p in furnished.placements if p.room == room.id and p.how in ('floor', 'hung')
                and footprint(p.name, p.x, p.z, p.yaw, p.scale).grown(0.2).contains(x, z)]
        assert not near, (room.id, near)
