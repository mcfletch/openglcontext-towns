"""Cross wings: a doorway from the main block into the wing on every storey, the wing's rooms and their furniture."""
import math
from dataclasses import replace

import pytest

pytest.importorskip('pyjoltphysics')

from openglcontext_towns.compose import wing_layout  # noqa: E402 after the engine's physics is known to be there
from openglcontext_towns.townhouse.assemble import build_townhouse, wing_rooms  # noqa: E402
from openglcontext_towns.townhouse.floorplan import PlanError, plan_house  # noqa: E402
from openglcontext_towns.townhouse.footprints import footprint  # noqa: E402
from openglcontext_towns.townhouse.furnish import furnish, wing_furnished  # noqa: E402
from openglcontext_towns.townhouse.shell import Wing, interior_house, shell_of  # noqa: E402
from openglcontext_towns.townhouse.walkcheck import walk_house  # noqa: E402

from .test_furnish import check  # noqa: E402

WINGED = 'p6dbefedd8afe'


@pytest.fixture(scope='module')
def winged(town):
    return [b for b in town.buildings if b.house.cross_wing > 0.0 and b.house.cross_wing_proj >= 0.8 and b.house.arch is None]


@pytest.fixture(scope='module')
def planned(town, hero_lib, winged):
    found = []
    for b in winged:
        try:
            plan = plan_house(b, town.seed, hero_lib)
        except PlanError:
            continue
        if plan.wing is not None:
            found.append((b, plan, furnish(b, plan, town.seed)))
    return found


def test_most_houses_with_a_cross_wing_have_a_room_in_it(winged, planned):
    assert winged
    assert len(planned) >= 0.7 * len(winged), (len(planned), len(winged))


def test_a_wing_without_a_doorway_has_no_inside(town, hero_lib):
    spec = town.building(WINGED)
    assert shell_of(spec, town.seed, hero_lib, wing=False).annex is None
    assert shell_of(spec, town.seed, hero_lib).annex is not None


def test_the_main_block_has_a_doorway_into_the_wing_on_every_storey(planned):
    for spec, plan, _ in planned:
        lo, hi = plan.shell.wing
        for storey in plan.shell.storeys:
            doorways = [a for a in storey.on('F') if a.kind == 'wing_door']
            assert len(doorways) == 1, (spec.id, storey.index)
            assert lo < doorways[0].lo and doorways[0].hi < hi, (spec.id, storey.index)
        assert plan.shell.front_door.kind == 'door'


def test_the_wing_has_a_room_on_each_storey_with_the_doorway_for_its_front_door(planned):
    for spec, plan, _ in planned:
        assert [r.storey for r in plan.wing.rooms] == list(range(len(plan.shell.storeys))), spec.id
        assert len({r.id for r in plan.wing.rooms}) == len(plan.wing.rooms)
        for storey in plan.wing.shell.storeys:
            assert [a.kind for a in storey.on('F')] == ['door'], (spec.id, storey.index)
        assert plan.wing.shell.leafless and plan.wing.stair is None


def test_the_rooms_of_a_wing_stand_in_front_of_the_main_blocks_wall_and_inside_the_wings_span(planned):
    for spec, plan, _ in planned:
        lo, hi = plan.shell.wing
        for room in wing_rooms(plan):
            storey = plan.shell.storeys[room.storey]
            assert lo <= room.rect.x0 and room.rect.x1 <= hi, (spec.id, room.id)
            assert room.rect.z0 == pytest.approx(storey.front), (spec.id, room.id)
            assert room.rect.z1 <= storey.front + plan.shell.wing_proj, (spec.id, room.id)


def test_the_wing_is_furnished_as_a_house_of_its_own(planned):
    furnished = rooms = 0
    for spec, plan, done in planned:
        check(plan, done)
        for room in plan.wing.rooms:
            rooms += 1
            furnished += len([p for p in done.placements if p.room == f'wing-{room.id}']) >= 3
            assert any(light.room == f'wing-{room.id}' for light in done.lights), (spec.id, room.id)
    assert furnished >= 0.95 * rooms, (furnished, rooms)


def test_a_furnishing_of_the_wing_stands_inside_the_wing_in_the_main_blocks_coordinates(planned):
    for spec, plan, done in planned[:10]:
        lo, hi = plan.shell.wing
        rooms = {r.id: r for r in wing_rooms(plan)}
        for p in done.placements:
            if p.room.startswith('wing-') and p.solid:
                assert rooms[p.room].rect.holds(footprint(p.name, p.x, p.z, p.yaw, p.scale)), (spec.id, p)


def test_the_wings_furnishings_come_back_to_where_the_wing_furnisher_put_them(planned):
    spec, plan, done = planned[0]
    again = wing_furnished(plan, done)
    assert again.placements
    wing = plan.shell.annex
    for p in again.placements:
        storey = next(r.storey for r in plan.wing.rooms if r.id == p.room)
        moved = next(q for q in done.placements if q.room == f'wing-{p.room}' and q.name == p.name and q.y == p.y
                     and wing.point(storey, p.x, p.z) == pytest.approx((q.x, q.z)))
        assert moved.yaw == pytest.approx(p.yaw + math.pi)


def test_the_turn_between_the_wings_floor_and_the_main_blocks_comes_back_where_it_started():
    wing = Wing(None, 6.0, (0.0, 0.5))  # type: ignore[arg-type]  # only the mapping is under test
    for storey in (0, 1):
        x, z = wing.point(storey, 1.25, -0.75)
        assert wing.inverse(storey, x, z) == pytest.approx((1.25, -0.75))
    assert wing.point(1, 1.0, 2.0) == pytest.approx((5.0, -1.5))


def test_the_exterior_of_a_house_with_no_inside_is_unchanged_by_its_wing(town):
    spec = town.building(WINGED).house
    plain = wing_layout(spec)
    assert plain is not None and plain[0].wing_door is None and plain[1].wing_door is None
    inside = wing_layout(interior_house(spec))
    assert inside is not None and inside[0].wing_door is not None and inside[1].wing_door is None


def test_a_doorway_is_made_only_where_the_house_has_neither_an_arch_nor_an_arcade(town):
    spec = interior_house(town.building(WINGED).house)
    assert wing_layout(replace(spec, arch=0.5))[0].wing_door is None
    assert wing_layout(replace(spec, arcade=True))[0].wing_door is None


def test_the_wing_is_walked_into_from_the_main_block_on_every_storey(town, hero_lib, tmp_path):
    house = build_townhouse(town.building(WINGED), hero_lib, town.seed)
    path = tmp_path / 'wing.glb'
    house.write(path)
    assert any(v.name.startswith('wing-') for v in house.views)
    walk = walk_house(path, house.plan, house.furnished)
    assert walk.ok, walk.report()
    arrived = {leg.name for leg in walk.legs}
    assert {f'wing-{room.id}' for room in house.plan.wing.rooms} <= arrived


def test_no_partition_or_its_door_stands_across_a_doorway_into_the_wing(planned):
    from openglcontext_towns.townhouse.floorplan import door_zone

    for spec, plan, _ in planned:
        for storey in plan.shell.storeys:
            zones = [door_zone(storey, a) for a in storey.on('F') if a.kind == 'wing_door']
            for partition in plan.partitions_on(storey.index):
                for zone in zones:
                    assert not partition.leaf().overlaps(zone), (spec.id, storey.index, 'leaf')
                    assert not partition.footprint().overlaps(zone), (spec.id, storey.index, 'wall')


def test_every_room_of_a_wing_has_floor_to_stand_on(planned):
    from openglcontext_towns.townhouse.furnish import furnished_grid

    for spec, plan, furnished in planned:
        inside, own = plan.wing, wing_furnished(plan, furnished)
        for storey in inside.shell.storeys:
            reach = furnished_grid(inside, own, storey.index).reach(inside.entry(storey.index))
            for room in inside.rooms_on(storey.index):
                assert reach.area(room.rect) >= 0.8, (spec.id, room.id)



def _exterior_triangles(house, tmp_path):
    """The exterior's triangles of ``house`` as read back from its glb, an array of shape (n, 3, 3)."""
    import json
    import struct

    import numpy as np

    path = tmp_path / 'house.glb'
    house.write(path)
    blob = path.read_bytes()
    size = struct.unpack('<I', blob[12:16])[0]
    document, data = json.loads(blob[20:20 + size]), blob[20 + size + 8:]
    node = next(n for n in document['nodes'] if n.get('name') == 'exterior')
    found = []
    for primitive in document['meshes'][node['mesh']]['primitives']:
        views = []
        for accessor, width in ((primitive['attributes']['POSITION'], 3), (primitive['indices'], 1)):
            accessor = document['accessors'][accessor]
            view = document['bufferViews'][accessor['bufferView']]
            kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[accessor['componentType']]
            views.append(np.frombuffer(data, kind, accessor['count'] * width, view.get('byteOffset', 0) + accessor.get('byteOffset', 0)))
        points, indices = views[0].reshape(-1, 3), views[1].reshape(-1, 3)
        found.append(points[indices])
    return np.concatenate(found)


def test_nothing_of_the_exterior_stands_in_the_clear_opening_of_a_doorway_into_the_wing(hero_lib, tmp_path):
    """A stray face at the head of the doorway through a jettied wall is a ceiling the controller bumps its head on."""
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.town import Town

    town = Town(sample_plan(seed=9, style='english'))
    house = build_townhouse(town.building('paf8777329489'), hero_lib, town.seed)
    triangles = _exterior_triangles(house, tmp_path)
    shell = house.plan.shell
    for storey in shell.storeys:
        for a in storey.on('F'):
            if a.kind != 'wing_door':
                continue
            lo, hi = a.lo + 0.1, a.hi - 0.1
            y0, y1 = storey.floor + 0.05, storey.base + a.head - 0.1
            low, high = triangles.min(axis=1), triangles.max(axis=1)
            inside = ((low[:, 0] < hi) & (high[:, 0] > lo) & (low[:, 1] > y0) & (high[:, 1] < y1)
                      & (low[:, 2] < storey.front - 0.05) & (high[:, 2] > storey.inner.z1 + 0.01))
            assert not inside.any(), (storey.index, triangles[inside][:2].tolist())


@pytest.mark.parametrize(('style', 'seed', 'wing'), [('english', 9, 'paf8777329489'), ('english', 4, 'p5958619e58ee'), ('breton', 4, 'p28c8f6622516')])
def test_the_wing_is_walked_into_through_the_doorway_of_a_jettied_wall(style, seed, wing, hero_lib, tmp_path):
    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.town import Town

    town = Town(sample_plan(seed=seed, style=style))
    house = build_townhouse(town.building(wing), hero_lib, town.seed)
    path = tmp_path / 'wing.glb'
    house.write(path)
    walk = walk_house(path, house.plan, house.furnished)
    assert walk.ok, walk.report()
