"""The built inside of the demonstration house: floors, ceilings and the stair."""
import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream
from openglcontext_towns.townhouse.floorplan import plan_floors
from openglcontext_towns.townhouse.joinery import GROUND_FLAGS, build_room, lips_of
from openglcontext_towns.townhouse.shell import WALL, shell_of
from openglcontext_towns.townhouse.stairs import FLOOR


@pytest.fixture(scope='module')
def plan(town, spec, hero_lib):
    return plan_floors(spec, shell_of(spec, town.seed, hero_lib))


#: A merchant's house whose second storey is much lower than its ground storey: its stair arrives short of the entry end.
LIPPED = 'p421ba443d8c4'


@pytest.fixture(scope='module')
def lipped(town, hero_lib):
    spec = town.building(LIPPED)
    assert spec is not None
    return spec, plan_floors(spec, shell_of(spec, town.seed, hero_lib))


@pytest.fixture(scope='module')
def materials(hero_lib):
    if GROUND_FLAGS not in hero_lib:
        hero_lib.add(hero_lib['flagstone'].tinted(GROUND_FLAGS, (0.86, 0.8, 0.72), scale=3.2))
    return {n: hero_lib[n] for n in hero_lib._materials}


def faces(mesh):
    """Every triangle of ``mesh`` as its three corners, with the way it faces and its material."""
    for p in mesh.primitives:
        corners = np.asarray(p.attributes['POSITION'])[np.asarray(p.indices).reshape(-1, 3)]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        for c, n in zip(corners, normals):
            yield c, n, p.extras['material']


def room_mesh(plan, spec, materials, room):
    mesh = MeshBuilder(materials, cell=1.0)
    build_room(Frame(mesh, (0.0, 0.0, 0.0)), plan, spec, room, Stream(1, 'rooms'), 'plaster_cream')
    return mesh.mesh(room.id)


def covers(triangle, x, z):
    """Whether the triangle, seen from above, holds the point."""
    sides = []
    for k in range(3):
        a, b = triangle[k], triangle[(k + 1) % 3]
        sides.append((b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0]))
    return all(s >= -1e-9 for s in sides) or all(s <= 1e-9 for s in sides)


def test_a_stair_arriving_short_of_its_entry_end_has_floor_reaching_into_its_stairwell(lipped):
    _, plan = lipped
    assert lips_of(plan, 1)
    assert lips_of(plan, 0) == []


@pytest.mark.parametrize('storey', [1, 2])
def test_a_strip_of_floor_in_the_stairwell_is_seen_from_below(lipped, materials, storey):
    spec, plan = lipped
    below = [r for r in plan.rooms if r.storey == storey - 1]
    soffits = [c for room in below for c, n, _ in faces(room_mesh(plan, spec, materials, room))
               if n[1] < -0.99 and abs(c[0][1] - (plan.shell.storeys[storey].floor - FLOOR)) < 0.005]
    for lip in lips_of(plan, storey):
        x, z = lip.centre
        assert any(covers(c, x, z) for c in soffits), lip


def test_the_threshold_of_a_partition_doorway_is_wood(plan, spec, materials):
    partition = next(p for p in plan.partitions if p.door is not None)
    floor = plan.shell.storeys[partition.storey].floor
    along = sum(partition.door) / 2.0
    for side in (-0.02, 0.02):
        x, z = (partition.at + side, along) if partition.axis == 'x' else (along, partition.at + side)
        found = [(c[0][1], material) for room in plan.rooms if room.storey == partition.storey
                 for c, n, material in faces(room_mesh(plan, spec, materials, room))
                 if n[1] > 0.99 and abs(c[0][1] - floor) < 0.03 and covers(c, x, z)]
        height, material = max(found)
        assert not material.startswith('plaster'), (side, found)
        assert height - floor < 0.02


def test_a_closed_door_fills_its_opening_seen_from_inside(plan, spec, materials):
    storey = plan.shell.storeys[0]
    back = next(a for a in storey.apertures if a.kind == 'door' and a.side == 'B')
    found = [c[:, :2] for room in plan.rooms_on(0) for c, n, _ in faces(room_mesh(plan, spec, materials, room))
             if n[2] > 0.99 and abs(c[0][2] - storey.inner.z0) < 0.06]
    for x in np.linspace(back.lo - 0.008, back.hi + 0.008, 40):
        for y in np.linspace(storey.floor + 0.12, storey.base + back.head - 0.02, 12):
            assert any(holds(t, (x, y)) for t in found), (x, y)


def holds(triangle, point):
    """Whether a triangle of the plane holds a point."""
    sides = []
    for k in range(3):
        a, b = triangle[k], triangle[(k + 1) % 3]
        sides.append((b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]))
    return all(v >= -1e-9 for v in sides) or all(v <= 1e-9 for v in sides)


def test_a_rooms_floor_stops_at_the_walls_so_the_threshold_stone_lies_alone(plan, spec, materials):
    """The outside's door has a stone threshold level with the floor: a second surface through the wall would fight with it."""
    inner = plan.shell.storeys[0].inner
    for room in plan.rooms_on(0):
        for c, n, material in faces(room_mesh(plan, spec, materials, room)):
            if material == GROUND_FLAGS and n[1] > 0.99:
                assert c[:, 2].min() >= inner.z0 - 0.01 and c[:, 2].max() <= inner.z1 + 0.01, c


def test_the_plaster_of_a_room_stays_inside_the_wall_and_off_the_threshold(plan, spec, materials):
    """The doorway's reveal ends within the wall's thickness, and nothing of it lies level with the stone a walker crosses."""
    storey = plan.shell.storeys[0]
    inner = storey.inner
    for room in plan.rooms_on(0):
        for c, n, material in faces(room_mesh(plan, spec, materials, room)):
            if not material.startswith('plaster'):
                continue
            assert c[:, 2].min() >= inner.z0 - WALL + 0.05 and c[:, 2].max() <= inner.z1 + WALL - 0.05, c
            assert not (n[1] > 0.99 and abs(c[0][1] - storey.floor) < 0.005), c
