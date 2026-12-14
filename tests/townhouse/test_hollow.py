"""A house built hollow: its openings are see-through from both sides, for a house whose inside is built too."""
import math
from dataclasses import replace

import numpy as np
import pytest

from openglcontext_towns.frame import Frame
from openglcontext_towns.house import HouseSpec, build_house
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.parts import DOOR_REVEAL, Opening, WallFrame, door, window
from openglcontext_towns.rng import Stream

SPEC = HouseSpec(width=6.5, depth=5.5, storeys=(2.8, 2.4), jetty=(0.0, 0.4), shop=True, door_x=0.1, door_ajar=1.15,
                 open_windows=1.0, facade='timber', ground='plaster', ivy=0.0, pots=0.0)


def build(hero_lib, hollow, spec=SPEC):
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=2.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0))
    frame.hollow = hollow
    frame.openings = []
    build_house(frame, spec, Stream(1, 'h'))
    return mesh.mesh('house'), frame.openings


def materials(mesh):
    return {p.extras['material'] for p in mesh.primitives}


def test_a_house_is_not_hollow_unless_asked(hero_lib):
    assert Frame(MeshBuilder({}), (0.0, 0.0, 0.0)).hollow is False
    assert {'interior', 'plain_dark', 'glass'} <= materials(build(hero_lib, False)[0])


def test_a_hollow_house_has_no_dark_backing_and_clear_glass(hero_lib):
    found = materials(build(hero_lib, True)[0])
    assert not found & {'interior', 'plain_dark', 'opening_dark', 'glass', 'curtain'}
    assert 'glass_clear' in found


def test_a_hollow_house_records_the_same_openings(hero_lib):
    assert build(hero_lib, True)[1] == build(hero_lib, False)[1]


def triangles_in(mesh, low, high, skip=()):
    """The triangles of ``mesh`` whose middle is inside the box."""
    found = []
    for p in mesh.primitives:
        if p.extras['material'] in skip:
            continue
        corners = np.asarray(p.attributes['POSITION'])[np.asarray(p.indices).reshape(-1, 3)]
        middle = corners.mean(axis=1)
        inside = np.all((middle > low) & (middle < high), axis=1)
        found.extend(corners[inside])
    return found


@pytest.mark.parametrize('ajar', [1.15])
def test_the_open_front_door_leaves_a_way_through(hero_lib, ajar):
    """The leaf and the lining leave 0.74 m clear from the threshold to 1.95 m: a walker is 0.6 m wide and 1.8 m tall."""
    mesh, openings = build(hero_lib, True)
    door = next(o for wall, storey, found in openings if wall == 'F' and storey == 0 for o in found if o.kind == 'door')
    middle = (door.s0 + door.s1) / 2.0 + 0.03
    low = np.array([middle - 0.37, 0.14, -0.6])
    high = np.array([middle + 0.37, 1.95, 0.45])
    assert triangles_in(mesh, low, high) == []


def test_the_doorstep_is_no_higher_than_the_floor_inside(hero_lib):
    mesh, openings = build(hero_lib, True)
    door = next(o for wall, storey, found in openings if wall == 'F' and storey == 0 for o in found if o.kind == 'door')
    low = np.array([door.s0 + 0.1, 0.085, 0.02])
    high = np.array([door.s1 - 0.1, 0.5, 0.9])
    assert triangles_in(mesh, low, high) == []


def test_the_plain_build_is_unchanged_by_the_option(hero_lib):
    spec = replace(SPEC, door_ajar=0.0)
    first, second = build(hero_lib, False, spec)[0], build(hero_lib, False, spec)[0]
    assert [len(p.indices) for p in first.primitives] == [len(p.indices) for p in second.primitives]


@pytest.mark.parametrize('ajar', [0.0, 1.15])
def test_no_light_comes_between_the_planks_of_a_see_through_door(hero_lib, ajar):
    """Looking square at the leaf, wood is in the way everywhere across it."""
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=2.0)
    frame = Frame(mesh, (0.0, 0.0, 0.0))
    door(frame, WallFrame((0.0, 0.0, 0.0), (1, 0, 0)), Opening(0.0, 0.0, 1.0, 2.0, 'door'), door_mat='door_oak', iron='iron',
         frame_mat='oak_dark', stone='stone_step', ajar=ajar, see_through=True)
    leaf = [p for p in mesh.mesh('door').primitives if p.extras['material'] == 'door_oak']
    assert len(leaf) == 1
    corners = np.asarray(leaf[0].attributes['POSITION'])[np.asarray(leaf[0].indices).reshape(-1, 3)]
    # the leaf's own coordinates: across it from its hinge, and up
    swing = ajar * math.pi / 2.0
    across = np.array([math.cos(swing), 0.0, -math.sin(swing)])
    hinge = np.array([0.07, 0.0, -DOOR_REVEAL + 0.06])
    flat = np.stack([(corners - hinge) @ across, corners[..., 1]], axis=-1)
    for s in np.arange(0.003, 0.857, 0.002):
        assert any(holds(t, (s, 0.7)) for t in flat), s


def holds(triangle, point):
    """Whether a triangle of the plane holds a point."""
    sides = []
    for k in range(3):
        a, b = triangle[k], triangle[(k + 1) % 3]
        sides.append((b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]))
    area = (triangle[1][0] - triangle[0][0]) * (triangle[2][1] - triangle[0][1]) - (triangle[1][1] - triangle[0][1]) * (triangle[2][0] - triangle[0][0])
    return abs(area) > 1e-9 and (all(v >= -1e-9 for v in sides) or all(v <= 1e-9 for v in sides))


def test_the_stain_under_a_see_through_window_stops_at_the_foot_of_its_wall(hero_lib):
    """Below a jettied storey's wall is open air, where a walker comes to the door."""
    mesh = MeshBuilder({n: hero_lib[n] for n in hero_lib._materials}, cell=2.0)
    window(Frame(mesh, (0.0, 0.0, 0.0)), WallFrame((0.0, 2.8, 0.7), (1, 0, 0)), Opening(0.5, 0.8, 1.4, 1.8), Stream(1, 'w'),
           frame_mat='oak_dark', glass='glass', see_through=True)
    stain = next(p for p in mesh.mesh('window').primitives if p.extras['material'] == 'stain')
    assert np.asarray(stain.attributes['POSITION'])[:, 1].min() >= 2.8 - 1e-5
