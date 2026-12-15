"""Every front door of the gate lane opens onto ground at its sill, up the climbing way as much as on the flat."""
import numpy as np
import pytest

from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane.scene import PAVING_LIFT, LaneScene
from openglcontext_towns.herotown.site import make_site

#: How far the ground at a doorstep may stand above or below the sill, metres: the gutter and the grade across a door.
STEP = 0.12


@pytest.fixture(scope='module')
def scene(textures):
    return LaneScene(gl.plan_gatelane(7), textures, make_site(7), crop_size=64)


def triangles_of(mesh):
    """A mesh's triangles (n, 3, 3)."""
    return np.concatenate([p.attributes['POSITION'][np.asarray(p.indices).reshape(-1, 3)] for p in mesh.mesh().primitives])


@pytest.fixture(scope='module')
def underfoot(scene):
    """The triangles of the paving and of every doorstep."""
    mesh = scene.builder()
    scene.paving(mesh)
    for sector in gl.SECTORS:
        scene.ring_paving(mesh, sector)
    for house in scene.plan.houses:
        scene.doorstep(mesh, house)
    return triangles_of(mesh)


def drawn_at(triangles, x, z):
    """The height of the highest triangle over (x, z), or None."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v0, v1 = (b - a)[:, [0, 2]], (c - a)[:, [0, 2]]
    v2 = np.array((x, z)) - a[:, [0, 2]]
    area = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / area
        v = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / area
    hit = (np.abs(area) > 1e-9) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
    if not hit.any():
        return None
    return float(np.max(a[hit, 1] + u[hit] * (b - a)[hit, 1] + v[hit] * (c - a)[hit, 1]))


def ground_outside(scene, underfoot, house, s, out):
    x, z = house.front_point(s, out)
    ground = drawn_at(underfoot, x, z)
    if ground is None:  # the hill draws the ground there
        ground = scene.land(x, z) + PAVING_LIFT
    return float(ground)


def test_the_ground_outside_every_front_door_is_at_its_sill(scene, underfoot):
    wrong = []
    for house in scene.plan.houses:
        sill, _drop = scene.floor(house)
        s0, s1 = gl.door_span(house)
        for s in (s0 + 0.1, (s0 + s1) / 2.0, s1 - 0.1):
            off = ground_outside(scene, underfoot, house, s, gl.DOOR_OUT) - sill
            if abs(off) > STEP:
                wrong.append((house.id, round(float(s), 1), round(off, 2)))
    assert not wrong, '%d of the doorsteps are off their sill: %s' % (len(wrong), sorted(wrong, key=lambda w: -abs(w[2]))[:12])


def test_the_street_before_each_doorstep_is_one_step_from_the_sill(scene, underfoot):
    wrong = []
    for house in scene.plan.houses:
        if house.row:
            continue
        sill, _drop = scene.floor(house)
        s0, s1 = gl.door_span(house)
        off = ground_outside(scene, underfoot, house, (s0 + s1) / 2.0, gl.DOOR_OUT + 0.5) - sill
        if abs(off) > 0.3:
            wrong.append((house.id, round(off, 2)))
    assert not wrong, wrong


def test_the_street_up_the_hill_is_at_the_road_from_front_to_front(scene):
    for z in (95.0, 85.0, 75.0, 65.0, 55.0, 48.0):
        middle = gl.centre_x(z)
        for x in (middle - 2.9, middle, middle + 2.9):
            assert scene.land(x, z) >= float(scene.site.hill.road_level(x, z)) - 0.01, (x, z)
