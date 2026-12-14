"""The joints a room's eye can reach - round the linings of the openings, at the foot of the wall, about the shut front door - have no crack to see out through."""
import math
from functools import partial

import numpy as np
import pytest

from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.heroes.model import build_model
from openglcontext_towns.heroes.tavern import secret, tower
from openglcontext_towns.heroes.tavern.areas import shell_models
from openglcontext_towns.heroes.tavern.build import _weathering
from openglcontext_towns.heroes.tavern.door import build_door_leaf
from openglcontext_towns.heroes.tavern.plan import UPPER_SPLAY_WIDTH, TavernPlan
from openglcontext_towns.rng import Stream

PLAN = TavernPlan()


def corners(model):
    return np.concatenate([p.positions[p.triangles] for p in model.levels[0].primitives])


@pytest.fixture(scope='module')
def built(hero_lib):
    """The tower's outside and the walls of the common room and the room upstairs, each weathered as the document has it."""
    outside = build_model(hero_lib, 'exterior', lambda f: tower.build_exterior(f, PLAN, Stream(7, 'ext')), levels=(0,), cell=1.0,
                          weathering=_weathering(7))
    shells = shell_models(hero_lib, PLAN, seed=7, weathering=_weathering(7, 0.7))
    return np.concatenate([corners(outside), *(corners(shells[name]) for name in shells)])


def hits(triangles, start, ends):
    """Which of the straight lines from ``start`` to each of ``ends`` pass through a triangle."""
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    t0 = start - a
    q = np.cross(t0, e1)
    out = np.zeros(len(ends), bool)
    for k, end in enumerate(ends):
        ray = end - start
        p = np.cross(ray, e2)
        det = np.einsum('ij,ij->i', e1, p)
        with np.errstate(divide='ignore', invalid='ignore'):
            u = np.einsum('ij,ij->i', t0, p) / det
            v = q @ ray / det
            t = np.einsum('ij,ij->i', e2, q) / det
        out[k] = bool(np.any((np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)))
    return out


def near(triangles, point, reach):
    """The triangles whose bounds come within ``reach`` metres of ``point``."""
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    return triangles[np.all((low <= point + reach) & (high >= point - reach), axis=1)]


def openings():
    """``(name, angle, half angle, sill, head, the radius of the face the lining starts at, the radius to look as far as)``."""
    mean = (PLAN.outer_radius(0.0) + PLAN.outer_radius(PLAN.stone_top)) / 2.0
    for w in PLAN.windows():
        yield 'window %.0f' % math.degrees(w.angle), w.angle, w.width / 2.0 / PLAN.r_in, w.sill - 0.25, w.head + 0.1, PLAN.r_in, mean - 0.3
    for alcove in PLAN.alcoves():
        far = tower.alcove_back(PLAN, alcove)
        yield 'slit %.0f' % math.degrees(alcove.angle), alcove.angle, tower.ARROW_SPLAY / 2.0 / far, *tower.ARROW_BACK, far, mean - 0.3
    yield 'front door', 0.0, PLAN.door_width / 2.0 / PLAN.r_in, 0.0, PLAN.door_height, PLAN.r_in, PLAN.front_door_z - 0.2
    upper = PLAN.outer_radius(PLAN.stone_top)
    for angle in PLAN.upper_slits():
        yield 'upper slit %.0f' % math.degrees(angle), angle, UPPER_SPLAY_WIDTH / 2.0 / PLAN.r_in, *PLAN.upper_splay, PLAN.r_in, upper - 0.3


OPENINGS = list(openings())


@pytest.mark.parametrize('name, angle, half, sill, head, face, beyond', OPENINGS, ids=[o[0] for o in OPENINGS])
def test_nothing_is_seen_past_the_rim_of_a_lining(built, name, angle, half, sill, head, face, beyond):
    """A line of sight that crosses the face within a hand's breadth of the rim ends on the wall or on the lining, and not in the thickness of the wall."""
    middle = half * face
    near_rim = min(0.5, 1.6 * middle) / face
    triangles = near(built, polar(face, angle, (sill + head) / 2.0), 4.0)
    escaped = []
    for side in (-1.0, 1.0):
        rim = angle + side * half
        for y in np.linspace(sill + 0.12, head - 0.12, 5):
            # from back in the room before the middle of the opening and before the far side of it, and from close to the face, looking
            # along it: there a line may cross the face well inside the opening and still run past the lining's end
            for back, stand in ((1.2, angle), (1.2, angle - side * half * 2.0), (0.2, angle), (0.15, rim - side * near_rim), (0.06, rim - side * near_rim)):
                eye = polar(face - back, stand, y)
                inside = 0.04 if back > 1.0 else min(0.3, 0.8 * middle)
                targets = [polar(face, rim + side * offset / face, y) for offset in np.arange(-inside, 0.0401, 0.002)]
                ends = []
                for target in targets:
                    ray = target - eye
                    # carried on to the radius `beyond`
                    a, b, c = ray[0] ** 2 + ray[2] ** 2, 2 * (eye[0] * ray[0] + eye[2] * ray[2]), eye[0] ** 2 + eye[2] ** 2 - beyond ** 2
                    ends.append(eye + ray * (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a))
                missed = ~hits(triangles, eye, ends)
                if missed.any():
                    escaped.append((int(side), round(float(y), 2), int(missed.sum())))
    assert not escaped


def test_nothing_is_seen_under_the_foot_of_the_wall(built):
    """The floor of the common room reaches the wall all the way round: a line of sight down at their joint ends on something indoors."""
    foot = near(built, np.array([0.0, 0.0, 0.0]), 20.0)
    foot = foot[(foot[:, :, 1].min(axis=1) < 0.6) & (np.hypot(foot[:, :, 0], foot[:, :, 2]).max(axis=1) > 8.0)]
    escaped = []
    for degrees in np.arange(0.0, 360.0, 0.4):
        angle = math.radians(degrees)
        eye = polar(PLAN.r_in - 0.2, angle, 0.3)
        round_there = near(foot, polar(PLAN.r_in, angle, 0.0), 1.2)
        ends = [polar(radius, angle, -0.05) for radius in np.arange(PLAN.r_in - 0.03, PLAN.r_in + 0.04, 0.005)]
        if not hits(round_there, eye, ends).all():
            escaped.append(round(float(degrees), 1))
    assert not escaped


@pytest.fixture(scope='module')
def shut_door(hero_lib):
    """The front door's two leaves where they stand shut."""
    out = []
    for side, builder in ((-1.0, build_door_leaf), (1.0, partial(build_door_leaf, hand=-1))):
        leaf = corners(build_model(hero_lib, 'leaf', builder, levels=(0,)))
        out.append(leaf + np.array([side * PLAN.door_width / 2.0, 0.0, PLAN.front_door_z]))
    return np.concatenate(out)


class TestTheShutFrontDoor:
    def test_nothing_is_seen_between_its_leaves(self, shut_door):
        for y in (0.3, 1.0, 1.75, 2.5):
            eye = np.array([0.0, y, PLAN.front_door_z - 1.5])
            ends = [np.array([x, y, PLAN.front_door_z + 0.1]) for x in np.arange(-0.03, 0.031, 0.002)]
            assert hits(shut_door, eye, ends).all(), y

    def test_nothing_is_seen_over_them(self, shut_door):
        # lines that climb to the head of the doorway from inside it, and would leave through the leaves' plane
        eye = np.array([0.4, 1.0, PLAN.front_door_z - 1.6])
        for x in (-0.8, -0.3, 0.3, 0.8):
            heights = np.arange(PLAN.door_height - 0.1, PLAN.door_height + 0.01, 0.005)
            ends = [eye + (np.array([x, y, PLAN.front_door_z - 0.15]) - eye) * 1.12 for y in heights]
            assert hits(shut_door, eye, ends).all(), x


@pytest.mark.parametrize('alcove', PLAN.alcoves(), ids=lambda a: '%.0f' % math.degrees(a.angle))
def test_an_alcoves_floor_and_ceiling_reach_its_sides(built, alcove):
    mouth = math.sqrt(PLAN.r_in ** 2 - (alcove.width / 2) ** 2)
    radial = np.array([math.sin(alcove.angle), 0.0, math.cos(alcove.angle)])
    across = np.array([math.cos(alcove.angle), 0.0, -math.sin(alcove.angle)])
    triangles = near(built, radial * (mouth + alcove.depth / 2.0) + np.array([0.0, 1.0, 0.0]), 2.5)
    escaped = []
    for rho in np.arange(mouth + 0.15, mouth + alcove.depth - 0.1, 0.2):
        for height, corner in ((0.6, -0.012), (1.7, 2.262)):
            eye = radial * rho + np.array([0.0, height, 0.0])
            for side in (-1.0, 1.0):
                # lines from the middle of the alcove into the corner, a little past it
                targets = [radial * rho + across * side * (alcove.width / 2.0 + off) + np.array([0.0, corner, 0.0]) for off in np.arange(-0.03, 0.0401, 0.005)]
                missed = ~hits(triangles, eye, [eye + (t - eye) * 1.04 for t in targets])
                if missed.any():
                    escaped.append((round(float(rho), 2), height, int(side), int(missed.sum())))
    assert not escaped


def test_the_floor_at_the_foot_of_the_hidden_stair_faces_up(hero_lib):
    """A floor that faced down would not be drawn, and the ground under the building would show where it should be."""
    model = build_model(hero_lib, 'stairs', lambda f: secret.build_stairs(f, PLAN, Stream(7, 'stairs')), levels=(0,))
    triangles = corners(model)
    foot = triangles[(np.abs(triangles[:, :, 1] - 0.012) < 0.002).all(axis=1)]
    assert len(foot)
    assert (np.cross(foot[:, 1] - foot[:, 0], foot[:, 2] - foot[:, 0])[:, 1] > 0.0).all()
