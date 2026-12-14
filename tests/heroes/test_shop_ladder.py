"""The ladder to the attic: it stays inside its opening, there is headroom where it arrives, and the engine's walker climbs it."""
import numpy as np
import pytest
from OpenGLContext.loaders import gltf as loader
from OpenGLContext.loaders.gltf.writer import write_glb
from OpenGLContext.physics.service import Physics
from OpenGLContext.physics.settings import PhysicsDefinition
from OpenGLContext.physics.types import CharacterCapabilities

from openglcontext_towns.heroes.shop.build import build_shop
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.timbers import ceiling_timbers
from openglcontext_towns.heroes.shop.walk import floor

#: The viewer's avatar in a world of metres.
WALKER = CharacterCapabilities(radius=0.3, standHeight=1.8, eyeHeight=1.6, stepHeight=0.4, maxSlope=50.0, walkSpeed=3.0)


@pytest.fixture(scope='module')
def plan():
    return ShopPlan()


@pytest.fixture(scope='module')
def world(hero_lib):
    """The built shop's collision world, cooked from the document a viewer would load."""
    scene = loader.load_gltf(write_glb([build_shop(hero_lib, ground=False).root]), base_url='http://example.invalid/shop.glb')
    physics = Physics(PhysicsDefinition(mode='inline', tickHz=120.0, colliders='scene'))
    physics.scenery_changed(getattr(scene, 'group', None) or scene.root, 1)
    assert physics.wait_cooked(300)
    yield physics
    physics.close()


def walk(physics, walker, direction, seconds):
    """Hold ``direction`` for ``seconds``."""
    for _ in range(int(seconds * 60)):
        walker.set_move(direction)
        physics.frame(1 / 60)


def climb(physics, walker, plan):
    """Walk into the ladder until the walker is on the attic floor beyond it, or six seconds have gone, then stand."""
    for _ in range(360):
        walk(physics, walker, (0.0, 0.0, 1.0), 1 / 60)
        _, y, z = walker.position
        if y > plan.attic_floor - 0.05 and z > plan.ladder.top + 0.35:
            break
    walk(physics, walker, (0.0, 0.0, 0.0), 0.5)


class TestTheLadderStandsInItsOpening:
    def test_it_passes_the_ceiling_and_its_timbers_inside_the_hatch(self, plan):
        ladder = plan.ladder
        x0, x1, z0, z1 = plan.hatches['attic']
        assert x0 < ladder.x - ladder.width / 2 and ladder.x + ladder.width / 2 < x1
        underside = plan.workshop_floor + plan.workshop_clear - 0.35
        for y in np.linspace(underside, plan.attic_floor, 20):
            assert z0 + 0.03 < ladder.z_at(y) < z1 - 0.03, y

    def test_it_goes_from_the_workshop_floor_to_the_attic_floor(self, plan):
        ladder = plan.ladder
        assert ladder.z_at(plan.workshop_floor) == pytest.approx(ladder.foot)
        assert ladder.z_at(plan.attic_floor) == pytest.approx(ladder.top)
        assert 0.18 <= ladder.rise <= 0.3

    def test_no_ceiling_timber_crosses_the_opening(self, plan):
        x0, x1, z0, z1 = plan.hatches['attic']
        for t in ceiling_timbers(plan.inner_left, plan.inner_right, plan.inner_rear, plan.front_inner(1), spacing=1.15,
                                 hole=plan.hatches['attic'], stack=plan.breast):
            fx0, fx1, fz0, fz1 = t.footprint
            assert not (fx0 < x1 - 1e-6 and x0 < fx1 - 1e-6 and fz0 < z1 - 1e-6 and z0 < fz1 - 1e-6), (t.kind, t.a, t.b)

    def test_a_person_stands_upright_under_the_roof_where_it_arrives(self, plan):
        ladder = plan.ladder
        assert plan.roof_height(ladder.x) - plan.attic_floor > 2.0
        assert plan.roof_height(ladder.x + 0.3) - plan.attic_floor > 1.8

    def test_a_walker_reaches_its_foot_and_goes_past_it_to_the_front_windows(self, plan):
        ground = floor(plan, 1)
        foot = (plan.ladder.x, plan.ladder.foot - 0.45)
        assert ground.can_reach(plan.workshop_exit, foot)
        for o in plan.windows(1):
            if o.wall == 'front':
                assert ground.can_reach(plan.workshop_exit, plan.reach_point(o, 0.8)), o.name


class TestTheWalkerClimbsIt:
    @pytest.mark.parametrize('aside', [-0.12, 0.0, 0.12])
    def test_walking_into_the_foot_arrives_standing_in_the_attic(self, plan, world, aside):
        ladder = plan.ladder
        walker = world.add_character(capabilities=WALKER, position=(ladder.x + aside, plan.workshop_floor + 0.05, ladder.foot - 0.4))
        try:
            climb(world, walker, plan)
            x, y, z = walker.position
            assert y == pytest.approx(plan.attic_floor, abs=0.08), (x, y, z)
            assert z > ladder.top and walker.grounded, (x, y, z)
        finally:
            walker.remove()

    def test_it_can_walk_on_across_the_attic(self, plan, world):
        ladder = plan.ladder
        walker = world.add_character(capabilities=WALKER, position=(ladder.x, plan.workshop_floor + 0.05, ladder.foot - 0.4))
        try:
            climb(world, walker, plan)
            start = np.array(walker.position, dtype=float)
            walk(world, walker, (-1.0, 0.0, 0.0), 0.6)
            moved = np.array(walker.position, dtype=float) - start
            assert moved[0] < -1.2 and abs(moved[1]) < 0.1, moved
        finally:
            walker.remove()

    def test_it_can_walk_back_down(self, plan, world):
        ladder = plan.ladder
        walker = world.add_character(capabilities=WALKER, position=(ladder.x, plan.attic_floor + 0.05, ladder.top + 0.6))
        try:
            walk(world, walker, (0.0, 0.0, -1.0), 2.0)
            walk(world, walker, (0.0, 0.0, 0.0), 1.0)
            x, y, z = walker.position
            assert y == pytest.approx(plan.workshop_floor, abs=0.08) and walker.grounded, (x, y, z)
        finally:
            walker.remove()


class TestTheAtticIsClosed:
    @pytest.mark.parametrize('direction', [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)])
    def test_a_knee_wall_meets_the_floor_under_each_eave(self, plan, world, direction):
        hit = world.raycast((0.0, plan.attic_floor + 0.05, -5.0), direction)
        assert hit is not None and hit.distance == pytest.approx(plan.inner_right, abs=0.12)

    def test_the_rear_gable_meets_the_floor(self, plan, world):
        hit = world.raycast((0.3, plan.attic_floor + 0.05, -9.5), (0.0, 0.0, -1.0))
        assert hit is not None and hit.distance == pytest.approx(-9.5 - plan.inner_rear, abs=0.12)
