"""The magic shop's ground floor as two rooms that are shown and hidden apart: the shop and the storeroom behind it."""
import numpy as np
import pytest

from openglcontext_towns.heroes.shop.build import build_shop
from openglcontext_towns.heroes.shop.plan import ShopPlan

#: The node that holds each room of the layout.
ROOMS = {'shop': 'interior-shop', 'store': 'interior-storeroom'}

#: The model of each room's walls, floor and ceiling.
SHELLS = ('shop-room-shell', 'storeroom-shell')


@pytest.fixture(scope='module')
def shop(hero_lib):
    return build_shop(hero_lib, ground=False)


def names_under(node):
    yield node.name or ''
    for child in node.children:
        yield from names_under(child)


class TestTheGroundFloorIsTwoRooms:
    def test_the_interior_holds_one_node_for_each(self, shop):
        assert [child.name for child in shop.nodes['interior'].children] == list(ROOMS.values())
        for name in ROOMS.values():
            assert shop.nodes[name] in shop.nodes['interior'].children

    @pytest.mark.parametrize(('room', 'node'), ROOMS.items())
    def test_every_piece_is_in_the_node_of_its_room(self, shop, room, node):
        pieces = {p.node for p in shop.placements if p.room == room}
        assert pieces and pieces <= set(names_under(shop.nodes[node]))

    def test_the_fire_burns_in_the_shop(self, shop):
        fires = {p.node for p in shop.placements if p.name == 'shop_fire'}
        held = set(names_under(shop.nodes['interior-shop']))
        assert fires and all(any(name.startswith(fire + '-') for name in held) for fire in fires)

    def test_each_has_its_walls_on_its_own_side_of_the_partition(self, shop):
        middle = sum(ShopPlan().partition_z) / 2.0
        front, behind = (shop.models[name] for name in SHELLS)
        # weathering moves a wall by a few centimetres
        assert front.bounds()[0][2] > middle - 0.15
        assert behind.bounds()[1][2] < middle + 0.15

    def test_each_shell_has_two_levels(self, shop):
        for name in SHELLS:
            assert len(shop.models[name].levels) == 2
            assert shop.triangles(name, 1) < shop.triangles(name, 0)


def covered_triangles(corners, points):
    """Which of the 2D ``points`` lie in one of the triangles ``corners`` (n, 3, 2)."""
    hit = np.zeros(len(points), dtype=bool)
    for a, b, c in corners:
        (ux, uy), (vx, vy) = b - a, c - a
        area = ux * vy - uy * vx
        if abs(area) < 1e-9:
            continue
        offset = points - a
        s = (offset[:, 0] * vy - offset[:, 1] * vx) / area
        t = (ux * offset[:, 1] - uy * offset[:, 0]) / area
        hit |= (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.0 + 1e-6)
    return hit


def covered(mesh, points):
    """Which of ``points``, as ``(x, y)``, have a triangle of ``mesh`` in front of or behind them along z."""
    corners = [primitive.attributes['POSITION'][np.asarray(primitive.triangles)][:, :, :2].astype('f8') for primitive in mesh.primitives]
    return covered_triangles(np.concatenate(corners), points)


class TestTheShutStoreroomDoorSealsItsDoorway:
    """The room behind a shut door is not drawn, so no gap round the door may show where it would be."""

    def test_the_door_covers_the_opening_and_its_weathered_edges(self, shop):
        door = ShopPlan().opening('storeroom-door')
        closed = shop.nodes['store-door-closed']
        # the doorway's lining is weathered up to 2 cm out of true
        across = np.linspace(door.x0 - 0.025, door.x1 + 0.025, 64)
        up = np.linspace(0.025, door.head + 0.01, 96)
        points = np.stack([v.ravel() for v in np.meshgrid(across, up)], axis=1)
        hit = np.zeros(len(points), dtype=bool)
        for child in closed.children:
            model = shop.models['door-store-' + child.name.rsplit('-', 1)[1]]
            hit |= covered(model.levels[0], points - np.array(child.translation[:2]))
        assert hit.all(), 'open at %s' % points[~hit][:5].round(3).tolist()

    def test_the_seal_is_only_there_while_the_door_is_shut(self, shop):
        assert 'store-door-closed-seal' in names_under(shop.nodes['store-door-closed'])
        assert 'store-door-closed-seal' not in names_under(shop.nodes['store-door-open'])


class TestTheWorkshopsFloorHasNoCracks:
    """The shop under the workshop is not drawn from it, so the floor between them is whole."""

    @pytest.mark.parametrize('level', [0, 1])
    @pytest.mark.parametrize('end', ['front', 'rear'])
    def test_the_boards_beside_the_stairs_opening_meet(self, shop, level, end):
        plan = ShopPlan()
        x, _x1, z0, z1 = plan.stairwell
        y = plan.workshop_floor
        boards = []
        for primitive in shop.models['workshop-shell'].levels[level].primitives:
            if primitive.extras['material'] == 'floor_worn':
                corners = primitive.attributes['POSITION'][np.asarray(primitive.triangles)].astype('f8')
                boards.append(corners[(np.abs(corners[:, :, 1] - y) < 0.1).all(axis=1)])
        # a strip 20 cm wide along the line of the opening's side, beyond one end of the opening; weathering moves it a few centimetres
        span = (z1 + 0.1, plan.front_inner(1) - 0.15) if end == 'front' else (plan.inner_rear + 0.15, z0 - 0.1)
        points = np.stack([v.ravel() for v in np.meshgrid(np.linspace(x - 0.1, x + 0.1, 101), np.linspace(*span, 120))], axis=1)
        hit = covered_triangles(np.concatenate(boards)[:, :, (0, 2)], points)
        assert hit.all(), 'open at %s' % points[~hit][:5].round(3).tolist()


class TestTheStoreroomsThresholdIsWhole:
    """Each room's floor reaches the middle of the doorway, so no slot shows past it whichever of the two is drawn."""

    @pytest.mark.parametrize('level', [0, 1])
    @pytest.mark.parametrize(('model', 'side'), [('shop-room-shell', 0), ('storeroom-shell', 1)])
    def test_each_room_s_floor_reaches_the_middle_of_the_doorway(self, shop, model, side, level):
        plan = ShopPlan()
        door = plan.opening('storeroom-door')
        middle = sum(plan.partition_z) / 2.0
        flat = []
        for primitive in shop.models[model].levels[level].primitives:
            corners = primitive.attributes['POSITION'][np.asarray(primitive.triangles)].astype('f8')
            flat.append(corners[(np.abs(corners[:, :, 1]) < 0.05).all(axis=1)])
        # from just the other side of the middle to just inside this room, between the weathered jambs
        z0, z1 = sorted((middle, plan.partition_z[side] + (0.01 if side == 0 else -0.01)))
        points = np.stack([v.ravel() for v in np.meshgrid(np.linspace(door.x0 + 0.03, door.x1 - 0.01, 60), np.linspace(z0 + 0.002, z1 - 0.002, 80))], axis=1)
        hit = covered_triangles(np.concatenate(flat)[:, :, (0, 2)], points)
        assert hit.all(), 'open at %s' % points[~hit][:5].round(3).tolist()
