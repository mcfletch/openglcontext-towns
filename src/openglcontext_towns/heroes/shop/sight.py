"""The zones that draw the magic shop's two ground-floor rooms and its cellar for a camera that can see them.

The shop and the storeroom are parted by a wall with one door in it. With the door shut a camera is drawn the room it is in. The
zones that look through the door are children of ``store-door-open``, so they are in force while it stands open: from either room
the other is drawn, from the street the storeroom as well as the shop, and from under the open trapdoor the shop as well as the
storeroom. The open trapdoor is in the storeroom's floor, so the cellar is drawn from the storeroom, and from the shop through the
open door.

The rooms' zones overlap in the doorway, so nothing appears or vanishes in view as a camera walks through.
"""
from __future__ import annotations

from dataclasses import dataclass

from OpenGLContext.loaders.gltf.writer import SceneNode, ZoneNode, zone_box

from openglcontext_towns.heroes.shop.plan import ShopPlan

__all__ = ['RoomZones', 'room_zones', 'trap_box']

Span = tuple[float, float]

#: The priority of these zones. Zones that show never disagree, so any value serves.
PRIORITY = 5

#: The height of the boxes over the ground-floor rooms: from the floor to above the beams.
ROOM_HEIGHT: Span = (0.0, 3.4)


@dataclass
class RoomZones:
    """The zone nodes, by what has to be open for each to be in force."""

    #: in force whatever is open
    always: list[SceneNode]
    #: to be children of ``store-door-open``
    store_door: list[SceneNode]
    #: to be children of ``cellar-trap-open``
    trap: list[SceneNode]


def _zone(name: str, x: Span, y: Span, z: Span, *shows: SceneNode) -> SceneNode:
    """A box zone, given by its extent along each axis, that shows the nodes ``shows``."""
    centre = ((x[0] + x[1]) / 2.0, (y[0] + y[1]) / 2.0, (z[0] + z[1]) / 2.0)
    box = zone_box((x[1] - x[0], y[1] - y[0], z[1] - z[0]))
    return SceneNode(name=name, translation=centre, zone=ZoneNode(name, box, priority=PRIORITY, shows=shows))


def trap_box(plan: ShopPlan) -> tuple[Span, Span, Span]:
    """The extent along x, y and z of the space under the trapdoor from which the storeroom is in sight: from the cellar's floor to the storeroom's."""
    x0, x1, z0, z1 = plan.hatches['cellar']
    return ((x0 - 1.2, x1 + 1.2), (plan.cellar.floor, 0.05), (z0 - 1.0, z1 + 1.0))


def room_zones(plan: ShopPlan, *, shop: SceneNode, storeroom: SceneNode, cellar: SceneNode, street: tuple[Span, Span, Span]) -> RoomZones:
    """The zones over the rooms and those that look through the storeroom's door and the trapdoor.

    ``street`` is the extent along x, y and z of the space in front of the building from which the shop is drawn.
    """
    across = (plan.inner_left - 0.2, plan.inner_right + 0.2)
    middle = sum(plan.partition_z) / 2.0
    # each room's box reaches through the doorway to the other room's face of the partition, and the shop's reaches through the front
    # wall to 10 cm short of the street face, so that it holds the recesses of the window and the front door
    in_shop = (across, ROOM_HEIGHT, (middle - 0.16, -0.1))
    in_storeroom = (across, ROOM_HEIGHT, (plan.inner_rear - 0.2, middle + 0.16))
    below = trap_box(plan)
    return RoomZones(
        always=[_zone('shop-view', *in_shop, shop), _zone('storeroom-view', *in_storeroom, storeroom)],
        store_door=[_zone('store-door-from-shop', *in_shop, storeroom, cellar), _zone('store-door-from-storeroom', *in_storeroom, shop),
                    _zone('store-door-from-street', *street, storeroom), _zone('store-door-from-trap', *below, shop)],
        trap=[_zone('cellar-trap-room', *in_storeroom, cellar)])
