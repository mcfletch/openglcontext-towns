"""The magic shop assembled as a glTF document: levels of detail, the interior shown by zones, the doors that open, the stock as separate nodes and the lights.

The document's nodes:

- ``exterior`` - the building from outside, three levels (``MSFT_lod``), and ``sign`` its hanging sign;
- ``interior`` - the ground floor as two nodes shown apart, ``interior-shop`` and ``interior-storeroom`` (with the stair): each room's walls at two
  levels, its furnishings and every item for sale as a node of its own (``item-<kind>-<n>``, its ``extras.item`` the name, kind, price and tags);
- ``workshop`` - the workshop's shell and the attic, two levels, and its furnishings (``workshop_layout``: each piece its own node), shown to a camera on the upper floors and
  in the half of the storeroom that holds the stair. Each window's velvet is two wrapper nodes, ``drape-<window>-drawn`` and ``drape-<window>-open``, one shown;
- ``standin`` - the shop as masses, shown to a camera far in front of the open door or the window;
- ``cellar`` - the vaulted hall under the building, the stair and the sewer under the street with their furnishings, shown to a camera in them, in the
  storeroom while the trapdoor is open, and in the shop while the storeroom's door is open;
- ``cellar-trap-closed`` and ``cellar-trap-open`` - the two leaves of the trapdoor in the storeroom's floor, ``sewer-door-closed`` and ``sewer-door-open`` the heavy door from the cellar to the sewer.
  Neither trap leaf collides, so the stairwell is open to a walker whichever state is shown; the sewer door collides in the state it is written in;
- ``door-closed`` and ``door-open`` - the front door shut and standing open, ``store-door-closed`` and ``store-door-open`` the door to the
  storeroom. The application shows one of each pair and hides the other; the zones that look through each door are children of its
  open node. The engine builds its collision mesh once from every node, so the leaf hidden when the file is written does not collide and the door's
  state at load is the one walked.

Zones: those of :mod:`~openglcontext_towns.heroes.shop.sight` show the ground floor's rooms and the cellar through the storeroom's door and the trapdoor;
``workshop-view`` (the workshop and the storeroom under its stair), ``attic-view`` and ``stair-view`` show the upper floors; ``window-near``
and ``window-far`` the shop and its stand-in through the window, ``door-near`` and ``door-far`` the same through the open front door;
``inside-view`` gives a camera on the ground floor the light of indoors.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from OpenGLContext.loaders.gltf.animationwriter import Animation
from OpenGLContext.loaders.gltf.writer import (
    PunctualLight,
    SceneNode,
    ZoneNode,
    camera_node,
    write_glb,
    zone_box,
)

from openglcontext_towns.pace import INDOOR_PACE
from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.heroes.furnishings_shop import SHOP_PIECES, shop_model
from openglcontext_towns.heroes.furnishings_workshop import WORKSHOP_PIECES, workshop_model
from openglcontext_towns.heroes.model import Model, build_model, part_nodes, placed
from openglcontext_towns.heroes.shop import (
    cellar,
    cellar_door,
    door,
    exterior,
    inside,
    sign,
    standin,
    workshop,
)
from openglcontext_towns.heroes.shop.cellar_layout import cellar_layout
from openglcontext_towns.heroes.shop.flames import fire_effects
from openglcontext_towns.heroes.shop.layout import Placement, layout
from openglcontext_towns.heroes.shop.motion import MotionPlan, motion_plan
from openglcontext_towns.heroes.shop.motion_build import animation as motion_animation
from openglcontext_towns.heroes.shop.motion_build import hang
from openglcontext_towns.heroes.shop.pieces import PIECE_MODULES
from openglcontext_towns.heroes.shop.plan import ShopPlan
from openglcontext_towns.heroes.shop.sight import room_zones, trap_box
from openglcontext_towns.heroes.shop.store_layout import StorePlacement
from openglcontext_towns.heroes.shop.workshop_layout import Placement as WorkshopPlacement
from openglcontext_towns.heroes.shop.workshop_layout import workshop_lamps, workshop_layout
from openglcontext_towns.heroes.tavern.secret_nodes import turn
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.rng import Stream
from openglcontext_towns.views import View

__all__ = ['Shop', 'build_shop', 'write_shop', 'VIEWS', 'INDOOR_SKY']

log = logging.getLogger(__name__)

#: The node of each room of the ground floor, by the room's name in the layout.
ROOM_NODES = {'shop': 'interior-shop', 'store': 'interior-storeroom'}

#: How much of the sky's light reaches the rooms.
INDOOR_SKY = 0.12

#: The distance beyond which a ground-floor room's walls are drawn at their coarser level, further than any zone shows them from.
SHELL_REACH = 22.0

#: The distance within which an open door or the window shows the interior, and the distance to which they show the stand-in.
NEAR, FAR = 6.0, 60.0

VIEWS = (
    View('street', (4.0, 1.7, 14.0), (0.0, 4.2, 0.0), 58.0),
    View('door', (1.2, 1.6, 3.6), (1.0, 1.7, -1.5), 64.0),
    View('shop', (-0.6, 1.62, -3.9), (0.3, 1.3, -0.6), 66.0),
    View('shelves', (0.4, 1.6, -2.1), (-1.5, 1.5, -5.3), 66.0),
    View('storeroom', (0.1, 1.65, -5.95), (-0.4, 1.3, -9.5), 68.0),
    View('stairs', (1.4, 1.6, -6.2), (2.6, 2.4, -9.0), 66.0),
    View('workshop', (1.2, 4.95, -9.6), (-0.6, 4.2, -2.0), 68.0),
    View('trapdoor', (-2.05, 1.6, -6.7), (-2.05, 0.0, -9.0), 70.0),
    View('cellar', (-2.05, -0.9, -9.9), (0.0, -1.6, -4.5), 74.0),
    View('sewer', (-1.0, -0.9, 0.2), (3.5, -1.8, 0.8), 74.0),
    View('aerial', (15.0, 15.0, 17.0), (0.0, 5.0, -4.0), 52.0),
)


@dataclass
class Shop:
    """The assembled building: its nodes, the pieces it places, and what is missing."""

    root: SceneNode
    nodes: dict[str, SceneNode]
    placements: list[Placement]
    workshop_placements: list[WorkshopPlacement] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    models: dict[str, Model] = field(default_factory=dict)
    cellar_placements: list[StorePlacement] = field(default_factory=list)
    #: What moves, and the one animation that moves it; None for a shop built without motion.
    motion: MotionPlan | None = None
    animation: Animation | None = None

    def items(self) -> list[Placement]:
        """The placements that are for sale."""
        return [p for p in self.placements if p.is_item]

    def triangles(self, name: str, level: int = 0) -> int:
        """The triangles of the model ``name`` at ``level``."""
        return self.models[name].triangles(level)


def coverage(radius: float, near: float, far: float, *, fov_degrees: float = 60.0) -> list[float]:
    """The screen-coverage figures for a three-level chain whose second level takes over at ``near`` metres and third at ``far``.

    Coverage is the object's bounding sphere's share of the window's height: ``radius / (distance * tan(fov / 2))``.
    """
    scale = radius / math.tan(math.radians(fov_degrees) / 2.0)
    return [min(1.0, scale / near), min(1.0, scale / far), 0.0]


def _weathering(seed: int, age: float = 0.8) -> Callable[[], Weathering]:
    def make() -> Weathering:
        return Weathering(Stream(seed, 'age'), age=age, height=12.0, size=(14.0, 14.0), irregularity=0.3)
    return make


def _model_coverage(model: Model, near: float, far: float) -> list[float]:
    """The screen-coverage figures of ``model``: its bounding sphere's share of the window at ``near`` and ``far`` metres."""
    low, high = model.bounds()
    return coverage(float(np.linalg.norm(high - low)) / 2.0, near, far)


def _dress(node: SceneNode, model: Model, cache: MaterialCache) -> SceneNode:
    """``node`` with the nodes that place ``model``'s moving parts as its children."""
    node.children = [*node.children, *part_nodes(model, cache, node.name or model.name)]
    return node


def _light(name: str, position: tuple[float, float, float], colour: tuple[float, float, float], intensity: float, light_range: float) -> SceneNode:
    return SceneNode(name='light-%s' % name, translation=position, light=PunctualLight('point', colour, intensity, range=light_range, name=name))


def _cellar_nodes(library: MaterialLibrary, cache: MaterialCache, plan: ShopPlan, seed: int, models: dict[str, Model], missing: list[str], *, storeroom: SceneNode,
                  cellar_open: bool, sewer_open: bool) -> tuple[list[SceneNode], dict[str, SceneNode], list[StorePlacement]]:
    """The cellar's nodes: the group of the hall, stair, sewer and furnishings, the trapdoor's and the sewer door's pairs of states, the zones and the lights.

    The root gets the returned nodes; the dictionary names the ones a test or an application looks for.
    """
    no_collision = {'OGLC_collides': False}
    cellar_plan = plan.cellar

    def lay(name: str, builder: Callable[[Frame], None], levels: tuple[int, ...] = (0, 1, 2), cell: float | tuple[float, ...] = 1.0,
            weathering: Callable[[], Weathering | None] | None = None) -> Model:
        models[name] = build_model(library, name, builder, levels=levels, cell=cell, weathering=weathering)
        return models[name]

    shell = lay('cellar-shell', lambda f: cellar.build_cellar_shell(f, plan, Stream(seed, 'cellar')), levels=(0, 1), cell=(1.0, 3.0), weathering=_weathering(seed, 0.7))
    lay('cellar-trap-west', lambda f: cellar_door.build_trap_leaf(f, east=False, length=cellar_door.trap_length(plan), depth=cellar_door.trap_depth(plan)))
    lay('cellar-trap-east', lambda f: cellar_door.build_trap_leaf(f, east=True, length=cellar_door.trap_length(plan), depth=cellar_door.trap_depth(plan)))
    coaming = lay('cellar-trap-coaming', lambda f: cellar_door.build_trap_coaming(f, plan))
    sewer_leaf = lay('cellar-sewer-leaf', cellar_door.build_sewer_leaf)
    placements = cellar_layout(plan, seed)
    furnishings: list[SceneNode] = []
    for p in placements:
        if p.name not in SHOP_PIECES:
            if p.name not in missing:
                missing.append(p.name)
            continue
        if p.name not in models:
            models[p.name] = shop_model(library, p.name)
        model = models[p.name]
        size = float(np.linalg.norm(model.bounds()[1] - model.bounds()[0]))
        near, far = (3.0, 9.0) if size < 0.6 else (8.0, 22.0)
        furnishings.append(_dress(placed(model, cache, (p.x, p.y, p.z), p.yaw, name=p.node, extras=p.extras(), coverage=_model_coverage(model, near, far)), model, cache))
    group = SceneNode(name='cellar', children=[placed(shell, cache, (0.0, 0.0, 0.0), 0.0, name='cellar-shell', coverage=[0.5, 0.0]), *furnishings])

    # the trapdoor: two leaves, each shut or stood up on its hinge; neither collides, so the stairwell is open to a walker whichever state is shown
    cellar_lights = [_light(lamp.name, (lamp.x, lamp.y, lamp.z), lamp.colour, lamp.intensity, lamp.range) for lamp in cellar_plan.lanterns()]
    hole = plan.hatches['cellar']
    zc = (hole[2] + hole[3]) / 2.0
    shut: list[SceneNode] = []
    swung: list[SceneNode] = []
    for which in ('west', 'east'):
        pose = cellar_door.trap_pose(plan, which)
        model = models['cellar-trap-' + which]
        coverage_figures = _model_coverage(model, 8.0, 22.0)
        shut.append(placed(model, cache, pose.position, pose.shut, name='cellar-trap-%s-closed-leaf' % which, extras=no_collision, coverage=coverage_figures))
        stood = placed(model, cache, pose.position, pose.open, name='cellar-trap-%s-open-leaf' % which, extras=no_collision, coverage=coverage_figures)
        stood.rotation = turn(pose.open, pose.open_pitch)
        swung.append(stood)
    near_box = zone_box((hole[1] - hole[0] + 3.0, 3.4, hole[3] - hole[2] + 3.4))
    below = trap_box(plan)
    below_box = zone_box((below[0][1] - below[0][0], below[1][1] - below[1][0], below[2][1] - below[2][0]))
    trap_near = SceneNode(name='cellar-trap-near', translation=((hole[0] + hole[1]) / 2.0, 1.0, zc),
                          zone=ZoneNode('cellar-trap-near', near_box, priority=4, shows=(group,), lights=tuple(cellar_lights)))
    trap_below = SceneNode(name='cellar-trap-below', translation=((hole[0] + hole[1]) / 2.0, (below[1][0] + below[1][1]) / 2.0, zc),
                           zone=ZoneNode('cellar-trap-below', below_box, priority=4, environment={'intensity': INDOOR_SKY}, shows=(group, storeroom), lights=tuple(cellar_lights)))
    trap_closed = SceneNode(name='cellar-trap-closed', visible=not cellar_open, children=shut)
    trap_open = SceneNode(name='cellar-trap-open', visible=cellar_open, children=[*swung, trap_near, trap_below])
    frame_node = placed(coaming, cache, (0.0, 0.0, 0.0), 0.0, name='cellar-trap-frame', extras=no_collision, coverage=_model_coverage(coaming, 8.0, 22.0))

    # the sewer door: one leaf at the cellar's face, shut or swung into the hall; the shown leaf is the one that collides
    pose = cellar_door.sewer_pose(plan)
    sewer_shut = None if not sewer_open else no_collision
    sewer_swung = no_collision if not sewer_open else None
    figures = _model_coverage(sewer_leaf, 8.0, 22.0)
    door_closed = SceneNode(name='sewer-door-closed', visible=not sewer_open,
                            children=[placed(sewer_leaf, cache, pose.position, pose.shut, name='sewer-door-closed-leaf', extras=sewer_shut, coverage=figures)])
    door_open = SceneNode(name='sewer-door-open', visible=sewer_open,
                          children=[placed(sewer_leaf, cache, pose.position, pose.open, name='sewer-door-open-leaf', extras=sewer_swung, coverage=figures)])

    rooms = cellar_plan.rooms()
    hall, sewer = rooms['cellar'], rooms['sewer']
    z0, z1 = hall.z0 - 0.2, sewer.z1 + 0.1
    y0, y1 = cellar_plan.channel_floor - 0.3, cellar_plan.crown + 0.2
    view_box = zone_box((sewer.x1 - sewer.x0 + 0.4, y1 - y0, z1 - z0))
    centre = (0.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0)
    view = SceneNode(name='cellar-view', translation=centre, zone=ZoneNode('cellar-view', view_box, priority=5, blend=0.3, environment={'intensity': INDOOR_SKY}, shows=(group,),
                                                                         lights=tuple(cellar_lights)))
    nodes = {'cellar': group, 'cellar-trap-closed': trap_closed, 'cellar-trap-open': trap_open, 'sewer-door-closed': door_closed, 'sewer-door-open': door_open}
    return [group, frame_node, trap_closed, trap_open, door_closed, door_open, *cellar_lights, view], nodes, placements


def build_shop(library: MaterialLibrary, plan: ShopPlan | None = None, *, seed: int = 7, ground: bool = True, door_open: bool = False,
               store_door_open: bool = False, drapes: str = 'open', cellar_open: bool = False, sewer_door_open: bool = False, motion: bool = True) -> Shop:
    """Build every model and assemble the document's nodes; the front door starts shut, or standing open with ``door_open``.

    ``cellar_open`` starts the trapdoor to the cellar standing open and ``sewer_door_open`` the cellar's door to the sewer.

    ``motion`` writes the animation that moves the sign, the hanging pieces, the parts of the machines, the flames and the lights; without it
    the shop is the same nodes at rest.

    ``drapes`` is ``'open'`` (the workshop's velvet gathered at the sides of its windows) or ``'drawn'`` (across them).
    """
    plan = plan or ShopPlan()
    cache = MaterialCache(library)
    missing: list[str] = []
    models: dict[str, Model] = {}

    def lay(name: str, builder: Callable[[Frame], None], levels: tuple[int, ...] = (0, 1, 2), cell: float | tuple[float, ...] = 1.0,
            weathering: Callable[[], Weathering | None] | None = None) -> Model:
        models[name] = build_model(library, name, builder, levels=levels, cell=cell, weathering=weathering)
        return models[name]

    log.debug('registered pieces: %d', len(PIECE_MODULES))
    ext = lay('exterior', lambda f: exterior.build_exterior(f, plan, Stream(seed, 'ext')), cell=(1.0, 2.5, 8.0), weathering=_weathering(seed, 0.55))

    def room_shell(name: str, build: Callable[[Frame, ShopPlan, Stream], None]) -> Model:
        return lay(name, lambda f: build(f, plan, Stream(seed, 'in')), levels=(0, 1), cell=(1.0, 3.0), weathering=_weathering(seed, 0.6))

    # the ground floor's two rooms are models of their own, so that each is shown and hidden apart
    room_shells = {'shop': room_shell('shop-room-shell', inside.build_shop_room), 'store': room_shell('storeroom-shell', inside.build_storeroom)}

    def upstairs(f: Frame) -> None:
        workshop.build_workshop_shell(f, plan, Stream(seed, 'up'))
        workshop.build_attic(f, plan)

    up_shell = lay('workshop-shell', upstairs, levels=(0, 1), cell=(1.0, 3.0), weathering=_weathering(seed, 0.6))
    stand = lay('standin', lambda f: standin.build_standin(f, plan), levels=(0,))
    lay('door-front-leaf', door.build_front_leaf, levels=(0, 1, 2))
    lay('door-store-leaf', door.build_store_leaf, levels=(0, 1, 2))
    lay('door-store-seal', door.build_store_seal, levels=(0,))
    sign_model = lay('shop-sign', sign.build_shop_sign)

    no_collision = {'OGLC_collides': False}
    exterior_node = placed(ext, cache, (0.0, 0.0, 0.0), 0.0, name='exterior', coverage=coverage(9.0, 40.0, 110.0))
    sx, sy, sz, _reach = plan.sign
    sign_node = _dress(placed(sign_model, cache, (sx, sy - 1.3, sz), -math.pi / 2, name='sign', coverage=_model_coverage(sign_model, 18.0, 60.0)), sign_model, cache)
    #: what each room of the ground floor holds: its shell, then its furnishings and fires
    held = {room: [placed(model, cache, (0.0, 0.0, 0.0), 0.0, name=ROOM_NODES[room] + '-shell', coverage=[_model_coverage(model, SHELL_REACH, SHELL_REACH)[0], 0.0])]
            for room, model in room_shells.items()}
    workshop_shell = placed(up_shell, cache, (0.0, 0.0, 0.0), 0.0, name='workshop-shell', coverage=[0.5, 0.0])
    standin_node = placed(stand, cache, (0.0, 0.0, 0.0), 0.0, name='standin', extras=no_collision)

    placements = layout(plan, seed)
    for p in placements:
        if p.name not in SHOP_PIECES:
            if p.name not in missing:
                missing.append(p.name)
            continue
        if p.name not in models:
            models[p.name] = shop_model(library, p.name)
        model = models[p.name]
        size = float(np.linalg.norm(model.bounds()[1] - model.bounds()[0]))
        near, far = (3.0, 9.0) if size < 0.6 else (8.0, 22.0)
        held[p.room].append(_dress(placed(model, cache, (p.x, p.y, p.z), p.yaw, name=p.node, extras=p.extras(), coverage=_model_coverage(model, near, far)), model, cache))
    for p in placements:
        if p.name == 'shop_fire':
            held[p.room].append(fire_effects(p.node, (p.x, p.y, p.z), p.yaw))
    rooms = {room: SceneNode(name=ROOM_NODES[room], children=children) for room, children in held.items()}
    interior_group = SceneNode(name='interior', children=list(rooms.values()))
    workshop_placements = workshop_layout(plan)
    workshop_nodes: list[SceneNode] = []
    for made in workshop_placements:
        if made.name not in WORKSHOP_PIECES:
            if made.name not in missing:
                missing.append(made.name)
            continue
        if made.name not in models:
            models[made.name] = workshop_model(library, made.name)
        model = models[made.name]
        size = float(np.linalg.norm(model.bounds()[1] - model.bounds()[0]))
        near, far = (3.0, 9.0) if size < 0.6 else (8.0, 22.0)
        node = _dress(placed(model, cache, (made.x, made.y, made.z), made.yaw, name=made.node if not made.window else made.node + '-cloth', extras=made.extras(), coverage=_model_coverage(model, near, far)), model, cache)
        if made.window:
            # a drape is a wrapper that the application shows or hides, named for its window and state
            shown = (made.state == 'drawn') == (drapes == 'drawn')
            node = SceneNode(name=made.node, visible=shown, children=[node])
        workshop_nodes.append(node)
    # the workshop's fire burns in the same firebox as the shop's, one storey up
    if 'shop_fire' not in models:
        models['shop_fire'] = shop_model(library, 'shop_fire')
    hearth = (plan.inner_left - 0.25, plan.workshop_floor + 0.12, plan.fire_z)
    workshop_nodes.append(_dress(placed(models['shop_fire'], cache, hearth, math.pi / 2, name='workshop-fire-logs', extras=no_collision,
                                        coverage=_model_coverage(models['shop_fire'], 8.0, 22.0)), models['shop_fire'], cache))
    workshop_nodes.append(fire_effects('workshop-fire', hearth, math.pi / 2))
    workshop_group = SceneNode(name='workshop', children=[workshop_shell, *workshop_nodes])

    lights: list[SceneNode] = []
    outside_lights: list[SceneNode] = []
    for lamp in plan.lanterns():
        if lamp.level == 1:
            continue
        node = _light(lamp.name, (lamp.x, lamp.y, lamp.z), lamp.colour, lamp.intensity, lamp.range)
        (outside_lights if lamp.name.startswith('door-') else lights).append(node)
    # the workshop's lamps are the workshop's own data; they light a camera anywhere in the building, as the ground floor's do
    lights += [_light(lamp.name, (lamp.x, lamp.y, lamp.z), lamp.color, lamp.intensity, lamp.range) for lamp in workshop_lamps(plan)]
    for lamp in plan.lanterns():
        if lamp.name.startswith('door-'):
            colour = 'violet' if lamp.name.endswith('left') else 'green'
            if 'lantern_' + colour not in models:
                models['lantern_' + colour] = shop_model(library, 'lantern_' + colour)
            outside_lights.append(placed(models['lantern_' + colour], cache, (lamp.x, lamp.y - 0.11, lamp.z), 0.0, name='door-lantern-%s' % colour,
                                         coverage=_model_coverage(models['lantern_' + colour], 12.0, 40.0), extras=no_collision))

    # the front door: one leaf hung at the right jamb, shut or swung inward
    opening = plan.opening('front-door')
    hinge_x = opening.x1 - 0.02
    leaf_z = -0.45 + door.FRONT_LEAF[2]
    shut = None if not door_open else no_collision
    swung = no_collision if not door_open else None
    closed_group = SceneNode(name='door-closed', visible=not door_open,
                             children=[placed(models['door-front-leaf'], cache, (hinge_x, 0.0, leaf_z), 0.0, name='door-closed-leaf', extras=shut)])
    near_z0, near_z1 = -1.2, NEAR
    far_z0, far_z1 = NEAR - 1.5, FAR
    near_box = zone_box((5.0, 3.6, near_z1 - near_z0))
    centre_x = opening.centre
    door_near = SceneNode(name='door-near', translation=(centre_x, 1.8, (near_z0 + near_z1) / 2.0),
                          zone=ZoneNode('door-near', near_box, priority=3, shows=(rooms['shop'],)))
    door_near_hide = SceneNode(name='door-near-hide', translation=(centre_x, 1.8, (near_z0 + near_z1) / 2.0), zone=ZoneNode('door-near-hide', near_box, priority=4, hides=(standin_node,)))
    door_far = SceneNode(name='door-far', translation=(centre_x, 3.0, (far_z0 + far_z1) / 2.0),
                         zone=ZoneNode('door-far', zone_box((14.0, 6.0, far_z1 - far_z0)), priority=2, shows=(standin_node,)))
    open_group = SceneNode(name='door-open', visible=door_open,
                           children=[placed(models['door-front-leaf'], cache, (hinge_x, 0.0, leaf_z), -math.radians(88.0), name='door-open-leaf', extras=swung),
                                     door_near, door_near_hide, door_far])
    # the storeroom door, hung at the left jamb in the middle of the partition
    store = plan.opening('storeroom-door')
    pz = (plan.partition_z[0] + plan.partition_z[1]) / 2.0 + door.STORE_LEAF[2] / 2.0
    store_shut = None if not store_door_open else no_collision
    store_swung = no_collision if not store_door_open else None
    store_closed = SceneNode(name='store-door-closed', visible=not store_door_open,
                             children=[placed(models['door-store-leaf'], cache, (store.x0 + 0.01, 0.0, pz), 0.0, name='store-door-closed-leaf', extras=store_shut),
                                       placed(models['door-store-seal'], cache, (store.x0 + 0.01, 0.0, pz), 0.0, name='store-door-closed-seal', extras=no_collision)])
    store_open = SceneNode(name='store-door-open', visible=store_door_open,
                           children=[placed(models['door-store-leaf'], cache, (store.x0 + 0.01, 0.0, pz), math.radians(88.0), name='store-door-open-leaf', extras=store_swung)])

    xl, xr = plan.inner_left, plan.inner_right
    width = xr - xl + 0.4
    ground_depth = -plan.front_stone - plan.inner_rear
    ground_zc = (-plan.front_stone + plan.inner_rear) / 2.0
    inside_view = SceneNode(name='inside-view', translation=(0.0, 1.7, ground_zc),
                            zone=ZoneNode('inside-view', zone_box((width, 3.4, ground_depth + 0.4)), priority=5, blend=0.3, environment={'intensity': INDOOR_SKY}, walk_pace=INDOOR_PACE))
    inside_hide = SceneNode(name='inside-hide', translation=(0.0, 1.7, ground_zc),
                            zone=ZoneNode('inside-hide', zone_box((width, 3.4, ground_depth + 0.4)), priority=5, hides=(standin_node,)))
    wz = (plan.front_inner(1) + plan.inner_rear) / 2.0
    wdepth = plan.front_inner(1) - plan.inner_rear
    workshop_view = SceneNode(name='workshop-view', translation=(0.0, plan.workshop_floor + 1.4, wz),
                              zone=ZoneNode('workshop-view', zone_box((width, 3.0, wdepth + 0.4)), priority=5, blend=0.3, environment={'intensity': INDOOR_SKY},
                                            shows=(workshop_group, rooms['store']), walk_pace=INDOOR_PACE))
    attic_view = SceneNode(name='attic-view', translation=(0.0, plan.attic_floor + 2.2, wz),
                           zone=ZoneNode('attic-view', zone_box((width, 4.4, wdepth + 0.4)), priority=5, environment={'intensity': INDOOR_SKY}, shows=(workshop_group,), walk_pace=INDOOR_PACE))
    # a camera by the stair can look up through its opening, so the workshop is drawn to one in the storeroom's half that holds the stair
    stair_x0 = 0.4
    stair_view = SceneNode(name='stair-view', translation=((stair_x0 + plan.inner_right) / 2.0, 1.7, (plan.partition_z[1] + plan.inner_rear) / 2.0),
                           zone=ZoneNode('stair-view', zone_box((plan.inner_right - stair_x0, 3.4, plan.partition_z[1] - plan.inner_rear)), priority=6, shows=(workshop_group,)))
    window = plan.opening('shop-window')
    wnear_box = zone_box((window.width + 1.4, 2.6, NEAR))
    window_near = SceneNode(name='window-near', translation=(window.centre, 1.5, NEAR / 2.0), zone=ZoneNode('window-near', wnear_box, priority=3, shows=(rooms['shop'],)))
    window_hide = SceneNode(name='window-near-hide', translation=(window.centre, 1.5, NEAR / 2.0), zone=ZoneNode('window-near-hide', wnear_box, priority=4, hides=(standin_node,)))
    window_far = SceneNode(name='window-far', translation=(window.centre - 4.0, 1.5, (NEAR - 1.5 + FAR) / 2.0),
                           zone=ZoneNode('window-far', zone_box((14.0, 3.0, FAR - NEAR + 1.5)), priority=2, shows=(standin_node,)))
    light_zone = SceneNode(name='inside-lights', translation=(0.0, 5.0, -5.0),
                           zone=ZoneNode('inside-lights', zone_box((plan.width + 2.0, 12.0, plan.depth + 2.0)), priority=1, lights=tuple(lights)))

    nodes: dict[str, SceneNode] = {'exterior': exterior_node, 'sign': sign_node, 'interior': interior_group, **{ROOM_NODES[room]: node for room, node in rooms.items()},
                                   'workshop': workshop_group, 'standin': standin_node,
                                   'door-closed': closed_group, 'door-open': open_group, 'store-door-closed': store_closed, 'store-door-open': store_open}
    children: list[SceneNode] = [exterior_node, sign_node, interior_group, workshop_group, standin_node, closed_group, open_group, store_closed, store_open, *lights,
                                 *outside_lights, inside_view, inside_hide, workshop_view, attic_view, stair_view, window_near, window_hide, window_far, light_zone]
    if ground:
        models['ground'] = build_model(library, 'ground', lambda f: exterior.build_ground(f), levels=(0,), cell=2.0)
        children.append(placed(models['ground'], cache, (0.0, 0.0, 0.0), 0.0, name='ground'))
    cellar_children, cellar_named, cellar_placements = _cellar_nodes(library, cache, plan, seed, models, missing, storeroom=rooms['store'], cellar_open=cellar_open,
                                                                     sewer_open=sewer_door_open)
    children += cellar_children
    # the space in front of the door and the window, which the zones above show the shop from
    street = ((min(window.centre - (window.width + 1.4) / 2.0, centre_x - 2.5), max(window.centre + (window.width + 1.4) / 2.0, centre_x + 2.5)), (0.0, 3.6), (near_z0, near_z1))
    looking = room_zones(plan, shop=rooms['shop'], storeroom=rooms['store'], cellar=cellar_named['cellar'], street=street)
    children += looking.always
    store_open.children = [*store_open.children, *looking.store_door]
    trap_open = cellar_named['cellar-trap-open']
    trap_open.children = [*trap_open.children, *looking.trap]
    nodes.update(cellar_named)
    root = SceneNode(name='hand-and-eye', children=children, extras={'title': 'The Hand and Eye', 'kind': 'shop'})
    moving = motion_plan(plan, seed)
    hang(root, moving.hangs)
    clip = motion_animation(moving, root, cache) if motion else None
    return Shop(root, nodes, placements, workshop_placements, missing, models, cellar_placements, moving, clip)


def write_shop(path: str | Path, library: MaterialLibrary, plan: ShopPlan | None = None, *, seed: int = 7, ground: bool = True, door_open: bool = False,
               store_door_open: bool = False, drapes: str = 'open', cellar_open: bool = False, sewer_door_open: bool = False, motion: bool = True, views: tuple[View, ...] = VIEWS) -> Shop:
    """Build the shop and write it as a GLB at ``path``; the cameras of ``views`` are in the file, and the animation of its motion unless ``motion`` is false."""
    shop = build_shop(library, plan, seed=seed, ground=ground, door_open=door_open, store_door_open=store_door_open, drapes=drapes, cellar_open=cellar_open,
                      sewer_door_open=sewer_door_open, motion=motion)
    cameras = [camera_node(v.name, v.eye, v.target, yfov=math.radians(v.fov_degrees)) for v in views]
    write_glb([shop.root, *cameras], path=str(path), animations=[shop.animation] if shop.animation is not None else [])
    return shop
