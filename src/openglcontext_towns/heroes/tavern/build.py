"""The Wyvern's Nest assembled as a glTF document: levels of detail, the areas of the interior shown by zones, the door that opens, the furnishings and the lights.

The document's nodes:

- ``exterior`` - the tower and annex from outside, three levels (``MSFT_lod``);
- ``upper-standin`` - the upper floor seen through the large windows, hidden from a camera inside the building;
- ``interior`` - the walls at two levels and the furnishings, as one child for each area of
  :mod:`~openglcontext_towns.heroes.tavern.areas`, ``interior-hall``, ``interior-family`` and the rest, each shown to a camera that can
  see it;
- ``standin`` - the common room as masses, shown to a camera far in front of the open door;
- ``door-closed`` and ``door-open`` - the front door shut and standing open; the application shows one and hides the other, and
  the zones that look through the open door are children of ``door-open``. The engine builds its collision mesh once, from every
  node, so the leaf that is hidden when the file is written does not collide and the door's state at load is the one walked;
- ``outdoors-...`` - the stable, the woodpile, the chopping block, the garden, the court and the ground, each with its levels,
  in groups by the openings of the building they can be seen through;
- ``outlook-...`` - what stands in, for a camera indoors, for what it cannot see
  (:mod:`~openglcontext_towns.heroes.tavern.outlook`).

Zones: those of :mod:`~openglcontext_towns.heroes.tavern.sight` show each area, ``sight-...`` indoors and ``door-near`` and
``door-windows`` (under ``door-open``) within 18 m in front of the door; ``door-far`` shows the stand-in from there to 70 m.
``inside-view`` and ``annex-view`` give a camera indoors its share of the sky's light, and ``inside-hide`` and ``annex-hide``
hide the stand-ins from it. The ``outlook-...`` zones hide what is out of doors from a camera that cannot see it.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
from OpenGLContext.loaders.gltf.writer import (
    PunctualLight,
    SceneNode,
    ZoneNode,
    camera_node,
    write_glb,
    zone_box,
)

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.heroes.court import court_lamps, court_spots, wall_pieces
from openglcontext_towns.heroes.court_ground import build_ground
from openglcontext_towns.heroes.court_models import any_model, collider_for
from openglcontext_towns.heroes.flames import flame_effects
from openglcontext_towns.heroes.furnishings import FURNISHINGS, furnishing_model
from openglcontext_towns.heroes.grounds import GROUNDS, grounds_model
from openglcontext_towns.heroes.model import Model, build_model, placed
from openglcontext_towns.heroes.tavern import annex, secret, upstairs
from openglcontext_towns.heroes.tavern.areas import AREAS, area_of, shell_models
from openglcontext_towns.heroes.tavern.door import build_door_leaf, swung_origin
from openglcontext_towns.heroes.tavern.layout import FIRE, Lamp, Placement, lamps, layout
from openglcontext_towns.heroes.tavern.outlook import DOOR, outlook_nodes, postern
from openglcontext_towns.heroes.tavern.plan import TavernPlan
from openglcontext_towns.heroes.tavern.secret_nodes import secret_nodes
from openglcontext_towns.heroes.tavern.sight import doorstep_sights, indoor_sights, sight_node
from openglcontext_towns.heroes.tavern.standin import build_standin
from openglcontext_towns.heroes.tavern.tower import build_exterior
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.pace import INDOOR_PACE
from openglcontext_towns.rng import Stream
from openglcontext_towns.views import View

__all__ = ['Tavern', 'build_tavern', 'build_tavern_outside', 'write_tavern', 'coverage', 'VIEWS']

log = logging.getLogger(__name__)

#: Where the stable and the garden stand in the tavern's frame, as (name, x, z, yaw). The rest of the court, the wall and the woodyard are
#: placed by :mod:`openglcontext_towns.heroes.court`.
YARD = (('stable', -16.5, -11.5, 0.0), ('garden', 0.0, -22.0, 0.0))

#: The distances at which a model of the court changes level: the wall and the gates from a long way, the small furnishings of the court nearer.
COURT_REACH = {'wall': (45.0, 120.0), 'furnishing': (30.0, 85.0)}

#: How much of the sky's light reaches the rooms: the walls are thick and the windows small, so lamps and fires light them.
INDOOR_SKY = 0.5

#: The distance beyond which an area's walls are drawn at their coarser level, further than any zone shows them from.
SHELL_REACH = 70.0

#: The distance within which the open door shows the full interior, and the distance to which it shows the stand-in.
NEAR, FAR = 18.0, 70.0

VIEWS = (
    View('street', (0.0, 1.7, 30.0), (0.0, 4.0, 0.0), 60.0),
    View('door', (0.0, 1.7, 15.5), (0.0, 1.6, 0.0), 65.0),
    View('hearth', (-3.0, 1.65, 6.5), (0.0, 1.2, 0.0), 65.0),
    View('bar', (5.5, 1.65, 6.0), (-2.0, 1.3, 3.5), 65.0),
    View('alcoves', (0.0, 1.6, 2.5), (-6.5, 1.3, -5.5), 70.0),
    View('gallery', (-3.0, 4.55, 7.0), (2.0, 3.4, -1.5), 70.0),
    View('upstairs', (-1.5, 8.8, -2.0), (-6.5, 7.9, 5.0), 70.0),
    View('annex', (14.5, 1.65, 0.0), (20.0, 1.4, 3.0), 70.0),
    View('stable', (-12.0, 1.7, -3.0), (-17.0, 1.2, -11.0), 65.0),
    View('garden', (6.0, 2.5, -18.0), (-4.0, 0.5, -36.0), 60.0),
    View('aerial', (36.0, 28.0, 44.0), (0.0, 8.0, -6.0), 55.0),
)


def coverage(radius: float, near: float, far: float, *, fov_degrees: float = 60.0) -> list[float]:
    """The screen-coverage figures for a three-level chain whose second level takes over at ``near`` metres and third at ``far``.

    Coverage is the object's bounding sphere's share of the window's height: ``radius / (distance * tan(fov / 2))``.
    """
    scale = radius / math.tan(math.radians(fov_degrees) / 2.0)
    return [min(1.0, scale / near), min(1.0, scale / far), 0.0]


@dataclass
class Tavern:
    """The assembled building: its nodes, the stand-in and door nodes the application drives, and what is missing."""

    root: SceneNode
    nodes: dict[str, SceneNode]
    missing: list[str] = field(default_factory=list)
    models: dict[str, Model] = field(default_factory=dict)

    def triangles(self, name: str, level: int = 0) -> int:
        """The triangles of the model ``name`` at ``level``."""
        return self.models[name].triangles(level)


def _weathering(seed: int, age: float = 0.85) -> Callable[[], Weathering]:
    def make() -> Weathering:
        return Weathering(Stream(seed, 'age'), age=age, height=20.0, size=(24.0, 24.0), irregularity=0.5)
    return make


def _ground_model(library: MaterialLibrary) -> Model:
    """The ground: grass, the street, the cobbled forecourt, packed earth, the paths and the wear of carts and horses."""
    return build_model(library, 'ground', build_ground, levels=(0,), cell=30.0)


def _model_coverage(model: Model, near: float, far: float) -> list[float]:
    """The screen-coverage figures of ``model``: its bounding sphere's share of the window at ``near`` and ``far`` metres."""
    low, high = model.bounds()
    return coverage(float(np.linalg.norm(high - low)) / 2.0, near, far)


def _court_nodes(library: MaterialLibrary, cache: MaterialCache, models: dict[str, Model], nodes: dict[str, SceneNode], missing: list[str]) -> list[SceneNode]:
    """The nodes of the court: the wall's bays, buttresses and gates, the stairs and the furnishings, each model built once and placed where
    :mod:`~openglcontext_towns.heroes.court` says.

    A bay's or a stair's visible model does not collide; a plain solid of its own does (a box under the walk, its sill and its merlons; a slope under the steps),
    so the walker meets a dozen triangles where the eye sees two thousand, and the wall-walk is walkable.
    """
    out: list[SceneNode] = []

    def place(name: str, x: float, y: float, z: float, yaw: float, stretch: float, reach: tuple[float, float]) -> None:
        if name not in models:
            try:
                models[name] = any_model(library, name)
            except KeyError:
                missing.append(name)
                return
        solid = collider_for(name)
        node = placed(models[name], cache, (x, y, z), yaw, name=name, coverage=_model_coverage(models[name], *reach), extras={'OGLC_collides': False} if solid else None)
        if stretch != 1.0:
            node.scale = (stretch, 1.0, 1.0)
        nodes.setdefault(name, node)
        out.append(node)
        if solid:
            if solid[0] not in models:
                models[solid[0]] = build_model(library, solid[0], solid[1], levels=(0,))
            proxy = placed(models[solid[0]], cache, (x, y, z), yaw, name=solid[0], extras={'OGLC_castsShadow': False})
            if stretch != 1.0:
                proxy.scale = (stretch, 1.0, 1.0)
            out.append(proxy)

    for piece in wall_pieces():
        place(piece.name, piece.x, 0.0, piece.z, piece.yaw, piece.stretch, COURT_REACH['wall'])
    for spot in court_spots():
        place(spot.name, spot.x, spot.y, spot.z, spot.yaw, 1.0, COURT_REACH['wall'] if spot.name == 'wall_stair' else COURT_REACH['furnishing'])
    return out


#: The furnishings that burn: where each one's flame stands in its own frame (across, up, out) and how tall it is, metres.
#: The firedogs' flames are over the embers of their hearth.
FIRES = {
    'fire_basket': ((0.0, 1.02, 0.0), 0.8),
    'standing_torch': ((0.0, 1.9, 0.0), 0.36),
    'wall_torch': ((0.0, 0.72, 0.33), 0.36),
    'firedogs': ((0.0, 0.24, -0.12), 0.75),
}


def _fire(item: Placement, seed: int) -> SceneNode:
    """The moving flame of the burning furnishing placed by ``item``."""
    (across, up, out), height = FIRES[item.name]
    c, s = math.cos(item.yaw), math.sin(item.yaw)
    position = (item.x + c * across + s * out, item.y + up, item.z - s * across + c * out)
    # the open fires burn brighter than a hearth's in its firebox, to read against the lit stone
    changes: dict[str, object] = {} if item.name == 'firedogs' else {'alpha': 0.7, 'rate': 30.0}
    return flame_effects('%s-fire-%d' % (item.name, seed), position, height, seed, sparks=item.name in ('fire_basket', 'firedogs'), **changes)


def _lamp_light(lamp: Lamp) -> PunctualLight:
    return PunctualLight('point', lamp.color, lamp.intensity, range=lamp.range, name=lamp.name, cast_shadows=lamp.shadows or None)


def build_tavern(library: MaterialLibrary, plan: TavernPlan | None = None, *, seed: int = 7, ground: bool = True,
                 door_open: bool = False, secret_open: Collection[str] = ()) -> Tavern:
    """Build every model and assemble the document's nodes; the front door starts shut, or standing open with ``door_open``.

    ``secret_open`` names the hidden doors that start open: ``'family-door'``, ``'family-postern'``, ``'dormitory-door'``, ``'dormitory-postern'``.
    """
    plan = plan or TavernPlan()
    cache = MaterialCache(library)
    missing: list[str] = []
    models: dict[str, Model] = {}

    def lay(builder_name: str, builder: Callable[[Frame], None], levels: tuple[int, ...] = (0, 1, 2),
            cell: float | tuple[float, ...] = 1.0, weathering: Callable[[], Weathering | None] | None = None) -> Model:
        models[builder_name] = build_model(library, builder_name, builder, levels=levels, cell=cell, weathering=weathering)
        return models[builder_name]

    def outside(frame: Frame) -> None:
        build_exterior(frame, plan, Stream(seed, 'ext'))
        annex.build_annex_exterior(frame, Stream(seed, 'annex'))
        secret.build_postern(frame, plan)

    exterior = lay('exterior', outside, cell=(1.0, 2.5, 8.0), weathering=_weathering(seed))

    shells = shell_models(library, plan, seed=seed, weathering=_weathering(seed, 0.7))
    models.update((model.name, model) for model in shells.values())
    upper = lay('upper-standin', lambda f: upstairs.build_upstairs(f, plan, Stream(seed, 'up')), levels=(1,))
    standin = lay('standin', lambda f: build_standin(f, plan), levels=(0,))
    lay('door-leaf', build_door_leaf, levels=(0,))
    lay('door-leaf-right', partial(build_door_leaf, hand=-1), levels=(0,))

    ext_coverage = coverage(17.0, 70.0, 170.0)
    exterior_node = placed(exterior, cache, (0.0, 0.0, 0.0), 0.0, name='exterior', coverage=ext_coverage)
    # the engine builds its collision mesh once from every node, shown or not: what only stands in for something else does not collide
    no_collision = {'OGLC_collides': False}
    upper_node = placed(upper, cache, (0.0, 0.0, 0.0), 0.0, name='upper-standin', extras=no_collision)
    #: what each area of the interior holds: its shell, then its furnishings
    held: dict[str, list[SceneNode]] = {area: [] for area in AREAS}
    for area, shell in shells.items():
        held[area].append(placed(shell, cache, (0.0, 0.0, 0.0), 0.0, name=shell.name + '-shell', coverage=[_model_coverage(shell, SHELL_REACH, SHELL_REACH)[0], 0.0]))
    standin_node = placed(standin, cache, (0.0, 0.0, 0.0), 0.0, name='standin', extras=no_collision)

    outdoors: list[SceneNode] = []
    for item in layout(plan):
        if item.name not in FURNISHINGS:
            if item.name not in missing:
                missing.append(item.name)
            continue
        if item.name not in models:
            models[item.name] = furnishing_model(library, item.name)
        holder = outdoors if item.room == 'outside' else held[area_of(item, plan)]
        node = placed(models[item.name], cache, (item.x, item.y, item.z), item.yaw, name=item.name)
        # a burning thing and its flame stand as one, shown together; beside the node rather than under it, so that the flame
        # outlasts its levels of detail
        holder.append(SceneNode(name='%s-burning' % item.name, children=[node, _fire(item, len(holder))]) if item.name in FIRES else node)

    lights = [SceneNode(name='light-%s' % lamp.name, translation=(lamp.x, lamp.y, lamp.z), light=_lamp_light(lamp)) for lamp in lamps(plan)
              if lamp.room != 'outside']
    # the lights out of doors are named by no zone, so they light whatever is in their range, the porch and the forecourt
    outside_lights = [SceneNode(name='light-%s' % lamp.name, translation=(lamp.x, lamp.y, lamp.z), light=_lamp_light(lamp)) for lamp in lamps(plan)
                      if lamp.room == 'outside']
    outside_lights += [SceneNode(name='light-%s' % name, translation=(x, y, z), light=_lamp_light(Lamp(name, x, y, z, FIRE, 36.0, 10.0, 'outside')))
                       for name, x, y, z in court_lamps()]
    areas = {area: SceneNode(name='interior-' + area, children=held[area]) for area in AREAS}
    interior_group = SceneNode(name='interior', children=list(areas.values()))

    # the door: two leaves, shut at their jambs, or swung inward on the same hinges
    hinge_x = plan.door_width / 2.0
    door_z = plan.front_door_z
    shut_extras = None if not door_open else no_collision
    swung_extras = no_collision if not door_open else None
    door_closed = [placed(models['door-leaf'], cache, (-hinge_x, 0.0, door_z), 0.0, name='door-closed-leaf', extras=shut_extras),
                   placed(models['door-leaf-right'], cache, (hinge_x, 0.0, door_z), 0.0, name='door-closed-leaf-right', extras=shut_extras)]
    door_closed_group = SceneNode(name='door-closed', visible=not door_open, children=door_closed)
    swing = math.radians(88.0)
    door_swung = [placed(models['door-leaf'], cache, swung_origin((-hinge_x, 0.0, door_z), swing), swing, name='door-open-leaf', extras=swung_extras),
                  placed(models['door-leaf-right'], cache, swung_origin((hinge_x, 0.0, door_z), -swing), -swing, name='door-open-leaf-right', extras=swung_extras)]
    # the zones overlap by two metres so that no camera is in neither: where both hold, the near zone hides the stand-in the far one shows
    near_z0, near_z1 = door_z - 2.2, door_z + NEAR
    far_z0, far_z1 = door_z + NEAR - 2.0, door_z + FAR
    near_box = zone_box((9.0, 5.5, near_z1 - near_z0))
    near = [sight_node(sight, areas) for sight in doorstep_sights(plan, door_z, NEAR)]
    near_hide = SceneNode(name='door-near-hide', translation=(0.0, 2.75, (near_z0 + near_z1) / 2.0),
                          zone=ZoneNode('door-near-hide', near_box, priority=4, hides=(standin_node,)))
    far = SceneNode(name='door-far', translation=(0.0, 6.0, (far_z0 + far_z1) / 2.0),
                    zone=ZoneNode('door-far', zone_box((34.0, 12.0, far_z1 - far_z0)), priority=2, shows=(standin_node,)))
    door_open_group = SceneNode(name='door-open', visible=door_open, children=[*door_swung, *near, near_hide, far])

    # indoors reaches into the thickness of the wall, to just behind the shut front door, so that it holds the recess of every doorway and the window bays
    indoors = door_z - 0.15
    cylinder = {'type': 'cylinder', 'cylinder': {'radiusTop': indoors, 'radiusBottom': indoors, 'height': 15.0}}
    inside_view = SceneNode(name='inside-view', translation=(0.0, 7.5, 0.0),
                            zone=ZoneNode('inside-view', cylinder, priority=5, blend=0.3, environment={'intensity': INDOOR_SKY}))
    inside_hide = SceneNode(name='inside-hide', translation=(0.0, 7.5, 0.0),
                            zone=ZoneNode('inside-hide', cylinder, priority=5, hides=(standin_node, upper_node)))
    a = annex.Annex
    annex_centre = ((a.x0 + a.x1) / 2.0, 2.9, 0.0)
    annex_box = zone_box((a.x1 - a.x0 - 0.8, 5.8, a.z1 - a.z0 - 1.0))
    annex_view = SceneNode(name='annex-view', translation=annex_centre,
                           zone=ZoneNode('annex-view', annex_box, priority=5, environment={'intensity': INDOOR_SKY}))
    annex_hide = SceneNode(name='annex-hide', translation=annex_centre,
                           zone=ZoneNode('annex-hide', annex_box, priority=5, hides=(standin_node, upper_node)))
    light_zone = SceneNode(name='inside-lights', translation=(8.0, 7.0, 0.0),
                           zone=ZoneNode('inside-lights', zone_box((2 * plan.r_out + 14.0, 16.0, 2 * plan.r_out)), priority=1, lights=tuple(lights)))

    # the pace of the rooms is a zone of its own, so that the slice's trimming of the zones that scope lights and sky leaves it
    pace_zone = SceneNode(name='inside-pace', translation=(0.0, 5.0, 0.0),
                          zone=ZoneNode('inside-pace', zone_box((2 * plan.r_out - 0.6, 10.0, 2 * plan.r_out - 0.6)), priority=0, walk_pace=INDOOR_PACE))

    hidden_ways = secret_nodes(library, cache, plan, areas=areas, hidden=(standin_node, upper_node), environment=INDOOR_SKY, open_doors=secret_open)
    models.update(hidden_ways.models)
    secret_named = {n.name: n for n in (*hidden_ways.nodes, *hidden_ways.outdoors) if n.name and n.zone is None}
    nodes: dict[str, SceneNode] = {'exterior': exterior_node, 'interior': interior_group, 'standin': standin_node, 'upper-standin': upper_node,
                                   'door-closed': door_closed_group, 'door-open': door_open_group, **secret_named}
    for name, x, z, yaw in YARD:
        if name not in GROUNDS:
            missing.append(name)
            continue
        model = models[name] = grounds_model(library, name)
        node = placed(model, cache, (x, 0.0, z), yaw, name=name, coverage=_model_coverage(model, *COURT_REACH['wall']))
        nodes[name] = node
        outdoors.append(node)
    outdoors += _court_nodes(library, cache, models, nodes, missing)
    if ground:
        models['ground'] = _ground_model(library)
        outdoors.append(placed(models['ground'], cache, (0.0, 0.0, 0.0), 0.0, name='ground'))
    doors = {DOOR: (door_closed_group, door_open_group)}
    doors.update((postern(route), (secret_named['secret-%s-postern-closed' % route.name], secret_named['secret-%s-postern-open' % route.name]))
                 for route in plan.secret_routes)
    outlook = outlook_nodes(cache, plan, shell=exterior_node, shell_model=exterior, outdoors=[*outdoors, *hidden_ways.outdoors], doors=doors)
    models.update(outlook.models)
    children: list[SceneNode] = [exterior_node, upper_node, interior_group, standin_node, door_closed_group, door_open_group,
                                 *lights, *outside_lights, inside_view, inside_hide, annex_view, annex_hide, light_zone, pace_zone,
                                 *[sight_node(sight, areas) for sight in indoor_sights(plan)], *hidden_ways.nodes, *outlook.nodes]
    root = SceneNode(name='wyverns-nest', children=children, extras={'title': "The Wyvern's Nest", 'kind': 'tavern'})
    return Tavern(root, nodes, missing, models)


def build_tavern_outside(library: MaterialLibrary, plan: TavernPlan | None = None, *, seed: int = 7) -> Tavern:
    """The tavern as it is seen from the village below: its walls and roofs, its curtain wall and court and the lamps out of doors,
    with the windows showing the stand-ins of its rooms and the front door shut. It has no inside, no zones and no hidden ways.
    """
    plan = plan or TavernPlan()
    cache = MaterialCache(library)
    missing: list[str] = []
    models: dict[str, Model] = {}

    def lay(name: str, builder: Callable[[Frame], None], levels: tuple[int, ...], cell: float | tuple[float, ...] = 1.0,
            weathering: Callable[[], Weathering | None] | None = None) -> Model:
        models[name] = build_model(library, name, builder, levels=levels, cell=cell, weathering=weathering)
        return models[name]

    def outside(frame: Frame) -> None:
        build_exterior(frame, plan, Stream(seed, 'ext'))
        annex.build_annex_exterior(frame, Stream(seed, 'annex'))
        secret.build_postern(frame, plan)

    exterior = lay('exterior', outside, (0, 1, 2), (1.0, 2.5, 8.0), _weathering(seed))
    upper = lay('upper-standin', lambda f: upstairs.build_upstairs(f, plan, Stream(seed, 'up')), (1,))
    standin = lay('standin', lambda f: build_standin(f, plan), (0,))
    lay('door-leaf', build_door_leaf, (0,))
    lay('door-leaf-right', partial(build_door_leaf, hand=-1), (0,))
    exterior_node = placed(exterior, cache, (0.0, 0.0, 0.0), 0.0, name='exterior', coverage=coverage(17.0, 70.0, 170.0))
    upper_node = placed(upper, cache, (0.0, 0.0, 0.0), 0.0, name='upper-standin', extras={'OGLC_collides': False})
    standin_node = placed(standin, cache, (0.0, 0.0, 0.0), 0.0, name='standin', extras={'OGLC_collides': False})
    hinge = plan.door_width / 2.0
    door = SceneNode(name='door-closed', children=[
        placed(models['door-leaf'], cache, (-hinge, 0.0, plan.front_door_z), 0.0, name='door-closed-leaf'),
        placed(models['door-leaf-right'], cache, (hinge, 0.0, plan.front_door_z), 0.0, name='door-closed-leaf-right')])
    nodes: dict[str, SceneNode] = {'exterior': exterior_node, 'upper-standin': upper_node, 'standin': standin_node, 'door-closed': door}
    outdoors: list[SceneNode] = []
    for name, x, z, yaw in YARD:
        if name not in GROUNDS:
            missing.append(name)
            continue
        model = models[name] = grounds_model(library, name)
        nodes[name] = placed(model, cache, (x, 0.0, z), yaw, name=name, coverage=_model_coverage(model, *COURT_REACH['wall']))
        outdoors.append(nodes[name])
    outdoors += _court_nodes(library, cache, models, nodes, missing)
    lights = [SceneNode(name='light-%s' % lamp.name, translation=(lamp.x, lamp.y, lamp.z), light=_lamp_light(lamp)) for lamp in lamps(plan)
              if lamp.room == 'outside']
    lights += [SceneNode(name='light-%s' % name, translation=(x, y, z), light=_lamp_light(Lamp(name, x, y, z, FIRE, 36.0, 10.0, 'outside')))
               for name, x, y, z in court_lamps()]
    root = SceneNode(name='wyverns-nest', children=[exterior_node, upper_node, standin_node, door, *outdoors, *lights],
                     extras={'title': "The Wyvern's Nest", 'kind': 'tavern'})
    return Tavern(root, nodes, missing, models)


def write_tavern(path: str | Path, library: MaterialLibrary, plan: TavernPlan | None = None, *, seed: int = 7, ground: bool = True,
                 door_open: bool = False, secret_open: Collection[str] = (), views: tuple[View, ...] = VIEWS) -> Tavern:
    """Build the tavern and write it as a GLB at ``path``; the cameras of ``views`` are in the file."""
    tavern = build_tavern(library, plan, seed=seed, ground=ground, door_open=door_open, secret_open=secret_open)
    cameras = [camera_node(v.name, v.eye, v.target, yfov=math.radians(v.fov_degrees)) for v in views]
    write_glb([tavern.root, *cameras], path=str(path))
    return tavern

