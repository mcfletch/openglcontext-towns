"""The nunnery assembled as nodes of the site's document: levels of detail, the rooms shown by zones, the porter's door that opens, the covered walks, the furniture and the lights.

The part's nodes, in the site's frame:

- ``nunnery-exterior`` - the range from outside, three levels (``MSFT_lod``); ``nunnery-walk`` and ``nunnery-crosswalk`` the covered walks;
- ``nunnery-ground`` and ``nunnery-upper`` - the shell of each floor, two levels, and every piece of furniture of it as a node of its own, shown only to a camera
  inside, near the range or at the open door; each piece's ``extras`` name its ``prop`` and its ``room``;
- ``nunnery-standin`` - a dark panel in every opening, shown to a camera far from the range, where the rooms are not drawn;
- ``nunnery-door-closed`` and ``nunnery-door-open`` - the two leaves of the north door shut and swung inward; the zones that show the hall to a camera before the
  open door are children of ``nunnery-door-open``. The leaves of the other doors stand open against the outside of the wall;
- the lights, at most :data:`~openglcontext_towns.heroes.cathedral.nunnery_plan.LIGHT_BUDGET`, lit for a camera inside the range's zone.

Zones: ``nunnery-ground-view`` and ``nunnery-upper-view`` show a floor to a camera on it, and ``nunnery-ground-hide`` and ``nunnery-upper-hide`` leave the other floor
and the stand-in undrawn. Both floors are shown where the stairwell is in sight: in the hall (``nunnery-hall-view``), on the landing (``nunnery-landing-view``), in the study
hall before the door to the hall (``nunnery-stairfoot-view``) and in the north end of the corridor and the cells west of it (``nunnery-stairhead-view``).
``nunnery-near`` and ``nunnery-far`` show the rooms or the stand-in to a camera outside, by the distance to the range.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from OpenGLContext.loaders.gltf.writer import PunctualLight, SceneNode, ZoneNode, zone_box

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.heroes.cathedral import (
    nunnery_cloister,
    nunnery_door,
    nunnery_exterior,
    nunnery_inside,
)
from openglcontext_towns.heroes.cathedral.assembly import SitePart
from openglcontext_towns.heroes.cathedral.doors import Leaf, door_pair
from openglcontext_towns.heroes.cathedral.nunnery_layout import nunnery_layout
from openglcontext_towns.heroes.cathedral.nunnery_plan import GROUND, UPPER, NunneryPlan
from openglcontext_towns.heroes.cathedral.pieces import any_model, known_piece
from openglcontext_towns.heroes.cathedral.site import SitePlan
from openglcontext_towns.heroes.model import Model, build_model, placed
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.rng import Stream
from openglcontext_towns.views import View

__all__ = ['build_nunnery', 'VIEWS', 'INDOOR_SKY', 'NEAR', 'FAR']

#: How much of the sky's light reaches the rooms.
INDOOR_SKY = 0.12
#: The distance within which the rooms are drawn to a camera outside, and the distance to which the stand-in is drawn.
NEAR, FAR = 6.0, 90.0


def _coverage(radius: float, near: float, far: float, *, fov_degrees: float = 60.0) -> list[float]:
    """The screen-coverage figures of a three-level chain whose second level takes over at ``near`` metres and its third at ``far``."""
    scale = radius / math.tan(math.radians(fov_degrees) / 2.0)
    return [min(1.0, scale / near), min(1.0, scale / far), 0.0]


def _model_coverage(model: Model, near: float, far: float) -> list[float]:
    low, high = model.bounds()
    return _coverage(float(np.linalg.norm(high - low)) / 2.0, near, far)


def _weathering(seed: int, age: float) -> Callable[[], Weathering]:
    def make() -> Weathering:
        return Weathering(Stream(seed, 'nunnery-age'), age=age, height=12.0, size=(10.0, 42.0), irregularity=0.1)
    return make


def _light(name: str, position: tuple[float, float, float], colour: tuple[float, float, float], intensity: float, reach: float) -> SceneNode:
    return SceneNode(name='light-nunnery-%s' % name, translation=position, light=PunctualLight('point', colour, intensity, range=reach, name='nunnery-' + name))


def build_nunnery(library: MaterialLibrary, cache: MaterialCache, site: SitePlan, *, seed: int = 7, door_open: bool = False) -> SitePart:
    """Build every model of the range and assemble its nodes; the porter's door starts shut, or open with ``door_open``."""
    plan = NunneryPlan(site=site)
    ox, oz = site.range.centre
    models: dict[str, Model] = {}
    missing: list[str] = []

    def at(x: float, y: float, z: float) -> tuple[float, float, float]:
        """A point of the range's frame in the close's."""
        return (ox + x, y, oz + z)

    def lay(name: str, builder: Callable[[Frame], None], levels: tuple[int, ...] = (0, 1, 2), cell: float | tuple[float, ...] = 1.0,
            weathering: Callable[[], Weathering | None] | None = None) -> Model:
        models[name] = build_model(library, name, builder, levels=levels, cell=cell, weathering=weathering)
        return models[name]

    ext = lay('nunnery-exterior', lambda f: nunnery_exterior.build_exterior(f, plan), cell=(1.0, 2.5, 8.0), weathering=_weathering(seed, 0.5))
    ground = lay('nunnery-ground-shell', lambda f: nunnery_inside.build_ground_shell(f, plan), levels=(0, 1), cell=(1.5, 4.0))
    upper = lay('nunnery-upper-shell', lambda f: nunnery_inside.build_upper_shell(f, plan), levels=(0, 1), cell=(1.5, 4.0))
    stand = lay('nunnery-standin', lambda f: nunnery_exterior.build_standin(f, plan), levels=(0,))
    cross_z = site.cross_walk.centre[1] - oz
    gap = (cross_z - site.cross_walk_width / 2.0, cross_z + site.cross_walk_width / 2.0)
    walk = lay('nunnery-walk', lambda f: nunnery_cloister.build_walk(f, plan, gap), cell=4.0)
    cross_length = site.cross_walk.width + 1.0
    cross = lay('nunnery-crosswalk', lambda f: nunnery_cloister.build_cross_walk(f, plan, cross_length), cell=4.0)

    quiet = {'OGLC_collides': False}
    exterior_node = placed(ext, cache, at(0.0, 0.0, 0.0), 0.0, name='nunnery-exterior', coverage=_coverage(22.0, 70.0, 170.0))
    walk_node = placed(walk, cache, at(0.0, 0.0, 0.0), 0.0, name='nunnery-walk', coverage=_coverage(22.0, 60.0, 150.0))
    cross_node = placed(cross, cache, (site.cross_walk.x0, 0.0, site.cross_walk.centre[1]), 0.0, name='nunnery-crosswalk', coverage=_coverage(8.0, 50.0, 120.0))
    standin_node = placed(stand, cache, at(0.0, 0.0, 0.0), 0.0, name='nunnery-standin', extras=quiet)
    door_lamp = next(lamp for lamp in plan.lanterns() if lamp.name == 'door-lantern')
    models['nun_hanging_lamp'] = any_model(library, 'nun_hanging_lamp')
    lantern_node = placed(models['nun_hanging_lamp'], cache, at(door_lamp.x, door_lamp.y + 0.67, door_lamp.z), 0.0, name='nunnery-door-lantern', extras={'prop': 'lamp', **quiet},
                          coverage=_model_coverage(models['nun_hanging_lamp'], 12.0, 40.0))

    placements = list(nunnery_layout(plan, statue=site.church.look.statue_small))
    ground_nodes = [placed(ground, cache, at(0.0, 0.0, 0.0), 0.0, name='nunnery-ground-shell', coverage=[0.5, 0.0])]
    upper_nodes = [placed(upper, cache, at(0.0, 0.0, 0.0), 0.0, name='nunnery-upper-shell', coverage=[0.5, 0.0])]
    for p in placements:
        if not known_piece(p.name):
            if p.name not in missing:
                missing.append(p.name)
            continue
        if p.name not in models:
            models[p.name] = any_model(library, p.name)
        model = models[p.name]
        size = float(np.linalg.norm(model.bounds()[1] - model.bounds()[0]))
        near, far = (3.0, 9.0) if size < 0.6 else (8.0, 22.0)
        node = placed(model, cache, at(p.x, p.y, p.z), p.yaw, name=p.node, extras=p.node_extras(), coverage=_model_coverage(model, near, far), scale=p.scale)
        (upper_nodes if plan.rooms()[p.room].level == UPPER else ground_nodes).append(node)
    ground_group = SceneNode(name='nunnery-ground', children=ground_nodes)
    upper_group = SceneNode(name='nunnery-upper', children=upper_nodes)

    # the leaves of the doors: the porter's pair swings, the others stand open against the wall
    leaf_models: dict[tuple[float, float, bool], Model] = {}

    def leaf_model(leaf: nunnery_door.DoorLeaf) -> Model:
        key = nunnery_door.leaf_dimensions(leaf)
        if key not in leaf_models:
            leaf_models[key] = lay('nunnery-door-leaf-%s-%s%s' % (key[0], key[1], '-r' if key[2] else ''), lambda f: nunnery_door.build_leaf(f, leaf.width, leaf.height, mirror=leaf.mirror))
        return leaf_models[key]

    porter = [Leaf(leaf.name, leaf_model(leaf), at(*leaf.hinge), leaf.shut, leaf.opened, {'prop': 'door', 'door': 'north'}) for leaf in nunnery_door.porter_leaves(plan)]
    door = plan.opening('north-door')
    near_box = zone_box((door.width + 3.0, 3.6, NEAR + 1.0))
    centre = at(door.centre, 1.8, plan.z_out - 1.0 + (NEAR + 1.0) / 2.0)
    door_near = SceneNode(name='nunnery-door-near', translation=centre, zone=ZoneNode('nunnery-door-near', near_box, priority=3, shows=(ground_group, upper_group)))
    door_near_hide = SceneNode(name='nunnery-door-near-hide', translation=centre, zone=ZoneNode('nunnery-door-near-hide', near_box, priority=4, hides=(standin_node,)))
    closed_node, open_node = door_pair('nunnery-door', porter, cache, opened=door_open, coverage=[0.12, 0.04, 0.0], open_children=(door_near, door_near_hide))
    standing = []
    for leaf in nunnery_door.standing_leaves(plan):
        standing.append(placed(leaf_model(leaf), cache, at(*leaf.hinge), leaf.opened, name='nunnery-%s-leaf' % leaf.name, extras={'prop': 'door', 'OGLC_collides': False}, coverage=[0.12, 0.04, 0.0]))

    # the lights, lit for a camera inside the range's box
    lights = []
    for lamp in plan.lanterns():
        lights.append(_light(lamp.name, at(lamp.x, lamp.y, lamp.z), lamp.colour, lamp.intensity, lamp.range))
    pad = 2.0
    light_zone = SceneNode(name='nunnery-lights', translation=at(0.0, plan.plate / 2.0, 0.0),
                           zone=ZoneNode('nunnery-lights', zone_box((plan.width + 2 * pad, plan.plate + 2 * pad, plan.length + 2 * pad)), priority=1, lights=tuple(lights)))

    zones = _zones(plan, at, ground_group, upper_group, standin_node)
    nodes = [exterior_node, walk_node, cross_node, lantern_node, standin_node, ground_group, upper_group, closed_node, open_node, *standing, *lights, light_zone, *zones]
    named = {'nunnery-exterior': exterior_node, 'nunnery-walk': walk_node, 'nunnery-crosswalk': cross_node, 'nunnery-standin': standin_node, 'nunnery-ground': ground_group,
             'nunnery-upper': upper_group, 'nunnery-door-closed': closed_node, 'nunnery-door-open': open_node, 'nunnery-door-lantern': lantern_node}
    return SitePart(nodes, named, models, placements, missing)


def _zones(plan: NunneryPlan, at: Callable[[float, float, float], tuple[float, float, float]], ground: SceneNode, upper: SceneNode, standin: SceneNode) -> list[SceneNode]:
    """The zones that show the rooms to a camera in them or near the range, and the stand-in to one far from it."""
    rooms = plan.rooms()
    x, z = plan.x_in + 0.1, plan.z_in + 0.1
    up, top = plan.floor_up, plan.plate + 0.4
    out: list[SceneNode] = []

    def zone(name: str, centre: tuple[float, float, float], size: tuple[float, float, float], *, priority: int, shows: tuple[SceneNode, ...] = (), hides: tuple[SceneNode, ...] = (),
             indoors: bool = False) -> None:
        environment = {'intensity': INDOOR_SKY} if indoors else None
        out.append(SceneNode(name=name, translation=at(*centre), zone=ZoneNode(name, zone_box(size), priority=priority, blend=0.3 if indoors else 0.0, environment=environment, shows=shows, hides=hides)))

    zone('nunnery-ground-view', (0.0, up / 2.0, 0.0), (2 * x, up, 2 * z), priority=5, shows=(ground,), indoors=True)
    zone('nunnery-ground-hide', (0.0, up / 2.0, 0.0), (2 * x, up, 2 * z), priority=5, hides=(standin, upper))
    zone('nunnery-upper-view', (0.0, (up + top) / 2.0, 0.0), (2 * x, top - up, 2 * z), priority=5, shows=(upper,), indoors=True)
    zone('nunnery-upper-hide', (0.0, (up + top) / 2.0, 0.0), (2 * x, top - up, 2 * z), priority=5, hides=(standin, ground))
    hall = rooms['hall']
    zone('nunnery-hall-view', (0.0, up / 2.0, (hall.z0 + hall.z1) / 2.0), (2 * x, up, hall.z1 - hall.z0 + 0.2), priority=6, shows=(ground, upper), indoors=True)
    landing = rooms['landing']
    zone('nunnery-landing-view', (0.0, (up + top) / 2.0, (landing.z0 + landing.z1) / 2.0), (2 * x, top - up, landing.z1 - landing.z0 + 0.2), priority=6, shows=(upper, ground), indoors=True)
    # the stairwell is also seen up through the hall's inner door from close beside it, and down from the corridor and from the cells on its west side
    door = next(o for wall in plan.walls(GROUND) for o in plan.openings_in(wall.name, GROUND) if o.name == 'door-study-hall')
    east, south = door.centre + door.width / 2.0 + 0.1, rooms['study-hall'].z1 - 2.1
    zone('nunnery-stairfoot-view', ((east - x) / 2.0, up / 2.0, (south + hall.z0) / 2.0), (east + x, up, hall.z0 - south), priority=6, shows=(ground, upper))
    east, south = rooms['corridor'].x1 + 0.1, rooms['cell-w2'].z0 - 0.1
    zone('nunnery-stairhead-view', ((east - x) / 2.0, (up + top) / 2.0, (south + landing.z0) / 2.0), (east + x, top - up, landing.z0 - south), priority=6, shows=(ground, upper))
    near = (plan.width + 2 * NEAR, plan.plate + 3.0, plan.length + 2 * NEAR)
    zone('nunnery-near', (0.0, (plan.plate + 3.0) / 2.0, 0.0), near, priority=3, shows=(ground, upper))
    zone('nunnery-near-hide', (0.0, (plan.plate + 3.0) / 2.0, 0.0), near, priority=4, hides=(standin,))
    far = (plan.width + 2 * FAR, plan.plate + 30.0, plan.length + 2 * FAR)
    zone('nunnery-far', (0.0, (plan.plate + 30.0) / 2.0, 0.0), far, priority=2, shows=(standin,))
    return out


def _view(plan: NunneryPlan, name: str, eye: tuple[float, float, float], target: tuple[float, float, float], fov: float = 62.0) -> View:
    """A camera given in the range's frame, as a :class:`~openglcontext_towns.views.View` in the close's."""
    ex, ez = plan.to_site(eye[0], eye[2])
    tx, tz = plan.to_site(target[0], target[2])
    return View(name, (ex, eye[1], ez), (tx, target[1], tz), fov)


def _views() -> tuple[View, ...]:
    plan = NunneryPlan()
    up = plan.floor_up
    return (
        _view(plan, 'nunnery-plaza', (-13.0, 1.7, 33.0), (0.0, 4.5, 20.0), 58.0),
        _view(plan, 'nunnery-garth', (-18.0, 1.7, 4.0), (-4.5, 3.6, 2.0), 62.0),
        _view(plan, 'nunnery-walk', (-5.9, 1.6, 19.0), (-5.9, 1.9, -14.0), 66.0),
        _view(plan, 'nunnery-cell', (-1.3, up + 1.55, 10.1), (-3.2, up + 0.5, 10.4), 70.0),
        _view(plan, 'nunnery-library', (-2.6, 1.65, 5.9), (1.4, 1.3, -1.5), 72.0),
        _view(plan, 'nunnery-study-hall', (-3.0, 1.65, 13.4), (1.0, 1.0, 9.0), 70.0),
        _view(plan, 'nunnery-kitchen', (-2.6, 1.65, -12.2), (2.6, 0.9, -14.6), 72.0),
        _view(plan, 'nunnery-refectory', (-3.1, 1.65, -4.3), (1.5, 1.1, -9.5), 70.0),
        _view(plan, 'nunnery-abbess', (-1.3, up + 1.6, 0.0), (-3.0, up + 0.8, -4.2), 72.0),
        _view(plan, 'nunnery-washroom', (1.4, up + 1.6, -0.1), (3.3, up + 0.9, -3.4), 72.0),
        _view(plan, 'nunnery-corridor', (0.0, up + 1.6, 11.0), (0.0, up + 1.5, -12.0), 66.0),
        _view(plan, 'nunnery-oratory', (0.0, up + 1.65, -13.4), (0.0, up + 1.2, -20.0), 66.0),
        _view(plan, 'nunnery-stair', (-1.2, 1.65, 19.5), (3.0, 2.4, 16.0), 70.0),
    )


#: The cameras written into the document: the range from the plaza, from the garth and from the walk, then a cell, the library, the study hall, the kitchen, the refectory, the abbess's room, the oratory and the stair.
VIEWS = _views()
