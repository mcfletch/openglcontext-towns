"""The church assembled as nodes of the site's document: the exterior in levels of detail, the interior shown by zones, the doors that open, the furnishings and the lights.

The part's nodes, in the church's frame:

- ``church-exterior`` - the building from outside: the west front, the two towers, every bay of both sides with its buttresses and roof, the apse and the aisles' ends,
  each part shared between the nodes that place it and drawn in three levels of detail (``MSFT_lod``);
- ``church-interior`` - the nave, the aisles, the balconies, the vault, the apse and every furnishing as a node of its own, shown only to a camera inside, at an
  open door or at a window; each piece's ``extras`` name its ``prop`` and the room it is in;
- ``church-standin`` - the nave as masses, shown to a camera far in front of an open door;
- ``great-door-closed`` and ``great-door-open`` - the two leaves of the great doors shut and swung open, ``wicket-closed`` and ``wicket-open`` the small door in the left leaf (in
  ``great-door-closed``, so it exists only while the great doors are shut), ``cloister-door-closed`` and ``cloister-door-open`` the pointed door from the south aisle to the
  cloister walk. The zones that look through an open door are children of its open node. The leaf not shown has ``OGLC_collides: false``, so the collision mesh the engine
  builds once from every node is the one of the doors' state when the file is written;
- the ``window-*`` markers, nodes with no mesh whose ``extras`` say what each apse window and the rose show, and ``light-*`` nodes.

A camera inside the church draws the outside only where a doorway looks out on it: :mod:`~openglcontext_towns.heroes.cathedral.sight` gathers
``church-exterior`` by doorway and adds the zones, once the whole site is built.

Zones: ``church-inside`` shows the interior to a camera in the church and lights it, ``great-door-near`` and ``wicket-near`` the interior to a camera before an open door,
``great-door-far`` the stand-in beyond that.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from OpenGLContext.loaders.gltf.writer import PunctualLight, SceneNode, ZoneNode, zone_box

from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.heroes.cathedral import (
    apse_exterior,
    buttress,
    church_doors,
    church_standin,
    dapple,
    exterior_bay,
    inside_apse,
    inside_bay,
    inside_floor,
    inside_pier,
    inside_west,
    nave_roof,
    stair,
    tower,
    vault,
    west_front,
)
from openglcontext_towns.heroes.cathedral.assembly import Shell, SitePart
from openglcontext_towns.heroes.cathedral.doors import Leaf, door_pair
from openglcontext_towns.heroes.cathedral.layout import Lamp, church_lamps, church_layout, window_markers
from openglcontext_towns.heroes.cathedral.modelops import mirror_model
from openglcontext_towns.heroes.cathedral.pieces import piece_model, register_pieces
from openglcontext_towns.heroes.cathedral.plan import CathedralPlan
from openglcontext_towns.heroes.model import Model, build_model, placed
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.rng import Stream
from openglcontext_towns.views import View

__all__ = ['build_church', 'VIEWS', 'INDOOR_SKY', 'NEAR', 'FAR', 'coverage']

#: How much of the sky's light reaches the nave.
INDOOR_SKY = 0.45
#: The distance within which an open door shows the interior, and the distance to which it shows the stand-in.
NEAR, FAR = 14.0, 140.0
NO_COLLISION = {'OGLC_collides': False}

VIEWS = (
    View('church-west', (16.0, 3.0, 40.0), (0.0, 13.0, 0.0), 55.0),
    View('church-doors', (4.0, 2.0, 9.0), (0.0, 5.5, 0.0), 72.0),
    View('church-flank', (46.0, 9.0, 8.0), (9.0, 11.0, -22.0), 60.0),
    View('church-aerial', (40.0, 44.0, 52.0), (16.0, 6.0, -24.0), 56.0),
    View('church-apse-outside', (-14.0, 9.0, -82.0), (0.0, 9.0, -52.0), 54.0),
    View('church-nave', (0.0, 1.7, -2.6), (0.0, 9.0, -42.0), 72.0),
    View('church-back', (0.0, 1.7, -39.0), (0.0, 9.5, -1.6), 74.0),
    View('church-balcony', (7.2, 7.6, -22.0), (-4.5, 9.5, -39.0), 76.0),
    View('church-altar', (0.0, 1.8, -31.0), (0.0, 3.2, -47.0), 62.0),
    View('church-apse-glass', (0.0, 2.6, -39.0), (0.0, 10.0, -51.0), 72.0),
    View('church-stair', (6.9, 1.7, -2.9), (8.4, 5.5, -9.5), 74.0),
    View('church-aisle', (7.4, 1.7, -4.0), (7.4, 4.0, -30.0), 72.0),
    View('church-font', (-1.0, 1.7, -1.9), (-3.6, 0.9, -4.4), 70.0),
    View('church-cloister', (21.0, 1.7, -31.9), (9.8, 1.5, -31.9), 66.0),
    View('church-statue', (2.6, 2.4, -41.0), (0.0, 2.8, -48.2), 55.0),
)


def coverage(radius: float, near: float, far: float, *, fov_degrees: float = 60.0) -> list[float]:
    """The screen-coverage figures of a three-level chain whose second level takes over at ``near`` metres and its third at ``far``."""
    scale = radius / math.tan(math.radians(fov_degrees) / 2.0)
    return [min(1.0, scale / near), min(1.0, scale / far), 0.0]


def _model_coverage(model: Model, near: float, far: float) -> list[float]:
    low, high = model.bounds()
    return coverage(float(np.linalg.norm(high - low)) / 2.0, near, far)


def _weathering(seed: int, age: float, height: float = 30.0) -> Callable[[], Weathering]:
    def make() -> Weathering:
        return Weathering(Stream(seed, 'church-age'), age=age, height=height, size=(24.0, 60.0), irregularity=0.0)
    return make


def _light(lamp: Lamp) -> SceneNode:
    return SceneNode(name='light-%s' % lamp.name, translation=(lamp.x, lamp.y, lamp.z), light=PunctualLight('point', lamp.colour, lamp.intensity, range=lamp.range, name=lamp.name))


def build_church(library: MaterialLibrary, cache: MaterialCache, plan: CathedralPlan | None = None, *, seed: int = 7, door_open: bool = False, wicket_open: bool = False,
                 cloister_open: bool = False) -> SitePart:
    """Build every model of the church and assemble its nodes; the great doors start shut or standing open with ``door_open``, the wicket and the cloister door likewise."""
    plan = plan or CathedralPlan()
    register_pieces()
    models: dict[str, Model] = {}
    missing: list[str] = []

    def lay(name: str, builder: Callable[[Frame], None], levels: tuple[int, ...] = (0, 1, 2), cell: float | tuple[float, ...] = (2.5, 4.0, 8.0), age: float = 0.1,
            weather: bool = True) -> Model:
        models[name] = build_model(library, name, builder, levels=levels, cell=cell, weathering=_weathering(seed, age) if weather else None)
        return models[name]

    # ---------------------------------------------------------------- the exterior
    ex_bay = lay('exterior-bay', lambda f: exterior_bay.build_bay_side(f, plan))
    ex_bay_tower = lay('exterior-bay-tower', lambda f: exterior_bay.build_bay_side(f, plan, tower=True))
    ex_bay_door = lay('exterior-bay-door', lambda f: exterior_bay.build_bay_side(f, plan, door=True))
    but = lay('buttress', lambda f: buttress.build_buttress(f, plan))
    roof = lay('nave-roof', lambda f: nave_roof.build_roof_bay(f, plan))
    front = lay('west-front', lambda f: west_front.build_west_front(f, plan))
    south_tower = lay('tower-south', lambda f: tower.build_tower(f, plan))
    north_tower = mirror_model(south_tower, 'tower-north')
    models['tower-north'] = north_tower
    apse = lay('apse-exterior', lambda f: apse_exterior.build_apse_exterior(f, plan))
    ends = lay('aisle-end-south', lambda f: apse_exterior.build_aisle_ends(f, plan))
    models['aisle-end-north'] = mirror_model(ends, 'aisle-end-north')

    # what the nave sees of those: the windows and doorways alone, for a camera that is not drawing the walls
    def openings(name: str, builder: Callable[[Frame], None]) -> Model:
        return lay(name + '-openings', builder, levels=(0,))

    in_openings = {
        'exterior-bay': openings('exterior-bay', lambda f: exterior_bay.build_bay_openings(f, plan)),
        'exterior-bay-tower': openings('exterior-bay-tower', lambda f: exterior_bay.build_bay_openings(f, plan, tower=True)),
        'exterior-bay-door': openings('exterior-bay-door', lambda f: exterior_bay.build_bay_openings(f, plan, door=True)),
        'west-front': openings('west-front', lambda f: west_front.build_west_openings(f, plan)),
        'tower-south': openings('tower-south', lambda f: tower.build_tower_openings(f, plan)),
        'apse-exterior': openings('apse-exterior', lambda f: apse_exterior.build_apse_openings(f, plan)),
        'aisle-end-south': openings('aisle-end-south', lambda f: apse_exterior.build_aisle_end_openings(f, plan)),
    }
    in_openings['tower-north'] = mirror_model(in_openings['tower-south'], 'tower-north-openings')
    in_openings['aisle-end-north'] = mirror_model(in_openings['aisle-end-south'], 'aisle-end-north-openings')
    shells_outside: list[Shell] = []

    def at(model: Model, x: float, y: float, z: float, yaw: float, name: str, reach: tuple[float, float], casts: int = -1) -> SceneNode:
        node = placed(model, cache, (x, y, z), yaw, name=name, coverage=_model_coverage(model, *reach))
        shells_outside.append(Shell(node, model, (x, y, z), yaw, in_openings.get(model.name), casts))
        return node

    exterior: list[SceneNode] = []
    big = (70.0, 200.0)
    exterior.append(at(front, 0.0, 0.0, 0.0, 0.0, 'west-front', big))
    exterior.append(at(south_tower, 0.0, 0.0, 0.0, 0.0, 'tower-south', big))
    exterior.append(at(north_tower, 0.0, 0.0, 0.0, 0.0, 'tower-north', big))
    exterior.append(at(apse, 0.0, 0.0, 0.0, 0.0, 'apse-exterior', big))
    exterior.append(at(ends, 0.0, 0.0, 0.0, 0.0, 'aisle-end-south', big))
    exterior.append(at(models['aisle-end-north'], 0.0, 0.0, 0.0, 0.0, 'aisle-end-north', big))
    for k in range(plan.bays):
        z = plan.bay_z(k)
        for side, yaw in (('south', 0.0), ('north', math.pi)):
            model = ex_bay_tower if k < 1 else ex_bay_door if (k == plan.door_bay and side == 'south') else ex_bay
            exterior.append(at(model, 0.0, 0.0, z, yaw, 'bay-%s-%d' % (side, k), (55.0, 160.0)))
        exterior.append(at(roof, 0.0, 0.0, z, 0.0, 'roof-%d' % k, (60.0, 170.0)))
    for k in range(1, plan.bays + 1):
        z = plan.pier_z(k)
        for side, yaw in (('south', 0.0), ('north', math.pi)):
            # at the end of an aisle a buttress alone keeps the sun out of the corner, and its coarsest shape lets some by
            exterior.append(at(but, 0.0, 0.0, z, yaw, 'buttress-%s-%d' % (side, k), (45.0, 130.0), casts=1))
    exterior_group = SceneNode(name='church-exterior', children=exterior)

    # ---------------------------------------------------------------- the interior
    shells: dict[str, Model] = {}

    def shell(name: str, builder: Callable[[Frame], None], cell: float | tuple[float, ...] = (2.5, 5.0)) -> Model:
        shells[name] = lay(name, builder, levels=(0, 1), cell=cell, age=0.0)
        return shells[name]

    in_bay = shell('bay-in', lambda f: inside_bay.build_bay_in(f, plan))
    in_stair = shell('bay-in-stair', lambda f: inside_bay.build_bay_in(f, plan, stair=True))
    in_door = shell('bay-in-door', lambda f: inside_bay.build_bay_in(f, plan, door=True))
    pier = shell('pier-in', lambda f: inside_pier.build_pier_in(f, plan))
    vault_bay = shell('vault-bay', lambda f: vault.build_vault_bay(f, plan), cell=(8.0, 8.0))
    rib = shell('transverse-rib', lambda f: vault.build_transverse_rib(f, plan))
    dome = shell('apse-dome', lambda f: vault.build_apse_dome(f, plan), cell=(8.0, 8.0))
    floor = shell('floor', lambda f: inside_floor.build_floor(f, plan), cell=(8.0, 10.0))
    west = shell('west-in', lambda f: inside_west.build_west_in(f, plan))
    strip = shell('end-strip', lambda f: inside_west.build_end_strip(f, plan))
    apse_in = shell('apse-in', lambda f: inside_apse.build_apse_in(f, plan))
    east = shell('east-in', lambda f: inside_apse.build_east_in(f, plan))
    steps = shell('stair', lambda f: stair.build_stair(f, plan))
    mirrors = {name: mirror_model(shells[name], name + '-north') for name in ('end-strip', 'east-in', 'stair')}
    models.update({m.name: m for m in mirrors.values()})

    def inside(model: Model, x: float, y: float, z: float, yaw: float, name: str) -> SceneNode:
        return placed(model, cache, (x, y, z), yaw, name=name, coverage=[0.4, 0.0])

    interior: list[SceneNode] = [inside(floor, 0.0, 0.0, 0.0, 0.0, 'floor'), inside(west, 0.0, 0.0, 0.0, 0.0, 'west-in'), inside(apse_in, 0.0, 0.0, 0.0, 0.0, 'apse-in'),
                                 inside(dome, 0.0, 0.0, 0.0, 0.0, 'apse-dome'), inside(strip, 0.0, 0.0, 0.0, 0.0, 'end-strip-south'),
                                 inside(mirrors['end-strip'], 0.0, 0.0, 0.0, 0.0, 'end-strip-north'), inside(east, 0.0, 0.0, 0.0, 0.0, 'east-in-south'),
                                 inside(mirrors['east-in'], 0.0, 0.0, 0.0, 0.0, 'east-in-north'), inside(steps, 0.0, 0.0, 0.0, 0.0, 'stair-south'),
                                 inside(mirrors['stair'], 0.0, 0.0, 0.0, 0.0, 'stair-north')]
    for k in range(plan.bays):
        z = plan.bay_z(k)
        interior.append(inside(vault_bay, 0.0, 0.0, z, 0.0, 'vault-%d' % k))
        for side, yaw in (('south', 0.0), ('north', math.pi)):
            model = in_stair if k < plan.stair_bays else in_door if (k == plan.door_bay and side == 'south') else in_bay
            interior.append(inside(model, 0.0, 0.0, z, yaw, 'arcade-%s-%d' % (side, k)))
    for k in range(plan.bays + 1):
        z = plan.pier_z(k)
        interior.append(inside(rib, 0.0, 0.0, z, 0.0, 'rib-%d' % k))
        for side, yaw in (('south', 0.0), ('north', math.pi)):
            interior.append(inside(pier, 0.0, 0.0, z, yaw, 'pier-%s-%d' % (side, k)))

    placements = church_layout(plan)
    furnishings: list[SceneNode] = []
    for p in placements:
        if p.name not in models:
            try:
                models[p.name] = piece_model(library, p.name)
            except KeyError:
                missing.append(p.name)
                continue
        model = models[p.name]
        size = float(np.linalg.norm(model.bounds()[1] - model.bounds()[0]))
        reach = (6.0, 18.0) if size < 1.0 else (14.0, 45.0) if size < 6.0 else (30.0, 90.0)
        node = placed(model, cache, (p.x, p.y, p.z), p.yaw, name=p.node, extras=p.node_extras(), coverage=_model_coverage(model, *reach))
        if p.room == 'tower' or p.room == 'portal':
            exterior.append(node)
        else:
            furnishings.append(node)
    exterior_group.children = exterior
    interior_group = SceneNode(name='church-interior', children=[*interior, *furnishings])

    if plan.look.dapples:
        patch = shell('dapple-bay', lambda f: dapple.build_dapple_bay(f, plan))
        for k in dapple.dapple_bays(plan):
            interior.append(placed(patch, cache, (0.0, 0.0, plan.bay_z(k)), 0.0, name='dapple-%d' % k, extras=NO_COLLISION, coverage=[0.3, 0.0]))
    interior_group.children = [*interior, *furnishings]
    standin_model = lay('church-standin', lambda f: church_standin.build_standin(f, plan), levels=(0,), weather=False)
    standin = placed(standin_model, cache, (0.0, 0.0, 0.0), 0.0, name='church-standin', extras=NO_COLLISION)
    plaza_model = lay('plaza', lambda f: church_standin.build_plaza(f, plan), levels=(0,), cell=20.0, weather=False)
    plaza = placed(plaza_model, cache, (0.0, 0.0, 0.0), 0.0, name='plaza')

    # ---------------------------------------------------------------- the doors
    portal = plan.portal
    right_leaf = lay('great-leaf-right', lambda f: church_doors.build_great_leaf(f, plan, side=1.0), cell=4.0, weather=False)
    left_leaf = lay('great-leaf-left', lambda f: church_doors.build_great_leaf(f, plan, side=-1.0, wicket=True), cell=4.0, weather=False)
    left_solid = lay('great-leaf-left-solid', lambda f: church_doors.build_great_leaf(f, plan, side=-1.0, wicket=True, solid=True), cell=4.0, weather=False)
    wicket = lay('wicket', lambda f: church_doors.build_wicket(f, plan), weather=False)
    cloister = lay('cloister-leaf', lambda f: church_doors.build_cloister_leaf(f, plan), weather=False)
    open_yaw = math.radians(church_doors.OPEN_ANGLE)
    hinge_z = portal.leaf_z
    half = portal.width / 2.0
    figures = _model_coverage(right_leaf, 25.0, 80.0)
    wide = zone_box((2.0 * plan.nave_half + 1.0, 12.0, NEAR + 1.5))
    great_near = SceneNode(name='great-door-near', translation=(0.0, 6.0, (NEAR - 1.5) / 2.0 + 0.2), zone=ZoneNode('great-door-near', wide, priority=3, shows=(interior_group,)))
    near_hide = SceneNode(name='great-door-near-hide', translation=(0.0, 6.0, (NEAR - 1.5) / 2.0 + 0.2), zone=ZoneNode('great-door-near-hide', wide, priority=4, hides=(standin,)))
    far = SceneNode(name='great-door-far', translation=(0.0, 12.0, (NEAR - 1.5 + FAR) / 2.0), zone=ZoneNode('great-door-far', zone_box((24.0, 24.0, FAR - NEAR + 1.5)), priority=2, shows=(standin,)))
    wicket_x = -half + church_doors.WICKET_FROM_HINGE
    wicket_box = zone_box((4.0, 3.6, 9.0))
    wicket_near = SceneNode(name='wicket-near', translation=(wicket_x + 0.5, 1.8, 4.5), zone=ZoneNode('wicket-near', wicket_box, priority=3, shows=(interior_group,)))
    wicket_hide = SceneNode(name='wicket-near-hide', translation=(wicket_x + 0.5, 1.8, 4.5), zone=ZoneNode('wicket-near-hide', wicket_box, priority=4, hides=(standin,)))
    wicket_closed, wicket_swung = door_pair('wicket', [Leaf('leaf', wicket, (wicket_x, 0.0, hinge_z), 0.0, -open_yaw)], cache, opened=wicket_open, coverage=_model_coverage(wicket, 15.0, 50.0),
                                            open_children=[wicket_near, wicket_hide])
    great_closed, great_open = door_pair('great-door', [Leaf('right', right_leaf, (half, 0.0, hinge_z), 0.0, open_yaw), Leaf('left', left_leaf, (-half, 0.0, hinge_z), 0.0, -open_yaw, open_model=left_solid)],
                                         cache, opened=door_open, coverage=figures, open_children=[great_near, near_hide, far], closed_children=[wicket_closed, wicket_swung])
    door = plan.cloister_door()
    door_z = plan.door_bay_z()
    hinge = (plan.outer_x - plan.wall / 2.0, 0.0, door_z - door.width / 2.0)
    cloister_near = SceneNode(name='cloister-door-near', translation=(plan.outer_x + 3.0, 1.6, door_z), zone=ZoneNode('cloister-door-near', zone_box((6.0, 3.4, 3.2)), priority=3, shows=(interior_group,)))
    cloister_hide = SceneNode(name='cloister-door-near-hide', translation=(plan.outer_x + 3.0, 1.6, door_z), zone=ZoneNode('cloister-door-near-hide', zone_box((6.0, 3.4, 3.2)), priority=4, hides=(standin,)))
    cloister_closed, cloister_open_node = door_pair('cloister-door', [Leaf('leaf', cloister, hinge, math.pi / 2.0, math.pi)], cache, opened=cloister_open,
                                                    coverage=_model_coverage(cloister, 15.0, 50.0), open_children=[cloister_near, cloister_hide])

    # ---------------------------------------------------------------- the zones, the lights and the markers
    lamps = church_lamps(plan)
    lights = [_light(lamp) for lamp in lamps]
    length = plan.length
    zone_size = (2.0 * plan.aisle_x + 0.6, plan.crown + 2.0, length - plan.west_wall + 0.4)
    centre = (0.0, zone_size[1] / 2.0 - 0.2, -(length + plan.west_wall) / 2.0 + 0.2)
    inside_zone = SceneNode(name='church-inside', translation=centre, zone=ZoneNode('church-inside', zone_box(zone_size), priority=5, blend=0.3, environment={'intensity': plan.look.indoor_sky}, shows=(interior_group,),
                                                                                    lights=tuple(lights)))
    inside_hide = SceneNode(name='church-inside-hide', translation=centre, zone=ZoneNode('church-inside-hide', zone_box(zone_size), priority=5, hides=(standin,)))
    markers = [SceneNode(name=m.name, translation=(m.x, m.y, m.z), extras=dict(m.extras)) for m in window_markers(plan)]
    lanterns = [SceneNode(name='portal-lantern-%s' % name, translation=(x, 3.0, 0.6), light=PunctualLight('point', plan.look.candle, plan.look.portal_glow, range=5.0, name='portal-%s' % name))
                for name, x in (('left', -5.4), ('right', 5.4))]

    named = {'church-exterior': exterior_group, 'church-interior': interior_group, 'church-standin': standin, 'great-door-closed': great_closed, 'great-door-open': great_open,
             'wicket-closed': wicket_closed, 'wicket-open': wicket_swung, 'cloister-door-closed': cloister_closed, 'cloister-door-open': cloister_open_node}
    nodes: list[SceneNode] = [plaza, exterior_group, interior_group, standin, great_closed, great_open, cloister_closed, cloister_open_node, inside_zone, inside_hide, *lights, *markers, *lanterns]
    return SitePart(nodes=nodes, named=named, models=models, placements=placements, missing=missing, shells=shells_outside)

