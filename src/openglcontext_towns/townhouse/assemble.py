"""A townhouse with its inside, written as a glTF document.

:func:`build_townhouse` plans, furnishes and builds one house; :meth:`Townhouse.write` writes it. The document holds

- ``exterior`` - the house as the town generator builds it, its windows see-through and its front door standing open;
- ``room-...`` - one mesh for each room, and ``stair`` for the flights and the rails round the stairwell;
- a node for each furnishing, sharing the library's meshes and their levels of detail;
- ``ground`` - a piece of street in front and yard round the rest;
- the lights, each room's named by a zone of its own so that it lights that room, and a sun and sky fill named by zones
  outside the walls so that they stay out of doors;
- a camera in the street, one at the door, one in each room and one at the foot of the stair.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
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

from openglcontext_towns.biography import BuildingSpec
from openglcontext_towns.compose import build_volumes
from openglcontext_towns.engine import MaterialCache
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.model import Model, mesh_primitives, placed
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.pace import INDOOR_PACE
from openglcontext_towns.rng import Stream
from openglcontext_towns.townhouse.carve import Box, carve, interior_boxes, wing_boxes, wing_doorways
from openglcontext_towns.townhouse.floorplan import FloorPlan, Room, front_door_leaf, plan_house
from openglcontext_towns.townhouse.footprints import footprint
from openglcontext_towns.townhouse.furnish import Furnished, furnish, furnished_grid, wing_furnished
from openglcontext_towns.townhouse.joinery import GROUND_FLAGS, build_room, room_extent
from openglcontext_towns.townhouse.newel import Newel
from openglcontext_towns.townhouse.rect import Rect
from openglcontext_towns.townhouse.shell import exterior_stream, interior_house
from openglcontext_towns.townhouse.stairwork import build_balustrade, build_stair
from openglcontext_towns.townhouse.traderooms import floor_material
from openglcontext_towns.views import View

__all__ = ['Townhouse', 'build_townhouse', 'views_of', 'wing_rooms', 'INDOOR_SKY']

#: How much of the sky's light reaches a room.
INDOOR_SKY = 0.6
#: The share of the window's height at which each level of a furnishing takes over: its finest to about 40 m, so nothing
#: seen from inside or from the doorstep changes level.
COVERAGE = (0.03, 0.012, 0.0)
#: The room a camera keeps between itself and the furniture and the stair: as much of the first as the room has a spot
#: for.
CAMERA_GAPS = (0.8, 0.45, 0.2)
#: How far in front of a camera the floor is kept open, where the room has such a view.
CAMERA_AHEAD = 1.3
#: The plasters of the rooms.
PLASTERS = ('plaster_cream', 'plaster_white')
#: How far the paved street reaches from the front wall: past where the first camera stands.
STREET = 12.0
#: The sun and the fill from the sky: direction of travel, colour and intensity.
SUN = ((-0.55, -0.55, -0.62), (1.0, 0.89, 0.7), 3.2)
FILL = ((0.6, -0.45, 0.66), (0.62, 0.72, 0.95), 0.7)


@dataclass
class Townhouse:
    """A built house: the nodes of its document, the plan and furniture they were built from, and the views of it."""

    spec: BuildingSpec
    plan: FloorPlan
    furnished: Furnished
    nodes: list[SceneNode]
    views: list[View]
    #: Triangles of the finest level of everything drawn.
    triangles: int = 0
    models: dict[str, Model] = field(default_factory=dict)

    def write(self, path: Path) -> None:
        cameras = [camera_node(v.name, v.eye, v.target, yfov=math.radians(v.fov_degrees), znear=0.05) for v in self.views]
        write_glb([SceneNode(name='townhouse', children=self.nodes), *cameras], path=str(path))


class _Meshes:
    """Meshes built by drawing in a frame, made into nodes, their triangles counted."""

    def __init__(self, library: MaterialLibrary) -> None:
        self.materials = {n: library[n] for n in library._materials}
        self.cache = MaterialCache(library)
        self.triangles = 0

    def builder(self, cell: float = 1.0) -> tuple[MeshBuilder, Frame]:
        mesh = MeshBuilder(self.materials, cell=cell)
        return mesh, Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0)

    def node(self, mesh: MeshBuilder, name: str, extras: dict | None = None, *, cut: Sequence[Box] = ()) -> SceneNode:
        """The node of what ``mesh`` holds, less whatever of it lies inside the boxes of ``cut``."""
        made = mesh.mesh(name)
        if cut:
            kept = []
            for primitive in made.primitives:
                assert primitive.indices is not None, 'a MeshBuilder indexes every primitive'
                primitive.attributes, indices = carve(primitive.attributes, primitive.indices, cut)
                primitive.indices = indices
                if len(indices):
                    kept.append(primitive)
            made.primitives = kept
        self.triangles += sum(int(np.asarray(p.indices).size) for p in made.primitives) // 3
        return SceneNode(name=name, mesh=mesh_primitives(made, self.cache), extras=extras)


def _exterior(meshes: _Meshes, spec: BuildingSpec, plan: FloorPlan, seed: int) -> SceneNode:
    house = interior_house(spec.house, back_door=not plan.shell.no_back_door, wing=plan.wing is not None)
    mesh = MeshBuilder(meshes.materials, cell=0.6)
    weathering = Weathering(Stream(seed, 'townhouse-age', spec.id), age=min(spec.wear, 0.55), height=sum(house.storeys),
                            size=(house.width, house.depth), irregularity=0.0)
    # the shell's front wall is the main block's, so a cross wing stands in front of z = 0
    frame = Frame(mesh, (0.0, 0.0, plan.shell.wing_proj), 0.0, weathering, detail=0)
    frame.hollow = True
    with frame.active():
        build_volumes(frame, house, exterior_stream(spec, seed))
    wing = plan.shell.annex
    return meshes.node(mesh, 'exterior', cut=[*interior_boxes(plan.shell), *(wing_boxes(wing) + wing_doorways(plan.shell) if wing is not None and plan.wing is not None else [])])


def _ground(meshes: _Meshes, plan: FloorPlan) -> SceneNode:
    """Cobbles along the street and trodden earth round the other three sides."""
    mesh, frame = meshes.builder(1.5)
    w, d = plan.shell.width, plan.shell.depth
    pieces = (('cobble_warm', Rect(-9.0, 0.0, w + 9.0, STREET)), ('yard_mud', Rect(-9.0, -d - 7.0, w + 9.0, -d)),
              ('yard_mud', Rect(-9.0, -d, 0.0, 0.0)), ('yard_mud', Rect(w, -d, w + 9.0, 0.0)))
    for material, r in pieces:
        frame.quad(material, (r.x0, 0.0, r.z1), (r.x1, 0.0, r.z1), (r.x1, 0.0, r.z0), (r.x0, 0.0, r.z0), cell=1.5)
    return meshes.node(mesh, 'ground')


def _rooms(meshes: _Meshes, spec: BuildingSpec, plan: FloorPlan, furnished: Furnished, seed: int) -> list[SceneNode]:
    stream = Stream(seed, 'townhouse-rooms', spec.id)
    plaster = stream.child('plaster').choice(PLASTERS)
    nodes = []
    for room in plan.rooms:
        mesh, frame = meshes.builder()
        build_room(frame, plan, spec, room, stream, plaster, floor=floor_material(spec, room), fireplace=not furnished.hearth_taken)
        nodes.append(meshes.node(mesh, f'room-{room.id}'))
    wing = plan.shell.annex
    if wing is not None and plan.wing is not None:
        for room in plan.wing.rooms:
            mesh = MeshBuilder(meshes.materials, cell=1.0)
            frame = Frame(mesh, (wing.x, 0.0, wing.fronts[room.storey]), math.pi, None, detail=0)
            build_room(frame, plan.wing, spec, room, stream.child('wing'), plaster, floor=None, fireplace=False)
            nodes.append(meshes.node(mesh, f'room-wing-{room.id}'))
    if plan.stair is not None:
        # one mesh for every flight and rail: a zone's lights reach a whole mesh, so each room's reach the underside of the
        # flight above it
        count = len(plan.shell.storeys)
        mesh, frame = meshes.builder()
        for storey in range(count):
            if storey + 1 < count:
                build_stair(frame, plan, storey)
            if storey > 0:
                build_balustrade(frame, plan, storey)
        nodes.append(meshes.node(mesh, 'stair'))
    return nodes


def _furniture(meshes: _Meshes, library: MaterialLibrary, furnished: Furnished) -> tuple[list[SceneNode], dict[str, Model]]:
    models: dict[str, Model] = {}
    nodes = []
    for i, p in enumerate(furnished.placements):
        if p.name not in models:
            models[p.name] = furnishing_model(library, p.name)
        model = models[p.name]
        meshes.triangles += model.triangles(0)
        extras = None if p.how in ('floor', 'hearth') else {'OGLC_collides': False}
        nodes.append(placed(model, meshes.cache, (p.x, p.y, p.z), p.yaw, name=f'{p.room}-{p.name}-{i}', scale=p.scale,
                            coverage=COVERAGE[:len(model.levels)], extras=extras))
    return nodes, models


def _direction(name: str, toward: tuple[float, float, float], color: tuple[float, float, float], intensity: float) -> SceneNode:
    """A directional light travelling along ``toward``; a glTF light shines down its node's -Z."""
    d = np.asarray(toward, dtype='f8') / np.linalg.norm(toward)
    start = np.array([0.0, 0.0, -1.0])
    axis = np.cross(start, d)
    w = 1.0 + float(start @ d)
    q = np.array([*axis, w])
    q /= np.linalg.norm(q)
    return SceneNode(name=name, rotation=tuple(float(v) for v in q), light=PunctualLight('directional', color, intensity, name=name))


def _lights(plan: FloorPlan, furnished: Furnished) -> list[SceneNode]:
    """The lights and the zones that keep each where it belongs."""
    nodes: list[SceneNode] = []
    by_room: dict[str, list[SceneNode]] = {}
    for i, light in enumerate(furnished.lights):
        name = f'light-{light.room}-{i}'
        node = SceneNode(name=name, translation=(light.x, light.y, light.z),
                         light=PunctualLight('point', light.color, light.intensity, range=light.range, name=name))
        by_room.setdefault(light.room, []).append(node)
        nodes.append(node)
    for room in [*plan.rooms, *wing_rooms(plan)]:
        storey = plan.shell.storeys[room.storey]
        extent = room_extent(plan, room).grown(-0.02)
        low, high = storey.floor - 0.015, storey.ceiling - 0.005
        centre = (extent.centre[0], (low + high) / 2, extent.centre[1])
        zone = ZoneNode(f'zone-{room.id}', zone_box((extent.width, high - low, extent.depth)), priority=3,
                        environment={'intensity': INDOOR_SKY}, lights=tuple(by_room.get(room.id, ())), walk_pace=INDOOR_PACE)
        nodes.append(SceneNode(name=f'zone-{room.id}', translation=centre, zone=zone))
    sun = _direction('sun', *SUN)
    fill = _direction('sky-fill', *FILL)
    nodes += [sun, fill]
    w, d = plan.shell.width, plan.shell.depth
    front = max(s.front for s in plan.shell.storeys)
    reach, high = 14.0, 20.0
    outside = {'street': Rect(-reach, front + 0.03, w + reach, front + reach), 'back': Rect(-reach, -d - reach, w + reach, -d - 0.03),
               'left': Rect(-reach, -d, -0.03, front), 'right': Rect(w + 0.03, -d, w + reach, front)}
    for name, r in outside.items():
        nodes.append(SceneNode(name=f'outdoors-{name}', translation=(r.centre[0], high / 2 - 0.5, r.centre[1]),
                               zone=ZoneNode(f'outdoors-{name}', zone_box((r.width, high, r.depth)), priority=1, lights=(sun, fill))))
    return nodes


def _open_ahead(eye: tuple[float, float], target: tuple[float, float], taken: Sequence[Rect]) -> bool:
    """Whether the first :data:`CAMERA_AHEAD` metres of the way from ``eye`` to ``target`` pass over none of ``taken``."""
    far = math.dist(eye, target)
    if far < 1e-6:
        return False
    for k in range(1, 9):
        t = CAMERA_AHEAD * k / 8 / far
        x, z = eye[0] + (target[0] - eye[0]) * t, eye[1] + (target[1] - eye[1]) * t
        if any(r.grown(0.15).contains(x, z) for r in taken):
            return False
    return True


def _room_view(plan: FloorPlan, furnished: Furnished, room: Room) -> View | None:
    """A view of ``room`` from a place a walker can stand, as far from what it looks at as is clear."""
    storey = plan.shell.storeys[room.storey]
    here = [p for p in furnished.placements if p.room == room.id]
    things = [p for p in here if p.how == 'floor']
    taken = [footprint(p.name, p.x, p.z, p.yaw, p.scale) for p in things]
    grid = plan.grid(room.storey)
    for rect in taken:
        grid.block(rect, clearance=0.12)
    spots = grid.reach(plan.entry(room.storey)).points(room.rect)
    if not spots:
        return None
    cx, cz = room.rect.centre
    if things:
        cx = (cx + sum(p.x for p in things) / len(things)) / 2
        cz = (cz + sum(p.z for p in things) / len(things)) / 2

    def prefer(clear: Callable[[tuple[float, float]], bool]) -> None:
        nonlocal spots
        spots = [s for s in spots if clear(s)] or spots

    # what would fill the picture from close by, the worst first
    for partition, _ in plan.walls_of(room):
        beside = partition.footprint().grown(0.5)
        prefer(lambda s, beside=beside: not beside.contains(*s))
    hung = [footprint(p.name, p.x, p.z, p.yaw, p.scale).grown(0.3) for p in here if p.how == 'hung']
    prefer(lambda s: not any(r.contains(*s) for r in hung))
    in_the_way = list(taken)
    if plan.stair is not None:
        in_the_way.append(plan.stair.rect)
    leaf = front_door_leaf(plan.shell) if room.storey == 0 else None
    if leaf is not None:
        in_the_way.append(leaf)
    prefer(lambda s: _open_ahead(s, (cx, cz), in_the_way))
    for gap in CAMERA_GAPS:
        clear = [s for s in spots if not any(r.grown(gap).contains(*s) for r in in_the_way)]
        if clear:
            spots = clear
            break
    eye = max(spots, key=lambda s: math.dist(s, (cx, cz)))
    height = storey.floor + min(1.66, storey.headroom - 0.3)
    return View(room.id, (eye[0], height, eye[1]), (cx, storey.floor + 0.75, cz), 82.0)


def _sight(plan: FloorPlan, furnished: Furnished, target: tuple[float, float], height: float, name: str,
           near: tuple[float, float] = (2.2, 4.2)) -> View | None:
    """A view of ``target`` from a place in its own room a walker can stand, as far from it as ``near`` allows and with nothing between."""
    grid = furnished_grid(plan, furnished, 0)
    here = [room for room in plan.rooms_on(0) if room.rect.contains(*target)] or plan.rooms_on(0)
    spots = [s for room in here for s in grid.reach(plan.entry(0)).points(room.rect)]
    solid = [footprint(p.name, p.x, p.z, p.yaw, p.scale) for p in furnished.placements if p.how == 'floor']
    solid = [r for r in solid if not r.contains(*target)]
    keep_off = [plan.stair.railed] if plan.stair is not None else []
    if plan.hearth is not None:
        keep_off.append(plan.hearth.rect)
    storey0 = plan.shell.storeys[0]
    keep_off += [plan.door_zone(storey0, a) for a in storey0.apertures if a.kind in ('door', 'arch_way')]
    leaf = front_door_leaf(plan.shell)
    if leaf is not None:
        keep_off.append(leaf)
    keep_off += [partition.footprint() for partition in plan.partitions_on(0)]
    for margin in (0.9, 0.6, 0.3, 0.0):
        free = [s for s in spots if not any(r.grown(margin).contains(*s) for r in keep_off)]
        if free:
            spots = free
            break
    solid += [plan.stair.railed] if plan.stair is not None else []
    around = [s for s in spots if near[0] <= math.dist(s, target) <= near[1]]
    clear = [s for s in around if _open_ahead(s, target, solid)]
    pool = clear or around or spots
    if not pool:
        return None
    middle = (near[0] + near[1]) / 2
    eye = min(pool, key=lambda s: abs(math.dist(s, target) - middle))
    storey = plan.shell.storeys[0]
    return View(name, (eye[0], storey.floor + min(1.62, storey.headroom - 0.3), eye[1]), (target[0], storey.floor + height, target[1]), 78.0)


def trade_views(plan: FloorPlan, furnished: Furnished, rooms: Sequence[View]) -> list[View]:
    """``shopfront``, from the shop floor toward the counter or the bar, ``workshop``, toward the piece a trade is worked at, and
    ``upper``, the first room above, taken from ``rooms``, the views of the rooms."""
    tags = dict(furnished.tags)
    views = []
    front = tags.get('counter') or tags.get('bar')
    if front is not None:
        view = _sight(plan, furnished, (front.x, front.z), 0.95, 'shopfront', near=(1.8, 3.6))
        if view is not None:
            views.append(view)
    work = tags.get('work')
    if work is not None:
        view = _sight(plan, furnished, (work.x, work.z), 1.1, 'workshop')
        if view is not None:
            views.append(view)
    above = [r.id for r in plan.rooms if r.storey == 1]
    first = next((v for v in rooms if above and v.name == above[0]), None)
    if first is not None:
        views.append(replace(first, name='upper'))
    return views


def wing_rooms(plan: FloorPlan) -> list[Room]:
    """The rooms of a cross wing, named ``wing-...`` and on the main block's floor."""
    wing = plan.shell.annex
    if wing is None or plan.wing is None:
        return []
    return [Room(f'wing-{r.id}', r.storey, r.kind, wing.rect(r.storey, r.rect)) for r in plan.wing.rooms]


def _wing_views(plan: FloorPlan, furnished: Furnished) -> list[View]:
    """A view of each room of a cross wing, taken in the wing's own coordinates and turned to the main block's."""
    wing = plan.shell.annex
    if wing is None or plan.wing is None:
        return []
    own = wing_furnished(plan, furnished)
    views = []
    for room in plan.wing.rooms:
        view = _room_view(plan.wing, own, room)
        if view is not None:
            (ex, ey, ez), (tx, ty, tz) = view.eye, view.target
            eye, target = wing.point(room.storey, ex, ez), wing.point(room.storey, tx, tz)
            views.append(View(f'wing-{room.id}', (eye[0], ey, eye[1]), (target[0], ty, target[1]), view.fov_degrees))
    return views


def _room_views(plan: FloorPlan, furnished: Furnished) -> list[View]:
    return [v for room in plan.rooms if (v := _room_view(plan, furnished, room)) is not None] + _wing_views(plan, furnished)


def _newel_views(plan: FloorPlan, stair: Newel) -> list[View]:
    """The foot of a newel stair, seen from the corner of the ground floor farthest from it, and its well from the top floor."""
    cx, cz = stair.centre
    inner = plan.shell.storeys[0].inner.grown(-0.4)
    ex, ez = max(((x, z) for x in (inner.x0, inner.x1) for z in (inner.z0, inner.z1)), key=lambda p: math.hypot(p[0] - cx, p[1] - cz))
    views = [View('stair', (ex, 1.6, ez), (cx, 1.2, cz), 80.0)]
    if len(plan.shell.storeys) > 1:
        last = plan.shell.storeys[-1]
        bx, bz = stair.at(0.0, stair.size / 2.0 + 0.45)
        views.append(View('stairwell', (bx, last.floor + 1.62, bz), (cx, last.floor - 0.5, cz), 84.0))
    return views


def views_of(plan: FloorPlan, furnished: Furnished) -> list[View]:
    """The street, the door, a corner of each room looking into it, and the foot of the stair."""
    door = plan.shell.front_door
    assert door is not None
    top = sum(s.height for s in plan.shell.storeys)
    x = door.centre
    back = 11.2
    fov = min(80.0, max(62.0, math.degrees(2 * math.atan(top * 0.9 / back))))
    views = [View('street', (x - back * 0.35, 1.7, back), (x + 0.7, top * 0.7, -0.5), fov),
             View('door', (x + 0.05, 1.68, 1.9), (x + 0.45, 1.15, -2.6), 68.0)]
    rooms = _room_views(plan, furnished)
    views += rooms + trade_views(plan, furnished, rooms)
    if isinstance(plan.stair, Newel):
        views += _newel_views(plan, plan.stair)
    elif plan.stair is not None:
        stair = plan.stair
        ex, ez = stair.point(-stair.shape.approach - 0.5, stair.shape.width * 0.9)
        inner = plan.shell.storeys[0].inner.grown(-0.35)
        ex, ez = min(max(ex, inner.x0), inner.x1), min(max(ez, inner.z0), inner.z1)
        tx, tz = stair.point(stair.run * 0.6, stair.shape.width * 0.4)
        views.append(View('stair', (ex, 1.72, ez), (tx, 1.55, tz), 80.0))
        if len(plan.shell.storeys) > 1:
            last = plan.shell.storeys[-1]
            ex, ez = stair.point(-0.45, stair.middle('down'))
            tx, tz = stair.point(stair.run, stair.shape.width * 0.45)
            views.append(View('stairwell', (ex, last.floor + 1.62, ez), (tx, last.floor - 0.5, tz), 84.0))
    return views


def build_townhouse(spec: BuildingSpec, library: MaterialLibrary, seed: int) -> Townhouse:
    """The house ``spec`` with its inside; raises :class:`~openglcontext_towns.townhouse.floorplan.PlanError` where no plan fits it.

    ``library`` is :func:`~openglcontext_towns.heroes.library.hero_library`'s.
    """
    plan = plan_house(spec, seed, library)
    furnished = furnish(spec, plan, seed)
    if GROUND_FLAGS not in library:
        library.add(library['flagstone'].tinted(GROUND_FLAGS, (0.86, 0.8, 0.72), scale=3.2))
    meshes = _Meshes(library)
    nodes = [_exterior(meshes, spec, plan, seed), _ground(meshes, plan), *_rooms(meshes, spec, plan, furnished, seed)]
    furniture, models = _furniture(meshes, library, furnished)
    nodes += furniture + _lights(plan, furnished)
    return Townhouse(spec, plan, furnished, nodes, views_of(plan, furnished), meshes.triangles, models)
