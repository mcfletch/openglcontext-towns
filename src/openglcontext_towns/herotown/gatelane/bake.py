"""The gate lane written as a 3D Tiles set: one tile each for the lane, the houses behind it, the wall, the watch fires, the land, the
forest, the land to the horizon, the imperial road through the fields and through the forest, and the tavern.

Each tile carries the point lights of its windows, lanterns and flames and the ``fire`` and ``smoke`` hooks the engine draws
particles for. ``tileset.json`` names the night the set opens in (:data:`NIGHT`): a painted sky, a low moon, a haze that
lies along the ground, and wet paving. The viewer's cameras are :func:`cameras`.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from OpenGLContext import atomicfiles

from openglcontext_towns.bake import SharedTextures, _write
from openglcontext_towns.heroes.flames import flame_effects, flame_sheet_png
from openglcontext_towns.herotown.cli import TAVERN_Z
from openglcontext_towns.herotown.gatelane import fields, imperial, omens, outland, wood
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane import ways as gw
from openglcontext_towns.herotown.gatelane.lights import Glow, glow_lights
from openglcontext_towns.herotown.gatelane.scene import FLAME, PAVING_LIFT, LaneScene, Spot
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.textures import texture_directory

__all__ = ['NIGHT', 'GLOWS', 'bake_gatelane', 'cameras', 'TileCost']

#: The hour the set is seen at (``asset.extras.environment``).
NIGHT: dict[str, Any] = {
    'dusk': {'night': 0.72, 'cloud': 0.42, 'brightness': 0.8, 'haze': 0.5, 'sunAzimuth': 0.25, 'width': 2048},
    'light': {'direction': [0.45, -0.55, 0.42], 'color': [0.36, 0.52, 1.0], 'intensity': 0.9},
    'fog': {'color': [0.10, 0.14, 0.26], 'range': 320.0, 'extinction': 0.008, 'heightFalloff': 0.05, 'baseHeight': 3.0,
            'ambientIntensity': 0.35, 'anisotropy': 0.35},
    'weather': {'wetness': 0.15, 'puddles': 0.0, 'overcast': 0.2, 'puddleScale': 2.2},
}

#: The light each lit material throws.
GLOWS = {
    'glass_lit': Glow((1.0, 0.52, 0.18), 0.55, 3.5, stand=0.5, cell=2.6),
    'lamp': Glow((1.0, 0.6, 0.25), 2.4, 5.0, stand=0.0, cell=0.8),
    FLAME: Glow((1.0, 0.45, 0.13), 11.0, 9.0, stand=0.0, cell=1.2),
}

#: The light of the ring lane's quarters: the gate lane's, its windows gathered into fewer and wider lamps.
RING_GLOWS = {**GLOWS, 'glass_lit': Glow((1.0, 0.52, 0.18), 1.1, 5.0, stand=0.5, cell=5.5)}

#: The finial of the tavern's tower.
TOWER = gl.TOWER_SEEN
#: Eye height, metres.
EYE_HEIGHT = 1.65
#: The painted land drawn round the town: x and z of its north-west corner, then of its south-east.
LAND = (-190.0, -190.0, 190.0, 260.0)
#: The tiles of open country, which cast no shadow.
_OPEN_GROUND = ('land', 'forest', 'horizon', 'road', 'deep-road')


@dataclass
class TileCost:
    """What one tile costs: its draw calls (one for each material), its triangles and its lights."""

    name: str
    draws: int
    triangles: int
    lights: int


def cameras(land: Callable[[float, float], float], top: float,
            road: imperial.ImperialRoad) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The named views, each the eye and the point looked at, at standing height but for ``outside``. ``top`` is the height of the
    stronghold's floor."""
    def at(x: float, z: float, up: float = EYE_HEIGHT) -> tuple[float, float, float]:
        return (x, round(land(x, z) + PAVING_LIFT + up, 2), z)

    def on_road(x: float, z: float, up: float = EYE_HEIGHT) -> tuple[float, float, float]:
        return (x, round(float(road.surface(np.array(x), np.array(z))) + up, 2), z)

    forest = road.forest

    return {
        'gate': (at(0.2, 153.8), at(-0.4, 130.0, 3.0)),
        'lane': (at(-0.1, 136.5), at(0.0, 100.0, 5.0)),
        'yard': (at(-0.6, 118.0), at(0.8, 100.0, 4.2)),
        'well': (at(5.0, 103.2), at(-2.2, 112.0, 2.4)),
        'back': (at(-0.6, 108.5), at(0.2, 140.0, 3.6)),
        'tavern': (at(*gl.YARD_VIEW), (TOWER[0], TOWER[1] - 12.0, TOWER[2])),
        # inside the open front door, looking at the hearth: the tavern's own `hearth` view set on the hill
        'hearth': ((-3.0, round(top + 1.65, 2), TAVERN_Z + 6.5), (0.0, round(top + 1.2, 2), TAVERN_Z)),
        'outside': ((-24.0, round(land(-24.0, 205.0) + 9.0, 2), 205.0), (0.0, 12.0, 80.0)),
        'ring': (at(-41.5, -8.0), at(-40.8, 14.0, 2.4)),
        'round': ((-95.0, 62.0, -105.0), (0.0, 6.0, 0.0)),
        'fields': (at(66.0, 124.0, 4.5), at(88.0, 105.0, 0.8)),
        'road': (on_road(-0.8, 176.0), on_road(0.3, 215.0, 1.0)),
        'wood': (on_road(-0.6, forest + 34.0), on_road(0.2, forest + 70.0, 1.0)),
    }


#: Where the sheet of the flames' tongues lies, from a tile.
FLAME_SHEET = 'textures/flame_sheet.png'
#: A fire of this height, metres, or more throws sparks.
_SPARKING = 0.7
#: The least and the most a fire's size multiplies its light by.
FIRE_SCALE = (0.5, 2.0)
#: What the stronghold's watch fires throw, which are larger than any fire in the village.
WATCH = Glow((1.0, 0.45, 0.14), 10.0, 22.0, stand=0.0, cell=2.0)
#: The share of its candela each of the tavern's lamps gives at night. They are made for the daytime's exposure, at which stone half
#: a metre from a lamp is white under the night's.
TAVERN_LIGHT = 0.45


def _lights(mesh: Any, glows: dict[str, Glow]) -> list[Any]:
    """The point lights of the lit materials in ``mesh``."""
    from OpenGLContext.loaders.gltf.writer import PunctualLight, SceneNode
    nodes = []
    for primitive in mesh.primitives:
        glow = glows.get(primitive.extras['material'])
        if glow is None:
            continue
        for light in glow_lights(primitive.attributes['POSITION'], primitive.attributes['NORMAL'], primitive.indices, glow):
            nodes.append(SceneNode(name='light', translation=list(light.position),
                                   light=PunctualLight('point', light.color, light.intensity, light.range)))
    return nodes


def _hooks(spots: Sequence[Spot]) -> list[Any]:
    """The effects of the spots: a plume of flame (:mod:`~openglcontext_towns.heroes.flames`) over each fire, sparks over the
    larger ones, and the engine's smoke from each chimney."""
    from OpenGLContext.loaders.gltf.writer import SceneNode
    out = []
    for k, spot in enumerate(spots):
        if spot.kind == 'fire':
            x, y, z = spot.position
            # the plume starts above the lip of its basket, and burns brighter than a hearth's against the lit street
            out.append(flame_effects('fire-%d' % k, (x, y + 0.2 * spot.scale, z), 1.3 * spot.scale, seed=11 + 2 * k,
                                     sparks=spot.scale >= _SPARKING, texture=FLAME_SHEET, alpha=0.7, rate=30.0))
        else:
            out.append(SceneNode(name=spot.kind, translation=list(spot.position), hook={'kind': spot.kind, 'scale': spot.scale}))
    return out


def _fire_lights(spots: Sequence[Spot], glow: Glow) -> list[Any]:
    """The point light of each fire among ``spots``: ``glow``'s, more of it for a larger fire."""
    from OpenGLContext.loaders.gltf.writer import PunctualLight, SceneNode
    low, high = FIRE_SCALE
    return [SceneNode(name='light', translation=[spot.position[0], spot.position[1] + 0.35 * spot.scale, spot.position[2]],
                      light=PunctualLight('point', glow.color, glow.intensity * min(max(3.7 * spot.scale, low), high), glow.range))
            for spot in spots if spot.kind == 'fire']


def _box(mesh: Any) -> list[float]:
    """The 3D Tiles bounding box (z up) of a y-up mesh."""
    positions = np.concatenate([p.attributes['POSITION'] for p in mesh.primitives])
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre, half = (low + high) / 2.0, (high - low) / 2.0 + 0.5
    return [float(centre[0]), float(-centre[2]), float(centre[1]), float(half[0]), 0.0, 0.0, 0.0, float(half[2]), 0.0, 0.0, 0.0, float(half[1])]


def _meshes(scene: LaneScene, plan: gl.Gatelane, say: Callable[[str], None]) -> dict[str, tuple[MeshBuilder, list[Spot]]]:
    """Every tile's mesh and the effects that stand in it, apart from the tavern's."""
    from openglcontext_towns.farmland import FieldMap
    from openglcontext_towns.herotown.hillrock import draw_hill
    from openglcontext_towns.herotown.layout import build_layout
    from openglcontext_towns.herotown.town import HeroGeometry, HeroTown

    out: dict[str, tuple[MeshBuilder, list[Spot]]] = {}

    def tile(name: str, draw: Callable[[MeshBuilder], None], cell: float = 1.0) -> None:
        say(name)
        mesh = scene.builder(cell)
        start = len(scene.spots)
        draw(mesh)
        out[name] = (mesh, scene.spots[start:])

    def lane(mesh: MeshBuilder) -> None:
        for house in plan.houses:
            if house.row == 0 and house.side in gl.LINES:
                scene.house(mesh, house, 0)
        for item in plan.clutter:
            if item.house.split('-')[0] in gl.LINES:
                scene.item(mesh, item)
        scene.paving(mesh)
        scene.old_road(mesh)
        scene.yard(mesh)
        for opening in gw.OPENINGS:
            scene.opening(mesh, opening)
        scene.lane_fixtures(mesh)

    def behind(mesh: MeshBuilder) -> None:
        for house in plan.houses:
            if house.side == 'back':
                scene.house(mesh, house, 1)

    def ring(mesh: MeshBuilder, sector: str) -> None:
        for house in plan.houses:
            if house.side == sector:
                scene.house(mesh, house, 0 if house.row == 0 else 1)
        for item in plan.clutter:
            if item.house.startswith(sector + '-'):
                scene.item(mesh, item)
        scene.ring_paving(mesh, sector)

    geometry = HeroGeometry(HeroTown(build_layout(plan.seed)), scene.library, scene.trees)
    # the fields of this town, in place of the daytime town's
    geometry.fieldmap = FieldMap(fields.plan_fields(plan.seed), plan.seed)
    if scene.trees:
        geometry.fieldmap.tree_planter = scene.trees.boundary
    things = fields.plan_things(plan.seed, geometry.fieldmap.parcels)
    copses = fields.plan_copses(plan.seed)
    signs = omens.plan_omens(plan.seed, geometry.fieldmap.parcels)

    beyond = outland.Outland(scene.site.hill, plan.seed)  # type: ignore[attr-defined]
    wild = wood.plan_wood(plan.seed, geometry.fieldmap.parcels, [(signs.shed[0], signs.shed[1], omens.SHED_CLEARING)])

    def land(mesh: MeshBuilder) -> None:
        draw_hill(geometry, mesh, (-90.0, -110.0, 90.0, 101.0), 0, 2.0)
        geometry.hero_ground(mesh, LAND, 4.0, keep=beyond.open_ground)
        geometry.fieldmap.ground(mesh, LAND, geometry.height, cell=4.0, lift=0.06, library=scene.library, shade=geometry.relief)
        omens.draw_ruin(mesh, scene.trees, signs, geometry.height, plan.seed)

    def forest(mesh: MeshBuilder) -> None:
        beyond.ground(mesh, LAND, geometry.relief, horizon=False)
        if scene.trees:
            beyond.plant(mesh, scene.trees, wild, walked=False)

    def horizon(mesh: MeshBuilder) -> None:
        beyond.ground(mesh, LAND, None, horizon=True)

    def road(mesh: MeshBuilder) -> None:
        beyond.road_ground(mesh, geometry.relief)
        beyond.road.draw(mesh, imperial.PAVED, beyond.forest)
        beyond.verges(mesh, scene.trees, imperial.START, beyond.forest)

    def deep(mesh: MeshBuilder) -> None:
        beyond.road.draw(mesh, beyond.forest, imperial.END)
        beyond.overgrowth(mesh, imperial.START, imperial.END)
        beyond.verges(mesh, scene.trees, beyond.forest, imperial.END)
        beyond.floor(mesh, scene.trees)
        if scene.trees:
            beyond.plant(mesh, scene.trees, wild, walked=True)

    def wall(mesh: MeshBuilder) -> None:
        scene.wall(mesh, 0)
        omens.draw_defences(scene, mesh, signs)

    tile('lane', lane)
    tile('behind', behind, 4.0)
    tile('wall', wall)
    tile('watch', scene.watch_fires)
    tile('land', land, 4.0)
    tile('forest', forest, 4.0)
    tile('horizon', horizon, 4.0)
    tile('road', road, 4.0)
    tile('deep-road', deep, 4.0)
    for sector in gl.SECTORS:
        tile(sector, partial(ring, sector=sector), 4.0)
    for quarter in fields.QUARTERS:
        tile(quarter, partial(fields.draw_fields, fieldmap=geometry.fieldmap, things=things, copses=copses, trees=scene.trees,
                              height=geometry.height, quarter=quarter, seed=plan.seed), 4.0)
    return out


def bake_gatelane(out: Path, *, seed: int = 7, textures: Path | None = None, crop_size: int = 1024, tavern: bool = True,
                  say: Callable[[str], None] = lambda text: None) -> list[TileCost]:
    """Write the gate lane's tile set to ``out`` and return what each tile costs."""
    from openglcontext_towns.herotown.layout import build_layout
    out = Path(out).resolve()
    (out / 'tiles').mkdir(parents=True, exist_ok=True)
    textures = textures or texture_directory()
    plan = gl.plan_gatelane(seed)
    site = build_layout(seed).site
    scene = LaneScene(plan, textures, site, crop_size=crop_size)
    shared = SharedTextures(scene.library, out / 'tiles' / 'textures')
    (out / 'tiles' / FLAME_SHEET).parent.mkdir(exist_ok=True)
    atomicfiles.write_bytes(str(out / 'tiles' / FLAME_SHEET), flame_sheet_png())
    costs: list[TileCost] = []
    children = []
    low = np.full(3, np.inf)
    high = -low
    for name, (builder, spots) in _meshes(scene, plan, say).items():
        mesh = builder.mesh(name)
        quiet = {key: GLOWS[key] for key in ('lamp', FLAME)}
        own: dict[str, dict[str, Glow]] = {'behind': quiet, 'watch': {FLAME: WATCH}, **dict.fromkeys(gl.SECTORS, RING_GLOWS)}
        glows = own.get(name, GLOWS)
        lights = [*_lights(mesh, glows), *_fire_lights(spots, glows[FLAME])]
        _write(mesh, builder.cloths, shared, out / 'tiles' / (name + '.glb'), extra=[*lights, *_hooks(spots)],
               casts_shadow=name not in _OPEN_GROUND and name not in fields.QUARTERS, shadow_proxy=False)
        box = _box(mesh)
        children.append({'boundingVolume': {'box': box}, 'geometricError': 0.0, 'refine': 'ADD', 'content': {'uri': 'tiles/%s.glb' % name}})
        # the set's own box, which a viewer sizes its speeds and its opening view by, leaves out the land to the horizon
        if name != 'horizon':
            centre, half = np.array(box[:3]), np.array([box[3], box[7], box[11]])
            low, high = np.minimum(low, centre - half), np.maximum(high, centre + half)
        triangles = sum(len(p.indices) // 3 for p in mesh.primitives if p.indices is not None)
        costs.append(TileCost(name, len(mesh.primitives), triangles, len(lights)))
    if tavern:
        say('tavern')
        costs.append(_tavern(out, textures, site.top, seed))
        children.append({'boundingVolume': {'box': [0.0, 5.0, float(site.top) + 14.0, 32.0, 0.0, 0.0, 0.0, 45.0, 0.0, 0.0, 0.0, 26.0]},
                         'geometricError': 0.0, 'refine': 'ADD', 'content': {'uri': 'tiles/tavern.glb'}})
    centre, half = (low + high) / 2.0, (high - low) / 2.0
    views = cameras(scene.land, float(site.top), outland.Outland(site.hill, seed).road)
    eye, target = views['lane']
    document = {
        'asset': {'version': '1.1', 'gltfUpAxis': 'Y', 'extras': {'unit': 'metre', 'memory': 1536, 'camera': {'eye': list(eye), 'target': list(target)},
                                                                  'environment': NIGHT}},
        'geometricError': 500.0,
        'root': {'boundingVolume': {'box': [float(centre[0]), float(centre[1]), float(centre[2]), float(half[0]), 0.0, 0.0, 0.0, float(half[1]),
                                            0.0, 0.0, 0.0, float(half[2])]},
                 'geometricError': 500.0, 'refine': 'ADD', 'children': children},
    }
    atomicfiles.write_text(str(out / 'tileset.json'), json.dumps(document, indent=1))
    atomicfiles.write_text(str(out / 'cameras.json'), json.dumps({k: {'eye': list(e), 'target': list(t)} for k, (e, t) in views.items()}, indent=1))
    return costs


def _tavern(out: Path, textures: Path, top: float, seed: int) -> TileCost:
    """The tavern on its hilltop, its front door open: the rooms and their furnishings are in the tile, each shown by the zones to a
    camera that can see it."""
    from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.heroes.tavern.build import build_tavern
    target = out / 'tiles' / 'tavern.glb'
    tavern = build_tavern(hero_library(textures), seed=seed, ground=False, door_open=True)
    _visibility_zones_only(tavern.root)
    _dim(tavern.root, TAVERN_LIGHT)
    write_glb([SceneNode(name='wyverns-nest-site', children=[tavern.root], translation=(0.0, top, TAVERN_Z))], path=str(target))
    return _glb_cost('tavern', target)


def _visibility_zones_only(node: Any) -> None:
    """Take from ``node`` and what is under it the zones that give lights or an environment, keeping those that show and hide.

    The Vulkan renderer keeps what stands still from frame to frame only in a scene where no zone scopes a light or an
    environment, and the village's frame rate rests on it. The tavern's lamps then light by their ranges alone.
    """
    node.children = [child for child in node.children or ()
                     if not (child.zone is not None and (child.zone.lights or child.zone.environment is not None))]
    for child in node.children:
        _visibility_zones_only(child)


def _dim(node: Any, share: float) -> None:
    """Give the lights of ``node`` and what is under it ``share`` of their intensity."""
    if node.light is not None:
        node.light = replace(node.light, intensity=node.light.intensity * share)
    for child in node.children or ():
        _dim(child, share)


def _glb_cost(name: str, path: Path) -> TileCost:
    import struct
    data = path.read_bytes()
    length = struct.unpack('<I', data[12:16])[0]
    document = json.loads(data[20:20 + length])
    accessors = document.get('accessors', [])
    meshes = document.get('meshes', [])
    draws = triangles = 0
    for node in document.get('nodes', []):
        if 'mesh' in node:
            for primitive in meshes[node['mesh']]['primitives']:
                draws += 1
                triangles += accessors[primitive['indices']]['count'] // 3 if 'indices' in primitive else 0
    lights = document.get('extensions', {}).get('KHR_lights_punctual', {}).get('lights', [])
    return TileCost(name, draws, triangles, len(lights))

