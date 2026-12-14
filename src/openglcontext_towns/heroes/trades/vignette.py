"""The trades' props arranged as shop interiors in one glTF file, one room for each trade.

``oglc-trade-props out.glb`` writes seven rooms side by side, each an open-fronted bay 6 m wide and 4.6 m deep with a floor and three
plaster walls: the smithy, bakery, butcher, chandler, potter, draper and the general shop. The props stand against the walls and on the
floor, and the counters, tables and shelves carry goods laid by :func:`~openglcontext_towns.heroes.trades.goods.scatter_goods`. The file has a
camera for each room (``<trade>``, ``<trade>-left`` and ``<trade>-right``) and ``overview``; ``oglc-view out.glb --camera smithy`` opens it.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from OpenGLContext.loaders.gltf.writer import SceneNode, camera_node, write_glb

from openglcontext_towns.engine import MaterialCache, scene_nodes
from openglcontext_towns.heroes.furnishings import furnishing_model
from openglcontext_towns.heroes.furnishings_base import FURNISHINGS
from openglcontext_towns.heroes.model import Model, placed
from openglcontext_towns.heroes.trades.goods import scatter_goods
from openglcontext_towns.heroes.trades.kit import TRADES, surfaces
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

__all__ = ['DEPTH', 'HEIGHT', 'ROOMS', 'WIDTH', 'Item', 'Room', 'build_vignette', 'main', 'room_items', 'write_vignette']

#: A room's width, depth and wall height, in metres.
WIDTH, DEPTH, HEIGHT = 6.0, 4.6, 3.0

#: The gap left between a prop and the wall it stands against.
WALL_GAP = 0.02


@dataclass(frozen=True)
class Item:
    """A prop in a room: where its origin is, turned ``yaw`` radians about +Y, and the goods laid on its tops.

    ``x`` and ``z`` are measured from the middle of the room, ``y`` is the height of the surface the prop stands on, and ``sells`` names
    the categories of goods laid on every top of the prop (nothing when empty).
    """

    piece: str
    x: float
    z: float
    yaw: float = 0.0
    y: float = 0.0
    sells: tuple[str, ...] = ()
    arrangement: str = 'scatter'
    density: float = 0.4


@dataclass(frozen=True)
class Room:
    """One trade's room: its name, its wall colour and floor, and its props."""

    trade: str
    wall: str
    floor: str
    items: tuple[Item, ...]


def against(piece: str, side: str, along: float, *, sells: tuple[str, ...] = (), arrangement: str = 'scatter', density: float = 0.4) -> Item:
    """``piece`` standing against the ``side`` wall (``back``, ``left`` or ``right``) with its middle ``along`` the wall from the room's middle."""
    depth = FURNISHINGS[piece].size[2]
    if side == 'back':
        x, z, yaw = along, -DEPTH / 2 + depth / 2 + WALL_GAP, 0.0
    elif side == 'left':
        x, z, yaw = -WIDTH / 2 + depth / 2 + WALL_GAP, along, math.pi / 2
    else:
        x, z, yaw = WIDTH / 2 - depth / 2 - WALL_GAP, along, -math.pi / 2
    return Item(piece, x, z, yaw, sells=sells, arrangement=arrangement, density=density)


def _smithy() -> Room:
    return Room('smithy', 'plaster_smoked', 'flagstone', (
        against('smithy_forge', 'back', 0.0), Item('smithy_bellows', -1.85, -1.9, -math.pi / 2),
        against('smithy_tool_rack', 'back', 1.95), against('smithy_hung_goods', 'left', 0.1),
        against('smithy_coal_bin', 'right', -1.2), against('smithy_bench', 'right', 0.5),
        Item('smithy_anvil', 0.0, -0.3), Item('smithy_trough', 1.2, -0.8), Item('smithy_grindstone', -1.4, 1.0),
        Item('smithy_nail_barrel', -0.8, 1.7), against('smithy_chest', 'left', 1.6),
        Item('shop_counter_long', 1.0, 1.8, 0.0, sells=('smithy',), density=0.35),
    ))


def _bakery() -> Room:
    return Room('bakery', 'plaster_white', 'flagstone', (
        against('bakery_oven', 'back', -1.6), against('bakery_woodstack', 'back', 0.3),
        against('bakery_shelves', 'back', 2.05, sells=('bakery',), arrangement='rows', density=0.5),
        against('bakery_flour_bins', 'left', 0.5), against('bakery_rack', 'right', -1.0, sells=('bakery',), arrangement='rows', density=0.5),
        Item('bakery_trough', -1.2, 0.5), Item('bakery_counter', -0.3, 1.6, 0.0, sells=('bakery',), density=0.4),
        Item('bakery_table', 2.0, 0.2, 0.0, sells=('bakery',), density=0.2), Item('bakery_flour_sacks', -2.1, 1.8),
        Item('bakery_boards', 2.0, 1.7),
    ))


def _butcher() -> Room:
    return Room('butcher', 'plaster_worn', 'flagstone', (
        against('butcher_knife_rack', 'back', 2.1), against('butcher_joint_rack', 'back', 0.7),
        against('butcher_salting_trough', 'right', 0.2),
        Item('butcher_hook_rail', -1.3, -0.8), Item('butcher_tub', -2.5, -1.9), Item('butcher_chopping_block', 1.5, -0.9),
        Item('butcher_slab_counter', 1.3, 1.6, 0.0, sells=('butcher', 'fish', 'dairy'), density=0.4),
        Item('butcher_bench', -1.4, 1.7), Item('butcher_scales', -1.4, 1.7, 0.0, y=0.88),
    ))


def _chandler() -> Room:
    return Room('chandler', 'plaster_ochre', 'floor_worn', (
        against('chandler_wall_rack', 'back', -2.2), against('chandler_shelves', 'back', 0.2, sells=('chandler',), arrangement='rows', density=0.5),
        against('chandler_stock', 'back', 2.2),
        Item('chandler_tallow_vat', -1.8, -0.5), Item('chandler_dipping_frame', 0.0, -0.9), Item('chandler_candle_rack', 1.9, -0.6),
        Item('chandler_wax_blocks', -1.9, 0.9), Item('shop_counter', 0.4, 1.6, 0.0, sells=('chandler',), density=0.4),
    ))


def _potter() -> Room:
    return Room('potter', 'plaster_terracotta', 'flagstone', (
        against('potter_kiln', 'back', -1.8), against('potter_shelves', 'back', 0.45, sells=('potter',), arrangement='rows', density=0.5),
        against('potter_drying_rack', 'right', -0.2, sells=('potter',), arrangement='rows', density=0.4),
        against('potter_clay_bin', 'left', 1.4), against('potter_glaze_tub', 'right', 1.3),
        Item('potter_kick_wheel', -1.0, 1.0), Item('potter_drying_boards', 1.0, 1.7),
        Item('potter_wedging_table', 1.2, 0.4, 0.0, sells=('potter',), density=0.3),
    ))


def _draper() -> Room:
    return Room('draper', 'plaster_sage', 'floor_worn', (
        against('draper_shelving', 'back', -1.9), against('draper_cabinet', 'back', 0.4), against('draper_rail', 'back', 1.95),
        Item('draper_table', 0.0, 0.5), Item('draper_scales', -0.8, 0.5, 0.0, y=0.90),
        Item('shop_counter', -1.6, 1.7, 0.0, sells=('draper',), density=0.4), Item('draper_stool', 1.0, 1.7),
        Item('draper_display', 1.9, 0.6, 0.0, sells=('draper',), density=0.3),
    ))


def _shop() -> Room:
    return Room('shop', 'plaster_cream', 'floor_worn', (
        against('shop_shelves_4', 'back', -2.2, sells=('general',), arrangement='rows', density=0.5),
        against('shop_shelves_3', 'back', -0.4, sells=('general',), arrangement='rows', density=0.5),
        against('shop_shutter_counter', 'back', 1.9),
        Item('shop_counter_long', -0.3, 0.9, 0.0, sells=('produce', 'dairy', 'fish'), density=0.3),
        Item('shop_counter', -1.8, 1.8, 0.0, sells=('general',), density=0.3), Item('shop_till', -1.5, 1.85, 0.0, y=0.95),
        Item('shop_stock', 2.0, 0.5), Item('shop_sign_bracket', -2.8, 2.0),
    ))


#: The rooms, west to east.
ROOMS: tuple[Room, ...] = (_smithy(), _bakery(), _butcher(), _chandler(), _potter(), _draper(), _shop())


def _turn(x: float, z: float, yaw: float) -> tuple[float, float]:
    """The point ``(x, z)`` turned ``yaw`` radians about +Y, the way a glTF node's rotation turns it."""
    return x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)


def room_items(room: Room, seed: int) -> list[tuple[str, float, float, float, float]]:
    """Every piece and good of ``room`` as ``(furnishing, x, y, z, yaw)`` with ``x`` and ``z`` from the room's middle."""
    placements = []
    for item in room.items:
        placements.append((item.piece, item.x, item.y, item.z, item.yaw))
        if not item.sells:
            continue
        for index, top in enumerate(surfaces(item.piece)):
            for category in item.sells:
                stream = Stream(seed, room.trade, item.piece, index, category)
                for good in scatter_goods(category, top.rect, stream, item.density / len(item.sells), arrangement=item.arrangement):
                    gx, gz = _turn(good.x, good.z, item.yaw)
                    placements.append((good.furnishing, item.x + gx, item.y + top.y + good.y, item.z + gz, item.yaw + good.yaw))
    return placements


def _walls(library: MaterialLibrary, cache: MaterialCache, rooms: tuple[Room, ...]) -> list[SceneNode]:
    nodes: list[SceneNode] = []
    for index, room in enumerate(rooms):
        centre = (index - (len(rooms) - 1) / 2) * WIDTH
        x0, x1, z0, z1 = centre - WIDTH / 2, centre + WIDTH / 2, -DEPTH / 2, DEPTH / 2
        mesh = MeshBuilder({n: library[n] for n in library._materials})
        mesh.quad(room.floor, (x0, -0.002, z1), (x1, -0.002, z1), (x1, -0.002, z0), (x0, -0.002, z0))
        mesh.quad(room.wall, (x0, 0.0, z0), (x1, 0.0, z0), (x1, HEIGHT, z0), (x0, HEIGHT, z0))
        mesh.quad(room.wall, (x0, 0.0, z1), (x0, 0.0, z0), (x0, HEIGHT, z0), (x0, HEIGHT, z1))
        mesh.quad(room.wall, (x1, 0.0, z0), (x1, 0.0, z1), (x1, HEIGHT, z1), (x1, HEIGHT, z0))
        nodes.extend(SceneNode(mesh=n.mesh, name='%s-room' % room.trade) for n in scene_nodes(mesh.mesh(room.trade), cache))
    return nodes


def _cameras(rooms: tuple[Room, ...]) -> list[SceneNode]:
    fov = math.radians(55)
    cameras = []
    for index, room in enumerate(rooms):
        c = (index - (len(rooms) - 1) / 2) * WIDTH
        cameras.append(camera_node(room.trade, [c, 1.9, DEPTH / 2 + 2.6], [c, 1.0, -0.8], yfov=fov))
        cameras.append(camera_node(room.trade + '-left', [c - 2.4, 1.7, DEPTH / 2 - 0.2], [c + 0.6, 0.9, -1.2], yfov=fov))
        cameras.append(camera_node(room.trade + '-right', [c + 2.4, 1.7, DEPTH / 2 - 0.2], [c - 0.6, 0.9, -1.2], yfov=fov))
    span = WIDTH * len(rooms)
    cameras.append(camera_node('overview', [0.0, span * 0.4, span * 0.6], [0.0, 0.0, 0.0], yfov=math.radians(45)))
    return cameras


def build_vignette(library: MaterialLibrary, *, seed: int = 7, trades: tuple[str, ...] | None = None) -> list[SceneNode]:
    """The glTF nodes of the rooms of ``trades`` (all of them by default), their cameras and every prop and good, each model built once."""
    rooms = tuple(r for r in ROOMS if trades is None or r.trade in trades)
    cache = MaterialCache(library)
    models: dict[str, Model] = {}
    nodes = _walls(library, cache, rooms)
    for index, room in enumerate(rooms):
        centre = (index - (len(rooms) - 1) / 2) * WIDTH
        for name, x, y, z, yaw in room_items(room, seed):
            if name not in models:
                models[name] = furnishing_model(library, name)
            nodes.append(placed(models[name], cache, (centre + x, y, z), yaw, name='%s/%s' % (room.trade, name)))
    return nodes + _cameras(rooms)


def write_vignette(path: Path, library: MaterialLibrary, *, seed: int = 7, trades: tuple[str, ...] | None = None) -> Path:
    """Write the rooms to the glTF binary ``path``; returns ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_glb(build_vignette(library, seed=seed, trades=trades), path=str(path))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='oglc-trade-props', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='the .glb file to write')
    parser.add_argument('--trades', nargs='+', choices=sorted(TRADES), help='only these trades (default all)')
    parser.add_argument('--seed', type=int, default=7, help='the goods: the same seed lays the same goods')
    parser.add_argument('--textures', type=Path, default=None, help='the texture directory')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.textures import texture_directory
    library = hero_library(args.textures or texture_directory())
    print('wrote %s' % write_vignette(args.out, library, seed=args.seed, trades=tuple(args.trades) if args.trades else None))
    return 0


if __name__ == '__main__':
    sys.exit(main())

