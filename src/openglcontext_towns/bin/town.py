"""oglc-town: generate a town and write it as a glTF file the engine's viewer opens.

    oglc-town export town.glb --seed 4 --radius 230 --region 110
    oglc-view town.glb --camera market

``gallery`` writes a directory holding every kind of building in the town as its full, medium and far builds side by side, a camera each:

    oglc-town gallery samples/gallery --style fantasy --seed 12 --radius 420 --density 2 --count 500
    oglc-view samples/gallery/tileset.json

``export`` plans the town, builds the region around the market (buildings near the first camera in
full detail, farther ones simpler) and writes it with named cameras: ``aerial``, ``market``,
``street``, ``church``. ``plan`` draws the plan as a picture, and ``save`` writes the plan as JSON.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from opengl_extrusions import Mesh

from openglcontext_towns.church import church_origin, church_proportions
from openglcontext_towns.components import component_directory
from openglcontext_towns.files import write_text
from openglcontext_towns.geometry import point_in_polygon
from openglcontext_towns.plan import Feature, TownPlan, World, Zone
from openglcontext_towns.rng import Stream
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.textures import texture_directory
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.views import View, starting_view

__all__ = ['main', 'sample_plan', 'views_for']


def sample_plan(seed: int = 4, radius: float = 230.0, year: int = 1300, style: str = 'english', parishes: int = 0,
                density: float = 1.0) -> TownPlan:
    """A market town: a square at the middle and a parish church off to one side, and ``parishes`` more small churches."""
    church_at = (radius * 0.30, -radius * 0.24)
    plan = (TownPlan(world=World(seed=seed, radius=radius, year=year, style=style, density=density))
            .with_feature(Feature('market', 'market', (0.0, 0.0), size=(40.0, 30.0), name='Market'))
            .with_feature(Feature('church', 'church', church_at, size=(14.0, 34.0), angle=1.57, name='St Mary')))
    # the other parish churches stand on a ring between the market and the wall, each turned a different way
    for k in range(parishes):
        s = Stream(seed, 'parish', k)
        around = 2 * math.pi * (k + 0.5 * s.uniform()) / max(parishes, 1) + 0.4
        at = radius * s.uniform(0.38, 0.8)
        if math.hypot(at * math.cos(around) - church_at[0], at * math.sin(around) - church_at[1]) < 60.0:
            continue
        plan = plan.with_feature(Feature('parish-%d' % k, 'church', (at * math.cos(around), at * math.sin(around)),
                                         size=(10.0, s.uniform(20.0, 26.0)), angle=s.uniform(0, 2 * math.pi), name='Parish %d' % k))
    return plan


#: How wide the sea is, metres, from the shore out; it is a river of that width running along the coast, and how deep it is cut.
SEA_WIDTH = 700.0
SEA_DEPTH = 12.0


def sea_course(shore: float) -> tuple[np.ndarray, float, float]:
    """The ``river``, ``river_width`` and ``river_depth`` of a terrain whose sea lies to the +z side of the town with its shore ``shore`` metres
    from the middle: a channel deep enough that the water begins within a few metres of the shore and not a hundred out."""
    middle = shore + SEA_WIDTH / 2.0
    return np.array([[-2500.0, middle], [2500.0, middle]]), SEA_WIDTH, SEA_DEPTH


def thieves_quarter(radius: float) -> Zone:
    """A thieves' quarter in a town of this wall radius: a ring on the west side, 55 m across at 230 m and scaling with the town."""
    reach = 55.0 * radius / 230.0
    ring = tuple((-radius * 0.38 + reach * math.cos(a), radius * 0.3 + reach * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False))
    return Zone('thieves-quarter', 'thieves', ring)


def _shot(town: Town, text: str) -> View:
    """A camera from ``NAME=X,H,Z/X,H,Z``: the eye and the look point, each with a height above the ground."""
    name, _, rest = text.partition('=')
    eye, _, look = rest.partition('/')
    points = []
    for part in (eye, look):
        x, height, z = (float(v) for v in part.split(','))
        points.append((x, float(town.terrain.height(np.array(x), np.array(z))) + height, z))
    return View(name, points[0], points[1])


def _open_ground(town: Town, point: np.ndarray, reserved: list[np.ndarray], radius: float) -> bool:
    """Whether no building or reserved footprint lies within ``radius`` metres of ``point``."""
    probes = [point] + [point + radius * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0.0, 2 * math.pi, 8, endpoint=False)]
    return all(town.building_at(p[0], p[1]) is None and not any(point_in_polygon(p, r) for r in reserved) for p in probes)


def _sees(town: Town, eye: np.ndarray, target: np.ndarray, stop: float = 9.0) -> bool:
    """Whether no building stands on the line from ``eye`` to within ``stop`` metres of ``target``."""
    length = float(np.linalg.norm(target - eye))
    for t in np.arange(2.0, max(length - stop, 2.0), 2.0):
        p = eye + (target - eye) * (t / length)
        if town.building_at(p[0], p[1]) is not None:
            return False
    return True


def views_for(town: Town, region: float, centre: tuple[float, float] = (0.0, 0.0)) -> tuple[View, ...]:
    """Cameras placed from the plan: over the town, in the market, along a main street, before the church."""
    h = lambda x, z: float(town.terrain.height(np.array(x), np.array(z)))  # noqa: E731
    cx, cz = centre
    views = [View('aerial', (cx - region * 1.25, region * 0.95, cz + region * 1.25), (cx, 0.0, cz))]
    market = town.plan.of_kind('market')
    if market:
        m = market[0]
        mx, mz = m.position
        hx, hz = m.size[0] / 2, m.size[1] / 2
        views.append(View('market', (mx - hx * 0.4, h(mx - hx * 0.4, mz + hz - 2) + 1.75, mz + hz - 2),
                          (mx + 4.0, h(mx, mz) + 3.5, mz - hz)))
        views.append(View('stalls', (mx + hx * 0.7, h(mx + hx * 0.7, mz) + 1.7, mz + 1.0),
                          (mx - hx, h(mx, mz) + 2.2, mz - 3.0)))
    reserved = town.reserved_polygons()
    # a main street: stand on its centreline about 70 m from the market and look along it toward the square
    best = None
    for _i, kind, pts in town.streets.lines:
        if kind != 'main' or len(pts) < 6:
            continue
        for i in range(2, len(pts) - 2):
            d = float(np.linalg.norm(pts[i]))
            clear = _open_ground(town, pts[i], reserved, 5.0)
            beside_water = any(min(float(np.linalg.norm(pts[i] - a)), float(np.linalg.norm(pts[i] - b))) < 20.0
                               for a, b, _w in town.streets.bridges)
            clear = clear and not beside_water
            if clear and 50.0 < d < region * 0.8 and (best is None or abs(d - 72.0) < best[0]):
                step = -1 if np.linalg.norm(pts[0]) < np.linalg.norm(pts[-1]) else 1
                best = (abs(d - 72.0), pts, i, step)
    if best is not None:
        _, pts, i, step = best
        eye = pts[i]
        target = pts[max(0, min(len(pts) - 1, i + step * 5))]
        eye_y = h(eye[0], eye[1]) + 1.75
        views.append(View('street', (eye[0], eye_y, eye[1]), (target[0], eye_y + 0.8, target[1])))
    # a view of the nearest of each kind of special building, from nine metres out in front of it
    seen: set[str] = set()
    for building in sorted(town.buildings, key=lambda b: float(np.linalg.norm(np.array(b.origin) - np.array(centre)))):
        house = building.house
        for label, wanted in (('civic', house.civic), ('arcade', house.arcade), ('smithy', house.trade == 'smithy'), ('bakery', house.trade == 'bakery'),
                              ('tavern', house.trade == 'tavern'), ('inn', house.trade == 'inn'), ('crosswing', house.cross_wing > 0.0), ('porch', house.porch),
                              ('bay', house.bay is not None), ('recess', house.recess > 0.0)):
            if not wanted or label in seen or float(np.linalg.norm(np.array(building.origin) - np.array(centre))) > region * 1.3:
                continue
            seen.add(label)
            c, sn = math.cos(building.yaw), math.sin(building.yaw)
            front = np.array(building.origin) + np.array([c, -sn]) * house.width / 2
            outward = np.array([sn, c])
            eye = front + outward * 9.0
            for reach in (9.0, 11.0, 13.0, 15.0, 18.0, 22.0):
                eye = front + outward * reach
                if town.building_at(float(eye[0]), float(eye[1])) is None:
                    break
            views.append(View(label, (eye[0], h(eye[0], eye[1]) + 1.7, eye[1]), (front[0], h(front[0], front[1]) + 4.0, front[1])))
    # the back of the nearest house with a lean-to annex, from behind it
    for building in sorted(town.buildings, key=lambda b: float(np.linalg.norm(np.array(b.origin) - np.array(centre)))):
        house = building.house
        if house.annex_depth <= 0.0 or float(np.linalg.norm(np.array(building.origin) - np.array(centre))) > region * 1.3:
            continue
        from openglcontext_towns.annexes import annex_span_x
        x0, x1 = annex_span_x(house)
        c, sn = math.cos(building.yaw), math.sin(building.yaw)
        x_axis, z_axis = np.array([c, -sn]), np.array([sn, c])
        back = np.array(building.origin) + x_axis * (x0 + x1) / 2 - z_axis * (house.depth + house.annex_depth / 2)
        eye = back - z_axis * 9.0
        for reach in (9.0, 7.0, 12.0, 15.0):
            eye = back - z_axis * reach
            if town.building_at(float(eye[0]), float(eye[1])) is None:
                break
        views.append(View('annex', (eye[0], h(eye[0], eye[1]) + 1.7, eye[1]), (back[0], h(back[0], back[1]) + 1.5, back[1])))
        break
    # the steps up the wall where a road stops at it, from the road
    if town.streets.wall_ends:
        tip, heading = town.streets.wall_ends[0]
        e = tip - heading * 13.0
        views.append(View('wallsteps', (e[0], h(e[0], e[1]) + 1.8, e[1]), (tip[0], h(tip[0], tip[1]) + 4.0, tip[1])))
    for a, b, _width in town.streets.bridges[:1]:
        axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        mid = (a + b) / 2
        e = mid + np.array([-axis[1], axis[0]]) * 22.0 - axis * 4.0
        views.append(View('bridge', (e[0], h(e[0], e[1]) + 11.0, e[1]), (mid[0], h(mid[0], mid[1]) + 1.0, mid[1])))
    for zone in town.plan.zones:
        if zone.kind != 'thieves' or town.streets.lines is None:
            continue
        zone_centre = np.mean(np.array(zone.polygon, dtype='f8'), axis=0)
        lanes = [(float(np.linalg.norm(a - zone_centre)), a, b) for block in town.blocks for a, b in block.lanes]
        if lanes:
            _, a, b = min(lanes, key=lambda item: item[0])
            axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
            e = a - axis * 3.0
            t = b + axis * 6.0
            views.append(View('alley', (e[0], h(e[0], e[1]) + 1.7, e[1]), (t[0], h(t[0], t[1]) + 2.0, t[1])))
        break
    for g in [g for g in town.streets.gates[:1] if float(np.linalg.norm(g - np.array(centre))) < region * 0.95][:1]:
        inward = -g / max(float(np.linalg.norm(g)), 1e-9)
        e = g + inward * 38.0
        views.append(View('gate', (e[0], h(e[0], e[1]) + 1.8, e[1]), (g[0], h(g[0], g[1]) + 7.0, g[1])))
        o = g - inward * 34.0
        views.append(View('gate_out', (o[0], h(o[0], o[1]) + 1.8, o[1]), (g[0], h(g[0], g[1]) + 7.0, g[1])))
    for f in town.plan.of_kind('church', 'cathedral')[:1]:
        fx, fz = church_origin(f.position, f.angle, church_proportions(f.size)[0])
        front = np.array([math.sin(f.angle), math.cos(f.angle)])
        tower = np.array([fx, fz])
        ring = [tower + front * d * math.cos(t) + np.array([-front[1], front[0]]) * d * math.sin(t)
                for d in (30.0, 38.0, 46.0) for t in np.linspace(-1.2, 1.2, 13)]
        e = next((c for c in sorted(ring, key=lambda c: abs(float(np.dot(c - tower, front)) - 30.0))
                  if _open_ground(town, c, reserved, 4.0) and _sees(town, c, tower)), ring[0])
        views.append(View('church', (e[0], h(e[0], e[1]) + 1.8, e[1]), (fx, h(fx, fz) + 11.0, fz)))
    return tuple(views)


def _add_interiors(town: Town, geometry: TownGeometry, mesh: Mesh, views: tuple[View, ...], count: int) -> tuple[Mesh, tuple[View, ...]]:
    """``mesh`` with the rooms of the ``count`` buildings nearest the street camera, and a camera standing in the nearest."""
    from openglcontext_towns.meshbuilder import MeshBuilder
    from openglcontext_towns.tiles import _join
    anchor = next((v for v in views if v.name == 'street'), views[0])
    ax, az = anchor.eye[0], anchor.eye[2]
    near = sorted((b for b in town.buildings if b.house.width >= 4.5 and b.kind in ('house', 'inn', 'shop', 'merchant', 'tenement')),
                  key=lambda b: math.hypot(b.origin[0] - ax, b.origin[1] - az))[:count]
    if not near:
        return mesh, ()
    builder = MeshBuilder({name: geometry.library[name] for name in geometry.library._materials}, cell=1.0)
    for spec in near:
        geometry.interior(builder, spec)
    mesh = _join(mesh, builder.mesh('interiors'))
    spec = near[0]
    base, _ = geometry.floor_level(spec)
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)

    def world(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (spec.origin[0] + c * lx + s * lz, base + ly, spec.origin[1] - s * lx + c * lz)

    h = spec.house
    return mesh, (View('inside', world(h.width * 0.5, 1.6, -h.depth * 0.8), world(h.width * 0.5, 1.2, -h.depth * 0.1)),)


def _bake(town: Town, plan: TownPlan, args: argparse.Namespace) -> int:
    from openglcontext_towns.bake import bake_town
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.tiles import TownGeometry
    started = time.time()
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library, component_directory=None if args.no_cache else component_directory())
    tiles = TownTiles(geometry, library, cell=args.cell)
    out = Path(args.out)
    start = starting_view(views_for(town, min(args.extent or 105.0, 130.0)))
    camera = None
    if start is not None:
        ground = float(geometry.height(start.eye[0], start.eye[2])) + 1.75
        camera = ((start.eye[0], ground, start.eye[2]), (start.target[0], ground, start.target[2]))
    baked = bake_town(tiles, library, out, extent=args.extent, progress=lambda text: print(text, flush=True) if args.verbose else None,
                      plan_json=plan.to_json(), simulate_cloth=args.simulate_cloth, near=args.near, mid=args.mid, camera=camera,
                      mood=plan.world.mood)
    if args.river_probes:
        from openglcontext_towns.probes import bake_river_probes
        bake_river_probes(out, progress=lambda text: print(text, flush=True))
    extent = args.extent if args.extent is not None else tiles.extent
    walked = _write_walk(town, geometry, extent, out / 'walk.json', args.walk_length, args.walk_speed)
    print('%s: %d tiles in %d cells, %.0f MB, %.0f s; walk route of %d points\nopen it with: oglc-view %s' % (
        baked.tileset, baked.tiles, baked.cells, baked.megabytes, time.time() - started, walked, baked.tileset))
    return 0


def _write_walk(town: Town, geometry: Any, extent: float, path: Path, length: float, speed: float) -> int:
    """Write the route a walker takes to ``path``; the points it has"""
    from openglcontext_towns.walkroute import route_through, write_route
    route = route_through(town.road_graph, geometry.height, extent=extent - 12.0, length=length)
    if len(route):
        write_route(path, route, speed=speed)
    return len(route)


def _walk_route(town: Town, args: argparse.Namespace) -> int:
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.tiles import TownGeometry
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library, component_directory=None if args.no_cache else component_directory())
    extent = args.extent if args.extent is not None else TownTiles(geometry, library, cell=args.cell).extent
    count = _write_walk(town, geometry, extent, args.out, args.walk_length, args.walk_speed)
    print('%s: %d points' % (args.out, count))
    return 0 if count else 1


def _view(town: Town, args: argparse.Namespace) -> int:
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.tiles import TownGeometry
    from openglcontext_towns.viewer import view_town
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library, component_directory=None if args.no_cache else component_directory())
    tiles = TownTiles(geometry, library, cell=args.cell, near=args.near, mid=args.mid, simulate_cloth=args.simulate_cloth)
    def point(text: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
        if text is None:
            return default
        values = [float(v) for v in text.split(',')]
        x, z = (values[0], values[1]) if len(values) == 2 else (values[0], values[2])
        height = 1.8 if len(values) == 2 else values[1]
        return (x, float(geometry.height(x, z)) + height, z)

    start = point(args.eye, (0.0, float(geometry.height(0.0, 46.0)) + 1.8, 46.0))
    target = point(args.look, (0.0, start[1], 0.0)) if args.look else None
    if args.camera:
        named = {v.name: v for v in views_for(town, 105.0)}
        if args.camera not in named:
            raise SystemExit('no camera %r; the plan has %s' % (args.camera, ', '.join(named)))
        start, target = tuple(named[args.camera].eye), tuple(named[args.camera].target)  # type: ignore[assignment]
    size = tuple(int(v) for v in args.size.lower().split('x')) if args.size else None
    view_town(tiles, start=start, reach=args.reach, size=size, target=target, tour=args.tour, mood=args.mood, walk=not args.fly, grass=not args.no_grass)  # type: ignore[arg-type]
    return 0


def _river_probes(argv: list[str]) -> int:
    """``oglc-town river-probes DIRECTORY``: the river of a baked town reflects probes of the town captured from it"""
    from openglcontext_towns.probes import MARGIN, SIZE, bake_river_probes
    parser = argparse.ArgumentParser(prog='oglc-town river-probes', description=_river_probes.__doc__)
    parser.add_argument('directory', type=Path, help='a baked town: its tileset-<mood>.json files and tiles/apron.glb')
    parser.add_argument('--size', type=int, default=SIZE, help='texels on a side of a probe face (default %(default)s)')
    parser.add_argument('--margin', type=float, nargs=2, default=MARGIN, metavar=('ACROSS', 'UP'),
                        help='metres beyond a stretch the box a probe is read through reaches, across the water and up')
    parser.add_argument('--moods', default=None, help='comma-separated moods to capture; default every mood the town has a tileset for')
    args = parser.parse_args(argv)
    written = bake_river_probes(args.directory, size=args.size, margin=args.margin,
                                moods=args.moods.split(',') if args.moods else None, progress=lambda text: print(text, flush=True))
    print('%d probes written' % written)
    return 0


def main(argv: list[str] | None = None) -> int:
    args_in = sys.argv[1:] if argv is None else argv
    if args_in and args_in[0] == 'river-probes':
        return _river_probes(args_in[1:])
    parser = argparse.ArgumentParser(prog='oglc-town', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('export', 'plan', 'save', 'view', 'bake', 'gallery', 'walk-route'):
        p = sub.add_parser(name)
        p.add_argument('out', type=Path, nargs='?' if name == 'view' else None, default=None,
                       help='the file to write' if name != 'view' else 'unused')
        p.add_argument('--seed', type=int, default=4)
        p.add_argument('--radius', type=float, default=230.0, help='the town wall radius in metres')
        p.add_argument('--year', type=int, default=1300)
        p.add_argument('--style', choices=('english', 'fantasy', 'german', 'breton', 'italian'), default='english',
                       help='the local architecture: timber and thatch, white plaster with red-brown timbers, plaster and tile, granite and slate, or rubble and terracotta')
        p.add_argument('--relief', type=float, default=8.0, help='how hilly the ground is, metres')
        p.add_argument('--layout', choices=('radial', 'grid'), default='', help='how the streets are laid out; each style has its own')
        p.add_argument('--density', type=float, default=1.0,
                       help='how tightly the town is built, 1 (open, the default) to 3 (packed: narrow plots, tall houses, paved courts, no open lots)')
        p.add_argument('--parishes', type=int, default=0, help='add this many smaller parish churches around the town')
        p.add_argument('--mood', choices=('day', 'dusk', 'night'), default='day', help='the hour: dusk and night light windows and lamps')
        p.add_argument('--tilt', type=float, default=0.0, help='the ground rises this much for each metre toward +z, rise over run: 0.5 is a mountainside of 27 degrees')
        p.add_argument('--max-slope', type=float, default=0.45, help='the steepest ground built on, rise over run; raise it for a hillside town')
        p.add_argument('--squalor', type=float, default=0.0, help='how run down the town is, 0 to 1: dirt rises up the walls')
        p.add_argument('--darkness', type=float, default=0.0, help='how black with soot the town is, 0 to 1: at 1 every colour is a third')
        p.add_argument('--thieves', action='store_true', help='add a thieves\' quarter of narrow, partly covered lanes')
        p.add_argument('--no-reflections', action='store_true',
                       help='the river shows the sky and not the town: a reflection is a second draw of the town, about half of a frame beside a river')
        p.add_argument('--river', action='store_true', help='run a river past the town, with bridges and wharves')
        p.add_argument('--coast', type=float, default=None, metavar='Z', help='a sea to the +z side of the town, its shore Z metres from the middle (inside the wall for a harbour); replaces --river')
        p.add_argument('--gorge', type=float, default=0.0, help='with --river, a gorge this many metres deep: the town on both lips and the river in the bottom')
        p.add_argument('--river-width', type=float, default=20.0, help='the river\'s width in metres; the Thames at London is about 250')
        p.add_argument('--plan-file', type=Path, default=None, help='read the plan from this JSON instead of making one')
    gallery = sub.choices['gallery']
    gallery.add_argument('--count', type=int, default=500, help='how many buildings: one of each kind first, then repeats')
    gallery.add_argument('--columns', type=int, default=10, help='how many cells (a building in three levels of detail) in a row')
    view = sub.choices['view']
    view.add_argument('--near', type=float, default=70.0, help='tiles nearer than this are built in full')
    view.add_argument('--mid', type=float, default=140.0, help='and nearer than this as a walker sees them; the rest as walls and roofs')
    view.add_argument('--reach', type=float, default=240.0, help='tiles are made within this many metres of the camera')
    view.add_argument('--cell', type=float, default=48.0, help='the side of a tile in metres')
    view.add_argument('--eye', default=None, help="where to stand: 'X,Z' in metres, or 'X,H,Z' with a height above the ground")
    view.add_argument('--look', default=None, help="the point to look at, 'X,Z' or 'X,H,Z'")
    view.add_argument('--camera', default=None, help='start at a named camera of the plan: market, stalls, street, bridge, alley, church, gate')
    view.add_argument('--tour', type=float, default=0.0, help='walk toward the look point this many metres a frame')
    view.add_argument('--size', default=None, help='window size, e.g. 1280x720')
    view.add_argument('--textures', type=Path, default=None)
    view.add_argument('--simulate-cloth', action='store_true', help='simulate awnings as soft bodies instead of leaving them draped')
    view.add_argument('--fly', action='store_true', help='fly the camera freely instead of walking on the ground')
    view.add_argument('--no-grass', action='store_true', help='leave out the grass and flowers drawn over open ground')
    view.add_argument('--no-cache', action='store_true',
                    help='build every part afresh instead of keeping built parts in $OPENGLCONTEXT_TOWNS_COMPONENTS or ~/.cache/openglcontext_towns/components')
    bake = sub.choices['bake']
    bake.add_argument('--cell', type=float, default=48.0, help='the side of a tile in metres')
    bake.add_argument('--near', type=float, default=25.0, help='the full detail is drawn within this many metres of the camera')
    bake.add_argument('--mid', type=float, default=60.0, help='and the walking detail within this many; beyond that, walls and roofs')
    bake.add_argument('--extent', type=float, default=None, help='bake cells this far from the origin; default the wall radius and a margin')
    bake.add_argument('--textures', type=Path, default=None)
    bake.add_argument('--no-cache', action='store_true', help='build every part afresh instead of reading built parts from the component cache')
    bake.add_argument('--simulate-cloth', action='store_true', help='tag awnings for the engine to simulate as soft bodies instead of leaving them draped')
    bake.add_argument('--verbose', action='store_true', help='say each cell as it is written')
    bake.add_argument('--river-probes', action='store_true',
                      help='then capture the river\'s reflection probes (oglc-town river-probes); needs an offscreen GL context')
    for name in ('bake', 'walk-route', 'gallery'):
        sub.choices[name].add_argument('--walk-length', '--length', dest='walk_length', type=float, default=900.0,
                                       help='metres of street in the walk route written to walk.json (oglc-view --walk-route)')
        sub.choices[name].add_argument('--walk-speed', '--speed', dest='walk_speed', type=float, default=3.0, help='metres a second to walk it at')
    route = sub.choices['walk-route']
    route.add_argument('--extent', type=float, default=None, help='the route stays this far from the origin; default the wall radius and a margin')
    route.add_argument('--cell', type=float, default=48.0)
    route.add_argument('--textures', type=Path, default=None)
    route.add_argument('--no-cache', action='store_true')
    export = sub.choices['export']
    export.add_argument('--region', type=float, default=110.0, help='half the side of the square built, metres')
    export.add_argument('--near', type=float, default=40.0, help='buildings nearer the market than this are built in full')
    export.add_argument('--mid', type=float, default=95.0, help='and nearer than this at reduced detail; the rest as massing')
    export.add_argument('--centre', default='0,0', help="the middle of the region: 'X,Z' in metres, or 'gate' for the main gate")
    export.add_argument('--shot', action='append', default=[], metavar='NAME=X,H,Z/X,H,Z',
                        help='an extra camera: eye and look point as X,H,Z with H metres above the ground; repeatable')
    export.add_argument('--overlay', action='store_true', help='draw the plan over the ground: wealth, streets, plots and zones')
    export.add_argument('--interiors', type=int, default=0, metavar='N',
                        help='build the rooms of the N buildings nearest the street camera, with a camera inside the nearest')
    export.add_argument('--textures', type=Path, default=None)
    export.add_argument('--no-cache', action='store_true',
                    help='build every part afresh instead of keeping built parts in $OPENGLCONTEXT_TOWNS_COMPONENTS or ~/.cache/openglcontext_towns/components')
    args = parser.parse_args(argv)
    plan = TownPlan.from_json(args.plan_file.read_text()) if args.plan_file else sample_plan(args.seed, args.radius, args.year, args.style, args.parishes, args.density)
    river = np.array([[-420.0, 110.0], [-200.0, 70.0], [-40.0, 80.0], [120.0, 45.0], [300.0, 75.0], [450.0, 25.0]]) if args.river else None
    river_width, river_depth = args.river_width, 3.0
    if args.coast is not None:
        river, river_width, river_depth = sea_course(args.coast)
    if args.thieves:
        plan = plan.with_zone(thieves_quarter(args.radius))
    plan = plan.with_world(mood=args.mood, reflections=not args.no_reflections, squalor=args.squalor, darkness=args.darkness, max_slope=args.max_slope,
                           **({'layout': args.layout} if args.layout else {}))
    town = Town(plan, RollingTerrain(args.seed + 100, relief=args.relief if river is None else min(args.relief, 3.0), river=river, river_width=river_width, river_depth=river_depth, gorge=args.gorge,
                                     tilt=(0.0, args.tilt)))
    started = time.time()
    if args.command == 'save':
        write_text(args.out, plan.to_json())
        return 0
    if args.command == 'plan':
        from openglcontext_towns.planmap import draw_plan
        draw_plan(town, args.out)
        print('%d buildings on %d plots, %.1f s' % (len(town.buildings), len(town.plots), time.time() - started))
        return 0
    if args.command == 'view':
        return _view(town, args)
    if args.command == 'bake':
        return _bake(town, plan, args)
    if args.command == 'walk-route':
        return _walk_route(town, args)
    if args.command == 'gallery':
        return _gallery(town, args, started)
    from OpenGLContext.loaders.gltf.writer import SceneNode

    from openglcontext_towns.engine import MaterialCache, cloth_nodes, river_meshes, write_scene
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.reflectionzones import town_water_zones
    from openglcontext_towns.tiles import Levels, TownGeometry
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library, component_directory=None if args.no_cache else component_directory())
    r = args.region
    cx, cz = (tuple(float(v) for v in town.streets.gates[0]) if args.centre == 'gate'
              else tuple(float(v) for v in args.centre.split(',')))
    bounds = (cx - r, cz - r, cx + r, cz + r)
    # the market and every camera standing in the region are built in full
    views = tuple(v for v in views_for(town, r, (cx, cz)) if v.name == 'aerial'
                  or (bounds[0] < v.eye[0] < bounds[2] and bounds[1] < v.eye[2] < bounds[3]))
    views = (*views, *(_shot(town, text) for text in args.shot))
    focus = [(cx, cz), *[(v.eye[0], v.eye[2]) for v in views if v.name != 'aerial']]
    cloths: list = []
    mesh = geometry.region(bounds, focus, Levels(args.near, args.mid), cloths=cloths)
    if args.interiors > 0:
        mesh, inside = _add_interiors(town, geometry, mesh, views, args.interiors)
        views = (*views, *inside)
    if args.overlay:
        from openglcontext_towns.overlay import plan_overlay
        from openglcontext_towns.tiles import _join
        mesh = _join(mesh, plan_overlay(town, library, bounds, lambda x, z: float(geometry.height(x, z)) + 0.15))
    water = river_meshes(town.terrain, (bounds[0] - 700, bounds[1] - 700, bounds[2] + 700, bounds[3] + 700), reflect=town.plan.world.reflections)
    extra: list[Any] = [SceneNode(mesh=sheet, name='river-%d' % k) for k, sheet in enumerate(water)]
    extra.extend(town_water_zones(town, town.terrain, max(abs(v) for v in bounds), list(extra)))
    extra.extend(cloth_nodes(cloths, MaterialCache(library)))
    write_scene(mesh, library, args.out, views=views, extra=extra)
    print('%s: %d triangles, %.0f MB, %.0f s; cameras: %s' % (
        args.out, sum(len(p.indices if p.indices is not None else p.positions) // 3 for p in mesh.primitives), Path(args.out).stat().st_size / 1e6,
        time.time() - started, ', '.join(v.name for v in views)))
    return 0


def _gallery(town: Town, args: argparse.Namespace, started: float) -> int:
    """Write the building gallery of ``town`` into the directory ``args.out`` (:mod:`openglcontext_towns.gallery`)."""
    from openglcontext_towns.gallery import build_gallery
    from openglcontext_towns.kit import kit_library
    from openglcontext_towns.tiles import TownGeometry
    library = kit_library(texture_directory())
    geometry = TownGeometry(town, library, component_directory=component_directory())
    gallery = build_gallery(geometry, library, args.out, count=args.count, columns=args.columns, progress=print)
    from openglcontext_towns.walkroute import gallery_route, write_route
    route = gallery_route([entry['eye'] for entry in gallery.entries], length=args.walk_length)
    if len(route):
        write_route(Path(args.out) / 'walk.json', route, speed=args.walk_speed)
    print('%s: %d buildings, %.0f MB, %.0f s; open it with: oglc-view %s' % (
        gallery.path, len(gallery.entries), gallery.path.stat().st_size / 1e6, time.time() - started, gallery.path))
    return 0


if __name__ == '__main__':
    sys.exit(main())
