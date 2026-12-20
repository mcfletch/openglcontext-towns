"""``oglc-herotown``: build the hero town as a 3D Tiles set, list its cameras, and open it in the viewer.

    oglc-herotown build OUT       write the tile set to OUT (the tavern's tile too) and print how to walk it
    oglc-herotown view OUT --camera gate-approach
    oglc-herotown cameras         list the named viewpoints
    oglc-herotown plan            print the layout's numbers
    oglc-herotown stats OUT       draw calls, triangles and instances of each tile and of the view from a point
    oglc-herotown walkcheck       walk an avatar from the gate up the causeway and at each cliff with the engine's physics

The gate lane is the village's crowded quarter at night, from the gate past the well up to the stronghold, built as a set of its own::

    oglc-herotown slice OUT       write its tile set to OUT and print what each tile costs
    oglc-herotown slice-view OUT --camera lane
    oglc-herotown slice-walk OUT  walk an avatar up and down the main road, the imperial road into the forest, every side street and every opening
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from OpenGLContext import atomicfiles

__all__ = ['main']

#: Where the tavern stands on its hill: the tower's middle, metres south of the platform's centre line datum, so the street gate falls near the platform's front.
TAVERN_Z = 5.0
#: What the gate lane is viewed with: the Vulkan renderer's fog, weather, bloom and ray effects, and temporal anti-aliasing. A
#: variable already set in the environment is left as it is.
SLICE_SETTINGS = {
    'OPENGLCONTEXT_API': 'vulkan', 'OPENGLCONTEXT_BACKEND': 'glfw', 'OPENGLCONTEXT_VOLUMETRIC_FOG': '1', 'OPENGLCONTEXT_WEATHER': '1',
    'OPENGLCONTEXT_BLOOM': '1', 'OPENGLCONTEXT_RAY_OCCLUSION': '1',
    # Drawn from half the window's size and put together over frames; wet ground reflects what the screen holds, since traced
    # reflections take most of a frame there; and the renderer gives up quality before it gives up the frame rate. Shadows are
    # not traced: with this many lamps the sampled shadows draw as dotted patches.
    'OPENGLCONTEXT_TAA': 'taau', 'OPENGLCONTEXT_RENDER_SCALE': '0.5', 'OPENGLCONTEXT_SSR': '1', 'OPENGLCONTEXT_QUALITY_LADDER': '1',
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='oglc-herotown', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build', help='write the tile set')
    build.add_argument('out', type=Path)
    build.add_argument('--seed', type=int, default=7, help='the land, the village and the clumps (default %(default)s)')
    build.add_argument('--style', default='fantasy', help="the generator's style for every building (default %(default)s)")
    build.add_argument('--cell', type=float, default=80.0, help='metres on a side of a tile (default %(default)s)')
    build.add_argument('--near', type=float, default=70.0, help='metres within which a tile is full detail (default %(default)s)')
    build.add_argument('--mid', type=float, default=200.0, help='metres within which a tile is walking detail (default %(default)s)')
    build.add_argument('--extent', type=float, default=None, help='metres from the origin the tiles reach (default: the whole land)')
    build.add_argument('--no-tavern', action='store_true', help="leave out the tavern's tile (it is about 170 MB)")
    build.add_argument('--textures', type=Path, default=None)
    build.add_argument('--verbose', action='store_true')
    view = sub.add_parser('view', help='open a built tile set in oglc-view; other options are passed to it')
    view.add_argument('out', type=Path)
    view.add_argument('--camera', default='gate-approach')
    sub.add_parser('cameras', help='list the named viewpoints')
    plan = sub.add_parser('plan', help="print the layout's numbers")
    plan.add_argument('--seed', type=int, default=7)
    stats = sub.add_parser('stats', help='what a built tile set costs to draw')
    stats.add_argument('out', type=Path)
    stats.add_argument('--eye', default='0,-20', help='x,z of the view to count (default: the hilltop)')
    stats.add_argument('--cell', type=float, default=80.0)
    stats.add_argument('--near', type=float, default=70.0)
    stats.add_argument('--mid', type=float, default=200.0)
    walk = sub.add_parser('walkcheck', help="walk the hill with the engine's character controller")
    walk.add_argument('--seed', type=int, default=7)
    walk.add_argument('--textures', type=Path, default=None)
    lane = sub.add_parser('slice', help='write the tile set of the gate lane at night')
    lane.add_argument('out', type=Path)
    lane.add_argument('--seed', type=int, default=7, help='the houses and what stands about them (default %(default)s)')
    lane.add_argument('--textures', type=Path, default=None)
    lane.add_argument('--trees', type=Path, default=None,
                      help='the folder holding the four grass-card pictures of GRASS_CARDS (default: $OPENGLCONTEXT_TOWNS_TREES, else the forest demo\'s assets)')
    lane.add_argument('--allow-missing-inputs', action='store_true',
                      help='bake with the meadow\'s grass cards left out where the trees folder lacks them; the town then differs from one baked with them')
    lane.add_argument('--no-tavern', action='store_true', help="leave out the stronghold's tile")
    lane_view = sub.add_parser('slice-view', help='open a built gate lane in oglc-view with the effects it is lit for')
    lane_view.add_argument('out', type=Path)
    lane_view.add_argument('--camera', default='lane')
    lane_walk = sub.add_parser('slice-walk', help="walk the gate lane with the engine's character controller")
    lane_walk.add_argument('out', type=Path)
    lane_walk.add_argument('--seed', type=int, default=7)
    return parser


def _cameras(seed: int) -> dict:
    from openglcontext_towns.herotown.cameras import named_cameras
    from openglcontext_towns.herotown.layout import build_layout
    layout = build_layout(seed)
    return named_cameras(layout, lambda x, z: float(layout.site.terrain.height(x, z)))


def _build(args: argparse.Namespace) -> int:
    from openglcontext_towns.bake import FAR_KEEP, bake_town
    from openglcontext_towns.components import component_directory
    from openglcontext_towns.herotown.layout import build_layout
    from openglcontext_towns.herotown.town import HeroGeometry, HeroTown, hero_materials
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.textures import texture_directory
    started = time.time()
    # the tree cards keep their cut-out pictures at every distance, since a flat colour makes each an opaque panel
    # fields keep their crop pictures at every distance: the rows of a crop are what tells a field from meadow
    keep = {1: (*FAR_KEEP[1], 'hero_', 'crop_', 'headland'), 2: ('hero_', 'crop_', 'headland')}
    textures = args.textures or texture_directory()
    layout = build_layout(args.seed)
    town = HeroTown(layout, style=args.style)
    library, trees = hero_materials(textures)
    geometry = HeroGeometry(town, library, trees, component_directory=component_directory())
    tiles = TownTiles(geometry, library, cell=args.cell, near=args.near, mid=args.mid)
    from openglcontext_towns.herotown.cameras import named_cameras
    cameras = named_cameras(layout, lambda x, z: float(layout.site.terrain.height(x, z)))
    start = cameras['gate-approach']
    baked = bake_town(tiles, library, args.out, extent=args.extent, progress=lambda text: print(text, flush=True) if args.verbose else None,
                      plan_json=town.plan.to_json(), near=args.near, mid=args.mid, camera=start, mood=town.plan.world.mood, keep=keep)
    atomicfiles.write_text(str(args.out / 'cameras.json'), json.dumps({k: {'eye': list(e), 'target': list(t)} for k, (e, t) in cameras.items()}, indent=1))
    if not args.no_tavern:
        _tavern(args.out, textures, layout, args.seed)
    print('%s: %d tiles in %d cells, %.0f MB, %.0f s\nwalk it with: oglc-herotown view %s --camera gate-approach\nor: oglc-view %s'
          % (baked.tileset, baked.tiles, baked.cells, baked.megabytes, time.time() - started, args.out, baked.tileset))
    return 0


def _tavern(out: Path, textures: Path, layout: object, seed: int) -> None:
    """Write the tavern on its hilltop as one more tile of the set, drawn together with every tile beneath it."""
    from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.heroes.tavern.build import build_tavern
    top = layout.site.top  # type: ignore[attr-defined]
    tavern = build_tavern(hero_library(textures), seed=seed, ground=False)
    root = SceneNode(name='wyverns-nest-site', children=[tavern.root], translation=(0.0, top, TAVERN_Z))
    target = out / 'tiles' / 'tavern.glb'
    write_glb([root], path=str(target))
    box = [0.0, top + 14.0, TAVERN_Z - 14.0, 30.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 40.0]
    for path in sorted(out.glob('tileset*.json')):
        document = json.loads(path.read_text())
        tile = {'boundingVolume': {'box': box}, 'geometricError': 0.0, 'refine': 'ADD', 'content': {'uri': 'tiles/tavern.glb'}}
        document['root'].setdefault('children', []).append(tile)
        atomicfiles.write_text(str(path), json.dumps(document, indent=1))


def _view(args: argparse.Namespace) -> int:
    cameras = json.loads((args.out / 'cameras.json').read_text())
    if args.camera not in cameras:
        print('no camera %r; the cameras are %s' % (args.camera, ', '.join(cameras)), file=sys.stderr)
        return 2
    eye, target = cameras[args.camera]['eye'], cameras[args.camera]['target']
    command = [shutil.which('oglc-view') or 'oglc-view', str(args.out / 'tileset.json'), '--eye=' + ','.join('%.2f' % v for v in eye),
               '--look-at=' + ','.join('%.2f' % v for v in target), *[a for a in args.viewer_args if a != '--']]
    os.execv(command[0], command)
    return 0  # pragma: no cover - exec does not return


def _slice(args: argparse.Namespace) -> int:
    from openglcontext_towns.herotown.gatelane.bake import bake_gatelane
    from openglcontext_towns.herotown.trees import missing_grass_cards
    from openglcontext_towns.trees import trees_directory
    if args.trees is not None:
        os.environ['OPENGLCONTEXT_TOWNS_TREES'] = str(args.trees)
    folder = trees_directory()
    missing = missing_grass_cards(folder)
    print('grass cards from %s' % (folder if folder is not None else 'no folder'), flush=True)
    if missing and not args.allow_missing_inputs:
        print('the meadow is drawn from grass cards that are not in the trees folder: %s\n'
              'name the folder with --trees DIR or $OPENGLCONTEXT_TOWNS_TREES, or bake without them with --allow-missing-inputs'
              % ', '.join(missing), file=sys.stderr)
        return 2
    started = time.time()
    costs = bake_gatelane(args.out, seed=args.seed, textures=args.textures, tavern=not args.no_tavern,
                          say=lambda text: print(text, flush=True))
    for cost in costs:
        print('%-8s draw calls %5d  triangles %7d  lights %3d' % (cost.name, cost.draws, cost.triangles, cost.lights))
    print('%s written in %.0f s\nwalk it with: oglc-herotown slice-view %s --camera lane' % (args.out, time.time() - started, args.out))
    return 0


def _slice_view(args: argparse.Namespace) -> int:
    for name, value in SLICE_SETTINGS.items():
        os.environ.setdefault(name, value)
    return _view(args)


def _slice_walk(args: argparse.Namespace) -> int:
    from openglcontext_towns.herotown.gatelane.walk import walk_imperial, walk_network, walk_road
    from openglcontext_towns.herotown.layout import build_layout
    hill = build_layout(args.seed).site.hill
    up, down = walk_road(args.out, hill)
    out, home = walk_imperial(args.out, hill, args.seed)
    walks = {'gate to the tavern door': up, 'tavern door to the gate': down, 'gate into the deep forest': out,
             'deep forest to the gate': home, **walk_network(args.out, hill)}
    for name, walked in walks.items():
        print('%s: %s, stopped at %s' % (name, 'arrived' if walked.arrived else 'did not arrive', tuple(round(float(v), 1) for v in walked.reached)))
    return 0 if all(walked.arrived for walked in walks.values()) else 1


def _plan(args: argparse.Namespace) -> int:
    from openglcontext_towns.herotown.layout import build_layout, feature_kinds
    layout = build_layout(args.seed)
    roles = Counter(s.role for s in layout.slots)
    print('buildings %d: %s' % (len(layout.buildings), dict(roles)))
    print('clumps %d, trees %d, field parcels %d, features %d of %d kinds'
          % (len(layout.clumps), sum(len(c.trees) for c in layout.clumps), len(layout.parcels), len(layout.features), len(feature_kinds(layout))))
    return 0


def _stats(args: argparse.Namespace) -> int:
    from openglcontext_towns.herotown.stats import tile_stats, view_stats
    each = tile_stats(args.out)
    for name, group in (('full tiles', [v for k, v in each.items() if k.endswith('_full.glb')]),
                        ('walking groups', [v for k, v in each.items() if k.startswith('g1_')]),
                        ('far groups', [v for k, v in each.items() if k.startswith('g2_')])):
        if group:
            calls, tris = sorted(v.draw_calls for v in group), sorted(v.triangles for v in group)
            print('%-15s %3d  draw calls %d..%d (median %d)  triangles %d..%d (median %d)'
                  % (name, len(group), calls[0], calls[-1], calls[len(calls) // 2], tris[0], tris[-1], tris[len(tris) // 2]))
    for name in ('apron.glb', 'tavern.glb'):
        if name in each:
            print('%-15s      draw calls %d  triangles %d  instances %d' % (name, each[name].draw_calls, each[name].triangles, each[name].instances))
    x, z = (float(v) for v in args.eye.split(','))
    view = view_stats(args.out, (x, z), cell=args.cell, near=args.near, mid=args.mid)
    total = sum(v.triangles for v in view.values())
    print('view from (%g, %g): %s; %d triangles, %d draw calls'
          % (x, z, '; '.join('%s %d draw calls %d triangles' % (k, v.draw_calls, v.triangles) for k, v in view.items()), total, sum(v.draw_calls for v in view.values())))
    return 0


def _walkcheck(args: argparse.Namespace) -> int:
    from openglcontext_towns.herotown.layout import build_layout
    from openglcontext_towns.herotown.town import HeroGeometry, HeroTown, hero_materials
    from openglcontext_towns.herotown.walkcheck import CLIFFS, hill_scene, try_cliff, walk_up
    from openglcontext_towns.textures import texture_directory
    layout = build_layout(args.seed)
    library, trees = hero_materials(args.textures or texture_directory(), crop_size=256)
    scene = hill_scene(HeroGeometry(HeroTown(layout), library, trees))
    height = layout.site.terrain.height
    up = walk_up(scene, layout, lambda x, z: float(height(x, z)))
    print('gate to the tavern gate: %s, stopped at %s' % ('arrived' if up.arrived else 'did not arrive', tuple(round(v, 1) for v in up.reached)))
    failed = not up.arrived
    for face in CLIFFS:
        walked = try_cliff(scene, layout, lambda x, z: float(height(x, z)), face)
        print('%s cliff: %s at %s' % (face, 'CLIMBED' if walked.arrived else 'stopped', tuple(round(v, 1) for v in walked.reached)))
        failed = failed or walked.arrived
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args, others = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.command in ('view', 'slice-view'):
        args.viewer_args = others
    elif others:
        parser.error('unrecognized arguments: %s' % ' '.join(others))
    if args.command == 'cameras':
        for name, (eye, target) in _cameras(7).items():
            print('%-18s eye %s  looks at %s' % (name, ','.join('%.0f' % v for v in eye), ','.join('%.0f' % v for v in target)))
        return 0
    return {'build': _build, 'view': _view, 'plan': _plan, 'stats': _stats, 'walkcheck': _walkcheck, 'slice': _slice,
            'slice-view': _slice_view, 'slice-walk': _slice_walk}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
