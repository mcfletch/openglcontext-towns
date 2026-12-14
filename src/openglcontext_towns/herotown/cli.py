"""``oglc-herotown``: build the hero town as a 3D Tiles set, list its cameras, and open it in the viewer.

    oglc-herotown build OUT       write the tile set to OUT (the tavern's tile too) and print how to walk it
    oglc-herotown view OUT --camera gate-approach
    oglc-herotown cameras         list the named viewpoints
    oglc-herotown plan            print the layout's numbers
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
    view = sub.add_parser('view', help='open a built tile set in oglc-view')
    view.add_argument('out', type=Path)
    view.add_argument('--camera', default='gate-approach')
    view.add_argument('viewer_args', nargs=argparse.REMAINDER, help='passed to oglc-view')
    sub.add_parser('cameras', help='list the named viewpoints')
    plan = sub.add_parser('plan', help="print the layout's numbers")
    plan.add_argument('--seed', type=int, default=7)
    return parser


def _cameras(seed: int) -> dict:
    from openglcontext_towns.herotown.cameras import named_cameras
    from openglcontext_towns.herotown.layout import build_layout
    layout = build_layout(seed)
    return named_cameras(layout, lambda x, z: float(layout.site.terrain.height(x, z)))


def _build(args: argparse.Namespace) -> int:
    from openglcontext_towns.bake import bake_town
    from openglcontext_towns.components import component_directory
    from openglcontext_towns.herotown.layout import build_layout
    from openglcontext_towns.herotown.town import HeroGeometry, HeroTown, hero_materials
    from openglcontext_towns.streaming import TownTiles
    from openglcontext_towns.textures import texture_directory
    started = time.time()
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
                      plan_json=town.plan.to_json(), near=args.near, mid=args.mid, camera=start, mood=town.plan.world.mood)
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
    command = [shutil.which('oglc-view') or 'oglc-view', str(args.out / 'tileset.json'), '--eye', ','.join('%.2f' % v for v in eye),
               '--look-at', ','.join('%.2f' % v for v in target), *[a for a in args.viewer_args if a != '--']]
    os.execv(command[0], command)
    return 0  # pragma: no cover - exec does not return


def _plan(args: argparse.Namespace) -> int:
    from openglcontext_towns.herotown.layout import build_layout, feature_kinds
    layout = build_layout(args.seed)
    roles = Counter(s.role for s in layout.slots)
    print('buildings %d: %s' % (len(layout.buildings), dict(roles)))
    print('clumps %d, trees %d, field parcels %d, features %d of %d kinds'
          % (len(layout.clumps), sum(len(c.trees) for c in layout.clumps), len(layout.parcels), len(layout.features), len(feature_kinds(layout))))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == 'cameras':
        for name, (eye, target) in _cameras(7).items():
            print('%-18s eye %s  looks at %s' % (name, ','.join('%.0f' % v for v in eye), ','.join('%.0f' % v for v in target)))
        return 0
    return {'build': _build, 'view': _view, 'plan': _plan}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
