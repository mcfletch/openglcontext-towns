"""Generate a medieval town and walk about in it.

    python demos/walk_town.py [--style fantasy] [--seed 4] [--radius 230] [--density 1] [--thieves] [--river] [--mood day|dusk|night]
                              [--camera civic] [--fly]

The town is made from the plan as the camera nears each square of it: buildings, roads, walls, market and river, with grass and
flowers over the open ground. Walk with the arrow keys or ``W A S D``, look with the mouse, ``f`` to fly and ``g`` to hand the
camera back to the free-fly navigator. ``oglc-town bake`` writes the same town as a 3D Tiles dataset for ``oglc-view``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from opengl_towns.bin.town import sample_plan, thieves_quarter, views_for
from opengl_towns.components import component_directory
from opengl_towns.kit import kit_library
from opengl_towns.streaming import TownTiles
from opengl_towns.terrain import RollingTerrain
from opengl_towns.textures import texture_directory
from opengl_towns.tiles import TownGeometry
from opengl_towns.town import Town
from opengl_towns.viewer import view_town


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--style', default='fantasy', choices=('english', 'fantasy', 'german', 'breton', 'italian'))
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--relief', type=float, default=6.0, help='how hilly the ground is, metres')
    parser.add_argument('--radius', type=float, default=230.0, help='the wall radius in metres: 90 a hamlet, 230 a market town, 400 and over a city')
    parser.add_argument('--density', type=float, default=1.0, help='how tightly the town is built: 1 open, 3 packed with almost no green')
    parser.add_argument('--thieves', action='store_true', help='a thieves\' quarter of narrow lanes, built close whatever the density')
    parser.add_argument('--parishes', type=int, default=0, help='this many smaller parish churches')
    parser.add_argument('--no-reflections', action='store_true', help='the river shows the sky and not the town: about twice the frame rate beside a river')
    parser.add_argument('--river', action='store_true')
    parser.add_argument('--mood', default='day', choices=('day', 'dusk', 'night'))
    parser.add_argument('--camera', default='street', help='where to start: aerial, market, stalls, street, or a kind of building this town has (civic, arcade, smithy, bakery, tavern, inn, crosswing, porch, bay, recess, annex, alley, wallsteps, gate)')
    parser.add_argument('--fly', action='store_true', help='fly instead of walking on the ground')
    parser.add_argument('--textures', type=Path, default=None)
    args = parser.parse_args(argv)

    plan = sample_plan(args.seed, args.radius, 1300, args.style, args.parishes, args.density).with_world(mood=args.mood, reflections=not args.no_reflections)
    if args.thieves:
        plan = plan.with_zone(thieves_quarter(args.radius))
    river = None
    if args.river:
        import numpy as np
        river = np.array([[-420.0, 110.0], [-200.0, 70.0], [-40.0, 80.0], [120.0, 45.0], [300.0, 75.0], [450.0, 25.0]])
    town = Town(plan, RollingTerrain(args.seed + 100, relief=min(args.relief, 3.0) if river is not None else args.relief,
                                     river=river, river_width=14.0))
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library, component_directory=component_directory())
    tiles = TownTiles(geometry, library)
    views = {v.name: v for v in views_for(town, min(105.0, args.radius * 0.5))}
    if args.camera not in views:
        parser.error('no camera %r; this town has %s' % (args.camera, ', '.join(views)))
    view = views[args.camera]
    view_town(tiles, start=tuple(view.eye), target=tuple(view.target), reach=200.0, mood=args.mood, walk=not args.fly)  # type: ignore[arg-type]


if __name__ == '__main__':
    main()
