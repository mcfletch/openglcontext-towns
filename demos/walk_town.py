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

from openglcontext_towns.bin.town import sample_plan, sea_course, thieves_quarter, views_for
from openglcontext_towns.components import component_directory
from openglcontext_towns.kit import kit_library
from openglcontext_towns.streaming import TownTiles
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.textures import texture_directory
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.viewer import view_town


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
    parser.add_argument('--coast', type=float, default=None, metavar='Z', help='a sea to the +z side, its shore Z metres from the middle of town (50 puts a harbour inside the wall); replaces --river')
    parser.add_argument('--gorge', type=float, default=0.0, help='with --river, a gorge this many metres deep with the town on both lips (25 is a good one)')
    parser.add_argument('--river-width', type=float, default=14.0, help='the river\'s width in metres, rim to rim for a gorge (40 with --gorge 25)')
    parser.add_argument('--squalor', type=float, default=0.0, help='0 to 1: the grime, patched stalls and crowding of a poor town')
    parser.add_argument('--darkness', type=float, default=0.0, help='0 to 1: the soot and muted colours of a grim town')
    parser.add_argument('--tilt', type=float, default=0.0, help='the slope of the ground under the whole town, rise over run: 0.5 is a mountainside')
    parser.add_argument('--max-slope', type=float, default=0.45, help='the steepest ground a plot may stand on, rise over run (1.0 with --tilt 0.5)')
    parser.add_argument('--story', action='store_true', help='tell the built-in story of demos/tell_story.py first: dusk, a gibbet, a fire, a ruin')
    parser.add_argument('--story-every', type=float, default=None, metavar='SECONDS', help='tell the built-in story one edit each SECONDS while you walk: the tiles an edit touches are made again in front of you')
    parser.add_argument('--mood', default='day', choices=('day', 'dusk', 'night'))
    parser.add_argument('--camera', default='street', help='where to start: aerial, market, stalls, street, or a kind of building this town has (civic, arcade, smithy, bakery, tavern, inn, crosswing, porch, bay, recess, annex, alley, wallsteps, gate)')
    parser.add_argument('--fly', action='store_true', help='fly instead of walking on the ground')
    parser.add_argument('--textures', type=Path, default=None)
    args = parser.parse_args(argv)

    plan = sample_plan(args.seed, args.radius, 1300, args.style, args.parishes, args.density).with_world(
        mood=args.mood, reflections=not args.no_reflections, squalor=args.squalor, darkness=args.darkness, max_slope=args.max_slope)
    if args.thieves:
        plan = plan.with_zone(thieves_quarter(args.radius))
    if args.story:
        from tell_story import STORY

        from openglcontext_towns.story import Edit, TownState, building_locator
        state = TownState(plan)
        for entry in STORY:
            if entry['kind'] in ('burn', 'collapse', 'restore', 'repaint'):
                ground = RollingTerrain(args.seed + 100, relief=args.relief, tilt=(0.0, args.tilt))
                state = TownState(state.plan, state.log, building_locator(Town(state.plan, ground)))
            state = state.apply(Edit(entry['kind'], entry['target'], entry['params']))
        plan = state.plan
        args.mood = plan.world.mood
    river = None
    river_width, river_depth = args.river_width, 3.0
    if args.river:
        import numpy as np
        river = np.array([[-420.0, 110.0], [-200.0, 70.0], [-40.0, 80.0], [120.0, 45.0], [300.0, 75.0], [450.0, 25.0]])
    if args.coast is not None:
        river, river_width, river_depth = sea_course(args.coast)
    town = Town(plan, RollingTerrain(args.seed + 100, relief=min(args.relief, 3.0) if river is not None else args.relief,
                                     river=river, river_width=river_width, river_depth=river_depth, gorge=args.gorge, tilt=(0.0, args.tilt)))
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library, component_directory=component_directory())
    tiles = TownTiles(geometry, library)
    views = {v.name: v for v in views_for(town, min(105.0, args.radius * 0.5))}
    if args.camera not in views:
        parser.error('no camera %r; this town has %s' % (args.camera, ', '.join(views)))
    view = views[args.camera]
    live = None
    if args.story_every is not None:
        from tell_story import STORY

        from openglcontext_towns.story import Edit
        live = [Edit(e['kind'], e['target'], e['params']) for e in STORY]
    view_town(tiles, start=tuple(view.eye), target=tuple(view.target), reach=200.0, mood=args.mood, walk=not args.fly,  # type: ignore[arg-type]
              story=live, story_every=args.story_every or 20.0)


if __name__ == '__main__':
    main()
