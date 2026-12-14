"""oglc-hero: write a hero building as a glTF file the engine's viewer opens.

    oglc-hero tavern tavern.glb
    oglc-view tavern.glb --camera hearth
    oglc-hero shop shop.glb --no-ground
    oglc-view shop.glb --camera shop
    oglc-hero cathedral cathedral.glb --door open --wicket open
    oglc-view cathedral.glb --camera church-nave
    oglc-hero cathedral human.glb --style gothic

The building's interior is drawn only to a camera inside it or in front of the open door; ``--door open`` writes the
front door standing open, and the cameras of the file stand inside, on the gallery and in the yard. The shop's interior is drawn to a camera inside it,
at its window and in front of its open door. The shop is written with one looping animation of 60 seconds, which ``oglc-view`` plays: the sign and the hanging lamps
swing, the clock's pendulum and the machines of the workshop move, the fire and the lamps flicker and pulse and the sewer water flows. ``--still`` writes it without.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from openglcontext_towns.textures import texture_directory

__all__ = ['main', 'HEROES']

#: The hero buildings by name.
HEROES = ('tavern', 'shop', 'cathedral')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='oglc-hero', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('building', choices=HEROES, help='the building to write')
    parser.add_argument('out', type=Path, help='the .glb file to write')
    parser.add_argument('--door', choices=('closed', 'open'), default='closed', help='the front door at the start; an application shows door-open or door-closed')
    parser.add_argument('--store-door', choices=('closed', 'open'), default='closed', help='the shop: the door between the shop and the storeroom at the start')
    parser.add_argument('--cellar', choices=('closed', 'open'), default='closed', help='the shop: the trapdoor to the cellar at the start; an application shows cellar-trap-open or cellar-trap-closed')
    parser.add_argument('--sewer-door', choices=('closed', 'open'), default='closed', help="the shop: the cellar's heavy door to the sewer at the start")
    parser.add_argument('--drapes', choices=('drawn', 'open'), default='open', help="the shop: the workshop's velvet drapes at the start, drawn across the windows or gathered at their sides")
    parser.add_argument('--still', action='store_true', help='the shop: write it without the animation that swings the sign and the hanging lamps, turns the machines, flickers the fire and the lights, and slides the sewer water')
    parser.add_argument('--style', choices=('elvish', 'gothic'), default='elvish',
                        help='the cathedral: elvish (stone tracery, filtered light, the default) or gothic (a human church of solid walls and saturated glass)')
    parser.add_argument('--wicket', choices=('closed', 'open'), default='closed', help='the cathedral: the small door in the left leaf of the great doors at the start')
    parser.add_argument('--cloister-door', choices=('closed', 'open'), default='closed', help="the cathedral: the pointed door from the church's south aisle to the cloister walk at the start")
    parser.add_argument('--nunnery-door', choices=('closed', 'open'), default='closed', help="the cathedral: the nunnery's north door at the start")
    parser.add_argument('--gate', choices=('closed', 'open'), default='closed', help="the cathedral: the close's gate onto the plaza at the start")
    parser.add_argument('--secret-open', nargs='*', default=[], metavar='DOOR',
                        help='hidden doors that start open: family-door, family-postern, dormitory-door, dormitory-postern')
    parser.add_argument('--seed', type=int, default=7, help='the building: the same seed gives the same wear, curtains and rooms')
    parser.add_argument('--no-ground', action='store_true', help='leave out the ground: the tavern\'s grass, forecourt and yard, the shop\'s strip of paving, for a building placed in a town')
    parser.add_argument('--textures', type=Path, default=None, help='the texture directory (default %s)' % texture_directory())
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    from openglcontext_towns.heroes.library import hero_library
    library = hero_library(args.textures or texture_directory())
    if args.building == 'cathedral':
        from openglcontext_towns.heroes.cathedral.build import write_cathedral
        built = write_cathedral(args.out, library, style=args.style, seed=args.seed, door_open=args.door == 'open', wicket_open=args.wicket == 'open', cloister_open=args.cloister_door == 'open',
                                nunnery_door_open=args.nunnery_door == 'open', gate_open=args.gate == 'open')
        if built.missing:
            print('not built (no model): %s' % ', '.join(built.missing), file=sys.stderr)
        print('wrote %s' % args.out)
        return 0
    if args.building == 'shop':
        from openglcontext_towns.heroes.shop.build import write_shop
        shop = write_shop(args.out, library, seed=args.seed, ground=not args.no_ground, door_open=args.door == 'open', store_door_open=args.store_door == 'open', drapes=args.drapes,
                          cellar_open=args.cellar == 'open', sewer_door_open=args.sewer_door == 'open', motion=not args.still)
        if shop.missing:
            print('not built (no model): %s' % ', '.join(shop.missing), file=sys.stderr)
        print('wrote %s' % args.out)
        return 0
    from openglcontext_towns.heroes.tavern.build import write_tavern
    tavern = write_tavern(args.out, library, seed=args.seed, ground=not args.no_ground, door_open=args.door == 'open', secret_open=args.secret_open)
    if tavern.missing:
        print('not built (no model): %s' % ', '.join(tavern.missing), file=sys.stderr)
    print('wrote %s' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
