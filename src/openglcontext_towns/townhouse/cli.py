"""oglc-townhouse: write one house of a town, inside and out, as a glTF file the engine's viewer opens.

    oglc-townhouse house.glb                      the demonstration house
    oglc-townhouse house.glb --seed 3             another, drawn from the town's houses
    oglc-townhouse house.glb --id p4fd291f4f34a   the building with this id
    oglc-townhouse smithy.glb --trade smithy      a smithy (--seed picks which); also bakery, butcher, chandler, potter, draper, tavern, inn
    oglc-view house.glb                           starts in the street; press g to walk

``--survey`` plans and furnishes every building of the town without writing anything, and reports how many come out
walkable.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from openglcontext_towns.textures import texture_directory
from openglcontext_towns.townhouse.choose import DEFAULT_ID, DEFAULT_STYLE

__all__ = ['main']

TRADE_CHOICES = ('smithy', 'bakery', 'butcher', 'chandler', 'potter', 'draper', 'tavern', 'inn')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='oglc-townhouse', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, nargs='?', help='the .glb file to write')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--id', help='the id of the building to write')
    which.add_argument('--seed', type=int, help='write a house drawn by this number: the same number gives the same house')
    parser.add_argument('--trade', choices=sorted(TRADE_CHOICES), help='write a house of this trade; --seed picks which')
    parser.add_argument('--style', default=DEFAULT_STYLE, help='the style of the sample town (default %(default)s)')
    parser.add_argument('--survey', action='store_true', help='plan and furnish every building of the town and report')
    parser.add_argument('--textures', type=Path, default=None, help='the texture directory (default %s)' % texture_directory())
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.out is None and not args.survey:
        parser.error('give the .glb file to write, or --survey')

    from openglcontext_towns.bin.town import sample_plan
    from openglcontext_towns.heroes.library import hero_library
    from openglcontext_towns.town import Town
    from openglcontext_towns.townhouse.floorplan import PlanError

    town = Town(sample_plan(style=args.style))
    library = hero_library(args.textures or texture_directory())
    if args.survey:
        from openglcontext_towns.townhouse.survey import survey
        print(survey(town, library).report())
        if args.out is None:
            return 0

    from openglcontext_towns.townhouse.assemble import build_townhouse
    from openglcontext_towns.townhouse.choose import pick

    start = time.perf_counter()
    if args.trade is not None and args.id is not None:
        parser.error('--trade and --id name a building twice')
    if args.seed is not None or args.trade is not None:
        try:
            spec = pick(town, args.seed or 0, library, args.trade or '')
        except PlanError as err:
            print(err, file=sys.stderr)
            return 1
    else:
        found = town.building(args.id or DEFAULT_ID)
        if found is None:
            parser.error('the %s town has no building %s' % (args.style, args.id or DEFAULT_ID))
        spec = found
    try:
        house = build_townhouse(spec, library, town.seed)
    except PlanError as err:
        print('%s (a %s) has no floor plan: %s' % (spec.id, spec.kind, err), file=sys.stderr)
        return 1
    house.write(args.out)
    taken = time.perf_counter() - start
    print('%s: a %s of %d storeys, %.1f m by %.1f m' % (spec.id, spec.kind, len(spec.house.storeys), spec.house.width, spec.house.depth))
    print('rooms: %s' % ', '.join(r.id for r in house.plan.rooms))
    print('%d furnishings, %d lights, %d triangles, %.1f MB, built in %.1f s'
          % (len(house.furnished.placements), len(house.furnished.lights), house.triangles, args.out.stat().st_size / 1e6, taken))
    print('cameras: %s' % ', '.join(v.name for v in house.views))
    print('wrote %s' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
