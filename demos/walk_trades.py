"""Walk a street lined with one of each trade and special building of a town.

    python demos/walk_trades.py                        # the fantasy city: civic hall, arcades, inn, tavern, bakery, smithy ...
    python demos/walk_trades.py --style english --seed 4 --fly
    python demos/walk_trades.py --camera smithy
    python demos/walk_trades.py --darkness 1 --squalor 0.8     # a city black with soot

The row is the first building of each kind the town has (``openglcontext_towns.tradestreet``): a civic hall, an arcaded merchant's house,
an inn, a tavern, a bakery, a smithy, a butcher, a chandler, a potter, a draper, a merchant's house, a shop and a house, each at its own
size with its sign and front, facing a cobbled street. The cameras ``start`` and ``end`` are the two ends of the street and each
building has one named for it (``--camera bakery``); the walker starts at ``--camera``, ``start`` by default.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from openglcontext_towns.bin.town import sample_plan, thieves_quarter
from openglcontext_towns.components import component_directory
from openglcontext_towns.kit import kit_library
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.textures import texture_directory
from openglcontext_towns.tiles import TownGeometry
from openglcontext_towns.town import Town
from openglcontext_towns.tradestreet import build_trade_street


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--style', default='fantasy', choices=('english', 'fantasy', 'german', 'breton', 'italian'))
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--radius', type=float, default=420.0)
    parser.add_argument('--density', type=float, default=2.0)
    parser.add_argument('--squalor', type=float, default=0.0, help='how run down the town is, 0 to 1')
    parser.add_argument('--darkness', type=float, default=0.0, help='how black with soot the town is, 0 to 1')
    parser.add_argument('--out', type=Path, default=None, help='where to write trade-street.glb (a temporary directory by default)')
    parser.add_argument('--camera', default='start', help='where to start: start, end, or a label of the row (bakery, smithy, civic ...)')
    parser.add_argument('--fly', action='store_true', help='fly instead of walking on the ground')
    parser.add_argument('--no-view', action='store_true', help='write the file and stop')
    args = parser.parse_args(argv)
    plan = sample_plan(args.seed, args.radius, 1300, args.style, 4, args.density)
    plan = plan.with_world(squalor=args.squalor, darkness=args.darkness)
    if args.radius >= 300.0:
        plan = plan.with_zone(thieves_quarter(args.radius))
    town = Town(plan, RollingTerrain(args.seed + 100, relief=3.0))
    library = kit_library(texture_directory())
    geometry = TownGeometry(town, library, component_directory=component_directory())
    directory = args.out or Path(tempfile.mkdtemp(prefix='trade-street-'))
    street = build_trade_street(geometry, library, directory)
    print('%s: %.0f m, %s' % (street.path, street.length, ', '.join(f['label'] for f in street.fronts)))
    if args.no_view:
        return 0
    return subprocess.call(['oglc-view', str(street.path), '--camera', args.camera, '--no-physics' if args.fly else '--physics'])


if __name__ == '__main__':
    sys.exit(main())
