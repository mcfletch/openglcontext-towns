"""Walk among a town's buildings, each shown as its full, medium and far build side by side.

    python demos/walk_gallery.py                      # build the gallery if it is missing, stand in front of the first building
    python demos/walk_gallery.py --kind inn           # in front of the first inn
    python demos/walk_gallery.py --building 405       # in front of building 405
    python demos/walk_gallery.py --fly                # fly instead of walking on the ground

The gallery (``oglc-town gallery``) is a 3D Tiles dataset of blocks of fifty buildings, streamed as the camera moves, so walking along a
row loads the next block. ``--list`` prints the buildings with their numbers and kinds. Each building stands three times in a row:
the full build, the medium build of the walking tiles and the far build of the distant ones, which is where a pop between levels of
detail shows.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def pick(entries: list[dict], kind: str | None, number: int | None) -> dict:
    """The entry the user asked for: building ``number``, else the first of ``kind`` (a kind, a trade or a camera name part), else the first."""
    if number is not None:
        for entry in entries:
            if entry['camera'].startswith('%03d_' % number):
                return entry
        raise SystemExit('no building %d; the gallery has %d' % (number, len(entries)))
    if kind:
        for entry in entries:
            if kind in (entry['kind'], entry['trade']) or kind in entry['camera']:
                return entry
        raise SystemExit('no %r in this gallery; try --list' % kind)
    return entries[0]


def command(directory: Path, entry: dict, *, fly: bool) -> list[str]:
    """The ``oglc-view`` command that stands in front of ``entry``, walking with gravity unless ``fly``."""
    eye = ','.join('%g' % v for v in entry['eye'])
    target = ','.join('%g' % v for v in entry['target'])
    return ['oglc-view', str(directory / 'tileset.json'), '--eye', eye, '--look-at', target, '--no-physics' if fly else '--physics']


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', type=Path, default=Path('samples/gallery'), help='the gallery directory; built here if it has no tileset.json')
    parser.add_argument('--building', type=int, default=None, help='the number of the building to stand in front of')
    parser.add_argument('--kind', default=None, help='a kind (civic, inn, merchant, shop, house, tenement, hovel) or a trade (smithy, bakery, tavern ...)')
    parser.add_argument('--count', type=int, default=500, help='how many buildings, when the gallery has to be built')
    parser.add_argument('--style', default='fantasy', choices=('english', 'fantasy', 'german', 'breton', 'italian'))
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--radius', type=float, default=420.0)
    parser.add_argument('--density', type=float, default=2.0)
    parser.add_argument('--fly', action='store_true', help='fly instead of walking on the ground')
    parser.add_argument('--list', action='store_true', help='print the buildings and stop')
    args = parser.parse_args(argv)
    if not (args.dir / 'tileset.json').exists():
        from openglcontext_towns.bin.town import main as town
        town(['gallery', str(args.dir), '--style', args.style, '--seed', str(args.seed), '--radius', str(args.radius), '--density', str(args.density),
              '--thieves', '--count', str(args.count)])
    entries = json.loads((args.dir / 'gallery.json').read_text())
    if args.list:
        for entry in entries:
            print('%-24s %s' % (entry['camera'], entry['id']))
        return 0
    chosen = pick(entries, args.kind, args.building)
    print('standing in front of %s' % chosen['camera'])
    return subprocess.call(command(args.dir, chosen, fly=args.fly))


if __name__ == '__main__':
    sys.exit(main())
