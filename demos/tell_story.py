"""Tell a story to a town: apply a log of edits to its plan and see what each one rebuilds.

    python demos/tell_story.py                          # the built-in story: dusk falls, a gibbet in the market, the church is named, a house burns and another falls
    python demos/tell_story.py --log story.json         # your own log: [{"kind": "rename", "target": "church", "params": {"name": "St Aldric"}}, ...]
    python demos/tell_story.py --view                   # then open the town after the story at the market

Each edit prints the area it changes and the 48 m tiles a viewer builds again for it; an edit to the whole world (the hour, a setting)
rebuilds every tile. The plan before and after are written as ``before.json`` and ``after.json`` with the log as ``story.json``, and
``oglc-town export`` writes ``before.glb`` and ``after.glb`` of the market region, so the change can be looked at (``oglc-view after.glb
--camera market``). See ``openglcontext_towns.story`` for the edits and the questions a story can ask (``find_buildings``, ``describe_building``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from OpenGLContext import atomicfiles

from openglcontext_towns.bin.town import main as town_main
from openglcontext_towns.bin.town import sample_plan
from openglcontext_towns.story import Edit, TownState, building_locator
from openglcontext_towns.terrain import RollingTerrain
from openglcontext_towns.town import Town

CELL = 48.0
BUILDING_EDITS = ('repaint', 'burn', 'collapse', 'restore')
STORY = [
    {'kind': 'set_world', 'target': 'world', 'params': {'mood': 'dusk', 'darkness': 0.3}},
    {'kind': 'place', 'target': 'gibbet', 'params': {'kind': 'gibbet', 'position': [10.0, 18.0], 'size': [3.0, 3.0], 'angle': 0.4, 'name': 'the gibbet'}},
    {'kind': 'rename', 'target': 'church', 'params': {'name': 'St Aldric'}},
    {'kind': 'add_zone', 'target': 'plague', 'params': {'kind': 'slum', 'polygon': [[-90, -60], [-30, -60], [-30, 0], [-90, 0]], 'strength': 0.9}},
    {'kind': 'burn', 'target': 'p1a907825abe7', 'params': {}},
    {'kind': 'collapse', 'target': 'pc37bcc700686', 'params': {}},
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--log', type=Path, default=None, help='a JSON list of edits (the built-in story by default)')
    parser.add_argument('--style', default='fantasy', choices=('english', 'fantasy', 'german', 'breton', 'italian'))
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--radius', type=float, default=230.0)
    parser.add_argument('--out', type=Path, default=None, help='where to write the files (a temporary directory by default)')
    parser.add_argument('--no-export', action='store_true', help='print the edits and stop')
    parser.add_argument('--view', action='store_true', help='open the town after the story')
    args = parser.parse_args(argv)
    edits = [Edit(e['kind'], e['target'], e['params']) for e in (json.loads(args.log.read_text()) if args.log else STORY)]
    before = sample_plan(args.seed, args.radius, 1300, args.style, 0, 1.0)
    state = TownState(before)
    for edit in edits:
        if edit.kind in BUILDING_EDITS:
            # building ids come from the plots, which the earlier edits to the world and its zones can change
            state = replace(state, locate=building_locator(Town(state.plan, RollingTerrain(args.seed + 100, relief=8.0))))
        cells = state.cells(edit, CELL)
        bounds = state.touched(edit)
        state = state.apply(edit)
        where = 'the whole world' if cells is None else '%d tiles %s' % (len(cells), sorted(cells)[:4])
        print('%-9s %-8s %s; %s' % (edit.kind, edit.target, ('x %.0f to %.0f, z %.0f to %.0f' % (bounds[0], bounds[2], bounds[1], bounds[3])) if bounds else 'everywhere', where))
    if args.no_export:
        return 0
    out = args.out or Path(tempfile.mkdtemp(prefix='story-'))
    out.mkdir(parents=True, exist_ok=True)
    atomicfiles.write_text(str(out / 'before.json'), before.to_json())
    atomicfiles.write_text(str(out / 'after.json'), state.plan.to_json())
    atomicfiles.write_text(str(out / 'story.json'), json.dumps(state.log_json(), indent=1))
    for name in ('before', 'after'):
        town_main(['export', str(out / (name + '.glb')), '--plan-file', str(out / (name + '.json')), '--seed', str(args.seed), '--radius', str(args.radius),
                   '--style', args.style, '--region', '45'])
    print('wrote %s' % out)
    if args.view:
        return subprocess.call(['oglc-view', str(out / 'after.glb'), '--camera', 'market', '--physics'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
