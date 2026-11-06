"""oglc-town: generate a town and write it as a glTF file the engine's viewer opens.

    oglc-town export town.glb --seed 4 --radius 230 --region 110
    oglc-view town.glb --camera market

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

import numpy as np

from opengl_towns.church import church_origin
from opengl_towns.files import write_text
from opengl_towns.plan import Feature, TownPlan, World
from opengl_towns.terrain import RollingTerrain
from opengl_towns.textures import texture_directory
from opengl_towns.town import Town
from opengl_towns.views import View

__all__ = ['main', 'sample_plan', 'views_for']


def sample_plan(seed: int = 4, radius: float = 230.0, year: int = 1300, style: str = 'english') -> TownPlan:
    """A market town: a square at the middle and a parish church off to one side."""
    church_at = (radius * 0.30, -radius * 0.24)
    return (TownPlan(world=World(seed=seed, radius=radius, year=year, style=style))
            .with_feature(Feature('market', 'market', (0.0, 0.0), size=(40.0, 30.0), name='Market'))
            .with_feature(Feature('church', 'church', church_at, size=(14.0, 34.0), angle=1.57, name='St Mary')))


def views_for(town: Town, region: float) -> tuple[View, ...]:
    """Cameras placed from the plan: over the town, in the market, along a main street, before the church."""
    h = lambda x, z: float(town.terrain.height(np.array(x), np.array(z)))  # noqa: E731
    views = [View('aerial', (-region * 1.25, region * 0.95, region * 1.25), (0.0, 0.0, 0.0))]
    market = town.plan.of_kind('market')
    if market:
        m = market[0]
        mx, mz = m.position
        hx, hz = m.size[0] / 2, m.size[1] / 2
        views.append(View('market', (mx - hx * 0.4, h(mx - hx * 0.4, mz + hz - 2) + 1.75, mz + hz - 2),
                          (mx + 4.0, h(mx, mz) + 3.5, mz - hz)))
        views.append(View('stalls', (mx + hx * 0.7, h(mx + hx * 0.7, mz) + 1.7, mz + 1.0),
                          (mx - hx, h(mx, mz) + 2.2, mz - 3.0)))
    # a main street: stand on its centreline about 70 m from the market and look along it toward the square
    best = None
    for _i, kind, pts in town.streets.lines:
        if kind != 'main' or len(pts) < 6:
            continue
        for i in range(2, len(pts) - 2):
            d = float(np.linalg.norm(pts[i]))
            clear = all(town.building_at(pts[i][0] + 5.0 * math.cos(a), pts[i][1] + 5.0 * math.sin(a)) is None
                        for a in np.linspace(0.0, 2 * math.pi, 8, endpoint=False))
            if clear and 50.0 < d < region * 0.8 and (best is None or abs(d - 72.0) < best[0]):
                step = -1 if np.linalg.norm(pts[0]) < np.linalg.norm(pts[-1]) else 1
                best = (abs(d - 72.0), pts, i, step)
    if best is not None:
        _, pts, i, step = best
        eye = pts[i]
        target = pts[max(0, min(len(pts) - 1, i + step * 5))]
        eye_y = h(eye[0], eye[1]) + 1.75
        views.append(View('street', (eye[0], eye_y, eye[1]), (target[0], eye_y + 0.8, target[1])))
    for g in [g for g in town.streets.gates if float(np.linalg.norm(g)) < region * 0.95][:1]:
        inward = -g / max(float(np.linalg.norm(g)), 1e-9)
        e = g + inward * 38.0
        views.append(View('gate', (e[0], h(e[0], e[1]) + 1.8, e[1]), (g[0], h(g[0], g[1]) + 5.0, g[1])))
    for f in town.plan.of_kind('church', 'cathedral'):
        fx, fz = church_origin(f.position, f.angle)
        front = np.array([math.sin(f.angle), math.cos(f.angle)])
        e = np.array([fx, fz]) + front * 32.0 + np.array([-front[1], front[0]]) * 6.0
        views.append(View('church', (e[0], h(e[0], e[1]) + 1.8, e[1]), (fx, h(fx, fz) + 11.0, fz)))
    return tuple(views)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='oglc-town', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('export', 'plan', 'save'):
        p = sub.add_parser(name)
        p.add_argument('out', type=Path)
        p.add_argument('--seed', type=int, default=4)
        p.add_argument('--radius', type=float, default=230.0, help='the town wall radius in metres')
        p.add_argument('--year', type=int, default=1300)
        p.add_argument('--style', choices=('english', 'fantasy', 'german', 'breton', 'italian'), default='english',
                       help='the local architecture: timber and thatch, white plaster with red-brown timbers, plaster and tile, granite and slate, or rubble and terracotta')
        p.add_argument('--relief', type=float, default=8.0, help='how hilly the ground is, metres')
        p.add_argument('--thieves', action='store_true', help='add a thieves\' quarter of narrow, partly covered lanes')
        p.add_argument('--river', action='store_true', help='run a river past the town, with bridges and wharves')
        p.add_argument('--plan-file', type=Path, default=None, help='read the plan from this JSON instead of making one')
    export = sub.choices['export']
    export.add_argument('--region', type=float, default=110.0, help='half the side of the square built, metres')
    export.add_argument('--near', type=float, default=40.0, help='buildings nearer the market than this are built in full')
    export.add_argument('--mid', type=float, default=95.0, help='and nearer than this at reduced detail; the rest as massing')
    export.add_argument('--overlay', action='store_true', help='draw the plan over the ground: wealth, streets, plots and zones')
    export.add_argument('--textures', type=Path, default=None)
    args = parser.parse_args(argv)
    plan = TownPlan.from_json(args.plan_file.read_text()) if args.plan_file else sample_plan(args.seed, args.radius, args.year, args.style)
    river = np.array([[-420.0, 150.0], [-200.0, 105.0], [-40.0, 120.0], [120.0, 80.0], [300.0, 110.0], [450.0, 60.0]]) if args.river else None
    if args.thieves:
        from opengl_towns.plan import Zone
        ring = tuple((-args.radius * 0.38 + 55 * math.cos(a), args.radius * 0.3 + 55 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False))
        plan = plan.with_zone(Zone('thieves-quarter', 'thieves', ring))
    town = Town(plan, RollingTerrain(args.seed + 100, relief=args.relief if not args.river else min(args.relief, 3.0), river=river, river_width=20.0))
    started = time.time()
    if args.command == 'save':
        write_text(args.out, plan.to_json())
        return 0
    if args.command == 'plan':
        from opengl_towns.planmap import draw_plan
        draw_plan(town, args.out)
        print('%d buildings on %d plots, %.1f s' % (len(town.buildings), len(town.plots), time.time() - started))
        return 0
    from opengl_towns.engine import write_scene
    from opengl_towns.kit import kit_library
    from opengl_towns.tiles import Levels, TownGeometry
    library = kit_library(args.textures or texture_directory())
    geometry = TownGeometry(town, library)
    r = args.region
    # the market and every camera stand where buildings are built in full
    views = views_for(town, r)
    focus = [(0.0, 0.0), *[(v.eye[0], v.eye[2]) for v in views if v.name != 'aerial']]
    mesh = geometry.region((-r, -r, r, r), focus, Levels(args.near, args.mid))
    if args.overlay:
        from opengl_towns.overlay import plan_overlay
        from opengl_towns.tiles import _join
        mesh = _join(mesh, plan_overlay(town, library, (-r, -r, r, r), lambda x, z: float(geometry.height(x, z)) + 0.15))
    write_scene(mesh, library, args.out, views=views)
    print('%s: %d triangles, %.0f MB, %.0f s; cameras: %s' % (
        args.out, sum(len(p.indices) // 3 for p in mesh.primitives), Path(args.out).stat().st_size / 1e6,
        time.time() - started, ', '.join(v.name for v in views)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
