"""The ground of the close: lawn, gravel and flagged paths, cobbles, kitchen garden soil, trodden earth in the poultry yard and the stone kerbs of the garth.

The ground is one flat model in the close's frame (the same as the church's), drawn as layers a centimetre or two apart, all at or below
``y = 0``: grass at the bottom, earth and cobbles over it, the paths over those, and the kerbs standing 0.1 m proud. Nothing is drawn
under the range, and the covered walks get a floor of flags under whatever the range's own builder lays. Patches have irregular edges so
that gravel runs out into grass without a straight line between them.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.site import Rect
from openglcontext_towns.heroes.cathedral.yard_plan import YardPlan
from openglcontext_towns.heroes.court_ground import wobbly_rect
from openglcontext_towns.heroes.furnishings_base import obox
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.rng import Stream

__all__ = ['build_ground', 'ground_model', 'GRASS_Y', 'EARTH_Y', 'PAVED_Y', 'LAYERS']

#: Heights of the layers, metres: grass lowest, then earth and cobbles, gravel, flags, and the wear on top.
GRASS_Y, LAWN_Y, EARTH_Y, COBBLE_Y, GRAVEL_Y, PAVED_Y, WEAR_Y, WALK_Y = -0.06, -0.055, -0.05, -0.04, -0.035, -0.025, -0.02, -0.045
LAYERS = (GRASS_Y, LAWN_Y, EARTH_Y, COBBLE_Y, GRAVEL_Y, PAVED_Y, WEAR_Y, WALK_Y)

Point = tuple[float, float]


def _fan(frame: Frame, material: str, outline: Sequence[Point], y: float) -> None:
    """A patch of ground: triangles from the middle of ``outline`` to each of its edges, facing up, the texture running along the world's x and z."""
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, [*outline[1:], outline[0]], strict=True))
    points = list(outline) if area < 0 else list(outline)[::-1]
    cx = sum(p[0] for p in points) / len(points)
    cz = sum(p[1] for p in points) / len(points)
    for a, b in zip(points, [*points[1:], points[0]], strict=True):
        frame.polygon(material, [(cx, y, cz), (a[0], y, a[1]), (b[0], y, b[1])], u_axis=np.array([1.0, 0.0, 0.0]), v_up=np.array([0.0, 0.0, -1.0]))


def _flat(frame: Frame, material: str, rect: Rect, y: float) -> None:
    """A level rectangle of ground, one quad, with the texture running along the world's axes."""
    frame.quad(material, (rect.x0, y, rect.z0), (rect.x1, y, rect.z0), (rect.x1, y, rect.z1), (rect.x0, y, rect.z1), cell=60.0, u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 0.0, -1.0))


def _patch(frame: Frame, material: str, rect: Rect, y: float, stream: Stream, *, jitter: float = 0.3, step: float = 1.0, corner: float = 0.0) -> None:
    """An irregular patch inside ``rect``, its edge wandering ``jitter`` metres."""
    _fan(frame, material, wobbly_rect(rect.x0, rect.z0, rect.x1, rect.z1, stream, jitter=jitter, step=step, round_corners=corner), y)


def _disc(frame: Frame, material: str, centre: Point, radius: float, y: float, count: int = 32, *, wobble: float = 0.0, stream: Stream | None = None) -> None:
    """A disc of ground of ``radius`` about ``centre``; with ``wobble`` the radius of each of the ``count`` points varies by that share of itself."""
    ring = []
    for k in range(count):
        r = radius * (1.0 + (wobble * stream.child('r', k).uniform(-1.0, 1.0) if stream is not None else 0.0))
        ring.append((centre[0] + r * math.cos(math.tau * k / count), centre[1] + r * math.sin(math.tau * k / count)))
    _fan(frame, material, ring, y)


def ground_pieces(plan: YardPlan) -> dict[str, list[Rect]]:
    """The rectangles of lawn and trodden ground by kind: the close less the range and its covered walks, in four blocks."""
    site = plan.site
    close, rng, walk = site.close, site.range, site.walk
    return {
        'forecourt': [Rect(close.x0, close.x1, close.z0, rng.z0)],
        'west': [Rect(close.x0, walk.x0, rng.z0, close.z1)],
        'east': [Rect(rng.x1, close.x1, rng.z0, close.z1)],
        'south': [Rect(walk.x0, rng.x1, rng.z1, close.z1)],
    }


def build_ground(frame: Frame, plan: YardPlan) -> None:
    """Every layer of the ground: see the module's description."""
    site = plan.site
    stream = Stream(plan.seed, 'ground')
    pieces = ground_pieces(plan)
    for block in ('west', 'east', 'south'):
        for rect in pieces[block]:
            _flat(frame, 'grass', rect, GRASS_Y)
    for rect in pieces['forecourt']:
        _flat(frame, 'cobble_warm', rect, COBBLE_Y)
    garth = site.garth
    _flat(frame, 'lawn', Rect(garth.x0, garth.x1, garth.z0, garth.z1), LAWN_Y)
    garden = site.kitchen_garden
    _patch(frame, 'dirt_dark', Rect(garden.x0 - 0.1, garden.x1 + 0.0, garden.z0 + 0.0, garden.z1), EARTH_Y, stream.child('garden'), jitter=0.12, step=1.0)
    # the poultry yard: grass worn to earth round the run, the washing line, the well and the woodyard
    poultry = site.poultry_yard
    run = plan.run_rect
    _patch(frame, 'yard_mud', Rect(run.x0 - 2.0, run.x1 + 1.5, run.z0 + 1.6, run.z1 - 1.6), EARTH_Y, stream.child('run'), jitter=0.5, step=1.2, corner=1.4)
    _patch(frame, 'dirt_dark', Rect(run.x0 + 0.1, run.x1 - 0.1, run.z0 - 0.1, run.z1 + 0.1), WEAR_Y, stream.child('floor'), jitter=0.25, step=0.8, corner=0.8)
    _patch(frame, 'grass_dry', Rect(poultry.x0 + 1.0, poultry.x1 - 0.3, -10.0, -17.0), EARTH_Y, stream.child('line'), jitter=0.5, step=1.2, corner=1.2)
    _patch(frame, 'yard_mud', Rect(poultry.x1 - 5.5, poultry.x1 - 0.2, -17.0, -22.5), EARTH_Y, stream.child('woodyard'), jitter=0.4, step=1.0, corner=1.0)
    _patch(frame, 'yard_mud', Rect(poultry.x1 - 4.2, poultry.x1 - 0.5, -43.0, -48.0), EARTH_Y, stream.child('compost'), jitter=0.4, step=1.0, corner=1.0)
    well = next(s for s in plan.spots if s.name == 'yard_well')
    _disc(frame, 'yard_mud', (well.x, well.z), 2.2, EARTH_Y, 24, wobble=0.18, stream=stream.child('well'))
    # the dust bath the hens have scratched, and the feathers about it
    bath = (run.centre[0] + 1.6, run.centre[1] + 1.4)
    _disc(frame, 'dirt_dark', bath, 0.7, WEAR_Y + 0.003, 14, wobble=0.15, stream=stream.child('bath'))
    for k in range(9):
        s = stream.child('feather', k)
        a, r = s.uniform(0.0, math.tau), s.uniform(0.2, 1.2)
        c = (bath[0] + math.cos(a) * r, bath[1] + math.sin(a) * r)
        _fan(frame, 'feather_loose', [(c[0] - 0.05, c[1] - 0.012), (c[0] + 0.05, c[1] - 0.008), (c[0] + 0.05, c[1] + 0.012), (c[0] - 0.05, c[1] + 0.01)], WEAR_Y + 0.006)
    # the covered walks: a floor of flags below whatever the range lays
    for rect in (site.walk, site.cross_walk):
        _flat(frame, 'path_flags', rect, WALK_Y)
    # the paths
    for path in plan.paths:
        if path.name == 'fountain_court':
            continue
        material, level = ('path_flags', PAVED_Y) if path.surface == 'flags' else ('path_gravel', GRAVEL_Y)
        for k, rect in enumerate(path.rects()):
            outline = wobbly_rect(rect.x0, rect.z0, rect.x1, rect.z1, stream.child('path', path.name, k), jitter=0.04 if path.surface == 'flags' else 0.09, step=0.8)
            _fan(frame, material, outline, level)
    # the fountain's court: flags with a ring of cobbles, and a kerb of stones round it
    fx, fz = plan.fountain
    r = plan.fountain_court
    _disc(frame, 'cobble_grey', (fx, fz), r + 0.12, PAVED_Y - 0.004)
    _disc(frame, 'path_flags', (fx, fz), r - 0.28, PAVED_Y)
    for kerb in plan.edging:
        obox(frame, 'coping_stone', np.array([(kerb.x0 + kerb.x1) / 2.0, 0.0, (kerb.z0 + kerb.z1) / 2.0]), np.eye(3), (kerb.width / 2.0, 0.055, kerb.depth / 2.0), bevel=0.012, grain=0 if kerb.width > kerb.depth else 2)
    count = 30
    for k in range(count):
        a = math.tau * (k + 0.5) / count
        axes = np.array([[-math.sin(a), 0.0, math.cos(a)], [0.0, 1.0, 0.0], [math.cos(a), 0.0, math.sin(a)]])
        obox(frame, 'coping_stone', np.array([fx + math.cos(a) * (r + 0.06), 0.0, fz + math.sin(a) * (r + 0.06)]), axes, (math.pi * (r + 0.06) / count * 0.97, 0.055, 0.06), bevel=0.01, grain=0)


def ground_model(library: MaterialLibrary, plan: YardPlan | None = None) -> Model:
    """The close's ground as one model at one level."""
    plan = plan or YardPlan()
    return build_model(library, 'yard_ground', lambda f: build_ground(f, plan), levels=(0,), cell=60.0)
