"""What fills the ground around a building: yards behind it, a paved footpath before it, and small squares.

Nothing is left bare. The ground behind a house becomes a garden, a work yard, a paved court or a patch of
orchard, by the household's means and the draw of its id; the frontage on a street gets a raised footpath
with a kerb; a junction away from the market may open into a little square with seats and a tree.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.biography import BuildingSpec, footprints
from openglcontext_towns.frame import Frame, Weathering
from openglcontext_towns.geometry import distance_to_polyline, point_in_polygon
from openglcontext_towns.lived import TRADES, colonnade, kitchen, ladder, wall_gate, washing_line, workshop
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.outbuildings import ShedSpec, build_shed
from openglcontext_towns.parts import EYE, beam
from openglcontext_towns.plants import PlantCatalogue, place_plant
from openglcontext_towns.plots import Plot
from openglcontext_towns.props import barrel, blob, crate
from openglcontext_towns.rng import Stream
from openglcontext_towns.scenery import fountain
from openglcontext_towns.terrain import Ground
from openglcontext_towns.trees import TreeCatalogue, place_tree
from openglcontext_towns.vecmath import cross
from openglcontext_towns.yard import cart, fence, haystack, stone_wall, tree, trough, well, woodpile

__all__ = ['footpath', 'dress_yard', 'yard_kind', 'pocket_square', 'plant_tree', 'FOOTPATH_RISE', 'HEDGES', 'boundary_style']

UP = np.array([0.0, 1.0, 0.0])
#: How far a street footpath stands above the street, metres.
FOOTPATH_RISE = 0.16


def _lifted(mesh: MeshBuilder, height: Ground, x: float, z: float, detail: int) -> Frame:
    """A frame at the ground's height under (x, z), for a prop built from world x and z."""
    return Frame(mesh, (0.0, float(height(x, z)), 0.0), 0.0, None, detail=detail)


def plant_tree(mesh: MeshBuilder, trees: TreeCatalogue | None, height: Ground, detail: int,
          at: np.ndarray, size: float, stream: Stream) -> None:
    """A tree at ``at``: a maple from the catalogue within walking distance, a lump of foliage otherwise."""
    x, z = float(at[0]), float(at[1])
    if trees and detail <= 1:
        place_tree(mesh, trees, stream.integer(0, len(trees)), x, float(height(x, z)), z, stream.uniform(0, math.tau), size * 1.15)
    else:
        tree(_lifted(mesh, height, x, z, detail), x, z, size, stream)


MAX_RAISE = 1.0
#: The yards that are planted, which crowded ground has none of.
GREEN_YARDS = ('garden', 'kitchen', 'orchard')
#: A yard less deep than this, metres, is a paved or beaten strip with a boundary and no garden.
SMALL_YARD = 3.2


def _flat(level: float) -> Ground:
    def height(x: float | np.ndarray, z: float | np.ndarray) -> float:
        return level
    return height


def _box(frame: Frame, material: str, a: np.ndarray, b: np.ndarray, y0: float, y1: float, thickness: float) -> None:
    """A box from the ground-plan line a-b, centred on it, from ``y0`` to ``y1``."""
    length = float(np.linalg.norm(b - a))
    if length < 0.05 or y1 - y0 < 0.01:
        return
    u = np.array([b[0] - a[0], 0.0, b[1] - a[1]]) / length
    axes = np.stack([u, UP, cross(u, UP)])
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    frame.box(material, np.array([a[0], y0, a[1]]) - axes[2] * thickness / 2, axes, (length, y1 - y0, thickness), cell=40.0)


def retaining_wall(frame: Frame, a: np.ndarray, b: np.ndarray, ground: float, terrace: float, thickness: float = 0.5) -> None:
    """A rubble wall from the ground at ``ground`` up to a granite coping a little above ``terrace`` or ``ground``, the higher of them."""
    top = max(ground, terrace) + 0.18
    _box(frame, 'stone_rubble', a, b, min(ground, terrace) - 0.2, top, thickness)
    _box(frame, 'stone_granite', a, b, top, top + 0.1, thickness + 0.1)


def steps(frame: Frame, at: np.ndarray, along: np.ndarray, outward: np.ndarray, terrace: float, ground: float, stream: Stream,
          width: float = 1.2, tread: float = 0.34) -> None:
    """A flight of stone steps through a retaining wall at ``at``, joining ``terrace`` to ``ground``, going out toward ``outward``.

    Steps up from a terrace to higher ground stand inside the wall; steps down to lower ground
    stand outside it.
    """
    rise = ground - terrace
    n = max(2, int(math.ceil(abs(rise) / 0.19)))
    half = along * width / 2
    for k in range(n):
        if rise > 0:
            top = terrace + (k + 1) * rise / n
            t0, base = -(n - k) * tread, terrace
        else:
            top = terrace + k * rise / n
            t0, base = k * tread, ground
        centre = at + outward * (t0 + tread / 2)
        _box(frame, 'stone_step', centre - half, centre + half, min(base, top) - 0.1, top, tread)


def _pieces(p: np.ndarray, q: np.ndarray, step: float = 3.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """``p`` to ``q`` cut into runs no longer than ``step``, so each can stand at the ground under it."""
    n = max(1, int(math.ceil(float(np.linalg.norm(q - p)) / step)))
    return [(p + (q - p) * (k / n), p + (q - p) * ((k + 1) / n)) for k in range(n)]


def _span_frame(mesh: MeshBuilder, height: Ground, start: np.ndarray, along: np.ndarray, inward: np.ndarray, length: float,
                detail: int) -> Frame:
    """A frame whose local x runs along ``along`` for ``length`` metres from ``start`` (x, z) and whose +z looks toward the house."""
    yaw = math.atan2(-inward[0], -inward[1])
    x_axis = np.array([math.cos(yaw), -math.sin(yaw)])
    origin = start if float(np.dot(x_axis, along)) >= 0 else start + along * length
    return Frame(mesh, (float(origin[0]), float(height(origin[0], origin[1])), float(origin[1])), yaw, None, detail=detail)


def _built_yard(mesh: MeshBuilder, height: Ground, detail: int, s: Stream, choice: str, spec: BuildingSpec, at: Callable[[float, float], np.ndarray],
                ground: Callable[..., None], along: np.ndarray, inward: np.ndarray, width: float, depth: float, wealth: float) -> None:
    """A court with a colonnade, a kitchen yard or a trade workshop yard."""
    if choice == 'colonnade':
        ground('flagstone', 0.0, width, 0.0, depth, 0.02)
        length = max(3.0, width * 0.9)
        reach = min(2.5, depth * 0.45)
        base = _span_frame(mesh, height, at(width * 0.05, depth - reach), along, inward, length, detail)
        colonnade(base, length, reach, s.child('col'), stone=wealth > 0.55)
        p = at(width * 0.5, depth * 0.4)
        if width > 4.0:
            well(_lifted(mesh, height, p[0], p[1], detail), p[0], p[1], s.child('wl'))
    elif choice == 'kitchen':
        ground('yard_mud', 0.0, width, 0.0, depth)
        w = min(3.4, width * 0.6)
        kitchen(_span_frame(mesh, height, at(width * 0.08, depth - 2.7), along, inward, w, detail), s.child('kit'), width=w)
        ground('flagstone', 0.05 * width, 0.05 * width + w, depth - 2.7, depth, 0.02)
    else:
        ground('yard_mud', 0.0, width, 0.0, depth)
        w = min(4.2, width * 0.8)
        trade = s.child('trade').choice(TRADES)
        workshop(_span_frame(mesh, height, at(width * 0.1, depth - 3.0), along, inward, w, detail), trade, s.child('shop'), width=w)
        ground('flagstone', 0.1 * width, 0.1 * width + w, depth - 3.0, depth, 0.02)
        for k in range(2):
            q = at(width * s.child('c', k).uniform(0.2, 0.8), depth * 0.3)
            crate(Frame(mesh, (float(q[0]), float(height(q[0], q[1])), float(q[1])), 0.0, None, detail=detail), (0.0, 0.0, 0.0))


def _lived_in(mesh: MeshBuilder, height: Ground, spec: BuildingSpec, s: Stream, at: Callable[[float, float], np.ndarray], along: np.ndarray, inward: np.ndarray,
              width: float, depth: float, choice: str) -> None:
    """A washing line, a ladder against the back wall: the small signs of people living there."""
    if choice in ('garden', 'kitchen', 'workyard') and width > 4.0 and s.child('wash').chance(0.5):
        length = min(width - 1.5, 5.0)
        base = _span_frame(mesh, height, at(0.75, depth * 0.45), along, inward, length, 0)
        washing_line(base, length, s.child('line'))
    if s.child('ladder').chance(0.3):
        a = width * s.child('ladder').uniform(0.15, 0.85)
        p = at(a, -0.62)
        yaw = math.atan2(inward[0], inward[1])
        # a ladder leans on a wall the building has; a rear wing or a plot deeper than the house leaves the assumed wall bare
        if not any(float(distance_to_polyline(p[None, :], np.vstack([shape, shape[:1]]))[0]) <= 0.4 for shape in footprints(spec)):
            return
        ladder(Frame(mesh, (float(p[0]), float(height(p[0], p[1])), float(p[1])), yaw, None, detail=0), height=spec.house.storeys[0] + 1.0)


#: Whether a plot boundary or a verge may be a hedge. Off, :func:`boundary_style` gives a fence where the draw chose a hedge.
HEDGES = False


def boundary_style(style: str) -> str:
    """``style`` as built: a ``'hedge'`` is a ``'fence'`` while :data:`HEDGES` is off; any other style is unchanged."""
    return 'fence' if style == 'hedge' and not HEDGES else style


def hedge(frame: Frame, p: np.ndarray, q: np.ndarray, height: Ground, stream: Stream) -> None:
    """A clipped hedge from ``p`` to ``q``: a row of overlapping lumps of three leaf shades over a dark core that fills the gaps."""
    length = float(np.linalg.norm(q - p))
    if length < 0.5:
        return
    u = (q - p) / length
    # the core follows the ground in short lengths, each as high as the ground is at its higher end
    cuts = max(1, math.ceil(length / 0.6))
    for k in range(cuts):
        a, b = p + u * length * k / cuts, p + u * length * (k + 1) / cuts
        low, high = sorted((float(height(a[0], a[1])), float(height(b[0], b[1]))))
        _box(frame, 'hedge_core', a, b, low - 0.1, high + 0.9, 0.4)
    n = max(2, int(length / 0.45))
    for k in range(n + 1):
        c = p + u * (length * k / n)
        off = stream.child('o', k).uniform(-0.08, 0.08)
        base = float(height(c[0], c[1]))
        blob(frame, stream.child('s', k).choice(('leaf_dark', 'leaf', 'leaf_light')),
             (c[0] - u[1] * off, base + 0.6 + stream.child('y', k).uniform(0.0, 0.18), c[1] + u[0] * off),
             stream.child('r', k).uniform(0.42, 0.58), squash=1.25)


def _quad_up(mesh: MeshBuilder, material: str, pts: list[tuple[float, float, float]], **kw: object) -> None:
    """A quad over the ground, wound so that it faces up whichever way the corners run."""
    a, b, c, d = (np.array(p, dtype='f8') for p in pts)
    if float(cross(b - a, d - a)[1]) < 0:
        a, b, c, d = b, a, d, c
    mesh.quad(material, a, b, c, d, **kw)  # type: ignore[arg-type]


def footpath(mesh: MeshBuilder, spec: BuildingSpec, height: Ground, width: float = 1.15) -> None:
    """A raised paved strip along the building's frontage with a kerb on its outer edge."""
    plot = spec.plot
    if plot is None or plot.kind not in ('main', 'street'):
        return
    p0, p1 = plot.front
    out = -plot.inward
    y = float(height((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)) + FOOTPATH_RISE
    q0, q1 = p0 + out * width, p1 + out * width
    saved = mesh.warp
    mesh.warp = None
    try:
        _quad_up(mesh, 'flagstone', [(p0[0], y - 0.02, p0[1]), (p1[0], y - 0.02, p1[1]), (q1[0], y - 0.02, q1[1]), (q0[0], y - 0.02, q0[1])], cell=40.0)
        along = q1 - q0
        length = float(np.linalg.norm(along))
        if length > 0.1:
            u = np.array([along[0], 0.0, along[1]]) / length
            n = cross(u, UP)
            if float(np.dot(n, np.array([out[0], 0.0, out[1]]))) < 0:
                n = -n
            axes = np.stack([u, UP, cross(u, UP)])
            # a kerb stone along the outer edge, standing out toward the street
            edge = np.array([q0[0], y - FOOTPATH_RISE - 0.04, q0[1]])
            side = cross(u, UP)
            if float(np.dot(side, np.array([out[0], 0.0, out[1]]))) < 0:
                edge = edge + side * 0.18 * 0.0
            mesh.box('stone_dark', edge - (cross(u, UP) * (0.0 if float(np.dot(cross(u, UP), np.array([out[0], 0, out[1]]))) > 0 else 0.18)),
                     axes, (length, FOOTPATH_RISE + 0.06, 0.18), cell=40.0)
    finally:
        mesh.warp = saved


def _rect(spec: BuildingSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """The yard behind a building: its origin (x, z), the unit directions along the frontage and inward, and size."""
    plot = spec.plot
    if plot is None:
        return None
    h = spec.house
    p0, p1 = plot.front
    along = (p1 - p0) / max(plot.width, 1e-6)
    inward = plot.inward
    start = h.depth + (h.wing_depth if h.wing > 0.0 else 0.0) + 0.6
    depth = plot.depth - start - 0.2
    width = plot.width - 0.6
    if depth < 1.4 or width < 2.2:
        return None
    origin = p0 + along * 0.3 + inward * start
    for _ in range(6):
        corners = [origin, origin + along * width, origin + inward * depth, origin + along * width + inward * depth]
        if all(point_in_polygon(c, plot.polygon) for c in corners):
            return origin, along, inward, width, depth
        depth *= 0.88
        width *= 0.96
        if depth < 1.3:
            return None
    return None


def yard_kind(spec: BuildingSpec, seed: int) -> str:
    """What the yard behind ``spec``'s building is: ``garden``, ``kitchen``, ``workyard``, ``orchard``, ``court``, ``colonnade`` or ``works``.

    On crowded ground the green kinds (garden, kitchen, orchard) fall away to nothing and the paved kinds take their place.
    """
    s = Stream(seed, 'yard', spec.id)
    kind = spec.kind
    table: tuple[tuple[str, float], ...]
    if kind in ('merchant', 'inn', 'civic'):
        table = (('colonnade', 3.0), ('court', 2.0), ('garden', 1.5), ('kitchen', 1.2))
    elif kind == 'shop' or spec.house.shop:
        table = (('works', 4.0), ('workyard', 1.5), ('garden', 1.0), ('kitchen', 0.8))
    elif kind in ('hovel', 'tenement'):
        table = (('workyard', 2.5), ('kitchen', 1.5), ('garden', 2.0), ('orchard', 0.6))
    else:
        table = (('garden', 3.0), ('kitchen', 1.6), ('workyard', 1.2), ('orchard', 1.0), ('court', 0.8))
    crowd = spec.plot.crowding if spec.plot is not None else 0.0
    if crowd > 0.0:
        table = tuple((name, weight * (1.0 - crowd) ** 2 if name in GREEN_YARDS else weight * (1.0 + 2.0 * crowd)) for name, weight in table)
        table = tuple(entry for entry in table if entry[1] > 1e-9) or (('court', 1.0),)
    return s.choice(tuple(name for name, _weight in table), tuple(weight for _name, weight in table))


def dress_lot(mesh: MeshBuilder, plot: Plot, height: Ground, detail: int, seed: int,
              plants: PlantCatalogue | None = None, trees: TreeCatalogue | None = None) -> None:
    """Put a plot that has no building to use: a garden, an orchard or a work yard over all of it, fenced on its sides and back and
    along the street with a gap for a gate.
    """
    from openglcontext_towns.house import HouseSpec
    house = HouseSpec(width=plot.width, depth=0.0, wing=0.0)
    spec = BuildingSpec('lot-' + plot.id, 'hovel', house, (float(plot.front[1][0]), float(plot.front[1][1])), 0.0, 0.0, 0.5, plot)
    dress_yard(mesh, spec, height, detail, seed, plants, trees)
    s = Stream(seed, 'lot-front', plot.id)
    p0, p1 = plot.front
    out = -plot.inward
    along = (p1 - p0) / max(plot.width, 1e-6)
    gate = s.uniform(0.3, 0.7) * plot.width
    style = 'wall' if plot.wealth > 0.6 else 'fence'
    for k, (a, b) in enumerate(((0.0, gate - 0.6), (gate + 0.6, plot.width))):
        if b - a < 0.5:
            continue
        for pa, pb in _pieces(p0 + along * a + out * 0.15, p0 + along * b + out * 0.15):
            mid = (pa + pb) / 2
            base = _lifted(mesh, height, mid[0], mid[1], detail)
            if style == 'wall':
                stone_wall(base, (pa[0], pa[1]), (pb[0], pb[1]), height=1.2, thickness=0.4)
            else:
                fence(base, (pa[0], pa[1]), (pb[0], pb[1]), stream=s.child('f', k))


def dress_yard(mesh: MeshBuilder, spec: BuildingSpec, height: Ground, detail: int, seed: int,
               plants: PlantCatalogue | None = None, trees: TreeCatalogue | None = None, level: float | None = None) -> None:
    """Fill the ground behind ``spec``'s building with a garden, a work yard, a court or an orchard.

    With ``level``, the building's floor height, the yard is a flat terrace at that height (raised, up to a
    metre, to clear the rising ground); stone walls hold it where the terrain differs and a flight of steps
    joins it to ground that is more than 0.6 m above or below.
    """
    rect = _rect(spec)
    if rect is None:
        return
    origin, along, inward, width, depth = rect
    plot = spec.plot
    assert plot is not None
    s = Stream(seed, 'yard', spec.id)
    wealth = plot.wealth
    choice = yard_kind(spec, seed)
    if depth < SMALL_YARD:
        # a yard this shallow is a paved or beaten-earth strip behind the house, fenced
        choice = 'court' if wealth > 0.4 else 'workyard'

    def at(a: float, t: float) -> np.ndarray:
        return origin + along * a + inward * t

    def ground(material: str, a0: float, a1: float, t0: float, t1: float, lift: float = 0.015) -> None:
        pts = [at(a0, t0), at(a1, t0), at(a1, t1), at(a0, t1)]
        ys = [float(height(p[0], p[1])) + lift for p in pts]
        saved = mesh.warp, mesh.color
        mesh.warp = None
        mesh.color = None
        try:
            _quad_up(mesh, material, [(p[0], y, p[1]) for p, y in zip(pts, ys)], cell=40.0)
        finally:
            mesh.warp, mesh.color = saved

    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    yaw_along = math.atan2(along[0], along[1]) + math.pi / 2

    def y_at(a: float, t: float) -> float:
        p = at(a, t)
        return float(height(p[0], p[1]))

    terrain = height
    platform: float | None = None
    if level is not None:
        samples = [terrain(*at(a, t)) for a in (0.0, width / 2, width) for t in (0.0, depth / 2, depth)]
        platform = min(max(level, float(max(samples))), level + MAX_RAISE)
        height = _flat(platform)

    # the boundary: a hedge or a fence along the sides and the back, a stone wall for the well-off,
    # and a retaining wall wherever the terrace stands more than 0.3 m from the ground beside it
    for (a0, t0), (a1, t1) in (((0, 0), (0, depth)), ((width, 0), (width, depth)), ((0, depth), (width, depth))):
        p, q = at(a0, t0), at(a1, t1)
        style = boundary_style('wall' if wealth > 0.6 else ('fence' if s.child('b', a0, t0).chance(0.5) else 'hedge'))
        for k, (pa, pb) in enumerate(_pieces(p, q)):
            mid = (pa + pb) / 2
            ground_here = float(terrain(mid[0], mid[1]))
            if platform is not None and abs(platform - ground_here) > 0.3:
                retaining_wall(frame, pa, pb, ground_here, platform)
            elif style == 'wall':
                stone_wall(_lifted(mesh, height, mid[0], mid[1], detail), (pa[0], pa[1]), (pb[0], pb[1]), height=1.3, thickness=0.4)
            elif style == 'fence':
                fence(_lifted(mesh, height, mid[0], mid[1], detail), (pa[0], pa[1]), (pb[0], pb[1]), stream=s.child('f', a0, t0, k))
            else:
                hedge(frame, pa, pb, lambda x, z: float(terrain(x, z)), s.child('h', a0, t0, k))
        if style == 'wall' and t0 == depth and a0 == 0 and detail == 0 and wealth > 0.6:
            centre = (p + q) / 2 - inward * 0.22
            face = np.array([-inward[0], -inward[1]])
            gate_frame = Frame(mesh, (float(centre[0]), float(height(centre[0], centre[1])), float(centre[1])),
                               math.atan2(face[0], face[1]), None, detail=detail)
            x_axis = np.array([math.cos(math.atan2(face[0], face[1])), -math.sin(math.atan2(face[0], face[1]))])
            gate_frame.origin = gate_frame.origin + np.array([-x_axis[0], 0.0, -x_axis[1]]) * 0.65
            wall_gate(gate_frame)
        if platform is not None and t0 == depth and a0 == 0:
            mid = (p + q) / 2
            rise = float(terrain(mid[0], mid[1])) - platform
            if abs(rise) > 0.6:
                steps(frame, mid, -along, inward, platform, float(terrain(mid[0], mid[1])), s.child('steps'))
    flowers = plants.species('flower') if plants else []
    shrubs = plants.species('shrub') if plants else []
    if detail == 0:
        _lived_in(mesh, height, spec, s, at, along, inward, width, depth, choice)
    if choice == 'garden':
        ground('grass', 0.0, width, 0.0, depth)
        rows = max(2, int(width / 1.3))
        for r in range(rows):
            a = 0.5 + r * (width - 1.0) / max(rows - 1, 1)
            ground('soil', a - 0.35, a + 0.35, 0.5, depth * 0.7, 0.05)
            if detail == 0:
                for k in range(int(depth * 0.7 / 0.35)):
                    p = at(a, 0.6 + k * 0.35)
                    if flowers:
                        pick = s.child('crop', r, k)
                        place_plant(mesh, pick.choice(flowers), float(p[0]), y_at(a, 0.6 + k * 0.35), float(p[1]), pick, scale=pick.uniform(1.6, 2.6), cards=2)
                    else:
                        blob(frame, s.child('crop', r, k).choice(('leaf', 'leaf_light', 'ivy_light')), (p[0], y_at(a, 0.6 + k * 0.35) + 0.12, p[1]), 0.13, squash=0.8)
        if detail == 0:
            # stepping stones from the back door down the garden
            for k in range(int(depth * 0.7 / 0.7)):
                q = at(width * 0.5 + 0.25 * math.sin(k * 1.7), 0.5 + k * 0.7)
                from openglcontext_towns.parts import prism
                prism(frame, 'stone_step', (q[0], y_at(0, 0) + 0.01, q[1]), 0.34 + 0.06 * (k % 2), 0.06, sides=9)
        if depth > 4.0:
            p = at(width * s.uniform(0.3, 0.7), depth - 1.1)
            plant_tree(mesh, trees, height, detail, p, 4.5 + 2.0 * s.uniform(), s.child('fruit'))
    elif choice == 'workyard':
        ground('yard_mud', 0.0, width, 0.0, depth)
        p = at(width * 0.2, depth * 0.55)
        woodpile(_lifted(mesh, height, p[0], p[1], detail), p[0], p[1], min(2.4, width * 0.4), 1.1, yaw_along, s.child('wood'))
        for k in range(2 if detail == 0 else 0):
            q = at(width * s.child('bar', k).uniform(0.5, 0.9), depth * s.child('bt', k).uniform(0.3, 0.8))
            barrel(frame, (q[0], y_at(0, 0), q[1]), 0.32, 0.85)
        if width > 5.5 and depth > 5.0:
            q = at(width * 0.62, depth * 0.45)
            cart(_lifted(mesh, height, q[0], q[1], detail), q[0], q[1], yaw_along, s.child('cart'), loaded=s.child('load').choice(('hay', 'barrels')))
        # a lean-to shed in the back corner, its open front toward the house
        if depth > 3.8:
            corner = at(width - 0.3, depth - 0.2)
            yaw = math.atan2(-inward[0], -inward[1])
            shed_frame = Frame(mesh, (float(corner[0]), y_at(width - 0.3, depth - 0.2), float(corner[1])), yaw,
                               Weathering(s.child('shed-age'), age=0.7, height=2.5, size=(3, 2)) if detail == 0 else None, detail=detail)
            with shed_frame.active() if shed_frame.weathering is not None else _null():
                build_shed(shed_frame, ShedSpec(width=min(3.2, width * 0.5), depth=min(2.2, depth * 0.5), roof='roof_planks'), s.child('shed'))
    elif choice == 'court':
        ground('flagstone', 0.0, width, 0.0, depth, 0.02)
        p = at(width * 0.5, depth * 0.55)
        if width > 4.0 and depth > 3.0 and s.child('well').chance(0.6):
            well(_lifted(mesh, height, p[0], p[1], detail), p[0], p[1], s.child('wl'))
        else:
            trough(_lifted(mesh, height, p[0], p[1], detail), p[0], p[1], 1.8, yaw_along, 'oak_dark')
        bench = at(width * 0.2, depth - 0.7)
        frame.box('oak_mid', np.array([bench[0] - 0.8, y_at(0, 0) + 0.42, bench[1] - 0.18]), EYE, (1.6, 0.06, 0.38), long_axis=0)
        for dx in (-0.65, 0.65):
            frame.box('oak_dark', np.array([bench[0] + dx - 0.04, y_at(0, 0), bench[1] - 0.15]), EYE, (0.08, 0.42, 0.3))
        if detail == 0:
            for k in range(3):
                q = at(0.6 + k * (width - 1.2) / 2, 0.4)
                from openglcontext_towns.parts import prism
                prism(frame, 'clay_pot', (q[0], y_at(0, 0), q[1]), 0.18, 0.4, sides=8, radius_top=0.22)
                blob(frame, 'leaf', (q[0], y_at(0, 0) + 0.55, q[1]), 0.25, squash=1.1)
    elif choice in ('colonnade', 'kitchen', 'works'):
        _built_yard(mesh, height, detail, s, choice, spec, at, ground, along, inward, width, depth, wealth)
    else:  # orchard
        ground('grass', 0.0, width, 0.0, depth)
        for k in range(max(1, int(width / 3.2))):
            p = at(0.9 + k * 3.0, depth * (0.4 + 0.3 * s.child('o', k).uniform()))
            plant_tree(mesh, trees, height, detail, p, 4.0 + 2.5 * s.child('oh', k).uniform(), s.child('tree', k))
        if detail == 0 and flowers:
            for k in range(min(60, int(width * depth / 1.2))):
                pick = s.child('wild', k)
                q = at(pick.uniform(0.2, width - 0.2), pick.uniform(0.3, depth - 0.3))
                place_plant(mesh, pick.choice(flowers), float(q[0]), float(height(q[0], q[1])), float(q[1]), pick, scale=pick.uniform(1.8, 3.0), cards=2)
        if detail == 0 and shrubs:
            for k in range(max(1, int(width / 4.0))):
                pick = s.child('bush', k)
                q = at(pick.uniform(0.5, width - 0.5), depth - 0.5)
                species = pick.choice(shrubs)
                place_plant(mesh, species, float(q[0]), float(height(q[0], q[1])), float(q[1]), pick, scale=pick.uniform(0.8, 1.2) * 1.4 / species.height)
        if detail == 0 and width > 3.0:
            p = at(width * 0.3, depth * 0.3)
            haystack(_lifted(mesh, height, p[0], p[1], detail), p[0], p[1], 0.9, 1.8, s.child('rick'))


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def block_square(mesh: MeshBuilder, polygon: np.ndarray, height: Ground, seed: int, detail: int, *,
                 trees: TreeCatalogue | None = None) -> None:
    """A block left open: its ground paved with a kerb round it, a well, fountain or tree in the middle, benches and a lamp, and where
    there is room a few market stalls along one side.
    """
    from openglcontext_towns.geometry import centroid, inset_polygon
    from openglcontext_towns.landmarks import market_stall
    s = Stream(seed, 'square', int(round(float(centroid(polygon)[0]) * 2)), int(round(float(centroid(polygon)[1]) * 2)))
    inner = inset_polygon(polygon, 0.35)
    outline = polygon if inner is None else inner
    middle = centroid(outline)
    heights = [float(height(p[0], p[1])) for p in outline]
    y = max(heights) + 0.06
    saved = mesh.warp, mesh.color
    mesh.warp = None
    mesh.color = None
    try:
        mesh.polygon('flagstone', [np.array([p[0], y, p[1]]) for p in outline[::-1]], u_axis=np.array([1.0, 0, 0]), v_up=np.array([0, 0, -1.0]))
        for a, b in zip(outline, np.roll(outline, -1, axis=0)):
            mesh.quad('stone_dark', np.array([b[0], y, b[1]]), np.array([a[0], y, a[1]]), np.array([a[0], y - 0.4, a[1]]),
                      np.array([b[0], y - 0.4, b[1]]), cell=10.0)
    finally:
        mesh.warp, mesh.color = saved
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    pick = s.child('centre').choice(('well', 'fountain', 'tree'), (3.0, 3.0, 2.0))
    if pick == 'tree':
        plant_tree(mesh, trees, lambda x, z: y, detail, middle, 7.0 + 2.0 * s.uniform(), s.child('tree'))
    elif pick == 'fountain':
        fountain(frame, float(middle[0]), y, float(middle[1]), s.child('fountain'), radius=1.8)
    else:
        well(Frame(mesh, (float(middle[0]), y, float(middle[1])), 0.0, None, detail=detail), 0.0, 0.0, s.child('well'))
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    if min(hi - lo) > 11.0 and detail == 0:
        for k in range(s.child('stalls').integer(2, 4)):
            at = np.array([lo[0] + 2.5 + 3.4 * k, lo[1] + 1.6])
            if point_in_polygon(at, outline) and point_in_polygon(at + np.array([3.0, 1.9]), outline):
                market_stall(frame, float(at[0]), y, float(at[1]), 0.0, s.child('stall', k))
    for k, corner in enumerate(outline[:: max(1, len(outline) // 3)][:3]):          # trees at a few of the corners, in from the kerb
        if s.child('corner', k).chance(0.7):
            plant_tree(mesh, trees, lambda x, z: y, detail, corner + (middle - corner) * 0.1, 6.0 + 2.5 * s.child('corner', k, 'h').uniform(),
                       s.child('corner-tree', k))
    lamp = outline[0] + (middle - outline[0]) * 0.12
    beam(frame, 'iron', np.array([lamp[0], y, lamp[1]]), np.array([lamp[0], y + 3.2, lamp[1]]), 0.1, 0.1, np.array([1.0, 0, 0]))
    frame.box('lamp', np.array([lamp[0] - 0.14, y + 3.2, lamp[1] - 0.14]), EYE, (0.28, 0.4, 0.28))


def pocket_square(mesh: MeshBuilder, centre: np.ndarray, height: Ground, seed: int, detail: int, *, radius: float = 5.0,
                  trees: TreeCatalogue | None = None) -> None:
    """A little square: a paved disc with a kerb, benches round a tree, a fountain or a well, and a lamp post."""
    s = Stream(seed, 'pocket', int(centre[0]), int(centre[1]))
    y = float(height(centre[0], centre[1])) + 0.1
    saved = mesh.warp, mesh.color
    mesh.warp = None
    mesh.color = None
    try:
        ring = [(centre[0] + radius * math.cos(2 * math.pi * k / 20), y, centre[1] + radius * math.sin(2 * math.pi * k / 20)) for k in range(20)]
        pts = [np.array(p) for p in ring[::-1]]
        mesh.polygon('flagstone', pts, u_axis=np.array([1.0, 0, 0]), v_up=np.array([0, 0, -1.0]))
        for k in range(20):
            a0, a1 = ring[k], ring[(k + 1) % 20]
            mesh.quad('stone_dark', np.array([a1[0], y, a1[2]]), np.array([a0[0], y, a0[2]]), np.array([a0[0], y - 0.16, a0[2]]),
                      np.array([a1[0], y - 0.16, a1[2]]), cell=10.0)
    finally:
        mesh.warp, mesh.color = saved
    frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
    middle = s.child('centre').choice(('tree', 'fountain', 'well'), (4.0, 3.0, 3.0))
    if middle == 'tree':
        plant_tree(mesh, trees, height, detail, centre, 7.0 + 2.0 * s.uniform(), s.child('tree'))
    elif middle == 'fountain':
        fountain(frame, float(centre[0]), y, float(centre[1]), s.child('fountain'), radius=min(1.9, radius * 0.38))
    else:
        well(frame, float(centre[0]), float(centre[1]), s.child('well'))
    for k in range(3):
        a = 2 * math.pi * (k / 3 + 0.1 * s.child('rot').uniform())
        bx, bz = centre[0] + (radius - 1.2) * math.cos(a), centre[1] + (radius - 1.2) * math.sin(a)
        c, sn = math.cos(a), math.sin(a)
        axes = np.array([[-sn, 0, c], [0, 1, 0], [-c, 0, -sn]])
        if np.linalg.det(axes) < 0:
            axes[2] = -axes[2]
        frame.box('oak_mid', np.array([bx, y + 0.4, bz]) - axes[0] * 0.8 - axes[2] * 0.2, axes, (1.6, 0.06, 0.4), long_axis=0)
        frame.box('oak_dark', np.array([bx, y + 0.1, bz]) - axes[0] * 0.65 - axes[2] * 0.15, axes, (0.08, 0.3, 0.3))
        frame.box('oak_dark', np.array([bx, y + 0.1, bz]) + axes[0] * 0.57 - axes[2] * 0.15, axes, (0.08, 0.3, 0.3))
    # a lamp post at the edge
    lx, lz = centre[0] + radius * 0.8, centre[1] + radius * 0.3
    beam(frame, 'iron', np.array([lx, y, lz]), np.array([lx, y + 3.2, lz]), 0.1, 0.1, np.array([1.0, 0, 0]))
    frame.box('lamp', np.array([lx - 0.14, y + 3.2, lz - 0.14]), EYE, (0.28, 0.4, 0.28))
