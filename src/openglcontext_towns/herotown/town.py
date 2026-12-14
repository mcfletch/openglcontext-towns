"""The hero town as a :class:`~openglcontext_towns.town.Town` and its geometry.

:class:`HeroTown` takes its buildings from a :class:`~openglcontext_towns.herotown.layout.HeroLayout`: each slot becomes a plot and
``derive_building`` makes the house, so every ordinary building comes from the generator. :class:`HeroGeometry` builds a region of it:
the ground, the hill's faces, the causeway, the palisade, the well, the fields, the tree clumps, the small features and the farmyards.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property

import numpy as np
from opengl_extrusions import Mesh

from openglcontext_towns.biography import BuildingSpec, _apply_override, derive_building
from openglcontext_towns.cliffs import causeway_walls, rock_face
from openglcontext_towns.farmland import add_crop_materials, bake_crops
from openglcontext_towns.fortifications import palisade_gate, palisade_pieces, palisade_run, palisade_tower
from openglcontext_towns.frame import Frame
from openglcontext_towns.groundtex import BLOCK
from openglcontext_towns.herotown.layout import HeroLayout
from openglcontext_towns.herotown.site import GATE, PLAZA_RADIUS, WELL
from openglcontext_towns.herotown.trees import HeroTrees
from openglcontext_towns.herotown.village import HALF_WIDTH, Pen, Slot
from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.plots import Plot
from openglcontext_towns.rng import Stream
from openglcontext_towns.streets import StreetNetwork
from openglcontext_towns.tiles import Focus, Levels, TownGeometry, _distance, _join
from openglcontext_towns.town import Town
from openglcontext_towns.wayside import place_wayside
from openglcontext_towns.yard import cart, fence, haystack, trough, well

__all__ = ['HeroTown', 'HeroGeometry', 'hero_materials']

Array = np.ndarray
Bounds = tuple[float, float, float, float]

#: How far from the middle of the village, metres, the ground is painted as a patchwork; beyond it is meadow.
PAINTED_REACH = 190.0
#: The cell of the ground at each detail, metres.
GROUND_CELL = (2.0, 4.0, 8.0)
#: A way's material and its half width in metres, by kind.
WAY_MATERIAL = {'main': ('village_gravel', 3.6), 'street': ('village_gravel', 2.4), 'lane': ('lane_dirt', 1.3), 'road': ('gravel', 3.2),
                'track': ('lane_dirt', 1.6), 'path': ('lane_dirt', 0.9)}
#: The hill's faces as walls: material name and the kit material it copies.
ROCK_SOURCE = {'wall_cliff': 'stone_grey', 'wall_scree': 'stone_rubble', 'wall_scarp': 'stone_blocks'}
#: The stakes of the palisade stand this tall; the gate-house spans PALISADE_GATE_HALF either side of the gate.
GATE_HALF = 5.6


def _plot_of(slot: Slot, kind: str) -> Plot:
    """The generator's plot for a layout slot."""
    a, o = slot.along, slot.inward
    front = np.array([slot.x, slot.z])
    p0, p1 = front - a * slot.width / 2.0, front + a * slot.width / 2.0
    return Plot(slot.id, 'hero', slot.polygon, (p0, p1), o, slot.depth, kind, slot.wealth, slot.age, 0.55 if slot.role in ('smithy', 'bakery') else 0.3)


def kind_of(slot: Slot) -> str | None:
    """The generator's kind for a slot: a hovel on the poorest ground, a merchant's house on the richest, a plain house between."""
    if slot.role in ('smithy', 'bakery'):
        return 'shop'
    if slot.role == 'barn':
        return 'hovel'
    return 'hovel' if slot.wealth < 0.16 else 'merchant' if slot.wealth >= 0.62 else 'house'


class HeroTown(Town):
    """The town of a layout: its buildings are the generator's, on the layout's plots.

    ``style`` and ``styling_seed`` are the generator's inputs: they change how each building looks and never where it stands.
    """

    def __init__(self, layout: HeroLayout, *, style: str = 'fantasy', styling_seed: int | None = None) -> None:
        plan = layout.to_plan(style=style)
        if styling_seed is not None:
            plan = plan.with_world(seed=styling_seed)
        for slot in layout.buildings:
            plan = plan.with_override(slot.id, turret=0)
        super().__init__(plan, layout.site.terrain)
        self.layout = layout

    @cached_property
    def streets(self) -> StreetNetwork:
        lay = self.layout
        lines = [(lane.id, lane.kind, np.asarray(lane.points, dtype='f8')) for lane in lay.lanes]
        lines.append(('road', 'main', lay.road))
        lines.extend(('track-%d' % k, 'lane', np.asarray(t, dtype='f8')) for k, t in enumerate(lay.tracks))
        return StreetNetwork(lines=lines, boundary=np.asarray(lay.site.ring, dtype='f8'), gates=[np.array(GATE)], core=np.array(WELL))

    @cached_property
    def blocks(self) -> list:  # type: ignore[override]
        return []

    @cached_property
    def plots(self) -> list[Plot]:  # type: ignore[override]
        return [_plot_of(s, 'lane') for s in self.layout.buildings]

    @cached_property
    def candidate_plots(self) -> list[Plot]:  # type: ignore[override]
        return self.plots

    @cached_property
    def buildings(self) -> list[BuildingSpec]:  # type: ignore[override]
        out: list[BuildingSpec] = []
        for slot in self.layout.buildings:
            kind = kind_of(slot)
            trade = slot.role if slot.role in ('smithy', 'bakery') else None
            plot_kind = 'street' if trade else 'lane'
            spec = derive_building(_plot_of(slot, plot_kind), self.plan, self.seed, with_override=False, force_kind=kind, force_trade=trade)
            if spec is not None:
                out.append(_apply_override(spec, self.plan.override_for(spec.id)))
        return out


def hero_materials(textures: object, *, crop_size: int = 1024) -> tuple[MaterialLibrary, HeroTrees]:
    """The kit's materials with the crops', the tree models' and the grass cards', and the tree models; ``crop_size`` is the crop pictures' side in pixels."""
    from pathlib import Path

    from openglcontext_towns.kit import kit_library
    directory = Path(str(textures))
    library = kit_library(directory)
    bake_crops(directory, size=crop_size)
    add_crop_materials(library)
    library.add(replace(library['gravel'], name='lane_dirt', tint=(0.92, 0.80, 0.62)))
    library.add(replace(library['gravel'], name='village_gravel', tint=(1.0, 0.94, 0.82)))
    # named as walls so the walking level of detail keeps their pictures (``bake.FAR_KEEP``)
    for name, source in ROCK_SOURCE.items():
        library.add(replace(library[source], name=name))
    # the cliff's picture is large and warm so a face reads as rock rather than as a built wall
    library.add(replace(library['wall_cliff'], scale=3.4, tint=(1.35, 1.2, 1.05)))
    return library, HeroTrees(library)


class HeroGeometry(TownGeometry):
    """Builds a region of a :class:`HeroTown`."""

    def __init__(self, town: HeroTown, library: MaterialLibrary, trees: HeroTrees, **kwargs: object) -> None:
        super().__init__(town, library, **kwargs)  # type: ignore[arg-type]
        self.layout = town.layout
        self.site = town.layout.site
        self.fieldmap = town.layout.fields()
        self.hero_trees = trees

    # the ground is the terrain: no road grading, since the layout's lanes lie on the hills as they are
    def height(self, x: float | np.ndarray, z: float | np.ndarray) -> np.ndarray:
        return np.asarray(self.terrain.height(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')), dtype='f8')

    # -- ground ---------------------------------------------------------------------------------------------------

    def hero_ground(self, mesh: MeshBuilder, bounds: Bounds, cell: float) -> None:
        """Ground over ``bounds``: painted near the village, meadow beyond, none where a field, the hill's faces or the causeway are."""
        x0, z0, x1, z1 = bounds
        i0, i1 = math.ceil(x0 / cell - 0.5), math.ceil(x1 / cell - 0.5)
        j0, j1 = math.ceil(z0 / cell - 0.5), math.ceil(z1 / cell - 0.5)
        if i1 <= i0 or j1 <= j0:
            return
        xs, zs = (i0 + np.arange(i1 - i0 + 1)) * cell, (j0 + np.arange(j1 - j0 + 1)) * cell
        cx, cz = np.meshgrid((xs[:-1] + xs[1:]) / 2.0, (zs[:-1] + zs[1:]) / 2.0)
        hill = self.site.hill
        cells = ~(hill.in_band(cx, cz) | hill.on_causeway(cx, cz, 1.0) | self.fieldmap.covers(cx, cz))
        if not cells.any():
            return
        gx, gz = np.meshgrid(xs, zs)
        heights = self.height(gx, gz) - 0.03
        dz, dx = np.gradient(heights, cell)
        normals = np.stack([-dx, np.ones_like(dx), -dz], axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        points = np.stack([gx, heights, gz], axis=2)
        saved = mesh.color
        mesh.color = None
        centre = np.array(self.town.plan.world.centre)
        painted = np.hypot(cx - centre[0], cz - centre[1]) < PAINTED_REACH
        meadow = cells & ~painted
        if meadow.any():
            mesh.materials['grass'] = self._materials['grass']
            scale = self._materials['grass'].scale
            mesh.surface('grass', points, normals, np.stack([gx / scale, gz / scale], axis=2), cells=meadow)
        if (cells & painted).any():
            bx, bz = np.floor(cx / BLOCK).astype(int), np.floor(cz / BLOCK).astype(int)
            for key in {(int(a), int(b)) for a, b in zip(bx[cells & painted], bz[cells & painted])}:
                name = self.painter.paint(*key)
                if name not in self._materials:
                    material = Material(name, texture=name, scale=BLOCK, metallic=0.0, roughness=0.95)
                    self.library.add(material)
                    self._materials[name] = material
                mesh.materials[name] = self._materials[name]
                u = (gx - key[0] * BLOCK) / BLOCK
                v = (gz - key[1] * BLOCK) / BLOCK
                mesh.surface(name, points, normals, np.stack([u, v], axis=2), cells=cells & painted & (bx == key[0]) & (bz == key[1]))
        mesh.color = saved

    def ribbon(self, mesh: MeshBuilder, material: str, line: Array, half: float, bounds: Bounds, lift: float = 0.05, step: float = 3.0,
               surface: Callable[[Array, Array], Array] | None = None) -> None:
        """A flat strip of ``material`` along ``line`` (n, 2), ``half`` metres each side of it, lying on ``surface`` (the ground by default),
        for the part inside ``bounds``."""
        x0, z0, x1, z1 = bounds
        pts = np.asarray(line, dtype='f8')
        seg = np.hypot(*np.diff(pts, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(2, int(s[-1] / step) + 1)
        t = np.linspace(0.0, s[-1], n)
        x, z = np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])
        tx, tz = np.gradient(x), np.gradient(z)
        norm = np.maximum(np.hypot(tx, tz), 1e-9)
        nx, nz = -tz / norm, tx / norm
        # with a ``surface`` the strip is level across: both edges take the surface's height at the line
        centre = None if surface is None else np.asarray(surface(x, z), dtype='f8')
        mesh.materials[material] = self._materials[material]
        scale = self._materials[material].scale
        saved = mesh.color
        mesh.color = None
        for i in range(n - 1):
            mx, mz = (x[i] + x[i + 1]) / 2.0, (z[i] + z[i + 1]) / 2.0
            if not (x0 <= mx < x1 and z0 <= mz < z1):
                continue
            corners = []
            for k in (i, i + 1):
                for side in (-1.0, 1.0):
                    px, pz = x[k] + nx[k] * half * side, z[k] + nz[k] * half * side
                    y = float(centre[k]) if centre is not None else float(self.height(px, pz))
                    corners.append(np.array([px, y + lift, pz]))
            a, b, c, d = corners   # the corners at -side and +side of this station, then of the next
            uv = [(t[i] / scale, -half / scale), (t[i] / scale, half / scale), (t[i + 1] / scale, half / scale), (t[i + 1] / scale, -half / scale)]
            mesh.quad(material, a, b, d, c, cell=40.0, uv=uv)
        mesh.color = saved

    def ways_of_the_land(self, mesh: MeshBuilder, bounds: Bounds) -> None:
        lay = self.layout
        for lane in lay.lanes:
            material, half = WAY_MATERIAL[lane.kind]
            self.ribbon(mesh, material, lane.points, HALF_WIDTH[lane.kind], bounds)
        material, half = WAY_MATERIAL['road']
        self.ribbon(mesh, material, lay.road, half, bounds)
        self.ribbon(mesh, material, np.array([[GATE[0], GATE[1]], [GATE[0], lay.road[:, 1][np.argmin(abs(lay.road[:, 0]))]]]), half, bounds)
        for track in lay.tracks:
            self.ribbon(mesh, WAY_MATERIAL['track'][0], track, WAY_MATERIAL['track'][1], bounds)
        for path in lay.paths:
            self.ribbon(mesh, WAY_MATERIAL['path'][0], path, WAY_MATERIAL['path'][1], bounds, lift=0.06)

    # -- the hill ---------------------------------------------------------------------------------------------------

    def hill_parts(self, mesh: MeshBuilder, bounds: Bounds) -> None:
        """The faces, the causeway's surface and its revetment walls, and the plaza paving, inside ``bounds``."""
        hill = self.site.hill
        for name in ROCK_SOURCE:
            mesh.materials[name] = self._materials[name]
        rock_face(mesh, hill, bounds, materials={'cliff': 'wall_cliff', 'scree': 'wall_scree', 'scarp': 'wall_scarp'}, skip=lambda x, z: hill.on_causeway(x, z, 0.3))
        x0, z0, x1, z1 = bounds
        self.ribbon(mesh, 'flagstone', _causeway_line(hill), hill.causeway.width / 2.0, bounds, lift=0.0, step=1.5, surface=hill.road_level)
        for a_top, a_foot, b_top, b_foot in causeway_walls(hill):
            mid = (a_top + b_top) / 2.0
            if not (x0 <= mid[0] < x1 and z0 <= mid[2] < z1):
                continue
            mesh.materials['stone_blocks'] = self._materials['stone_blocks']
            mesh.quad('stone_blocks', a_foot, b_foot, b_top, a_top, cell=40.0, uv=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            mesh.quad('stone_blocks', a_top, b_top, b_foot, a_foot, cell=40.0, uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        if x0 <= WELL[0] < x1 and z0 <= WELL[1] < z1:
            self.plaza(mesh)

    def plaza(self, mesh: MeshBuilder) -> None:
        """A paved disc round the well and the well on it."""
        mesh.materials['flagstone'] = self._materials['flagstone']
        saved = mesh.color
        mesh.color = None
        for k in range(32):
            a0, a1 = math.tau * k / 32.0, math.tau * (k + 1) / 32.0
            r0, r1 = 0.8, PLAZA_RADIUS
            pts = [(WELL[0] + r0 * math.cos(a0), WELL[1] + r0 * math.sin(a0)), (WELL[0] + r1 * math.cos(a0), WELL[1] + r1 * math.sin(a0)),
                   (WELL[0] + r1 * math.cos(a1), WELL[1] + r1 * math.sin(a1)), (WELL[0] + r0 * math.cos(a1), WELL[1] + r0 * math.sin(a1))]
            ring = [np.array([x, float(self.height(x, z)) + 0.07, z]) for x, z in pts]
            mesh.quad('flagstone', ring[0], ring[3], ring[2], ring[1], cell=40.0,
                      uv=[((p[0] - WELL[0]) / 1.5, (p[2] - WELL[1]) / 1.5) for p in (ring[0], ring[3], ring[2], ring[1])])
        mesh.color = saved
        ground = float(self.height(WELL[0], WELL[1])) + 0.07
        frame = Frame(mesh, (0.0, ground, 0.0), 0.0, None, detail=0)
        well(frame, WELL[0], WELL[1], Stream(self.seed, 'well'))

    # -- the palisade ------------------------------------------------------------------------------------------------

    def palisade(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        x0, z0, x1, z1 = bounds
        pieces, towers = palisade_pieces(self.site.ring, 0, GATE_HALF)
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
        for k, (a, b) in enumerate(pieces):
            mid = (a + b) / 2.0
            if x0 <= mid[0] < x1 and z0 <= mid[1] < z1:
                # the ring is counter-clockwise by signed area, so the run's walkway (on its left) is outside unless the run is turned about
                palisade_run(frame, b, a, float(self.height(b[0], b[1])), float(self.height(a[0], a[1])), stream=Stream(self.seed, 'palisade', k))
        for k, (tx, tz) in enumerate(towers):
            if x0 <= tx < x1 and z0 <= tz < z1:
                palisade_tower(frame, float(tx), float(tz), float(self.height(tx, tz)), stream=Stream(self.seed, 'tower', k))
        if x0 <= GATE[0] < x1 and z0 <= GATE[1] < z1:
            palisade_gate(frame, GATE[0], GATE[1], float(self.height(GATE[0], GATE[1])), np.array([0.0, -1.0]), Stream(self.seed, 'gate'), open_leaves=math.pi / 2)

    # -- the fields, trees and small features -------------------------------------------------------------------------

    def trees_in(self, mesh: MeshBuilder, bounds: Bounds, detail: int, focus: Focus, levels: Levels) -> None:
        x0, z0, x1, z1 = bounds
        trees = self.hero_trees
        if not trees:
            return
        for clump in self.layout.clumps:
            if not (x0 - clump.radius <= clump.x < x1 + clump.radius and z0 - clump.radius <= clump.z < z1 + clump.radius):
                continue
            for k, tree in enumerate(clump.trees):
                x, z = clump.x + tree.dx, clump.z + tree.dz
                if not (x0 <= x < x1 and z0 <= z < z1):
                    continue
                y = float(self.height(x, z)) - 0.1
                variant = int(Stream(self.seed, 'variant', clump.id, k).integer(0, 7))
                if detail == 0:
                    trees.place(mesh, tree.species, x, y, z, tree.yaw, tree.height, variant)
                else:
                    trees.place_far(mesh, tree.species, x, y, z, tree.yaw, tree.height, Stream(self.seed, 'far', clump.id, k), variant)
            if detail <= 1:
                trees.tufts(mesh, self.height, clump.x, clump.z, clump.radius + 9.0, bounds, Stream(self.seed, 'grass', clump.id),
                            count=34 if detail == 0 else 12)

    def waysides(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        x0, z0, x1, z1 = bounds
        frame = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail)
        for k, p in enumerate(self.layout.features):
            if x0 <= p.x < x1 and z0 <= p.z < z1:
                place_wayside(frame, p.kind, p.x, p.z, p.yaw, Stream(self.seed, 'wayside', k), ground=float(self.height(p.x, p.z)))

    def pens_in(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        x0, z0, x1, z1 = bounds
        for pen in self.layout.pens:
            c = pen.polygon.mean(axis=0)
            if x0 <= c[0] < x1 and z0 <= c[1] < z1:
                self.pen(mesh, pen, detail)

    def pen(self, mesh: MeshBuilder, pen: Pen, detail: int) -> None:
        """A fenced pen with its gate toward the lane, a trough and a rick or a wallow."""
        poly = pen.polygon
        c = poly.mean(axis=0)
        ground = float(self.height(c[0], c[1]))
        frame = Frame(mesh, (0.0, ground, 0.0), 0.0, None, detail=detail)
        s = Stream(self.seed, 'pen', pen.id)
        gate_side = int(np.argmin([np.hypot(*((poly[i] + poly[(i + 1) % 4]) / 2.0 - (c + np.array([math.sin(pen.gate), math.cos(pen.gate)]) * 20.0))) for i in range(4)]))
        for i in range(4):
            a, b = poly[i], poly[(i + 1) % 4]
            if i == gate_side:
                m = (a + b) / 2.0
                u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
                fence(frame, a, m - u * 0.9, stream=s)
                fence(frame, m + u * 0.9, b, stream=s)
            else:
                fence(frame, a, b, stream=s)
        if pen.kind in ('pigs', 'hens'):
            mesh.materials['yard_mud'] = self._materials['yard_mud']
        trough(frame, float(c[0]), float(c[1]), 1.8, s.uniform(0.0, math.pi))
        haystack(frame, float(c[0]) + 1.6, float(c[1]) - 1.2, 1.1, 1.5, s.child('hay'))
        if pen.kind == 'cattle':
            cart(frame, float(c[0]) - 1.5, float(c[1]) + 1.5, s.uniform(0.0, math.pi), s.child('cart'))

    # -- the region ----------------------------------------------------------------------------------------------------

    def region(self, bounds: Bounds, focus: Focus, levels: Levels | None = None, *, ground: bool = True, props: bool = True, apron: bool = True,
               cloths: list | None = None) -> Mesh:
        levels = levels or Levels()
        x0, z0, x1, z1 = bounds
        near, mid, far = self._builder(1.0), self._builder(4.0), self._builder(40.0)
        for spec in self.town.buildings:
            ox, oz = spec.origin
            if not (x0 <= ox < x1 and z0 <= oz < z1):
                continue
            distance = _distance(focus, ox, oz)
            if distance < levels.near:
                self.building(near, spec, 0)
            elif distance < levels.mid:
                self.building(mid, spec, 1)
            else:
                self.building(far, spec, 2)
        middle = ((x0 + x1) / 2, (z0 + z1) / 2)
        reach = max(0.0, _distance(focus, *middle) - math.hypot(x1 - x0, z1 - z0) / 2)
        detail = 0 if reach < levels.near else 1 if reach < levels.mid else 2
        builder = (near, mid, far)[detail]
        self.palisade(builder, bounds, detail)
        self.hill_parts(builder, bounds)
        self.waysides(builder, bounds, detail)
        self.pens_in(builder, bounds, detail)
        self.trees_in(builder, bounds, detail, focus, levels)
        if ground:
            cell = GROUND_CELL[detail]
            self.hero_ground(far, bounds, cell)
            self.fieldmap.ground(far, bounds, self.height, cell=cell, library=self.library)
            if props and detail <= 1:
                self.fieldmap.furniture(builder, bounds, self.height, detail=detail, stream_seed=self.seed)
            self.ways_of_the_land(far, bounds)
            if apron:
                self.apron(far, bounds)
        if cloths is not None:
            cloths.extend(c for b in (near, mid, far) for c in b.cloths)
        merged = near.mesh('near')
        for other in (mid, far):
            merged = _join(merged, other.mesh())
        return merged


def _causeway_line(hill: object) -> Array:
    """The causeway's centre line (n, 2), sampled every 1.5 m, with 4 m more at each end so its surface meets the ground cells left out beside it."""
    path = np.asarray(hill.causeway.points, dtype='f8')  # type: ignore[attr-defined]
    head = path[0] + (path[0] - path[1]) / max(float(np.linalg.norm(path[0] - path[1])), 1e-9) * 4.0
    tail = path[-1] + (path[-1] - path[-2]) / max(float(np.linalg.norm(path[-1] - path[-2])), 1e-9) * 4.0
    path = np.vstack([head, path, tail])
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], max(2, int(s[-1] / 1.5)))
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)
