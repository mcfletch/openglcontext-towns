"""Farm fields round a village: parcels, the ground they are drawn on, their boundaries and furniture, and the paths between them.

:func:`allocate_parcels` divides a ring of land into :class:`Parcel` fields. A :class:`FieldMap` answers what the ground is at a
point (``material_at``), drapes it over the terrain as textured quads (``ground``) and builds what stands on it
(``furniture``). :func:`field_paths` finds tracks along the field boundaries. :func:`bake_crops` and :func:`add_crop_materials`
make the pictures and register the materials the ground uses.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence

import numpy as np

from openglcontext_towns.farmland_alloc import Parcel, allocate_parcels, parcel_neighbours
from openglcontext_towns.farmland_crops import (
    CROPS,
    HEADLAND,
    VARIANTS,
    add_crop_materials,
    bake_crops,
    crop_material,
)
from openglcontext_towns.farmland_furniture import (
    GATE_WIDTH,
    PIECE,
    boundary_tree,
    fence_run,
    foliage_colour,
    gate,
    hedge_run,
    plough,
    rick,
    stook,
    wall_run,
)
from openglcontext_towns.farmland_surface import Piece, cover_cells, fan_triangles, parcel_pieces
from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon, polygon_bounds
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.reliefshade import terrain_normals
from openglcontext_towns.rng import Stream, hash_u64

__all__ = ['Parcel', 'FieldMap', 'CROPS', 'allocate_parcels', 'parcel_neighbours', 'field_paths', 'bake_crops', 'add_crop_materials',
           'crop_material']

Array = np.ndarray
Ground = Callable[[Array, Array], Array]
#: How strongly each boundary style wins where two parcels share an edge.
RANK = {'open': 0, 'fence': 1, 'hedge': 2, 'wall': 3}
#: How wide a strip of a crop with no rows (grass, fallow) is, in strips of the cereal width.
GRASS_STRIP = 3.0
#: Distance between stooks along a row and between their lines across the strip, metres.
STOOK_ALONG, STOOK_LINES = 4.0, 3
#: How far a drawn field edge strays from the straight line between the parcel's corners, metres, and the width of the bends.
WOBBLE = 2.0
WOBBLE_SCALE = 36.0
#: The chance that a piece of a boundary is missing (a gap in a hedge, a fallen stretch of wall), by style.
GAP_CHANCE = {'hedge': 0.05, 'wall': 0.03}
#: The width of the hedgerow tree spacing: one piece in this many holds a tree.
TREE_EVERY = 14


def _tinted(tint: tuple[float, float, float], shade: Callable[[Array, object], Array] | None) -> Callable[[Array, object], Array]:
    """A vertex colour function: ``tint`` times what ``shade`` makes of the points."""
    factor = np.asarray(tint, dtype='f8')

    def colour(points: Array, material: object) -> Array:
        base = np.ones((len(points), 3)) if shade is None else shade(points, material)
        return base * factor

    return colour


class _Edge:
    """One boundary edge a FieldMap builds: its ends, its style, and where it has an opening."""

    __slots__ = ('a', 'b', 'length', 'style', 'parcel', 'index', 'opening', 'kind', 'gated')

    def __init__(self, a: Array, b: Array, style: str, parcel: int, index: int) -> None:
        self.a, self.b = a, b
        self.length = float(np.hypot(*(b - a)))
        self.style = style
        self.parcel = parcel
        self.index = index
        #: The span of the gate or gap along the edge in metres, or None.
        self.opening: tuple[float, float] | None = None
        self.kind = 'gate'
        self.gated = False


class FieldMap:
    """The fields of a village as a ground map: which parcel and which material lies at any point, and the geometry to draw them.

    ``headland`` is the width in metres of the grass and earth strip inside each boundary and ``strip`` the width of the
    parallel strips a crop is divided into across its rows, each with its own colour variant (``crop_wheat_a``, ``_b``, ``_c``).
    ``wobble`` is how far in metres a drawn edge strays from the straight line between a parcel's corners (see :meth:`warp`).
    """

    #: Draws a hedgerow tree in place of :func:`~openglcontext_towns.farmland_furniture.boundary_tree`, with the same arguments.
    tree_planter: Callable[[MeshBuilder, Ground, float, float, Stream, int], None] | None = None

    def __init__(self, parcels: Sequence[Parcel], seed: int, *, headland: float = 3.0, strip: float = 11.0, wobble: float = WOBBLE) -> None:
        self.parcels = list(parcels)
        self.seed = seed
        self.headland = headland
        self.strip = strip
        self.wobble = wobble
        self._boxes = [polygon_bounds(p.polygon) for p in self.parcels]
        self._rings = [np.vstack([p.polygon, p.polygon[:1]]) for p in self.parcels]
        self._axes = [(np.array([math.cos(p.angle), math.sin(p.angle)]), np.array([-math.sin(p.angle), math.cos(p.angle)])) for p in self.parcels]
        self._strips: list[tuple[float, float, list[str], list[bool]]] = []
        for i, p in enumerate(self.parcels):
            self._strips.append(self._plan_strips(i, p))
        self._pieces = [parcel_pieces(p.polygon, headland=headland, across=self._axes[i][1], origin=self._strips[i][0], width=self._strips[i][1],
                                      count=len(self._strips[i][2])) for i, p in enumerate(self.parcels)]
        self._edges = self._plan_edges()

    # -- planning -------------------------------------------------------------------------------------------------

    def _plan_strips(self, i: int, p: Parcel) -> tuple[float, float, list[str], list[bool]]:
        """The across-row origin and width of a parcel's strips, a colour letter for each and whether it is reaped."""
        _u, n = self._axes[i]
        across = p.polygon @ n
        grass = CROPS[p.crop].row_spacing == 0.0
        width = self.strip * (GRASS_STRIP if grass else 1.0)
        count = max(1, int(math.ceil((float(across.max()) - float(across.min())) / width)))
        s = Stream(self.seed, 'strips', p.id)
        letters: list[str] = []
        previous = ''
        for _ in range(count):
            letter = s.choice([v for v in VARIANTS if v != previous])
            letters.append(letter)
            previous = letter
        harvest = CROPS[p.crop].reaped and p.crop != 'stubble' and s.chance(0.6)
        reaped = [harvest and s.chance(0.4) for _ in range(count)]
        return float(across.min()), width, letters, reaped

    def _plan_edges(self) -> list[_Edge]:
        """The edges to build: each shared edge once, in the stronger of the two styles, with a gate where either parcel has one."""
        neighbours = parcel_neighbours(self.parcels, 1.2)
        edges: dict[tuple[int, int], _Edge] = {}
        for i, p in enumerate(self.parcels):
            for k in range(len(p.polygon)):
                edges[(i, k)] = _Edge(p.polygon[k], p.polygon[(k + 1) % len(p.polygon)], p.boundary if p.edges is None else p.edges[k], i, k)
                edges[(i, k)].gated = p.gate == k
        skipped: set[tuple[int, int]] = set()
        for i, p in enumerate(self.parcels):
            for k in range(len(p.polygon)):
                edge = edges[(i, k)]
                mid = ((edge.a + edge.b) / 2.0)[None, :]
                for j in sorted(neighbours[i]):
                    if j > i:
                        continue
                    q = self.parcels[j]
                    sides = [distance_to_polyline(mid, q.polygon[[r, (r + 1) % len(q.polygon)]])[0] for r in range(len(q.polygon))]
                    if min(sides) > 1.2:
                        continue
                    other = edges[(j, int(np.argmin(sides)))]
                    if RANK[edge.style] > RANK[other.style]:
                        other.style = edge.style
                    other.gated = other.gated or edge.gated
                    skipped.add((i, k))
                    break
        out = []
        for key, edge in edges.items():
            if key in skipped or edge.length < 1.0:
                continue
            if edge.gated and edge.style != 'open' and edge.length >= GATE_WIDTH + 1.0:
                edge.opening = self._opening(edge)
            out.append(edge)
        return out

    def _opening(self, edge: _Edge) -> tuple[float, float]:
        s = Stream(self.seed, 'gate', self.parcels[edge.parcel].id, edge.index)
        edge.kind = 'gate' if s.chance(0.7) else 'gap'
        centre = edge.length * s.uniform(0.35, 0.65)
        half = GATE_WIDTH / 2.0
        centre = min(max(centre, half + 0.5), max(edge.length - half - 0.5, half + 0.5))
        return centre - half, centre + half

    # -- where things are ---------------------------------------------------------------------------------------------

    def parcel_at(self, x: Array | float, z: Array | float) -> Array:
        """The index into the parcel list of the parcel at each (x, z), or -1 where there is none."""
        xs = np.asarray(x, dtype='f8')
        zs = np.asarray(z, dtype='f8')
        shape = np.broadcast(xs, zs).shape
        px, pz = np.broadcast_to(xs, shape).ravel(), np.broadcast_to(zs, shape).ravel()
        out = np.full(len(px), -1, dtype=int)
        for i, (x0, z0, x1, z1) in enumerate(self._boxes):
            near = np.nonzero((out < 0) & (px >= x0) & (px <= x1) & (pz >= z0) & (pz <= z1))[0]
            if len(near):
                inside = points_in_polygon(np.stack([px[near], pz[near]], axis=1), self.parcels[i].polygon)
                out[near[inside]] = i
        return out.reshape(shape)

    def covers(self, x: Array | float, z: Array | float) -> Array:
        """True where the ground at (x, z) is field."""
        return self.parcel_at(x, z) >= 0

    def _classify(self, x: Array, z: Array) -> tuple[Array, Array]:
        shape = np.shape(x)
        px, pz = np.asarray(x, dtype='f8').ravel(), np.asarray(z, dtype='f8').ravel()
        index = self.parcel_at(px, pz)
        names = np.full(len(px), '', dtype='<U24')
        for i in np.unique(index[index >= 0]):
            hit = np.nonzero(index == i)[0]
            pts = np.stack([px[hit], pz[hit]], axis=1)
            p = self.parcels[i]
            _u, n = self._axes[i]
            origin, width, letters, reaped = self._strips[i]
            s = np.clip(np.floor((pts @ n - origin) / width).astype(int), 0, len(letters) - 1)
            name = np.array([crop_material('stubble' if reaped[k] else p.crop, letters[k]) for k in range(len(letters))])[s]
            edge = distance_to_polyline(pts, self._rings[i])
            name = np.where(edge < self.headland, HEADLAND, name)
            names[hit] = name
        return index.reshape(shape), names.reshape(shape)

    def material_at(self, x: Array | float, z: Array | float) -> Array:
        """The material name of the ground at each (x, z): a crop variant, ``'headland'`` inside each boundary, ``''`` off the fields."""
        return self._classify(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8'))[1]

    def distance_to_boundary(self, parcel: int, x: Array, z: Array) -> Array:
        """How far inside parcel ``parcel`` each point is from its boundary, metres."""
        return distance_to_polyline(np.stack([np.ravel(x), np.ravel(z)], axis=1), self._rings[parcel]).reshape(np.shape(x))

    def texture_coordinates(self, parcel: int, x: Array, z: Array, scale: float) -> tuple[Array, Array]:
        """The texture coordinates at (x, z) of parcel ``parcel`` for a texture ``scale`` metres across: rows run along u, along ``Parcel.angle``."""
        u, n = self._axes[parcel]
        return (x * u[0] + z * u[1]) / scale, (x * n[0] + z * n[1]) / scale

    # -- ground ---------------------------------------------------------------------------------------------------

    def warp(self, x: Array | float, z: Array | float) -> tuple[Array, Array]:
        """Where the point (x, z) of the parcels' plan is drawn: moved by a smooth displacement of up to :attr:`wobble` metres.

        The displacement is one function of position, so two parcels that share an edge draw it as one bent line, and the surface, the strips,
        the hedges and the walls all bend together. It varies over about ``WOBBLE_SCALE`` metres and is the same for every tile.
        """
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        if self.wobble <= 0.0:
            return x, z
        dx = (fractal_noise(self.seed + 211, x, z, WOBBLE_SCALE, 2) - 0.5) * 2.0 * self.wobble
        dz = (fractal_noise(self.seed + 223, x, z, WOBBLE_SCALE, 2) - 0.5) * 2.0 * self.wobble
        return x + dx, z + dz

    def warp_points(self, xz: Array) -> Array:
        """:meth:`warp` of points (n, 2)."""
        x, z = self.warp(xz[:, 0], xz[:, 1])
        return np.stack([x, z], axis=1)

    def outline(self, parcel: int, spacing: float = 0.25) -> Array:
        """The drawn outline of parcel ``parcel`` as a closed polyline (n, 2): its edges cut every ``spacing`` metres and warped."""
        ring = self._rings[parcel]
        pts = [ring[k] + (ring[k + 1] - ring[k]) * (np.arange(max(1, int(math.ceil(float(np.hypot(*(ring[k + 1] - ring[k]))) / spacing)))) /
                                                       max(1, int(math.ceil(float(np.hypot(*(ring[k + 1] - ring[k]))) / spacing))))[:, None]
               for k in range(len(ring) - 1)]
        return self.warp_points(np.vstack([*pts, ring[:1]]))

    def whole_cells(self, xs: Array, zs: Array) -> Array:
        """A bool array (len(zs) - 1, len(xs) - 1), true for each cell of the lattice between the lines ``xs`` and ``zs`` that lies wholly inside one parcel
        and more than :attr:`wobble` metres from its outline, so no cell lies where a drawn edge may bend in across it."""
        gx, gz = np.meshgrid(xs, zs)
        index = self.parcel_at(gx, gz)
        for i in np.unique(index[index >= 0]):
            near = (index == i) & (self.distance_to_boundary(int(i), gx, gz) < self.wobble)
            index[near] = -1
        corner = index[:-1, :-1]
        return (corner >= 0) & (index[:-1, 1:] == corner) & (index[1:, :-1] == corner) & (index[1:, 1:] == corner)

    def ground(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], height: Ground, *, cell: float = 2.0,
               lift: float = 0.02, library: MaterialLibrary | None = None, shade: Callable[[Array, object], Array] | None = None) -> None:
        """The surface of every parcel inside ``bounds``, draped on ``height`` and ending exactly on each parcel's outline.

        The surface is made of the ``cell``-metre cells of a lattice at multiples of ``cell``, a cell belonging to ``bounds`` when its centre
        does, so the tiles of a grid share no cell and leave none out. A cell a parcel's piece (its headland, or one strip of its crop) fills is
        two triangles facing up, and a cell the outline or a strip's edge cuts holds the part of the piece inside it, so the parcel's edges
        are straight lines and not steps of the lattice. The surface lies ``lift`` metres above ``height``. Texture coordinates are the world
        position turned so the picture's rows run along ``Parcel.angle``. The strips of a crop are tinted by vertex colour (``VARIANTS``)
        and ``shade(points, material)`` multiplies a colour factor (n, 3) on top. ``library`` supplies any material the mesh does not hold yet.
        """
        x0, z0, x1, z1 = bounds
        i0, i1 = math.ceil(x0 / cell - 0.5), math.ceil(x1 / cell - 0.5)
        j0, j1 = math.ceil(z0 / cell - 0.5), math.ceil(z1 / cell - 0.5)
        nx, nz = i1 - i0, j1 - j0
        if nx <= 0 or nz <= 0:
            return
        xs = (i0 + np.arange(nx + 1)) * cell
        zs = (j0 + np.arange(nz + 1)) * cell
        lattice = (float(xs[0]), float(zs[0]), float(xs[-1]), float(zs[-1]))
        gx, gz = np.meshgrid(xs, zs)
        wx, wz = self.warp(gx, gz)
        points = np.stack([wx, np.asarray(height(wx, wz), dtype='f8') + lift, wz], axis=2)
        normals = terrain_normals(height, wx, wz)
        saved = mesh.color
        try:
            for i in range(len(self.parcels)):
                bx0, bz0, bx1, bz1 = self._boxes[i]
                if bx1 < lattice[0] or bx0 > lattice[2] or bz1 < lattice[1] or bz0 > lattice[3]:
                    continue
                u, v = self.texture_coordinates(i, gx, gz, 1.0)
                for piece in self._pieces[i]:
                    name, tint = self._look(i, piece)
                    if name not in mesh.materials:
                        if library is None:
                            raise KeyError('the mesh has no material %r; pass library= or build it from the library of add_crop_materials' % name)
                        mesh.materials[name] = library[name]
                    scale = mesh.materials[name].scale
                    whole, cut = cover_cells(piece.polygon, xs, zs)
                    mesh.color = _tinted(tint, shade)
                    if whole.any():
                        mesh.surface(name, points, normals, np.stack([u / scale, v / scale], axis=2), cells=whole)
                    if cut:
                        corner, triangles = fan_triangles(cut)
                        s, t = self.texture_coordinates(i, corner[:, 0], corner[:, 1], scale)
                        cx, cz = self.warp(corner[:, 0], corner[:, 1])
                        y = np.asarray(height(cx, cz), dtype='f8') + lift
                        mesh.triangles(name, np.stack([cx, y, cz], axis=1), terrain_normals(height, cx, cz), np.stack([s, t], axis=1), triangles)
        finally:
            mesh.color = saved

    def _look(self, parcel: int, piece: Piece) -> tuple[str, tuple[float, float, float]]:
        """The material name and vertex tint of a piece of parcel ``parcel``."""
        if piece.strip is None:
            return HEADLAND, (1.0, 1.0, 1.0)
        p = self.parcels[parcel]
        _origin, _width, letters, reaped = self._strips[parcel]
        return CROPS['stubble' if reaped[piece.strip] else p.crop].material, VARIANTS[letters[piece.strip]]

    # -- furniture ------------------------------------------------------------------------------------------------

    def furniture(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], height: Ground, *, detail: int = 0,
                  stream_seed: int = 0, clear: Callable[[float, float], bool] = lambda x, z: False) -> None:
        """Hedgerows, walls, fences and gates along the boundaries inside ``bounds``, and the stooks, ricks and ploughs in the fields there.

        A piece of boundary is built where its middle is inside ``bounds`` (a half-open rectangle) and ``clear(x, z)`` is False,
        so adjoining tiles build each piece once. ``detail`` 0 builds everything, 1 thins the stooks and tufts, 2 leaves a low
        hedge or wall mound only. ``stream_seed`` varies the draws.
        """
        x0, z0, x1, z1 = bounds
        saved = mesh.color
        try:
            for edge in self._edges:
                if edge.style == 'open':
                    continue
                lo, hi = min(edge.a[0], edge.b[0]), max(edge.a[0], edge.b[0])
                zlo, zhi = min(edge.a[1], edge.b[1]), max(edge.a[1], edge.b[1])
                if hi < x0 - PIECE or lo >= x1 + PIECE or zhi < z0 - PIECE or zlo >= z1 + PIECE:
                    continue
                self._build_edge(mesh, edge, bounds, height, detail, stream_seed, clear)
            mesh.color = saved
            if detail < 2:
                self._build_fields(mesh, bounds, height, detail, stream_seed, clear)
        finally:
            mesh.color = saved

    def _build_edge(self, mesh: MeshBuilder, edge: _Edge, bounds: tuple[float, float, float, float], height: Ground, detail: int,
                    stream_seed: int, clear: Callable[[float, float], bool]) -> None:
        x0, z0, x1, z1 = bounds
        count = max(1, int(math.ceil(edge.length / PIECE)))
        direction = (edge.b - edge.a) / edge.length
        keep = np.zeros(count, dtype=bool)
        mids = []
        for k in range(count):
            s0, s1 = k * PIECE, min((k + 1) * PIECE, edge.length)
            mid = edge.a + direction * (s0 + s1) / 2.0
            mids.append(mid)
            if not (x0 <= mid[0] < x1 and z0 <= mid[1] < z1):
                continue
            if edge.opening is not None and s1 > edge.opening[0] and s0 < edge.opening[1]:
                continue
            keep[k] = not clear(float(mid[0]), float(mid[1]))
        pid = self.parcels[edge.parcel].id
        seed = hash_u64(self.seed, stream_seed, pid, edge.index) & 0x7FFFFFFF
        # a hedge or a wall has a gap or a fallen stretch here and there
        gaps = Stream(self.seed, 'gaps', pid, edge.index)
        for k in range(count):
            if gaps.chance(GAP_CHANCE.get(edge.style, 0.0)):
                keep[k] = False
        if keep.any():
            if edge.style == 'hedge':
                mesh.color = foliage_colour(seed) if detail < 2 else None
                hedge_run(mesh, height, edge.a, edge.b, keep, seed, detail, warp=self.warp_points)
                mesh.color = None
                self._trees(mesh, edge, mids, keep, height, detail, seed)
            elif edge.style == 'wall':
                mesh.color = None
                wall_run(mesh, height, edge.a, edge.b, keep, seed, detail, warp=self.warp_points)
            elif edge.style == 'fence':
                mesh.color = None
                fence_run(mesh, height, edge.a, edge.b, keep, seed, detail, warp=self.warp_points)
        if edge.opening is not None:
            ends = [edge.a + direction * edge.opening[0], edge.a + direction * edge.opening[1]]
            middle = (ends[0] + ends[1]) / 2.0
            ends = list(self.warp_points(np.array(ends)))
            if x0 <= middle[0] < x1 and z0 <= middle[1] < z1 and not clear(float(middle[0]), float(middle[1])):
                mesh.color = None
                gate(mesh, height, ends[0], ends[1], edge.kind if edge.style != 'fence' else 'gate', detail, stone=edge.style == 'wall')

    def _trees(self, mesh: MeshBuilder, edge: _Edge, mids: list[Array], keep: Array, height: Ground, detail: int, seed: int) -> None:
        if detail >= 2:
            return
        for k in np.nonzero(keep)[0]:
            s = Stream(seed, 'tree', int(k))
            if s.integer(0, TREE_EVERY - 1) != 0 or (detail == 1 and s.chance(0.5)):
                continue
            x, z = self.warp(float(mids[k][0]), float(mids[k][1]))
            (self.tree_planter or boundary_tree)(mesh, height, float(x), float(z), s, detail)

    def _anchor(self, i: int, inset: float) -> Array:
        """A point inside parcel ``i`` ``inset`` metres in from the middle of its gate edge, or its centroid when it has none."""
        p = self.parcels[i]
        centre = p.polygon.mean(axis=0)
        if p.gate is None:
            return centre
        a, b = p.polygon[p.gate], p.polygon[(p.gate + 1) % len(p.polygon)]
        mid = (a + b) / 2.0
        inward = centre - mid
        inward /= max(float(np.hypot(*inward)), 1e-9)
        spot = mid + inward * inset
        return spot if points_in_polygon(spot[None, :], p.polygon)[0] else centre

    def _build_fields(self, mesh: MeshBuilder, bounds: tuple[float, float, float, float], height: Ground, detail: int, stream_seed: int,
                      clear: Callable[[float, float], bool]) -> None:
        x0, z0, x1, z1 = bounds
        corners = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]])
        for i, p in enumerate(self.parcels):
            bx0, bz0, bx1, bz1 = self._boxes[i]
            if bx1 < x0 or bx0 >= x1 or bz1 < z0 or bz0 >= z1:
                continue
            s = Stream(self.seed, stream_seed, 'field', p.id)
            if p.crop == 'ploughed' and s.chance(0.6):
                spot = self._anchor(i, 10.0)
                if x0 <= spot[0] < x1 and z0 <= spot[1] < z1 and not clear(float(spot[0]), float(spot[1])):
                    plough(mesh, height, float(spot[0]), float(spot[1]), p.angle, detail)
            if p.crop == 'meadow':
                for r in range(s.integer(1, 2)):
                    spot = self._anchor(i, 7.0 + 5.0 * r)
                    if r:
                        spot = spot + self._axes[i][1] * 6.0
                    if x0 <= spot[0] < x1 and z0 <= spot[1] < z1 and not clear(float(spot[0]), float(spot[1])) and self.parcel_at(spot[0], spot[1]) == i:
                        rick(mesh, height, float(spot[0]), float(spot[1]), s.child('rick', r), detail)
            stooked = CROPS[p.crop].reaped or p.crop == 'stubble'
            if stooked:
                self._stooks(mesh, i, corners, bounds, height, detail, s.child('stooks'), clear)

    def _stooks(self, mesh: MeshBuilder, i: int, corners: Array, bounds: tuple[float, float, float, float], height: Ground, detail: int,
                s: Stream, clear: Callable[[float, float], bool]) -> None:
        """Lines of stooks along the rows of the reaped strips of parcel ``i`` inside ``bounds``."""
        p = self.parcels[i]
        origin, width, _letters, reaped = self._strips[i]
        stubble = p.crop == 'stubble'
        if stubble and not s.chance(0.5):
            return
        if not stubble and not any(reaped):
            return
        u, n = self._axes[i]
        a_lo, a_hi = float((corners @ u).min()), float((corners @ u).max())
        b_lo, b_hi = float((corners @ n).min()), float((corners @ n).max())
        spacing = STOOK_ALONG * (2.0 if detail >= 1 else 1.0)
        along = np.arange(math.floor(a_lo / spacing), math.ceil(a_hi / spacing) + 1) * spacing
        lines = []
        for strip in range(len(reaped)):
            if not (reaped[strip] or stubble):
                continue
            for q in range(STOOK_LINES):
                b = origin + strip * width + width * (q + 0.5) / STOOK_LINES
                if b_lo - 1.0 <= b <= b_hi + 1.0:
                    lines.append(b)
        if not lines or len(along) == 0:
            return
        aa, bb = np.meshgrid(along, np.array(lines))
        jitter = np.array([[hash_u64(self.seed, p.id, int(round(a)), int(round(b * 10))) % 1000 / 1000.0 for a, b in zip(ra, rb)] for ra, rb in zip(aa, bb)])
        aa = aa + (jitter - 0.5) * 0.5
        pts = aa.ravel()[:, None] * u + bb.ravel()[:, None] * n
        inside = (pts[:, 0] >= bounds[0]) & (pts[:, 0] < bounds[2]) & (pts[:, 1] >= bounds[1]) & (pts[:, 1] < bounds[3])
        pts = pts[inside]
        if not len(pts):
            return
        pts = pts[points_in_polygon(pts, p.polygon)]
        if not len(pts):
            return
        pts = pts[self.distance_to_boundary(i, pts[:, 0], pts[:, 1]) >= self.headland + 1.5]
        for k, q in enumerate(pts):
            if clear(float(q[0]), float(q[1])):
                continue
            y = float(height(np.array([q[0]]), np.array([q[1]]))[0])
            stook(mesh, y, float(q[0]), float(q[1]), p.angle, s.child(k), detail)


# -- paths --------------------------------------------------------------------------------------------------------------

def _snap(point: Array) -> tuple[int, int]:
    return int(round(point[0] * 2.0)), int(round(point[1] * 2.0))


def _boundary_graph(parcels: Sequence[Parcel], tolerance: float = 1.2) -> tuple[Array, dict[int, dict[int, float]]]:
    """The parcel boundaries as a graph: nodes at their corners, welded within ``tolerance``, and at every corner that lies on another edge."""
    corners: list[Array] = []
    for p in parcels:
        corners.extend(p.polygon)
    nodes: list[Array] = []
    index: dict[tuple[int, int], list[int]] = {}
    where = []
    for c in corners:
        found = None
        key = (int(c[0] // tolerance), int(c[1] // tolerance))
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for k in index.get((key[0] + dx, key[1] + dz), ()):
                    if float(np.hypot(*(nodes[k] - c))) <= tolerance:
                        found = k
        if found is None:
            found = len(nodes)
            nodes.append(c)
            index.setdefault(key, []).append(found)
        where.append(found)
    pos = np.array(nodes)
    segments: list[tuple[int, int]] = []
    cursor = 0
    for p in parcels:
        n = len(p.polygon)
        ids = where[cursor:cursor + n]
        cursor += n
        for k in range(n):
            if ids[k] != ids[(k + 1) % n]:
                segments.append((ids[k], ids[(k + 1) % n]))
    # a corner lying on another edge splits that edge there
    split: list[tuple[int, int]] = []
    for a, b in {tuple(sorted(s)) for s in segments}:
        pa, pb = pos[a], pos[b]
        ab = pb - pa
        length2 = float(ab @ ab)
        on = []
        for k in range(len(pos)):
            if k in (a, b):
                continue
            t = float((pos[k] - pa) @ ab) / max(length2, 1e-9)
            if 0.0 < t < 1.0 and float(np.hypot(*(pa + ab * t - pos[k]))) <= tolerance:
                on.append((t, k))
        chain = [a] + [k for _t, k in sorted(on)] + [b]
        split.extend(zip(chain[:-1], chain[1:]))
    graph: dict[int, dict[int, float]] = {k: {} for k in range(len(pos))}
    for a, b in split:
        d = float(np.hypot(*(pos[a] - pos[b])))
        graph[a][b] = d
        graph[b][a] = d
    return pos, graph


def _reach(graph: dict[int, dict[int, float]], start: int, penalty: Callable[[int], float]) -> tuple[dict[int, float], dict[int, int]]:
    """The cost of the cheapest way from ``start`` to every node it reaches, and the node each such way comes from."""
    best = {start: 0.0}
    came: dict[int, int] = {}
    queue = [(0.0, start)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost > best.get(node, math.inf):
            continue
        for other, d in graph[node].items():
            c = cost + d * penalty(other)
            if c < best.get(other, math.inf):
                best[other] = c
                came[other] = node
                heapq.heappush(queue, (c, other))
    return best, came


def field_paths(parcels: Sequence[Parcel], centre: Sequence[float], gate_point: Sequence[float], *, seed: int, sectors: int = 6) -> list[Array]:
    """Field paths as polylines (n, 2): one from ``gate_point`` outward per sector of the ring, along parcel boundaries.

    Each path starts at ``gate_point``, follows the shared edges of the parcels, never crossing a parcel's interior, and ends at a
    boundary corner farther from ``centre`` than ``gate_point`` is. A sector whose corners the boundaries do not connect to the
    gate has no path.
    """
    if not parcels:
        return []
    c = np.asarray(centre, dtype='f8')
    start_point = np.asarray(gate_point, dtype='f8')
    pos, graph = _boundary_graph(parcels)
    radius = np.hypot(pos[:, 0] - c[0], pos[:, 1] - c[1])
    start_radius = float(np.hypot(*(start_point - c)))
    angle = np.arctan2(pos[:, 1] - c[1], pos[:, 0] - c[0])
    s = Stream(seed, 'paths')
    jitter = {k: 1.0 + 0.25 * s.uniform() for k in range(len(pos))}
    # the corner to leave from: the nearest the straight way to which keeps out of the fields, and that joins the most corners
    order = np.argsort(np.hypot(pos[:, 0] - start_point[0], pos[:, 1] - start_point[1]))
    best_start, best = None, (-1, 0.0)
    for k in order[:24]:
        if float(np.hypot(*(pos[k] - start_point))) >= 1.0 and _crosses(start_point, pos[k], parcels):
            continue
        reached, _came = _reach(graph, int(k), jitter.__getitem__)
        score = (len(reached), -float(np.hypot(*(pos[k] - start_point))))
        if score > best:
            best_start, best = int(k), score
    if best_start is None:
        return []
    reached, came = _reach(graph, best_start, jitter.__getitem__)
    inside = np.array([k in reached for k in range(len(pos))])
    offset = s.uniform(0.0, 2.0 * math.pi)
    paths = []
    for sector in range(sectors):
        lo = offset + sector * 2.0 * math.pi / sectors
        wedge = inside & (np.mod(angle - lo, 2.0 * math.pi) < 2.0 * math.pi / sectors) & (radius > start_radius + 5.0)
        candidates = np.nonzero(wedge)[0]
        if not len(candidates):
            continue
        far = candidates[np.argsort(-radius[candidates])][:max(1, len(candidates) // 6)]
        node = int(far[s.integer(0, len(far) - 1)])
        route = [node]
        while node in came:
            node = came[node]
            route.append(node)
        line = np.vstack([start_point[None, :], pos[route[::-1]]])
        paths.append(_simplify(line))
    return paths


def _crosses(a: Array, b: Array, parcels: Sequence[Parcel]) -> bool:
    """Whether the straight way from a to b passes through the inside of a parcel."""
    t = np.linspace(0.08, 0.92, 24)[:, None]
    pts = a + (b - a) * t
    for p in parcels:
        x0, z0, x1, z1 = polygon_bounds(p.polygon)
        near = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > z0) & (pts[:, 1] < z1)
        if near.any() and bool(np.any(points_in_polygon(pts[near], p.polygon) & (distance_to_polyline(pts[near], np.vstack([p.polygon, p.polygon[:1]])) > 0.8))):
            return True
    return False


def _simplify(line: Array) -> Array:
    """The polyline without points on a straight run."""
    keep = [0]
    for k in range(1, len(line) - 1):
        a, b, c = line[keep[-1]], line[k], line[k + 1]
        ab, bc = b - a, c - b
        if abs(float(ab[0] * bc[1] - ab[1] * bc[0])) > 1e-6 * max(float(np.hypot(*ab) * np.hypot(*bc)), 1e-9) or float(ab @ bc) < 0:
            keep.append(k)
    keep.append(len(line) - 1)
    return line[keep]
