"""Farmland: parcel allocation, the crop pictures and materials, ground quads, boundaries and furniture, field paths."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openglcontext_towns.farmland import (
    CROPS,
    FieldMap,
    Parcel,
    add_crop_materials,
    allocate_parcels,
    bake_crops,
    field_paths,
    parcel_neighbours,
)
from openglcontext_towns.farmland_alloc import BOUNDARIES
from openglcontext_towns.farmland_crops import HEADLAND, VARIANTS
from openglcontext_towns.farmland_furniture import hedge_run
from openglcontext_towns.geometry import (
    area,
    clip_convex,
    distance_to_polyline,
    points_in_polygon,
    polygon_bounds,
)
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder

CENTRE = (0.0, 0.0)
INNER, OUTER = 110.0, 500.0
VILLAGE = np.array([[120.0 * math.cos(a), 120.0 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)])
ROAD = np.array([[-400.0, 40.0], [-200.0, 10.0], [-100.0, 0.0], [0.0, -30.0], [150.0, -150.0], [400.0, -300.0]])
TARGET = (8000.0, 40000.0)


def allowed(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Ground fields may take: not the lake and not the cliff band."""
    lake = np.hypot(x - 260.0, z + 120.0) < 55.0
    cliff = (np.abs(x * 0.8 + z * 0.6 - 190.0) < 14.0) & (z > -300.0)
    return ~(lake | cliff)


def hill(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return 12.0 * np.exp(-((x + 150.0) ** 2 + (z - 200.0) ** 2) / 90000.0) + 0.02 * x


def flat(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.zeros(np.shape(x))


def triangles(mesh: MeshBuilder) -> np.ndarray:
    prims = [p for p in mesh.mesh().primitives if len(p.indices)]
    if not prims:
        return np.zeros((0, 3, 3))
    return np.concatenate([p.positions[p.indices.reshape(-1, 3)] for p in prims]).astype('f8')


def material_of(mesh: MeshBuilder, name: str) -> np.ndarray:
    return np.concatenate([p.positions[p.indices.reshape(-1, 3)] for p in mesh.mesh().primitives
                           if p.extras['material'] == name and len(p.indices)] or [np.zeros((0, 3))]).astype('f8')


@pytest.fixture(scope='module')
def parcels() -> list[Parcel]:
    return allocate_parcels(CENTRE, INNER, OUTER, seed=7, allowed=allowed, keep_out=[VILLAGE], roads=[ROAD], height=hill)


@pytest.fixture(scope='session')
def crop_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp('crops')
    bake_crops(directory, 512)
    return directory


@pytest.fixture(scope='session')
def farm_library(library: MaterialLibrary, textures: Path) -> MaterialLibrary:
    bake_crops(textures, 512)
    add_crop_materials(library)
    return library


@pytest.fixture(scope='module')
def field_map(parcels: list[Parcel]) -> FieldMap:
    return FieldMap(parcels, 7)


def mesh_for(library: MaterialLibrary) -> MeshBuilder:
    return MeshBuilder({n: library[n] for n in library._materials}, cell=1.0)


def square(side: float, angle: float = 0.0, *, crop: str = 'wheat', name: str = 'p', at: tuple[float, float] = (0.0, 0.0),
           boundary: str = 'hedge', gate: int | None = None) -> Parcel:
    h = side / 2.0
    poly = np.array([[at[0] - h, at[1] - h], [at[0] + h, at[1] - h], [at[0] + h, at[1] + h], [at[0] - h, at[1] + h]])
    return Parcel(name, poly, crop, angle, boundary, gate)


# -- allocation -----------------------------------------------------------------------------------------------------

def test_the_same_seed_gives_the_same_parcels_and_another_seed_others(parcels: list[Parcel]) -> None:
    again = allocate_parcels(CENTRE, INNER, OUTER, seed=7, allowed=allowed, keep_out=[VILLAGE], roads=[ROAD], height=hill)
    assert len(again) == len(parcels)
    for a, b in zip(parcels, again):
        assert a.id == b.id and a.crop == b.crop and a.boundary == b.boundary and a.gate == b.gate
        assert np.array_equal(a.polygon, b.polygon) and a.angle == b.angle
    other = allocate_parcels(CENTRE, INNER, OUTER, seed=8, allowed=allowed, keep_out=[VILLAGE], roads=[ROAD], height=hill)
    assert len(other) != len(parcels) or not all(np.array_equal(a.polygon, b.polygon) for a, b in zip(parcels, other))


def test_no_parcel_overlaps_another_or_the_village(parcels: list[Parcel]) -> None:
    assert len(parcels) >= 20
    worst = 0.0
    for i, a in enumerate(parcels):
        assert abs(area(clip_convex(a.polygon, VILLAGE))) < 1.0, a.id
        for b in parcels[i + 1:]:
            ba, bb = polygon_bounds(a.polygon), polygon_bounds(b.polygon)
            if ba[0] > bb[2] or bb[0] > ba[2] or ba[1] > bb[3] or bb[1] > ba[3]:
                continue
            clipped = clip_convex(a.polygon, b.polygon)
            worst = max(worst, abs(area(clipped)) if len(clipped) >= 3 else 0.0)
    assert worst < 1.0


def grid_in(poly: np.ndarray, step: float) -> np.ndarray:
    x0, z0, x1, z1 = polygon_bounds(poly)
    gx, gz = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step))
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    return pts[points_in_polygon(pts, poly)]


def test_parcels_stand_on_allowed_ground_inside_the_ring_and_clear_of_the_road(parcels: list[Parcel]) -> None:
    total = good = 0
    for p in parcels:
        pts = np.vstack([grid_in(p.polygon, 5.0), p.polygon])
        ok = allowed(pts[:, 0], pts[:, 1])
        r = np.hypot(pts[:, 0], pts[:, 1])
        total += len(pts)
        good += int(np.sum(ok & (r >= INNER - 0.5) & (r <= OUTER + 0.5)))
        assert float(distance_to_polyline(pts, ROAD).min()) >= 6.0, p.id
    assert good / total >= 0.98


def test_the_ring_is_filled(parcels: list[Parcel]) -> None:
    axis = np.arange(-OUTER, OUTER, 5.0) + 2.5
    gx, gz = np.meshgrid(axis, axis)
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    r = np.hypot(pts[:, 0], pts[:, 1])
    ok = (r >= INNER) & (r <= OUTER) & allowed(pts[:, 0], pts[:, 1]) & ~points_in_polygon(pts, VILLAGE)
    ok &= distance_to_polyline(pts, ROAD) >= 7.0
    ring = float(ok.sum()) * 25.0
    fields = sum(abs(area(p.polygon)) for p in parcels)
    assert fields / ring >= 0.55


def test_parcel_areas_and_their_variety(parcels: list[Parcel]) -> None:
    areas = np.array([abs(area(p.polygon)) for p in parcels])
    assert areas.min() >= 3000.0 and areas.max() <= 60000.0
    assert TARGET[0] <= areas.mean() <= TARGET[1]
    # long strips near the village, larger and squarer enclosures outside
    def aspect(p: Parcel) -> float:
        c = p.polygon - p.polygon.mean(axis=0)
        values = np.linalg.eigvalsh(c.T @ c)
        return float(math.sqrt(values[1] / max(values[0], 1e-9)))
    radius = np.array([np.hypot(*p.polygon.mean(axis=0)) for p in parcels])
    near = [a for a, r in zip(areas, radius) if r < 280.0]
    far = [a for a, r in zip(areas, radius) if r >= 380.0]
    assert np.mean(far) > 1.3 * np.mean(near)
    assert max(aspect(p) for p, r in zip(parcels, radius) if r < 300.0) >= 2.0


def steep(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """A hillside rising 0.15 toward +x and 0.1 toward +z: a slope of 12 degrees."""
    return 0.15 * x + 0.1 * z


def test_rows_run_along_the_contours_on_a_slope_and_along_the_longest_side_on_the_flat() -> None:
    on_slope = allocate_parcels(CENTRE, INNER, OUTER, seed=7, allowed=allowed, keep_out=[VILLAGE], roads=[ROAD], height=steep)
    fall = np.array([0.15, 0.1])
    assert len(on_slope) > 20
    for p in on_slope:
        rows = np.array([math.cos(p.angle), math.sin(p.angle)])
        assert abs(float(rows @ fall)) < 1e-6 * float(np.hypot(*fall)), p.id
    level = allocate_parcels(CENTRE, INNER, OUTER, seed=7, allowed=allowed, keep_out=[VILLAGE], roads=[ROAD], height=flat)
    for p in level:
        edges = np.roll(p.polygon, -1, axis=0) - p.polygon
        longest = edges[int(np.argmax(np.hypot(*edges.T)))]
        c = p.polygon - p.polygon.mean(axis=0)
        axis = np.linalg.eigh(c.T @ c)[1][:, 1]
        rows = np.array([math.cos(p.angle), math.sin(p.angle)])
        along = max(abs(float(rows @ longest)) / float(np.hypot(*longest)), abs(float(rows @ axis)))
        assert along > 0.999, p.id


def test_each_edge_of_a_parcel_has_a_style_and_the_mix_is_varied(parcels: list[Parcel]) -> None:
    assert all(p.edges is not None and len(p.edges) == len(p.polygon) and set(p.edges) <= set(BOUNDARIES) for p in parcels)
    seen = {style for p in parcels for style in p.edges or ()}
    assert seen == set(BOUNDARIES)
    assert any(p.boundary == 'open' and set(p.edges or ()) == {'open'} for p in parcels)


def test_a_walled_parcel_is_walled_on_most_edges_and_a_hedged_one_hedged() -> None:
    from openglcontext_towns.farmland_alloc import EDGE_STYLES
    for style, weights in EDGE_STYLES.items():
        assert math.isclose(sum(weights), 1.0, abs_tol=1e-9)
        assert max(zip(weights, BOUNDARIES))[1] == style


def test_neighbours_do_not_share_an_arable_crop(parcels: list[Parcel]) -> None:
    links = parcel_neighbours(parcels)
    assert sum(len(n) for n in links) > 40
    for i, neighbours in enumerate(links):
        for j in neighbours:
            if parcels[i].crop == parcels[j].crop:
                assert parcels[i].crop == 'pasture', (parcels[i].id, parcels[j].id, parcels[i].crop)


def test_crops_follow_the_rotation_and_distance(parcels: list[Parcel]) -> None:
    kinds = set()
    for seed in (1, 2, 3):
        kinds |= {p.crop for p in allocate_parcels(CENTRE, INNER, OUTER, seed=seed, allowed=allowed, keep_out=[VILLAGE], roads=[ROAD], height=hill)}
    assert len(kinds) >= 9 and kinds <= set(CROPS)
    radius = {p.id: float(np.hypot(*p.polygon.mean(axis=0))) for p in parcels}
    near = [p for p in parcels if radius[p.id] < INNER + 0.35 * (OUTER - INNER)]
    far = [p for p in parcels if radius[p.id] > INNER + 0.8 * (OUTER - INNER)]
    grass = ('pasture', 'meadow')
    assert sum(p.crop not in grass for p in near) / len(near) >= 0.6
    assert sum(p.crop in grass for p in far) / len(far) >= 0.8


def test_boundaries_and_gates(parcels: list[Parcel]) -> None:
    assert {p.boundary for p in parcels} >= {'hedge', 'wall'}
    assert all(p.boundary in ('hedge', 'wall', 'fence', 'open') for p in parcels)
    gated = [p for p in parcels if p.gate is not None]
    assert len(gated) >= 0.6 * len(parcels)
    for p in gated:
        a, b = p.polygon[p.gate], p.polygon[(p.gate + 1) % len(p.polygon)]
        assert 0 <= p.gate < len(p.polygon) and float(np.hypot(*(b - a))) >= 8.0 and p.boundary != 'open'
        assert area(p.polygon) > 0.0 and 0.0 <= p.angle < math.pi


# -- the map ----------------------------------------------------------------------------------------------------------

def test_covers_agrees_with_parcel_membership(field_map: FieldMap, parcels: list[Parcel]) -> None:
    rng = np.random.default_rng(3)
    x, z = rng.uniform(-520, 520, 3000), rng.uniform(-520, 520, 3000)
    index = field_map.parcel_at(x, z)
    assert np.array_equal(field_map.covers(x, z), index >= 0)
    for k in np.nonzero(index >= 0)[0][:200]:
        assert points_in_polygon(np.array([[x[k], z[k]]]), parcels[index[k]].polygon)[0]
    for k in np.nonzero(index < 0)[0][:200]:
        assert not any(points_in_polygon(np.array([[x[k], z[k]]]), p.polygon)[0] for p in parcels)
    centroids = np.array([p.polygon.mean(axis=0) for p in parcels])
    assert np.array_equal(field_map.parcel_at(centroids[:, 0], centroids[:, 1]), np.arange(len(parcels)))
    assert field_map.parcel_at(np.zeros((3, 4)), np.zeros((3, 4))).shape == (3, 4)
    assert int(field_map.parcel_at(0.0, 0.0)) == -1 and not bool(field_map.covers(0.0, 0.0))


def test_material_at_names_headland_strips_and_crops(field_map: FieldMap, parcels: list[Parcel], farm_library: MaterialLibrary) -> None:
    rng = np.random.default_rng(4)
    x, z = rng.uniform(-520, 520, 4000), rng.uniform(-520, 520, 4000)
    names = field_map.material_at(x, z)
    index = field_map.parcel_at(x, z)
    assert ((names == '') == (index < 0)).all()
    assert all(n in farm_library for n in set(names.tolist()) - {''})
    assert HEADLAND in names and any(n.startswith('crop_wheat_') or n.startswith('crop_barley_') for n in names)
    for k in np.nonzero(index >= 0)[0][:600]:
        d = float(distance_to_polyline(np.array([[x[k], z[k]]]), np.vstack([parcels[index[k]].polygon, parcels[index[k]].polygon[:1]]))[0])
        assert (names[k] == HEADLAND) == (d < 3.0)


def test_neighbouring_strips_take_different_colour_variants() -> None:
    fm = FieldMap([square(120.0, 0.0)], 1)
    z = np.arange(-40.0, 40.0, 0.5)
    names = fm.material_at(np.zeros_like(z), z)
    runs, widths = [names[0]], [0.0]
    for n in names:
        if n != runs[-1]:
            runs.append(n)
            widths.append(0.0)
        widths[-1] += 0.5
    assert len(runs) >= 6
    assert all(a != b for a, b in zip(runs, runs[1:]))
    assert all(abs(w - 11.0) < 1.0 for w in widths[1:-1])


# -- ground ---------------------------------------------------------------------------------------------------------

def footprint(tris: np.ndarray) -> float:
    """The area the triangles cover seen from above, square metres."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])).sum() / 2.0)


def outline_edges(tris: np.ndarray) -> np.ndarray:
    """The edges (n, 2, 2) in (x, z) that belong to one triangle only, after welding vertices that lie within a millimetre."""
    keys = np.round(tris[:, :, [0, 2]] * 1000.0).astype(np.int64)
    counts: dict[tuple, int] = {}
    for tri in keys:
        for k in range(3):
            edge = tuple(sorted((tuple(tri[k]), tuple(tri[(k + 1) % 3]))))
            counts[edge] = counts.get(edge, 0) + 1
    return np.array([edge for edge, n in counts.items() if n == 1], dtype='f8').reshape(-1, 2, 2) / 1000.0


def test_ground_fills_each_parcel_exactly_above_the_terrain_and_facing_up(field_map: FieldMap, parcels: list[Parcel], farm_library: MaterialLibrary) -> None:
    bounds = (-192.0, 128.0, -128.0, 192.0)
    mesh = mesh_for(farm_library)
    FieldMap(parcels, 7, wobble=0.0).ground(mesh, bounds, hill)
    tris = triangles(mesh)
    box = np.array([[bounds[0], bounds[1]], [bounds[2], bounds[1]], [bounds[2], bounds[3]], [bounds[0], bounds[3]]])
    expected = sum(abs(area(clip_convex(p.polygon, box))) for p in parcels if len(clip_convex(p.polygon, box)) >= 3)
    assert expected > 1000.0
    assert math.isclose(footprint(tris), expected, rel_tol=1e-6)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    assert (normals[:, 1] > 0).all()
    ground = hill(tris[:, :, 0], tris[:, :, 2])
    assert (tris[:, :, 1] >= ground - 1e-6).all()
    assert (tris[:, :, 1] - ground).max() < 0.1
    low, high = (tris[:, :, 0].min(), tris[:, :, 0].max()), (tris[:, :, 2].min(), tris[:, :, 2].max())
    assert low[0] >= bounds[0] - 1e-6 and high[1] <= bounds[3] + 1e-6


@pytest.mark.parametrize('cell', [2.0, 8.0])
def test_the_edge_of_a_field_is_its_outline_and_not_a_step_of_the_cells(cell: float, farm_library: MaterialLibrary) -> None:
    polygon = np.array([[-40.0, -30.0], [38.0, -42.0], [52.0, 14.0], [10.0, 47.0], [-31.0, 21.0]])
    parcel = Parcel('p', polygon, 'wheat', 0.3, 'hedge', None)
    ring = np.vstack([polygon, polygon[:1]])
    # with the headland and the strips drawn, no vertex lies outside the outline
    dressed = mesh_for(farm_library)
    FieldMap([parcel], 3, wobble=0.0).ground(dressed, (-64.0, -64.0, 64.0, 64.0), flat, cell=cell)
    verts = triangles(dressed)[:, :, [0, 2]].reshape(-1, 2)
    assert (points_in_polygon(verts, polygon) | (distance_to_polyline(verts, ring) < 0.05)).all()
    assert math.isclose(footprint(triangles(dressed)), abs(area(polygon)), rel_tol=1e-6)
    # with one strip and no headland the surface's own edge is the outline
    fm = FieldMap([parcel], 3, headland=0.0, strip=1000.0, wobble=0.0)
    mesh = mesh_for(farm_library)
    fm.ground(mesh, (-64.0, -64.0, 64.0, 64.0), flat, cell=cell)
    tris = triangles(mesh)
    assert math.isclose(footprint(tris), abs(area(polygon)), rel_tol=1e-6)
    edges = outline_edges(tris)
    ends = edges.reshape(-1, 2)
    assert float(distance_to_polyline(ends, ring).max()) < 0.05
    middles = edges.mean(axis=1)
    assert float(distance_to_polyline(middles, ring).max()) < 0.05
    length = float(np.hypot(*(edges[:, 1] - edges[:, 0]).T).sum())
    assert math.isclose(length, float(np.hypot(*(np.roll(polygon, -1, axis=0) - polygon).T).sum()), rel_tol=1e-3)
    direction = edges[:, 1] - edges[:, 0]
    slanted = np.abs(direction[:, 0] * direction[:, 1]) > 0.05 * (direction ** 2).sum(axis=1)
    assert slanted.sum() >= 4                         # slanted edges, not the horizontal and vertical steps of a lattice


def test_a_field_edge_bends_and_the_surface_ends_on_the_bent_outline(farm_library: MaterialLibrary) -> None:
    polygon = np.array([[-40.0, -30.0], [38.0, -42.0], [52.0, 14.0], [10.0, 47.0], [-31.0, 21.0]])
    parcel = Parcel('p', polygon, 'wheat', 0.3, 'hedge', None)
    fm = FieldMap([parcel], 3, headland=0.0, strip=1000.0, wobble=2.0)
    mesh = mesh_for(farm_library)
    fm.ground(mesh, (-64.0, -64.0, 64.0, 64.0), flat, cell=1.0)
    tris = triangles(mesh)
    outline = fm.outline(0)
    straight = np.vstack([polygon, polygon[:1]])
    # the drawn outline strays from the straight edge by up to the wobble and by metres along some stretch
    stray = distance_to_polyline(outline, straight)
    assert 0.8 < float(stray.max()) <= 2.0 * 1.45 and float(np.median(stray)) > 0.1
    edges = outline_edges(tris)
    assert float(distance_to_polyline(edges.reshape(-1, 2), outline).max()) < 0.05
    assert float(distance_to_polyline(edges.mean(axis=1), outline).max()) < 0.05
    assert math.isclose(footprint(tris), abs(area(outline[:-1])), rel_tol=2e-3)


def test_the_hedges_and_walls_bend_with_the_fields(farm_library: MaterialLibrary) -> None:
    polygon = np.array([[0.0, 0.0], [120.0, 0.0], [120.0, 90.0], [0.0, 90.0]])
    parcel = Parcel('p', polygon, 'wheat', 0.0, 'hedge', None, ('hedge', 'wall', 'fence', 'hedge'))
    mesh = mesh_for(farm_library)
    fm = FieldMap([parcel], 3, wobble=2.0)
    fm.furniture(mesh, (-20.0, -20.0, 140.0, 110.0), flat, detail=0)
    hedge = material_of(mesh, 'hedge')
    crown = hedge[(hedge[:, :, 2] < 6.0).all(axis=1) & (hedge[:, :, 1] > 1.2).all(axis=1)].reshape(-1, 3)
    drawn = fm.outline(0)
    centres = crown[:, [0, 2]]
    assert len(centres) > 20
    assert float(distance_to_polyline(centres, drawn).max()) < 0.9         # on the bent line, within a hedge's half width
    assert float(np.ptp(centres[:, 1])) > 0.8                              # and it is not the straight one


def test_cells_wholly_inside_a_parcel_are_found(field_map: FieldMap) -> None:
    xs = np.arange(-192.0, -128.0 + 1.0, 4.0)
    zs = np.arange(128.0, 192.0 + 1.0, 4.0)
    whole = field_map.whole_cells(xs, zs)
    assert (whole <= FieldMap(field_map.parcels, 7, wobble=0.0).whole_cells(xs, zs)).all()
    assert whole.shape == (len(zs) - 1, len(xs) - 1) and whole.any() and not whole.all()
    j, i = np.nonzero(whole)
    for jj, ii in zip(j[::7], i[::7]):
        corners = np.array([[xs[ii], zs[jj]], [xs[ii + 1], zs[jj]], [xs[ii + 1], zs[jj + 1]], [xs[ii], zs[jj + 1]]])
        index = field_map.parcel_at(corners[:, 0], corners[:, 1])
        assert index[0] >= 0 and (index == index[0]).all()


def test_neighbouring_tiles_share_no_cell_and_leave_none_out(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    whole, left, right = mesh_for(farm_library), mesh_for(farm_library), mesh_for(farm_library)
    field_map.ground(whole, (-192.0, 128.0, -64.0, 192.0), hill, cell=3.0)
    field_map.ground(left, (-192.0, 128.0, -128.0, 192.0), hill, cell=3.0)
    field_map.ground(right, (-128.0, 128.0, -64.0, 192.0), hill, cell=3.0)
    assert len(triangles(left)) + len(triangles(right)) == len(triangles(whole)) > 0


def test_ground_uvs_turn_so_rows_run_along_the_parcel_angle(farm_library: MaterialLibrary) -> None:
    angle = 0.6
    fm = FieldMap([square(120.0, angle)], 1, wobble=0.0)
    mesh = mesh_for(farm_library)
    fm.ground(mesh, (-20.0, -20.0, 20.0, 20.0), flat)
    prim = next(p for p in mesh.mesh().primitives if len(p.indices) and p.extras['material'].startswith('crop_wheat'))
    xz = prim.positions[:, [0, 2]].astype('f8')
    design = np.hstack([xz, np.ones((len(xz), 1))])
    u_fit = np.linalg.lstsq(design, prim.texcoords[:, 0].astype('f8'), rcond=None)[0]
    v_fit = np.linalg.lstsq(design, prim.texcoords[:, 1].astype('f8'), rcond=None)[0]
    scale = farm_library['crop_wheat_a'].scale
    assert abs(math.atan2(u_fit[1], u_fit[0]) - angle) < 0.05            # u grows along the rows
    assert abs(float(np.hypot(u_fit[0], u_fit[1])) * scale - 1.0) < 0.01  # one tile every `scale` metres
    assert abs(float(u_fit[0] * v_fit[0] + u_fit[1] * v_fit[1])) < 1e-3   # v grows square to u


def test_a_mesh_without_the_materials_asks_for_a_library(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    bare = MeshBuilder({}, cell=1.0)
    with pytest.raises(KeyError):
        field_map.ground(bare, (-192.0, 128.0, -128.0, 192.0), hill)
    field_map.ground(bare, (-192.0, 128.0, -128.0, 192.0), hill, library=farm_library)
    assert bare.triangle_count() > 0


def test_ground_of_a_tile_is_quick(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    import time
    mesh = mesh_for(farm_library)
    start = time.perf_counter()
    field_map.ground(mesh, (-192.0, 128.0, -128.0, 192.0), hill)
    assert time.perf_counter() - start < 0.5


# -- crop pictures and materials ----------------------------------------------------------------------------------------

def test_ten_crops_each_a_look_of_its_own() -> None:
    assert {'wheat', 'barley', 'oats', 'beans', 'flax', 'ploughed', 'stubble', 'fallow', 'pasture', 'meadow'} <= set(CROPS)
    assert all(c.name == k and c.material == 'crop_' + k and c.season_height >= 0.0 for k, c in CROPS.items())


def test_every_crop_has_its_three_maps_and_a_varied_coloured_picture(crop_dir: Path) -> None:
    means = {}
    for name in [*CROPS, HEADLAND]:
        stem = 'crop_' + name
        for kind in ('diff', 'nor_gl', 'arm'):
            assert (crop_dir / ('%s_%s.jpg' % (stem, kind))).exists(), (stem, kind)
        diff = np.asarray(Image.open(crop_dir / (stem + '_diff.jpg')).convert('RGB'), dtype='f8')
        assert diff.shape == (512, 512, 3)
        grey = diff.mean(axis=2)
        assert grey.std() > 12.0, name
        mean = diff.reshape(-1, 3).mean(axis=0)
        assert (mean.max() - mean.min()) / mean.max() > 0.12, name
        means[name] = mean
        if name in CROPS:
            assert float(np.linalg.norm(mean - np.array(CROPS[name].colour))) < 8.0, name
        nor = np.asarray(Image.open(crop_dir / (stem + '_nor_gl.jpg')), dtype='f8')
        assert nor[..., 2].mean() > 200.0 and 118.0 < nor[..., 0].mean() < 138.0
        arm = np.asarray(Image.open(crop_dir / (stem + '_arm.jpg')), dtype='f8')
        assert arm[..., 2].mean() < 3.0 and 200.0 < arm[..., 1].mean() < 255.0       # no metal, rough
    names = list(CROPS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert float(np.linalg.norm(means[a] - means[b])) > 12.0, (a, b)


def test_the_pictures_repeat_without_a_seam(crop_dir: Path) -> None:
    for name in ('wheat', 'ploughed', 'meadow'):
        image = np.asarray(Image.open(crop_dir / ('crop_%s_diff.jpg' % name)).convert('L'), dtype='f8')
        inner_x = np.abs(np.diff(image, axis=1)).mean()
        inner_y = np.abs(np.diff(image, axis=0)).mean()
        assert np.abs(image[:, 0] - image[:, -1]).mean() < 1.5 * inner_x + 1.0, name
        assert np.abs(image[0] - image[-1]).mean() < 1.5 * inner_y + 1.0, name


def test_baking_twice_keeps_the_files(crop_dir: Path) -> None:
    target = crop_dir / 'crop_wheat_diff.jpg'
    before = target.stat().st_mtime_ns
    bake_crops(crop_dir, 512)
    assert target.stat().st_mtime_ns == before


def test_the_hedge_has_a_picture_of_leaves_with_gaps_and_blossom(crop_dir: Path) -> None:
    for kind in ('diff', 'nor_gl', 'arm'):
        assert (crop_dir / ('crop_hedge_%s.jpg' % kind)).exists()
    diff = np.asarray(Image.open(crop_dir / 'crop_hedge_diff.jpg').convert('RGB'), dtype='f8')
    green = diff[..., 1] - 0.5 * (diff[..., 0] + diff[..., 2])
    assert green.mean() > 15.0 and diff.mean(axis=2).std() > 15.0
    assert (diff.mean(axis=2) < 30.0).mean() > 0.01           # dark gaps between the clumps
    assert (diff.min(axis=2) > 170.0).mean() > 0.0005         # a little white blossom


def test_pictures_drawn_by_another_size_or_version_are_drawn_again(tmp_path: Path) -> None:
    bake_crops(tmp_path, 64)
    target = tmp_path / 'crop_wheat_diff.jpg'
    first = target.stat().st_mtime_ns
    bake_crops(tmp_path, 64)
    assert target.stat().st_mtime_ns == first
    bake_crops(tmp_path, 96)
    assert target.stat().st_mtime_ns > first and Image.open(target).size == (96, 96)
    (tmp_path / 'crop_pictures.stamp').write_text('0 96\n')
    again = target.stat().st_mtime_ns
    bake_crops(tmp_path, 96)
    assert target.stat().st_mtime_ns > again


def test_a_row_crop_has_bands_of_passes_that_survive_blurring(crop_dir: Path) -> None:
    image = np.asarray(Image.open(crop_dir / 'crop_wheat_diff.jpg').convert('L'), dtype='f8')
    rows = image.mean(axis=1)
    smooth = np.convolve(np.tile(rows, 3), np.ones(24) / 24.0, mode='same')[len(rows):2 * len(rows)]
    spectrum = np.abs(np.fft.rfft(smooth - smooth.mean()))
    assert int(np.argmax(spectrum[1:20])) + 1 == 3             # three passes of the drill across the picture's height


def test_crop_materials_are_registered_with_their_textures(farm_library: MaterialLibrary) -> None:
    for crop in CROPS.values():
        base = farm_library[crop.material]
        assert base.texture == crop.material and base.scale == crop.tile and base.metallic == 0.0
        for variant in VARIANTS:
            m = farm_library['%s_%s' % (crop.material, variant)]
            assert m.texture == crop.material and m.scale == crop.tile and m.roughness > 0.9
        assert (farm_library.textures / (crop.material + '_diff.jpg')).exists()
    assert farm_library[HEADLAND].texture == 'crop_headland'
    assert farm_library['hedge'].texture == 'crop_hedge' and farm_library['hedge'].scale == 2.0
    tints = {farm_library['crop_wheat_%s' % v].tint for v in VARIANTS}
    assert len(tints) == len(VARIANTS)


# -- paths ----------------------------------------------------------------------------------------------------------

def test_field_paths_leave_the_gate_along_the_boundaries_and_end_farther_out(parcels: list[Parcel]) -> None:
    gate_point = (0.0, -100.0)
    paths = field_paths(parcels, CENTRE, gate_point, seed=3)
    assert 4 <= len(paths) <= 6
    start_radius = math.hypot(*gate_point)
    rings = [np.vstack([p.polygon, p.polygon[:1]]) for p in parcels]
    for line in paths:
        assert line.shape[1] == 2 and len(line) >= 2
        assert np.allclose(line[0], gate_point)
        assert float(np.hypot(*line[-1])) > start_radius + 100.0
        steps = np.hypot(*np.diff(line, axis=0).T)
        assert (steps > 0.5).all()
        for a, b in zip(line[1:-1], line[2:]):                       # between corners the way keeps to a boundary
            mid = ((a + b) / 2.0)[None, :]
            assert min(float(distance_to_polyline(mid, ring)[0]) for ring in rings) < 1.5
        corner = line[1:]
        assert all(min(float(distance_to_polyline(c[None, :], ring)[0]) for ring in rings) < 1.5 for c in corner)
    ends = {tuple(np.round(p[-1], 0)) for p in paths}
    assert len(ends) >= 3
    assert paths and all(np.array_equal(a, b) for a, b in zip(paths, field_paths(parcels, CENTRE, gate_point, seed=3)))


def test_field_paths_of_no_parcels_are_none() -> None:
    assert field_paths([], CENTRE, (0.0, -100.0), seed=1) == []


# -- furniture ------------------------------------------------------------------------------------------------------

def test_a_hedge_costs_under_a_thousand_triangles_in_forty_metres(farm_library: MaterialLibrary) -> None:
    for detail, limit in ((0, 1000), (1, 700), (2, 100)):
        mesh = mesh_for(farm_library)
        a, b = np.array([0.0, 0.0]), np.array([39.0, 0.0])
        keep = np.ones(13, dtype=bool)
        hedge_run(mesh, flat, a, b, keep, 5, detail)
        assert 0 < mesh.triangle_count() < limit, detail


def test_a_hedge_follows_the_ground_and_stands_a_metre_and_a_half_or_more(farm_library: MaterialLibrary) -> None:
    def slope(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 0.2 * x
    mesh = mesh_for(farm_library)
    hedge_run(mesh, slope, np.array([0.0, 0.0]), np.array([30.0, 0.0]), np.ones(10, dtype=bool), 3, 1)
    tris = triangles(mesh)
    rise = tris[:, :, 1] - slope(tris[:, :, 0], tris[:, :, 2])
    assert rise.min() > -0.3 and rise.max() > 1.4
    assert np.abs(rise[tris[:, :, 1] - slope(tris[:, :, 0], tris[:, :, 2]) < 0.5]).max() < 0.5
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    top = tris[:, :, 1].mean(axis=1) > 0.2 * tris[:, :, 0].mean(axis=1) + 1.4
    assert (normals[top, 1] > 0).mean() > 0.9                       # the crown faces up


def test_furniture_stands_on_the_ground_and_costs_a_bounded_tile(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    worst = 0
    for bounds in ((64.0, -320.0, 128.0, -256.0), (-192.0, 128.0, -128.0, 192.0), (-320.0, -256.0, -256.0, -192.0), (-128.0, -320.0, -64.0, -256.0)):
        mesh = mesh_for(farm_library)
        field_map.furniture(mesh, bounds, hill, detail=0, stream_seed=1)
        tris = triangles(mesh)
        worst = max(worst, len(tris))
        if len(tris):
            rise = tris[:, :, 1] - hill(tris[:, :, 0], tris[:, :, 2])
            assert rise.min() > -0.6
    assert 0 < worst < 40000


def test_furniture_is_deterministic(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    bounds = (-320.0, -256.0, -192.0, -128.0)
    first, second = mesh_for(farm_library), mesh_for(farm_library)
    field_map.furniture(first, bounds, hill, detail=0, stream_seed=2)
    field_map.furniture(second, bounds, hill, detail=0, stream_seed=2)
    assert np.array_equal(triangles(first), triangles(second))


def test_nothing_is_built_where_clear_says_no(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    bounds = (-448.0, -192.0, -64.0, 192.0)
    open_mesh = mesh_for(farm_library)
    field_map.furniture(open_mesh, bounds, hill, detail=0)
    assert open_mesh.triangle_count() > 1000
    shut = mesh_for(farm_library)
    field_map.furniture(shut, bounds, hill, detail=0, clear=lambda x, z: True)
    assert shut.triangle_count() == 0
    # a disc kept clear: nothing is built near its middle, and the rest is still built
    tris = triangles(open_mesh)
    centre = tris[len(tris) // 2].mean(axis=0)
    middle = (float(centre[0]), float(centre[2]))
    kept = mesh_for(farm_library)
    field_map.furniture(kept, bounds, hill, detail=0, clear=lambda x, z: math.hypot(x - middle[0], z - middle[1]) < 25.0)
    after = triangles(kept)
    assert 0 < len(after) < len(tris)
    assert np.hypot(after.mean(axis=1)[:, 0] - middle[0], after.mean(axis=1)[:, 2] - middle[1]).min() > 25.0 - 8.0


def test_far_detail_builds_far_less(field_map: FieldMap, farm_library: MaterialLibrary) -> None:
    bounds = (-448.0, -192.0, -64.0, 192.0)
    counts = []
    for detail in (0, 1, 2):
        mesh = mesh_for(farm_library)
        field_map.furniture(mesh, bounds, hill, detail=detail)
        counts.append(mesh.triangle_count())
    assert counts[0] > counts[1] > counts[2] >= 0
    assert counts[2] < 0.1 * counts[0]


def test_a_gate_leaves_a_gap_in_a_hedge_with_posts_and_a_gate(farm_library: MaterialLibrary) -> None:
    fm = FieldMap([square(60.0, 0.0, gate=2)], 1)
    mesh = mesh_for(farm_library)
    fm.furniture(mesh, (-100.0, -100.0, 100.0, 100.0), flat, detail=0)
    hedge = material_of(mesh, 'hedge')
    on_edge = hedge[(np.abs(hedge[:, :, 2] - 30.0) < 2.0).all(axis=1)]         # the edge at z = +30 is edge 2
    xs = np.sort(on_edge[:, :, 0].ravel())
    assert np.diff(xs).max() > 3.0                                            # a break in the hedge as wide as a gate
    assert len(material_of(mesh, 'oak_dark')) > 0                             # the posts
    solid = hedge[(np.abs(hedge[:, :, 2] + 30.0) < 2.0).all(axis=1)]            # the ungated edge at z = -30 has no break
    assert np.diff(np.sort(solid[:, :, 0].ravel())).max() < 3.5


def test_fields_carry_stooks_ricks_and_ploughs(farm_library: MaterialLibrary) -> None:
    def build(crop: str) -> MeshBuilder:
        ps = [square(120.0, 0.3, crop=crop, name='%s%d' % (crop, k), at=(k * 130.0, 0.0), boundary='open') for k in range(8)]
        mesh = mesh_for(farm_library)
        FieldMap(ps, 5).furniture(mesh, (-100.0, -100.0, 1100.0, 100.0), flat, detail=0)
        return mesh
    assert len(material_of(build('stubble'), 'hay')) > 0
    assert len(material_of(build('wheat'), 'hay')) > 0
    assert len(material_of(build('meadow'), 'hay')) > 0
    plough = material_of(build('ploughed'), 'oak_weathered')
    assert len(plough) > 0
    assert len(material_of(build('pasture'), 'hay')) == 0 and len(material_of(build('pasture'), 'oak_weathered')) == 0
    # stooks keep to the field and off the headland
    mesh = build('stubble')
    hay = material_of(mesh, 'hay')
    fm = FieldMap([square(120.0, 0.3, crop='stubble', name='stubble%d' % k, at=(k * 130.0, 0.0), boundary='open') for k in range(8)], 5)
    inside = fm.parcel_at(hay[:, :, 0].mean(axis=1), hay[:, :, 2].mean(axis=1))
    assert (inside >= 0).all()
