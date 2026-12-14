"""The hero town's ground as built: it follows the terrain in every band and keeps its relief, and a field's surface ends on its outline."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from openglcontext_towns.farmland import FieldMap
from openglcontext_towns.geometry import area, distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.layout import HeroLayout, build_layout
from openglcontext_towns.herotown.town import FIELD_LIFT, GROUND_CELL, HeroGeometry, HeroTown, hero_materials
from openglcontext_towns.meshbuilder import MeshBuilder

#: A stretch of land east of the village with fields and meadow in it and no building.
BOUNDS = (160.0, 120.0, 400.0, 360.0)
GROUND = ('grass', 'crop_', 'headland')


@pytest.fixture(scope='module')
def layout() -> HeroLayout:
    return build_layout(7)


@pytest.fixture(scope='module')
def geometry(textures: Path, layout: HeroLayout) -> HeroGeometry:
    library, trees = hero_materials(textures, crop_size=64)
    return HeroGeometry(HeroTown(layout), library, trees)


def land(geometry: HeroGeometry, detail: int, bounds: tuple[float, float, float, float] = BOUNDS) -> np.ndarray:
    """The triangles (n, 3, 3) of the ground of ``bounds`` at ``detail``."""
    mesh = MeshBuilder(geometry._materials, cell=40.0)
    geometry.land(mesh, bounds, detail)
    out = [p.positions[p.indices.reshape(-1, 3)] for p in mesh.mesh().primitives if p.extras['material'].startswith(GROUND) and len(p.indices)]
    return np.concatenate(out).astype('f8')


@pytest.mark.parametrize('detail', [0, 1, 2])
def test_the_ground_lies_on_the_terrain_at_every_vertex_and_between(geometry: HeroGeometry, layout: HeroLayout, detail: int) -> None:
    tris = land(geometry, detail)
    height = layout.site.terrain.height
    assert len(tris) > 200
    vertices = tris.reshape(-1, 3)
    error = vertices[:, 1] - height(vertices[:, 0], vertices[:, 2])
    assert error.min() > -0.04 and error.max() < FIELD_LIFT[detail] + 0.01
    # a point inside a triangle, at random weights, against the terrain under it
    rng = np.random.default_rng(detail)
    pick = tris[rng.integers(0, len(tris), 3000)]
    w = rng.dirichlet([1.0, 1.0, 1.0], 3000)
    point = np.einsum('nk,nkj->nj', w, pick)
    between = point[:, 1] - height(point[:, 0], point[:, 2])
    assert between.min() > -0.2 and between.max() < FIELD_LIFT[detail] + 0.12


@pytest.mark.parametrize('detail', [0, 1, 2])
def test_the_ground_keeps_the_relief_of_the_land(geometry: HeroGeometry, layout: HeroLayout, detail: int) -> None:
    tris = land(geometry, detail)
    height = layout.site.terrain.height
    xs = np.arange(BOUNDS[0], BOUNDS[2], 2.0)
    zs = np.arange(BOUNDS[1], BOUNDS[3], 2.0)
    gx, gz = np.meshgrid(xs, zs)
    truth = height(gx, gz)
    drawn = tris.reshape(-1, 3)[:, 1]
    assert truth.max() - truth.min() > 5.0
    assert abs(float(np.ptp(drawn)) - float(np.ptp(truth))) < 0.2 * float(np.ptp(truth))
    assert abs(float(drawn.std()) - float(truth.std())) < 0.2 * float(truth.std())


@pytest.mark.parametrize('detail', [0, 1, 2])
def test_no_ground_is_left_between_a_field_and_the_meadow(geometry: HeroGeometry, layout: HeroLayout, detail: int) -> None:
    """Seen from above, the ground of a tile has no hole: every point of the tile is under a triangle."""
    bounds = (200.0, 152.0, 280.0, 232.0)
    tris = land(geometry, detail, bounds)
    rng = np.random.default_rng(5)
    # the field's surface is drawn bent by up to the wobble, so the margin of a tile is drawn by the tile beside it
    px, pz = rng.uniform(bounds[0] + 3.0, bounds[2] - 3.0, 1500), rng.uniform(bounds[1] + 3.0, bounds[3] - 3.0, 1500)
    covered = np.zeros(len(px), dtype=bool)
    a, b, c = tris[:, 0][:, [0, 2]], tris[:, 1][:, [0, 2]], tris[:, 2][:, [0, 2]]
    for k in range(len(px)):
        p = np.array([px[k], pz[k]])
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        s = ((p[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[1] - a[:, 1])) / d
        t = ((b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (p[0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
        covered[k] = bool(np.any((s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)))
    assert covered.all()


def test_a_field_surface_ends_on_its_outline_at_every_band(geometry: HeroGeometry, layout: HeroLayout) -> None:
    parcel = next(p for p in layout.parcels if p.crop in ('wheat', 'barley', 'oats', 'ploughed', 'beans', 'flax'))
    low, high = parcel.polygon.min(axis=0), parcel.polygon.max(axis=0)
    bounds = (math.floor(low[0] / 16.0 - 1.0) * 16.0, math.floor(low[1] / 16.0 - 1.0) * 16.0,
              math.ceil(high[0] / 16.0 + 1.0) * 16.0, math.ceil(high[1] / 16.0 + 1.0) * 16.0)
    alone = FieldMap([parcel], layout.seed)
    ring = alone.outline(0)
    for detail in (0, 1, 2):
        mesh = MeshBuilder(geometry._materials, cell=40.0)
        alone.ground(mesh, bounds, geometry.height, cell=GROUND_CELL[detail], library=geometry.library)
        tris = np.concatenate([p.positions[p.indices.reshape(-1, 3)] for p in mesh.mesh().primitives if len(p.indices)]).astype('f8')
        verts = tris.reshape(-1, 3)[:, [0, 2]]
        assert (points_in_polygon(verts, ring[:-1]) | (distance_to_polyline(verts, ring) < 0.05)).all(), detail
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        footprint = float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])).sum() / 2.0)
        assert math.isclose(footprint, abs(area(ring[:-1])), rel_tol=5e-3), detail
