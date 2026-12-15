"""The hero town's hill as rock: an irregular outline, ledged faces that differ from one side to the next, a flank that eases out to the
fields, boulders at the foot, a causeway with its own line and width, and strips drawn on the height function."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from openglcontext_towns.cliffs import STEPS, rock_face
from openglcontext_towns.herotown.hillrock import HillRock
from openglcontext_towns.herotown.layout import build_layout
from openglcontext_towns.herotown.site import PLATFORM_CENTRE, TOP_RISE, Site, make_site
from openglcontext_towns.herotown.town import HeroGeometry, HeroTown, hero_materials
from openglcontext_towns.materials import Material
from openglcontext_towns.meshbuilder import MeshBuilder

#: The direction each face looks, radians from +z toward +x.
FACES = {'south': 0.0, 'east': math.pi / 2.0, 'north': math.pi, 'west': -math.pi / 2.0}
CLIFFS = ('east', 'north', 'west')


@pytest.fixture(scope='module')
def site() -> Site:
    return make_site(7)


def _side(angles: np.ndarray, name: str, width: float = 30.0) -> np.ndarray:
    """Which of ``angles`` (radians) look within ``width`` degrees of the face ``name``."""
    delta = np.abs((angles - FACES[name] + math.pi) % (2.0 * math.pi) - math.pi)
    return delta < math.radians(width)  # type: ignore[no-any-return]


def test_the_platforms_edge_is_irregular_and_differs_by_side(site: Site) -> None:
    """The edge strays from the rounded rectangle by several metres, and by a different amount on each cliff."""
    platform = site.hill.platform
    points, _ = platform.contour(1.0)
    offset = platform.rounded_distance(points[:, 0], points[:, 1])
    assert np.ptp(offset) > 5.0
    angles = platform.normal_angle(points[:, 0], points[:, 1])
    spread = {name: float(offset[_side(angles, name)].std()) for name in CLIFFS}
    assert min(spread.values()) > 0.7
    assert max(spread.values()) > 1.5 * min(spread.values())


def test_the_tavern_keeps_its_margin_on_the_platform(site: Site) -> None:
    """The curtain wall's footprint and the forecourt in front of the gate are at least two metres inside the edge."""
    for x0, x1, z0, z1 in ((-22.5, 23.0, -47.0, 28.5), (-10.0, 10.0, 20.0, 29.5)):
        x, z = np.meshgrid(np.linspace(x0, x1, 90), np.linspace(z0, z1, 160))
        assert site.hill.platform.signed_distance(x, z).max() < -2.0


def _stations(site: Site, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The profile of the face ``name`` at each station along it: the distances to the foot, the drops to the foot and the stations' normals."""
    columns = site.hill.columns(1.0)
    angles = site.hill.platform.normal_angle(columns.lip[:, 0], columns.lip[:, 1])
    keep = _side(angles, name, 20.0)
    return columns.runs[keep, -1], columns.drops[keep, -1], columns.normals[keep]


def test_each_cliff_has_its_own_height_and_lean(site: Site) -> None:
    height, lean = {}, {}
    for name in CLIFFS:
        foot, drop, _ = _stations(site, name)
        height[name] = float(drop.mean())
        lean[name] = float((foot / drop).mean())
    for a, b in (('east', 'north'), ('east', 'west'), ('north', 'west')):
        assert abs(height[a] - height[b]) > 0.4, (a, b, height)
        assert abs(lean[a] - lean[b]) > 0.05, (a, b, lean)


@pytest.mark.parametrize('name', CLIFFS)
def test_a_face_runs_out_by_different_amounts_along_its_length(site: Site, name: str) -> None:
    foot, _, _ = _stations(site, name)
    assert np.ptp(foot) > 0.4


@pytest.mark.parametrize('name', CLIFFS)
def test_a_face_is_a_stack_of_ledges(site: Site, name: str) -> None:
    """Down a face from its lip the ground alternates between near vertical risers and treads that are shallow by comparison."""
    columns = site.hill.columns(2.0)
    angles = site.hill.platform.normal_angle(columns.lip[:, 0], columns.lip[:, 1])
    middle = np.flatnonzero(_side(angles, name, 12.0))
    assert len(middle) > 3
    for k in middle:
        runs = columns.runs[k]
        distance = np.arange(runs[1], runs[-1], 0.02)
        p = site.hill.platform.offset_along(columns.points[k:k + 1].repeat(len(distance), 0), columns.normals[k:k + 1].repeat(len(distance), 0), distance)[0]
        y = site.hill.ground(p[:, 0], p[:, 1])
        slope = -np.diff(y) / 0.02
        steep = slope > 2.5
        shallow = slope < 0.9
        # runs of steep and of shallow ground, in order
        kinds = np.where(steep, 1, np.where(shallow, 0, -1))
        kinds = kinds[kinds >= 0]
        changes = int(np.count_nonzero(np.diff(kinds) != 0))
        assert changes >= 2 * (STEPS - 1), (name, k, changes)


def test_the_flank_eases_out_to_the_fields_at_no_more_than_35_degrees(site: Site) -> None:
    hill = site.hill
    step = 0.5
    x, z = np.meshgrid(np.arange(-90.0, 90.0, step), np.arange(-90.0, 70.0, step))
    height = hill.height(x, z)
    gz, gx = np.gradient(height, step)
    slope = np.hypot(gx, gz)
    flank = hill.in_flank(x, z) & ~hill.on_causeway(x, z, 14.0)
    assert flank.sum() > 2000
    assert slope[flank].max() < math.tan(math.radians(35.0))
    # the flank's toe is flat enough to build on and it ends within the clearance the village keeps from the hill
    d, reach = hill.band(x, z)
    assert float(reach[(d > 0.0) & (d < 20.0)].max()) < 15.0


def test_the_causeway_has_its_own_line_and_width(site: Site) -> None:
    way = site.hill.causeway
    points = np.asarray(way.points)
    chord = points[-1] - points[0]
    chord /= np.linalg.norm(chord)
    across = np.abs((points - points[0]) @ np.array([-chord[1], chord[0]]))
    assert across.max() > 6.0
    assert way.widths is not None
    assert np.ptp(np.asarray(way.widths)) > 1.2


def test_height_is_the_terrain_off_the_road_and_the_higher_of_it_and_the_road_on_it(site: Site) -> None:
    hill = site.hill
    x, z = np.meshgrid(np.arange(-20.0, 30.0, 1.0), np.arange(30.0, 100.0, 1.0))
    on = hill.on_causeway(x, z)
    assert on.sum() > 100
    assert np.array_equal(hill.height(x, z)[~on], hill.terrain_height(x, z)[~on])
    assert np.allclose(hill.height(x, z)[on], np.maximum(hill.terrain_height(x, z), hill.road_level(x, z))[on])


def _strips(site: Site) -> MeshBuilder:
    materials = {name: Material(name) for name in ('rock_strata', 'rock_cracked')}
    mesh = MeshBuilder(materials)
    rock_face(mesh, site.hill, (-100.0, -100.0, 100.0, 120.0), spacing=1.0)
    return mesh


def test_the_strips_of_the_faces_lie_on_the_height_function_or_under_it(site: Site) -> None:
    """Every vertex of the face strips is on the hill's height function, or inside it where an overhang cuts the face back."""
    mesh = _strips(site)
    total = 0
    for batch in mesh.chunks.values():
        arrays = batch.arrays()
        position = arrays['positions'].astype('f8')
        total += len(position)
        ground = site.hill.height(position[:, 0], position[:, 2])
        # where the causeway and the earth heaped against it join the hill they are the ground, and draw_hill leaves the strips out there
        clear = np.abs(site.hill.ground(position[:, 0], position[:, 2]) - ground) < 1e-9
        assert (position[clear, 1] <= ground[clear] + 1e-2).all()
        # nearly all stand on it: an overhang is a few columns of the face
        assert (np.abs(position[:, 1] - ground) < 0.05).mean() > 0.5
    assert total > 5000


def test_the_strips_face_outward(site: Site) -> None:
    """A triangle of the faces is wound so that its normal points away from the platform's middle."""
    mesh = _strips(site)
    centre = np.array(PLATFORM_CENTRE)
    for batch in mesh.chunks.values():
        arrays = batch.arrays()
        position, index = arrays['positions'].astype('f8'), arrays['indices'].reshape(-1, 3)
        a, b, c = position[index[:, 0]], position[index[:, 1]], position[index[:, 2]]
        normal = np.cross(b - a, c - a)
        out = ((a + b + c) / 3.0)[:, [0, 2]] - centre
        steep = np.abs(normal[:, 1]) < 0.7 * np.linalg.norm(normal, axis=1)
        facing = (normal[steep][:, [0, 2]] * out[steep]).sum(axis=1)
        assert (facing > 0).mean() > 0.97


def test_boulders_and_scree_lie_at_the_foot_clear_of_the_causeway(site: Site) -> None:
    rock = HillRock(site.hill, site.seed)
    stones = rock.stones
    big = [s for s in stones if not s.scree]
    assert len(big) >= 10
    assert len(stones) > 150
    x, z = np.array([s.x for s in stones]), np.array([s.z for s in stones])
    assert not site.hill.on_causeway(x, z, 4.0).any()
    d = site.hill.platform.signed_distance(x, z)
    assert d.min() > 0.5 and d.max() < 16.0
    assert max(s.radius for s in big) > 1.2
    assert [s.x for s in HillRock(site.hill, site.seed).stones] == [s.x for s in stones]


@pytest.fixture(scope='module')
def geometry(textures: Path) -> HeroGeometry:
    library, trees = hero_materials(textures, crop_size=64)
    return HeroGeometry(HeroTown(build_layout(7)), library, trees)


def _covered(geometry: HeroGeometry, bounds: tuple[float, float, float, float], detail: int, resolution: float) -> np.ndarray:
    """Which cells of a ``resolution`` metre grid over ``bounds`` some triangle of the ground and the hill covers, seen from above."""
    x0, z0, x1, z1 = bounds
    mesh = MeshBuilder(geometry._materials)
    geometry.land(mesh, bounds, detail)
    geometry.hill_parts(mesh, bounds, detail)
    width, height = round((x1 - x0) / resolution), round((z1 - z0) / resolution)
    canvas = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for chunk in mesh.chunks.values():
        arrays = chunk.arrays()
        position, index = arrays['positions'].astype('f8'), arrays['indices'].reshape(-1, 3)
        u, v = (position[:, 0] - x0) / resolution, (position[:, 2] - z0) / resolution
        for a, b, c in index:
            draw.polygon([(u[a], v[a]), (u[b], v[b]), (u[c], v[c])], fill=255)
    return np.asarray(canvas) > 0


@pytest.mark.parametrize('detail', [0, 1, 2])
def test_the_ground_has_no_gap_beside_the_causeway_or_under_the_faces(geometry: HeroGeometry, detail: int) -> None:
    """A gap between the ground, the faces, the flank and the road shows what is behind it as a pale sliver."""
    hill = geometry.site.hill
    for bounds in ((-40.0, 24.0, 56.0, 104.0), (-70.0, -30.0, -22.0, 20.0)):
        resolution = 0.5
        covered = _covered(geometry, bounds, detail, resolution)
        x = bounds[0] + (np.arange(covered.shape[1]) + 0.5) * resolution
        z = bounds[1] + (np.arange(covered.shape[0]) + 0.5) * resolution
        gx, gz = np.meshgrid(x, z)
        distance = hill.platform.signed_distance(gx, gz)
        # a region draws the cells whose centres it holds, so its outermost half cell (4 m at the coarsest level) is its neighbour's
        inner = (gx > bounds[0] + 4.0) & (gx < bounds[2] - 4.0) & (gz > bounds[1] + 4.0) & (gz < bounds[3] - 4.0)
        watched = inner & (((distance > -1.0) & (distance < 12.0)) | hill.on_causeway(gx, gz, 5.0))
        assert watched.sum() > 1000
        assert covered[watched].all(), (bounds, int((~covered[watched]).sum()))


def test_the_hill_is_a_stronghold_of_bare_rock_above_the_village(site: Site) -> None:
    """Its top stands TOP_RISE over the ground at its middle, and most of each side's fall is a steep face."""
    datum = float(site.calmed.height(np.array([0.0]), np.array([0.0]))[0])
    assert TOP_RISE >= 15.0
    assert site.top == pytest.approx(datum + TOP_RISE)
    for name in CLIFFS:
        foot, drop, _ = _stations(site, name)
        assert drop.mean() > 0.65 * TOP_RISE, name
        assert float((drop / foot).mean()) > 2.5, name
