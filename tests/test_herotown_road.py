"""The main road from the gate to the tavern's door, the side streets and the openings between them, and the imperial road out of
the gate into the forest: all clear, all walked, on ground that runs to the horizon."""
import json
import math

import numpy as np
import pytest

from openglcontext_towns.glbmodel import _accessor, _chunks
from openglcontext_towns.herotown.gatelane import fields, imperial, omens, outland, wood
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane import ways as gw
from openglcontext_towns.herotown.gatelane.bake import bake_gatelane
from openglcontext_towns.herotown.gatelane.walk import walk_imperial, walk_network, walk_road
from openglcontext_towns.herotown.layout import build_layout

#: Walking height above a way's floor: above what is stepped over, up to the top of a walker's capsule.
LOW, HIGH = 0.35, 1.8
#: Pictures of the ground itself and of the grass on it, which a walker treads on and through.
UNDERFOOT = ('textures/ground_', '_card_')


@pytest.fixture(scope='module')
def plan():
    return gl.plan_gatelane(7)


@pytest.fixture(scope='module')
def hill():
    return build_layout(7).site.hill


@pytest.fixture(scope='module')
def built(textures, tmp_path_factory):
    out = tmp_path_factory.mktemp('road')
    bake_gatelane(out, textures=textures, crop_size=64)
    return out


def test_the_road_runs_from_outside_the_gate_past_the_well_to_the_tavern_door():
    road = gl.road()
    assert road.points[0][1] > gl.GATE_Z + 4.0
    assert np.linalg.norm(road.points - gl.WELL, axis=1).min() < 6.0
    assert abs(road.points[-1][0]) < 0.5 and road.points[-1][1] == gl.DOOR_STEP
    assert road.half >= 1.25


def test_no_house_stands_on_a_way(plan):
    for house in plan.houses:
        ground = gl.footprint(house)
        widest = gl.footprint(house, jetty=True)
        fronting = house.row == 0 and (house.side in gl.LINES or house.side in gl.SECTORS)
        for way in plan.ways:
            if not fronting:
                assert not gw.intrudes(widest, way, way.reach), (house.id, way.id)
            elif way.kind != 'ring':
                # a front stands on the road's own edge, its upper floors over it
                assert not gw.intrudes(ground, way, way.half), (house.id, way.id)


def test_nothing_standing_about_is_in_a_way(plan):
    for item in plan.clutter:
        if item.y < 1.8:
            for way in plan.ways:
                assert gw.distance(way, item.x, item.z) >= way.half + item.reach, (item.kind, item.x, item.z, way.id)


def test_every_opening_joins_the_road_to_a_side_street_and_every_street_ends_at_a_way(plan):
    ways = {way.id: way for way in plan.ways}
    openings = [way for way in plan.ways if way.kind == 'opening']
    streets = [way for way in plan.ways if way.kind == 'street']
    assert len(openings) >= 6 and len(streets) == 2
    for opening in openings:
        assert gw.distance(ways['road'], *opening.points[0]) < 0.6, opening.id
        assert any(np.linalg.norm(street.points - opening.points[-1], axis=1).min() < 0.01 for street in streets), opening.id
    for street in streets:
        assert np.linalg.norm(ways['ring'].points - street.points[0], axis=1).min() < 0.01, street.id
        assert any(np.linalg.norm(way.points[-1] - street.points[-1]) < 0.01 for way in openings), street.id


def test_the_openings_are_spread_along_the_road_on_both_sides():
    for side in ('east', 'west'):
        heights = sorted(float(gl.opening_mouth(o)[0][1]) for o in gw.OPENINGS if o.side == side)
        assert len(heights) >= 3 and heights[-1] - heights[0] > 30.0 and min(np.diff(heights)) > 10.0


def test_every_stair_is_of_steps_a_walker_takes(plan, hill):
    stairs = 0
    for opening in gw.OPENINGS:
        steps = gl.stair_profile(hill, opening)
        if not steps:
            continue
        stairs += 1
        mouth, _out = gl.opening_mouth(opening)
        tops = [gl.ground_height(hill, *mouth.tolist())] + [top for _a, _b, top in steps]
        tops.append(float(hill.height(*opening.junction)))
        assert max(np.abs(np.diff(tops))) <= gl.STEP_RISE + 1e-6, opening.id
        assert all(end - start >= 0.25 for start, end, _top in steps), opening.id
    assert stairs >= 1


def _underfoot(document, primitive):
    material = document['materials'][primitive['material']]
    picture = material.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if picture is None:
        return False
    uri = document['images'][document['textures'][picture['index']]['source']].get('uri', '')
    return any(part in uri for part in UNDERFOOT)


def triangles(path, *, underfoot=False):
    """The triangles (n, 3, 3) drawn by the glb at ``path``, in the world, without what is hidden, stands in for a model far off or,
    unless ``underfoot``, is underfoot (:data:`UNDERFOOT`)."""
    document, blob = _chunks(path.read_bytes())
    nodes = document['nodes']
    out = []

    def local(node):
        if 'matrix' in node:
            return np.array(node['matrix'], dtype='f8').reshape(4, 4).T
        x, y, z, w = node.get('rotation', (0.0, 0.0, 0.0, 1.0))
        turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        matrix = np.eye(4)
        matrix[:3, :3] = turn * np.array(node.get('scale', (1.0, 1.0, 1.0)))
        matrix[:3, 3] = node.get('translation', (0.0, 0.0, 0.0))
        return matrix

    def visit(index, parent):
        node = nodes[index]
        if node.get('extensions', {}).get('KHR_node_visibility', {}).get('visible') is False:
            return
        world = parent @ local(node)
        if 'mesh' in node:
            assert 'EXT_mesh_gpu_instancing' not in node.get('extensions', {})
            for primitive in document['meshes'][node['mesh']]['primitives']:
                if not underfoot and _underfoot(document, primitive):
                    continue
                positions = np.asarray(_accessor(document, blob, primitive['attributes']['POSITION']), dtype='f8').reshape(-1, 3)
                indices = np.asarray(_accessor(document, blob, primitive['indices'])).reshape(-1, 3).astype(int)
                out.append((positions @ world[:3, :3].T + world[:3, 3])[indices])
        for child in node.get('children', ()):
            visit(child, world)

    for root in document['scenes'][document.get('scene', 0)]['nodes']:
        visit(root, np.eye(4))
    return np.concatenate(out)


def surface_points(corners, spacing=0.15):
    """Points no more than ``spacing`` apart over the triangles ``corners`` (n, 3, 3)."""
    edge = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    counts = np.maximum(1, np.ceil(edge / spacing)).astype(int)
    out = []
    for count in np.unique(counts):
        i, j = np.meshgrid(np.arange(count + 1), np.arange(count + 1))
        keep = i + j <= count
        u, v = i[keep] / count, j[keep] / count
        weights = np.stack([1.0 - u - v, u, v])
        out.append(np.einsum('kp,nkc->npc', weights, corners[counts == count]).reshape(-1, 3))
    return np.concatenate(out)


def test_nothing_drawn_stands_in_a_way_at_walking_height(built, plan, hill):
    stations = []
    for way in plan.ways:
        for a, b in zip(way.points[:-1], way.points[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.25)))
            for x, z in a + (b - a) * np.linspace(0.0, 1.0, count + 1)[:, None]:
                stations.append((way, x, z, gl.way_floor(hill, way, x, z)))
    half = max(way.half for way, _x, _z, _floor in stations)
    cells: dict = {}
    for station in stations:
        cells.setdefault((int(station[1] // 4), int(station[2] // 4)), []).append(station)
    blocked = {}
    for name in json.loads((built / 'tileset.json').read_text())['root']['children']:
        path = built / name['content']['uri']
        corners = triangles(path)
        low, high = corners.min(axis=1), corners.max(axis=1)
        near = np.zeros(len(corners), dtype=bool)
        for (i, j), here in cells.items():
            floors = [s[3] for s in here]
            near |= ((low[:, 0] < (i + 1) * 4 + half) & (high[:, 0] > i * 4 - half) & (low[:, 2] < (j + 1) * 4 + half)
                     & (high[:, 2] > j * 4 - half) & (low[:, 1] < max(floors) + HIGH) & (high[:, 1] > min(floors) + LOW))
        if not near.any():
            continue
        points = surface_points(corners[near])
        keys = np.floor(points[:, [0, 2]] / 4).astype(int)
        for i, j in np.unique(keys, axis=0):
            here = [s for di in (-1, 0, 1) for dj in (-1, 0, 1) for s in cells.get((i + di, j + dj), ())]
            if not here:
                continue
            those = points[(keys[:, 0] == i) & (keys[:, 1] == j)]
            for way_id in {s[0].id for s in here}:
                mine = [s for s in here if s[0].id == way_id]
                at = np.array([(x, z) for _way, x, z, _floor in mine])
                away = np.hypot(those[:, None, 0] - at[:, 0], those[:, None, 2] - at[:, 1])
                # each point is measured from the floor of the way's station nearest it
                nearest = away.argmin(axis=1)
                up = those[:, 1] - np.array([floor for *_rest, floor in mine])[nearest]
                inside = (away[np.arange(len(those)), nearest] < mine[0][0].half - 0.02) & (up > LOW) & (up < HIGH)
                for p in np.flatnonzero(inside):
                    blocked.setdefault((path.stem, way_id), []).append(tuple(np.round(those[p], 2).tolist()))
    assert not blocked, {key: (len(found), found[0]) for key, found in blocked.items()}


def test_an_avatar_walks_the_road_from_outside_the_gate_to_the_tavern_door_and_back(built, hill):
    up, down = walk_road(built, hill)
    assert up.arrived, up
    assert down.arrived, down


def test_an_avatar_walks_from_the_road_to_every_side_street_and_back(built, hill):
    walks = walk_network(built, hill)
    assert len(walks) >= 16
    assert not {name: walked for name, walked in walks.items() if not walked.arrived}


# -- the imperial road and the land round it ---------------------------------------------------------------------------


@pytest.fixture(scope='module')
def beyond(hill):
    return outland.Outland(hill, 7)


def _tiles(built):
    return {child['content']['uri'].split('/')[-1][:-4]: built / child['content']['uri']
            for child in json.loads((built / 'tileset.json').read_text())['root']['children']}


class Below:
    """The heights of the triangles over and under any place, from their outlines in (x, z) bucketed by ``cell`` metres."""

    def __init__(self, corners, cell=8.0):
        self.corners, self.cell, self.buckets = corners, cell, {}
        low = np.floor(corners[:, :, [0, 2]].min(axis=1) / cell).astype(int)
        high = np.floor(corners[:, :, [0, 2]].max(axis=1) / cell).astype(int)
        for index, ((i0, j0), (i1, j1)) in enumerate(zip(low.tolist(), high.tolist())):
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    self.buckets.setdefault((i, j), []).append(index)

    def at(self, x, z):
        found = self.buckets.get((int(x // self.cell), int(z // self.cell)))
        if not found:
            return np.zeros(0)
        a, b, c = (self.corners[found][:, k] for k in range(3))
        det = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
        flat = np.abs(det) > 1e-9
        a, b, c, det = a[flat], b[flat], c[flat], det[flat]
        u = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / det
        v = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / det
        w = 1.0 - u - v
        inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        return (u * a[:, 1] + v * b[:, 1] + w * c[:, 1])[inside]


@pytest.fixture(scope='module')
def ground(built):
    names = ('land', 'forest', 'horizon', 'road', 'deep-road', *fields.QUARTERS)
    tiles = _tiles(built)
    return Below(np.concatenate([triangles(tiles[name], underfoot=True) for name in names if name in tiles]))


def test_the_imperial_road_runs_straight_from_the_gate_to_deep_in_the_forest(beyond):
    line = wood.gate_road()
    assert np.ptp(line[:, 0]) == 0.0 and line[0][1] < gl.GATE_Z and line[-1][1] > beyond.forest + 150.0
    assert gl.GATE_Z + 60.0 < beyond.forest < gl.GATE_Z + 220.0


def test_the_paving_is_mostly_there_and_some_has_been_taken(beyond):
    stones = [s for s in beyond.road.stones() if s.outline.shape[0] >= 4 and abs(s.outline[:, 0].mean()) < imperial.HALF]
    area = sum(abs(float(np.sum(s.outline[:, 0] * np.roll(s.outline[:, 1], -1) - np.roll(s.outline[:, 0], -1) * s.outline[:, 1]))) / 2.0
               for s in stones)
    share = area / ((imperial.END - 9.0 - imperial.PAVED) * 2.0 * imperial.HALF)
    assert 0.8 < share < 0.97


def test_the_forest_closes_over_the_paving_the_further_it_goes(beyond):
    widths = beyond._visible(beyond.forest + np.array([-10.0, 0.0, 40.0, 100.0, 140.0]))
    assert widths[0] > 2.0 * imperial.HALF and all(np.diff(widths) < 0) and widths[-1] < 1.5


def test_no_field_lies_on_the_road_and_no_tree_stands_on_it(plan):
    parcels = fields.plan_fields(7)
    for parcel in parcels:
        assert np.abs(parcel.polygon[:, 0]).min() > imperial.CORRIDOR - 0.5 or parcel.polygon[:, 1].max() < gl.GATE_Z, parcel.id
    trees = wood.plan_wood(7, parcels)
    assert min(abs(t.x) for t in trees if t.z > gl.GATE_Z) >= wood.ROAD_CLEAR - 0.01


def test_every_tree_of_the_forest_stands_on_ground(beyond, ground):
    parcels = fields.plan_fields(7)
    shed = omens.plan_omens(7, parcels).shed
    trees = wood.plan_wood(7, parcels, [(shed[0], shed[1], omens.SHED_CLEARING)])
    assert len(trees) > 3000
    base = beyond.height(np.array([t.x for t in trees]), np.array([t.z for t in trees]))
    floating = [(round(t.x, 1), round(t.z, 1)) for t, y in zip(trees, base) if not np.any(np.abs(ground.at(t.x, t.z) - y) < 0.5)]
    assert not floating, (len(floating), floating[:5])


def test_the_ground_has_no_hole_through_the_forest_band(beyond, hill, ground):
    xs = np.arange(-397.0, 398.0, 5.0)
    gx, gz = (v.ravel() for v in np.meshgrid(xs, xs + wood.CENTRE[1]))
    depth = beyond.depth(gx, gz)
    keep = (depth > -12.0) & (depth < wood.DEPTH + 40.0)
    holes = [(x, z) for x, z in zip(gx[keep].tolist(), gz[keep].tolist()) if not len(ground.at(x, z))]
    assert keep.sum() > 4000
    assert not holes, (len(holes), holes[:5])


def test_the_ground_runs_on_to_the_horizon(ground):
    for radius in (420.0, 560.0, 700.0, 880.0):
        for bearing in np.linspace(0.0, math.tau, 91):
            x, z = radius * math.cos(bearing), wood.CENTRE[1] + radius * math.sin(bearing)
            assert len(ground.at(x, z)), (radius, round(x), round(z))


def test_nothing_stands_in_the_imperial_road(built, beyond):
    blocked = {}
    half = 1.25
    for name, path in _tiles(built).items():
        corners = triangles(path)
        low, high = corners.min(axis=1), corners.max(axis=1)
        near = (low[:, 0] < half) & (high[:, 0] > -half) & (high[:, 2] > gl.GATE_Z + 4.0) & (low[:, 2] < beyond.forest + 150.0)
        if not near.any():
            continue
        points = surface_points(corners[near])
        points = points[(np.abs(points[:, 0]) < half) & (points[:, 2] > gl.GATE_Z + 4.0) & (points[:, 2] < beyond.forest + 150.0)]
        up = points[:, 1] - beyond.road.surface(points[:, 0], points[:, 2])
        standing = points[(up > LOW) & (up < HIGH)]
        if len(standing):
            blocked[name] = (len(standing), tuple(np.round(standing[0], 2).tolist()))
    assert not blocked


def test_an_avatar_walks_the_imperial_road_from_the_gate_to_deep_forest_and_back(built, hill):
    for side in (0.0, 1.1):
        out, home = walk_imperial(built, hill, side=side)
        assert out.arrived, (side, out)
        assert home.arrived, (side, home)


# -- the fires ---------------------------------------------------------------------------------------------------------


def test_every_fire_has_a_moving_flame_whose_picture_the_tile_reaches(built):
    """Braziers, torches and watch fires: particles with a sheet of tongues, upright, and a light where each stands."""
    fires = {}
    for name, path in _tiles(built).items():
        document, _blob = _chunks(path.read_bytes())
        for node in document['nodes']:
            hook = node.get('extensions', {}).get('OGLC_hook')
            if not hook or hook['kind'] != 'fire':
                continue
            params = hook.get('params', hook)
            assert params['upright'] and params['sheetColumns'] * params['sheetRows'] == 4
            picture = params['texture']
            assert picture.startswith('data:image/png') or (path.parent / picture).is_file(), (name, picture)
            fires[name] = fires.get(name, 0) + 1
    assert fires['lane'] >= 8 and fires['wall'] >= 8 and fires['watch'] >= 5 and fires['tavern'] >= 8


def test_the_flames_of_a_tile_load_as_emitters_that_move(built):
    from OpenGLContext.loaders.gltf.loader import load_gltf

    scene = load_gltf(str(_tiles(built)['lane']))
    emitters, todo = [], [scene.group]
    while todo:
        node = todo.pop()
        if type(node).__name__ == 'ParticleEmitter' and node.upright:
            emitters.append(node)
        todo.extend(getattr(node, 'children', None) or ())
    assert len(emitters) >= 8
    fire = emitters[0]
    assert fire.texture and fire.rate > 0
    for _ in range(30):
        fire.simulate(1.0 / 30.0)
    before = fire.pool.position[:fire.pool.live].copy()
    fire.simulate(0.1)
    after = fire.pool.position[:fire.pool.live]
    assert len(before) >= 5 and not np.array_equal(before[:5], after[:5])
