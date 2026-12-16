"""The main road from the gate to the tavern's door, the side streets and the openings between them: all clear, all walked."""
import json

import numpy as np
import pytest

from openglcontext_towns.glbmodel import _accessor, _chunks
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.herotown.gatelane import ways as gw
from openglcontext_towns.herotown.gatelane.bake import bake_gatelane
from openglcontext_towns.herotown.gatelane.walk import walk_network, walk_road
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


def triangles(path):
    """The triangles (n, 3, 3) drawn by the glb at ``path``, in the world, without what is hidden, stands in for a model far off or
    is underfoot (:data:`UNDERFOOT`)."""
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
                if _underfoot(document, primitive):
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
