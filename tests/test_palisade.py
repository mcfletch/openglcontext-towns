"""The timber palisade: runs of stakes with a wall-walk, a watch tower, a gate-house, and the plan of a ring with one gate."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.components import ComponentCache
from openglcontext_towns.fortifications import (
    PALISADE_GATE_HALF,
    PALISADE_HEIGHT,
    palisade_gate,
    palisade_pieces,
    palisade_run,
    palisade_tower,
)
from openglcontext_towns.frame import Frame
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

GATE_HALF = PALISADE_GATE_HALF
PASSAGE = 4.2
STAKES = ('oak_weathered', 'oak_mid')


def make_mesh(library, *, cached: bool = False) -> MeshBuilder:
    materials = {n: library[n] for n in library._materials}
    return MeshBuilder(materials, cell=1.0, components=ComponentCache(materials) if cached else None)


def triangles(mesh: MeshBuilder, *materials: str) -> np.ndarray:
    """Every triangle of ``mesh`` (or of the named materials) as an (n, 3, 3) array."""
    found = [p.positions[p.indices.reshape(-1, 3)] for p in mesh.mesh().primitives
             if len(p.indices) and (not materials or p.extras['material'] in materials)]
    return np.concatenate(found).astype('f8') if found else np.zeros((0, 3, 3))


def run_mesh(library, a, b, base_a=0.0, base_b=0.0, *, detail: int = 1, cached: bool = False, **keywords) -> MeshBuilder:
    mesh = make_mesh(library, cached=cached)
    palisade_run(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), np.array(a, dtype='f8'), np.array(b, dtype='f8'),
                 base_a, base_b, **keywords)
    return mesh


def gate_mesh(library, *, direction=(0.0, -1.0), detail: int = 0, open_leaves: float = 0.0) -> MeshBuilder:
    mesh = make_mesh(library)
    palisade_gate(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), 0.0, 0.0, 0.0, np.array(direction, dtype='f8'), Stream(1, 'gate'),
                  open_leaves=open_leaves)
    return mesh


def tower_mesh(library, *, detail: int = 0, stream: Stream | None = None, yaw: float = 0.0) -> MeshBuilder:
    mesh = make_mesh(library)
    palisade_tower(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail), 0.0, 0.0, 0.0, stream=stream or Stream(1, 'tower'), yaw=yaw)
    return mesh


def centroids(tris: np.ndarray) -> np.ndarray:
    return tris.mean(axis=1)


def regular_ring(sides: int, radius: float = 40.0) -> np.ndarray:
    """A ring wound counter-clockwise seen from +y: x runs toward -z."""
    angles = 2 * math.pi * np.arange(sides) / sides
    return np.stack([radius * np.cos(angles), -radius * np.sin(angles)], axis=1)


def ring_length(ring: np.ndarray) -> float:
    return float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum())


def free_ends(pieces: list[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """The endpoints of ``pieces`` that no other endpoint coincides with."""
    ends = [p for piece in pieces for p in piece]
    return [p for p in ends if sum(bool(np.allclose(p, q, atol=1e-6)) for q in ends) == 1]


def distance_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    along = b - a
    t = min(max(float((p - a) @ along) / float(along @ along), 0.0), 1.0)
    return float(np.linalg.norm(a + along * t - p))


# --- the plan: pieces and towers --------------------------------------------------------------------

@pytest.mark.parametrize('gate_index', range(12))
def test_pieces_cover_the_ring_except_the_gate_gap(gate_index: int) -> None:
    ring = regular_ring(12)
    pieces, _ = palisade_pieces(ring, gate_index, GATE_HALF)
    total = sum(float(np.linalg.norm(b - a)) for a, b in pieces)
    assert total == pytest.approx(ring_length(ring) - 2 * GATE_HALF, abs=0.05)


def test_pieces_join_end_to_start_and_leave_two_free_ends_at_the_gate() -> None:
    ring = regular_ring(12)
    gate_index = 3
    gate = (ring[gate_index] + ring[gate_index + 1]) / 2
    pieces, _ = palisade_pieces(ring, gate_index, GATE_HALF)
    breaks = [k for k in range(len(pieces) - 1) if not np.allclose(pieces[k][1], pieces[k + 1][0], atol=1e-9)]
    assert breaks == []
    free = free_ends(pieces)
    assert len(free) == 2
    for p in free:
        assert float(np.linalg.norm(p - gate)) == pytest.approx(GATE_HALF, abs=0.01)
    assert float(np.linalg.norm(free[0] - free[1])) == pytest.approx(2 * GATE_HALF, abs=0.02)


def test_pieces_are_short_and_each_lies_along_one_edge_of_the_ring() -> None:
    ring = regular_ring(9, 33.0)
    pieces, _ = palisade_pieces(ring, 2, GATE_HALF, piece=6.0)
    edges = list(zip(ring, np.roll(ring, -1, axis=0)))
    assert len(pieces) > len(ring)
    for a, b in pieces:
        assert float(np.linalg.norm(b - a)) <= 6.0 + 1e-6
        on_one_edge = [max(distance_to_segment(a, e0, e1), distance_to_segment(b, e0, e1)) for e0, e1 in edges]
        assert min(on_one_edge) < 1e-6, (a, b)


def test_a_gap_wider_than_an_edge_runs_the_cut_across_the_vertex() -> None:
    ring = regular_ring(12, 12.0)                                  # edges of 6.2 m, a gap of 11.2 m
    pieces, _ = palisade_pieces(ring, 5, GATE_HALF)
    assert sum(float(np.linalg.norm(b - a)) for a, b in pieces) == pytest.approx(ring_length(ring) - 2 * GATE_HALF, abs=0.05)
    gate = (ring[5] + ring[6]) / 2
    free = free_ends(pieces)
    assert len(free) == 2
    assert all(float(np.linalg.norm(p - gate)) <= GATE_HALF + 1e-6 for p in free)


@pytest.mark.parametrize('sides', [8, 12])
def test_towers_keep_clear_of_the_gate_and_are_never_far_apart(sides: int) -> None:
    ring = regular_ring(sides)
    gate_index = 2
    gate = (ring[gate_index] + ring[gate_index + 1]) / 2
    _, towers = palisade_pieces(ring, gate_index, GATE_HALF, tower_every=36.0)
    assert len(towers) >= 4
    for tower in towers:
        assert float(np.linalg.norm(tower - gate)) >= GATE_HALF + 6.0 - 1e-6
    # each tower lies on the ring, and the ring distance from one to the next is at most 36 m
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    starts = np.concatenate([[0.0], np.cumsum(lengths)])

    def arc(p: np.ndarray) -> float:
        for i in range(len(ring)):
            t = float((p - ring[i]) @ edges[i]) / float(lengths[i] ** 2)
            if -1e-9 <= t <= 1 + 1e-9 and np.linalg.norm(ring[i] + edges[i] * t - p) < 1e-6:
                return float(starts[i] + t * lengths[i])
        raise AssertionError('tower %r is not on the ring' % (p,))

    gate_arc = float(starts[gate_index] + lengths[gate_index] / 2)
    arcs = sorted((arc(t) - gate_arc) % starts[-1] for t in towers)
    assert all(b - a <= 36.0 + 1e-6 for a, b in zip(arcs, arcs[1:]))


def test_towers_stand_on_every_sharp_corner_outside_the_gate_zone() -> None:
    ring = regular_ring(8)                                         # 45 degree corners
    gate = (ring[0] + ring[1]) / 2
    _, towers = palisade_pieces(ring, 0, GATE_HALF, tower_every=500.0)
    far = [v for v in ring if float(np.linalg.norm(v - gate)) >= GATE_HALF + 6.0]
    assert len(far) >= 5
    assert len(towers) == len(far)                                  # a spacing of 500 m adds none between them
    for vertex in far:
        assert min(float(np.linalg.norm(vertex - t)) for t in towers) < 1e-6


def test_a_gentle_bend_is_not_a_corner() -> None:
    ring = regular_ring(12)                                        # 30 degrees: not more than 30
    _, towers = palisade_pieces(ring, 0, GATE_HALF, tower_every=500.0)
    assert towers == []


@pytest.mark.parametrize('ring, gate_index, half', [
    (np.zeros((2, 2)), 0, 5.0),
    (regular_ring(8), 8, 5.0),
    (regular_ring(8, 1.5), 0, 5.0),
    (np.zeros((4, 3)), 0, 5.0),
])
def test_a_ring_that_cannot_hold_the_gate_is_refused(ring: np.ndarray, gate_index: int, half: float) -> None:
    with pytest.raises(ValueError):
        palisade_pieces(ring, gate_index, half)


# --- a run of stakes --------------------------------------------------------------------------------

def test_a_run_stands_the_height_asked_for_and_is_sunk_into_the_ground(library) -> None:
    tris = triangles(run_mesh(library, (0, 0), (40, 0), 3.0, 3.0))
    assert len(tris) > 1000
    top = tris[:, :, 1].max() - 3.0
    assert PALISADE_HEIGHT - 0.4 <= top <= PALISADE_HEIGHT + 0.4
    assert tris[:, :, 1].min() < 3.0 - 0.3                                # the feet are in the ground
    assert tris[:, :, 1].min() > 3.0 - 0.6
    shorter = triangles(run_mesh(library, (0, 0), (40, 0), 3.0, 3.0, height=2.0, walkway=False))
    assert 2.0 - 0.4 <= shorter[:, :, 1].max() - 3.0 <= 2.0 + 0.4


def test_the_tops_of_the_stakes_differ_by_up_to_a_quarter_metre(library) -> None:
    tris = triangles(run_mesh(library, (0, 0), (40, 0), walkway=False), *STAKES)
    tops = [tris[(centroids(tris)[:, 0] // 0.25) == k][:, :, 1].max() for k in range(160)]
    assert 0.3 < max(tops) - min(tops) <= 0.6
    assert min(tops) > PALISADE_HEIGHT - 0.35


def test_stakes_are_closed_up_along_the_whole_run(library) -> None:
    tris = triangles(run_mesh(library, (0, 0), (40, 0), walkway=False), *STAKES)
    low = centroids(tris)[:, 1] < 2.0                                       # the shafts below the points
    reached = np.unique(np.floor(centroids(tris[low])[:, 0] / 0.25).astype(int))
    assert reached.tolist() == list(range(160))


def test_a_run_on_a_slope_steps_up_with_the_ground_and_no_stake_floats(library) -> None:
    tris = triangles(run_mesh(library, (0, 0), (40, 0), 0.0, 10.0, walkway=False), *STAKES)         # a rise of 1 in 4
    cell = np.floor(centroids(tris)[:, 0] / 0.25).astype(int)
    assert cell.min() == 0 and cell.max() == 159
    foot = np.array([tris[cell == k][:, :, 1].min() for k in range(160)])
    top = np.array([tris[cell == k][:, :, 1].max() for k in range(160)])
    ground = 10.0 * (np.arange(160) + 0.5) * 0.25 / 40.0
    assert (foot <= ground - 0.3).all()                                    # every foot is below the ground at its stake
    assert (foot >= ground - 0.5).all()
    assert (top - ground).min() >= PALISADE_HEIGHT - 0.35 and (top - ground).max() <= PALISADE_HEIGHT + 0.3
    assert np.corrcoef(top, ground)[0, 1] > 0.99
    assert top[-16:].mean() > top[:16].mean() + 8.0                         # the high end is 9 m above the low end
    assert int(np.argmax(top)) >= 140


def test_a_run_along_z_has_its_walk_on_the_left_seen_from_above(library) -> None:
    """Left of a to b seen from above is cross(UP, b - a): -z for a run along +x, +x for a run along +z."""
    for a, b, axis, sign in (((0, 0), (30, 0), 2, -1.0), ((0, 0), (0, 30), 0, 1.0)):
        deck = triangles(run_mesh(library, a, b, detail=1))
        c = centroids(deck)
        band = deck[(c[:, 1] > 2.2) & (c[:, 1] < 2.6) & (np.abs(c[:, axis]) > 0.25)]
        assert len(band) > 0
        side = centroids(band)[:, axis] * sign
        assert (side > 0.25).all(), (a, b)
        assert side.max() > 1.0                                              # up to the far edge of the walk


def test_the_walkway_adds_triangles_between_2_2_and_2_6_metres_on_the_left_only(library) -> None:
    with_walk = triangles(run_mesh(library, (0, 0), (30, 0), walkway=True))
    without = triangles(run_mesh(library, (0, 0), (30, 0), walkway=False))

    def band(tris: np.ndarray) -> np.ndarray:
        c = centroids(tris)
        return tris[(c[:, 1] > 2.2) & (c[:, 1] < 2.6) & (np.abs(c[:, 2]) > 0.25)]

    left_with = band(with_walk)
    assert len(left_with) > 20
    assert (centroids(left_with)[:, 2] < 0).all()                            # left of +x seen from above is -z
    assert len(band(without)) == 0
    assert len(with_walk) > len(without)
    # nothing but the stakes stands on the right
    right = with_walk[centroids(with_walk)[:, 2] > 0.2]
    assert len(right) == 0


def test_the_walk_is_0_9_m_wide_and_carries_a_rail_above_it(library) -> None:
    tris = triangles(run_mesh(library, (0, 0), (30, 0), 1.0, 1.0))
    c = centroids(tris)
    deck = tris[(np.abs(c[:, 1] - 3.4) < 1e-5) & (c[:, 2] < -0.2) & (tris[:, :, 1].std(axis=1) < 1e-6)]     # the top of the planks, 2.4 m up
    assert len(deck) > 0
    assert -deck[:, :, 2].max() == pytest.approx(0.28, abs=0.01) and -deck[:, :, 2].min() == pytest.approx(0.28 + 0.9, abs=0.01)
    assert tris[:, :, 1].max() >= 1.0 + 2.4 + 0.9                           # the rail stands a metre above the walk


def test_the_posts_of_the_walk_stand_in_the_ground_and_reach_the_rail(library) -> None:
    tris = triangles(run_mesh(library, (0, 0), (30, 0), 0.0, 0.0, detail=1), 'oak_dark')
    posts = tris[(centroids(tris)[:, 2] < -1.0) & (centroids(tris)[:, 2] > -1.4)]
    assert posts[:, :, 1].min() < -0.2
    assert posts[:, :, 1].max() > 3.3


def test_lower_detail_is_cheaper(library) -> None:
    counts = [len(triangles(run_mesh(library, (0, 0), (40, 0), 0.0, 3.0, detail=d))) for d in (0, 1, 2)]
    assert counts[0] > counts[1] > counts[2]
    assert counts[2] < counts[0] / 3


def test_a_forty_metre_run_stays_inside_its_triangle_budget(library) -> None:
    assert len(triangles(run_mesh(library, (0, 0), (40, 0), 0.0, 4.0, detail=1))) < 6000
    assert len(triangles(run_mesh(library, (0, 0), (40, 0), 0.0, 4.0, detail=0))) < 6000


def test_detail_2_stakes_are_plain_boxes_without_points_or_walk_posts(library) -> None:
    mesh = run_mesh(library, (0, 0), (40, 0), detail=2)
    tris = triangles(mesh)
    stakes = triangles(run_mesh(library, (0, 0), (40, 0), detail=2, walkway=False), *STAKES)
    assert len(stakes) == 80 * 10                                            # five faces of two triangles on each of 80 stakes
    flat_tops = stakes[(stakes[:, :, 1].std(axis=1) < 1e-9)]
    assert len(flat_tops) >= 80 * 2                                          # every stake ends in a flat top, not a point
    assert len(triangles(mesh, 'oak_dark')) == 2 * 6                           # two rails of three faces each, and no posts, braces or bearers
    assert len(triangles(mesh, *STAKES)) > len(stakes)                         # the deck and its rail planks come as well
    assert len(tris) < 1000


def test_a_component_cache_builds_the_same_run(library) -> None:
    plain = run_mesh(library, (0, 0), (60, 10), 0.0, 1.0)
    cached = run_mesh(library, (0, 0), (60, 10), 0.0, 1.0, cached=True)
    assert len(triangles(cached)) == len(triangles(plain))
    a, b = (np.sort(triangles(m).reshape(-1, 3), axis=0) for m in (plain, cached))
    assert np.allclose(a, b, atol=1e-4)
    assert cached.components.stats['reused'] > cached.components.stats['built']


def test_the_same_stream_builds_the_same_run_and_another_stream_a_different_one(library) -> None:
    one = triangles(run_mesh(library, (0, 0), (20, 0), stream=Stream(4, 'a')))
    again = triangles(run_mesh(library, (0, 0), (20, 0), stream=Stream(4, 'a')))
    other = triangles(run_mesh(library, (0, 0), (20, 0), stream=Stream(4, 'b')))
    assert np.array_equal(one, again)
    assert not np.array_equal(one, other)


def test_a_run_shorter_than_half_a_metre_builds_nothing(library) -> None:
    assert run_mesh(library, (0, 0), (0.2, 0)).triangle_count() == 0


# --- the watch tower -------------------------------------------------------------------------------

def test_a_watch_tower_is_3_2_m_square_with_a_platform_at_4_6_m(library) -> None:
    tris = triangles(tower_mesh(library))
    ground = tris[tris[:, :, 1].max(axis=1) < 4.0]
    assert np.abs(ground[:, :, [0, 2]]).max() == pytest.approx(1.78, abs=0.1)        # the posts, the ladder standing out of the +z face
    c = centroids(tris)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    floor = tris[(np.abs(c[:, 1] - 4.6) < 1e-6) & (normal[:, 1] > 0)]
    assert len(floor) > 0
    assert floor[:, :, 0].min() == pytest.approx(-1.6, abs=1e-6) and floor[:, :, 0].max() == pytest.approx(1.6, abs=1e-6)
    assert floor[:, :, 2].min() == pytest.approx(-1.6, abs=1e-6) and floor[:, :, 2].max() == pytest.approx(1.6, abs=1e-6)


def test_the_tower_has_walls_to_1_2_m_an_open_stage_above_them_and_a_roof(library) -> None:
    tris = triangles(tower_mesh(library), 'oak_weathered')
    walls = tris[(tris[:, :, 1].max(axis=1) <= 1.2 + 1e-6) & (np.abs(centroids(tris)[:, [0, 2]]).max(axis=1) > 1.4)]
    assert len(walls) > 0 and walls[:, :, 1].max() == pytest.approx(1.2, abs=1e-6)
    everything = triangles(tower_mesh(library))
    c = centroids(everything)
    between = everything[(c[:, 1] > 1.3) & (c[:, 1] < 4.4) & (np.abs(c[:, [0, 2]]).max(axis=1) > 1.45)]
    assert len(between) > 0                                                 # braces climb the open stage
    roof = triangles(tower_mesh(library), 'roof_planks')
    assert roof[:, :, 1].max() > 6.0 + 1.0 and roof[:, :, 1].max() < 6.0 + 2.0
    assert np.abs(roof[:, :, [0, 2]]).max() == pytest.approx(1.6 + 0.55, abs=0.01)


def test_the_tower_hangs_a_lantern_and_the_height_sets_the_eaves(library) -> None:
    lamp = triangles(tower_mesh(library), 'lamp')
    assert len(lamp) > 0
    assert lamp[:, :, 1].min() > 4.6 and lamp[:, :, 1].max() < 6.0
    assert len(triangles(tower_mesh(library, detail=2), 'lamp')) == 0
    mesh = make_mesh(library)
    palisade_tower(Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=0), 0.0, 0.0, 0.0, stream=Stream(1), height=8.0)
    assert triangles(mesh, 'roof_planks')[:, :, 1].max() > 8.0 + 1.0


def test_the_tower_carries_either_a_brazier_or_pikes_by_stream(library) -> None:
    seen = {}
    for seed in range(12):
        mesh = tower_mesh(library, stream=Stream(seed, 'pick'))
        coals = len(triangles(mesh, 'lamp'))
        seen[coals] = seed
    assert len(seen) == 2                                                    # the brazier's coals add triangles of the lamp material


def test_the_tower_turns_with_yaw(library) -> None:
    def reach(yaw: float) -> tuple[float, float]:
        tris = triangles(tower_mesh(library, yaw=yaw))
        low = tris[tris[:, :, 1].max(axis=1) < 4.0]
        return float(np.abs(low[:, :, 0]).max()), float(np.abs(low[:, :, 2]).max())
    x0, z0 = reach(0.0)
    x1, z1 = reach(math.pi / 2)
    assert z0 > x0 + 0.05                                                    # the ladder stands out of the +z face
    assert x1 > z1 + 0.05                                                    # and out of the +x face after a quarter turn


def test_tower_triangle_budget(library) -> None:
    assert len(triangles(tower_mesh(library, detail=0))) < 8000
    assert len(triangles(tower_mesh(library, detail=2))) < len(triangles(tower_mesh(library, detail=0)))


# --- the gate-house --------------------------------------------------------------------------------

def inside_passage(tris: np.ndarray, *, half: float = PASSAGE / 2 - 0.05, top: float = 3.4, depth: float = 1.75) -> np.ndarray:
    c = centroids(tris)
    return tris[(np.abs(c[:, 0]) < half) & (c[:, 1] > 0.0) & (c[:, 1] < top) & (np.abs(c[:, 2]) < depth)]


def test_the_shut_gate_fills_the_passage_with_nothing_but_its_leaves(library) -> None:
    mesh = gate_mesh(library)
    blocked = inside_passage(triangles(mesh))
    assert len(blocked) > 50
    z = centroids(blocked)[:, 2]
    assert z.min() > -0.2 and z.max() < 0.1                                  # all of it in the thickness of the leaves
    leaves = inside_passage(triangles(mesh, 'door_oak'))
    assert len(leaves) > 0
    assert leaves[:, :, 0].min() < -2.0 and leaves[:, :, 0].max() > 2.0         # the leaves reach from jamb to jamb
    assert leaves[:, :, 1].max() >= 3.4


def test_the_open_gate_leaves_the_middle_of_the_passage_clear(library) -> None:
    mesh = gate_mesh(library, open_leaves=1.4)
    tris = triangles(mesh)
    assert len(inside_passage(tris, half=1.5)) == 0
    leaves = triangles(mesh, 'door_oak')
    assert len(leaves) > 0
    assert (np.abs(centroids(leaves)[:, 0]) > 1.5).all()
    assert centroids(leaves)[:, 2].min() < -1.5                              # swung toward the village, which is -z here


def test_the_leaves_swing_toward_the_village_and_not_toward_the_road(library) -> None:
    leaves = triangles(gate_mesh(library, open_leaves=1.0), 'door_oak')
    assert leaves[:, :, 2].min() < -1.2 and leaves[:, :, 2].max() < 0.3
    for sign in (-1.0, 1.0):                                                 # both hinges are on the jambs
        side = leaves[np.sign(centroids(leaves)[:, 0]) == sign]
        assert abs(side[:, :, 0]).max() == pytest.approx(2.1, abs=0.1)


def test_the_passage_is_4_2_m_wide_and_3_6_m_clear_under_the_bridge(library) -> None:
    tris = triangles(gate_mesh(library))
    c = centroids(tris)
    towers = tris[(c[:, 1] < 4.0) & (np.abs(c[:, 2]) < 1.7) & (np.abs(np.abs(c[:, 0]) - 2.1) < 1e-6)]
    assert len(towers) > 0                                                   # the faces of the towers stand at +-2.1
    framing = triangles(gate_mesh(library), 'oak_dark', 'oak_weathered')                      # all but the leaves
    over = framing[(np.abs(centroids(framing)[:, 0]) < 2.0) & (centroids(framing)[:, 1] > 3.4) & (centroids(framing)[:, 1] < 4.3)]
    assert len(over) > 0
    assert over[:, :, 1].min() >= 3.6 - 1e-6                                 # the lintel and the bridge beams
    bridge = tris[(np.abs(c[:, 1] - 4.2) < 1e-6) & (np.abs(c[:, 0]) < 2.0) & (np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])[:, 1] > 0)]
    assert len(bridge) > 0
    assert bridge[:, :, 0].min() == pytest.approx(-2.1, abs=1e-6) and bridge[:, :, 0].max() == pytest.approx(2.1, abs=1e-6)


def test_the_gate_house_spans_the_gate_half_width_along_the_wall(library) -> None:
    tris = triangles(gate_mesh(library))
    c = centroids(tris)
    below_roof = tris[c[:, 1] < 6.5]
    assert below_roof[:, :, 0].max() == pytest.approx(GATE_HALF, abs=1e-6)
    assert below_roof[:, :, 0].min() == pytest.approx(-GATE_HALF, abs=1e-6)
    assert math.isclose(GATE_HALF, PASSAGE / 2 + 3.5)
    platform = tris[(np.abs(c[:, 1] - 4.8) < 1e-6) & (np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])[:, 1] > 0)
                    & (np.abs(c[:, 0]) > 2.2)]
    assert len(platform) > 0                                                 # the platforms of the towers


def test_the_gate_turns_so_that_the_road_runs_along_direction(library) -> None:
    for direction in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.6, 0.8)):
        road = np.array(direction)
        wall = np.array([-road[1], road[0]])
        tris = triangles(gate_mesh(library, direction=direction))
        below = tris[centroids(tris)[:, 1] < 6.5][:, :, [0, 2]]
        assert np.abs(below @ wall).max() == pytest.approx(GATE_HALF, abs=1e-6), direction
        assert np.abs(below @ road).max() < 2.4, direction                 # the drop bar leans out to 2.32 m
        leaves = triangles(gate_mesh(library, direction=direction, open_leaves=1.2), 'door_oak')
        assert float((leaves[:, :, [0, 2]] @ road).mean()) > 0.2, direction  # the swung leaves lie on the village side


def test_a_drop_bar_leans_by_the_gate_on_the_village_side(library) -> None:
    tris = triangles(gate_mesh(library), 'oak_dark')
    bar = tris[(centroids(tris)[:, 2] < -1.8) & (centroids(tris)[:, 0] > 2.2) & (centroids(tris)[:, 0] < 2.7) & (tris[:, :, 1].max(axis=1) < 3.5)]
    assert len(bar) > 0
    assert bar[:, :, 1].min() < 0.1 and bar[:, :, 1].max() > 3.0


def test_each_tower_has_a_ladder_a_roof_and_the_bridge_a_rail(library) -> None:
    mesh = gate_mesh(library)
    roof = triangles(mesh, 'roof_planks')
    assert (roof[:, :, 0] > 0).any() and (roof[:, :, 0] < 0).any()
    assert roof[:, :, 1].max() > 7.1
    tris = triangles(mesh)
    c = centroids(tris)
    rung_side = tris[(c[:, 2] < -1.8) & (np.abs(c[:, 0]) > 3.0) & (c[:, 1] < 4.8)]
    assert len(rung_side) > 20
    rail = tris[(c[:, 1] > 4.2 + 0.4) & (c[:, 1] < 4.2 + 1.2) & (np.abs(c[:, 0]) < 2.0) & (np.abs(c[:, 2] + 0.7) < 0.7)]
    assert len(rail) > 0


def test_gate_leaves_have_iron_straps_on_the_village_face(library) -> None:
    mesh = gate_mesh(library)
    iron = triangles(mesh, 'iron')
    straps = iron[(np.abs(centroids(iron)[:, 0]) < 2.1) & (centroids(iron)[:, 2] > -0.2) & (centroids(iron)[:, 2] < 0.05)]
    assert len(straps) >= 6 * 12 // 2
    assert straps[:, :, 2].min() < -0.09                                      # on the -z face
    assert len(triangles(gate_mesh(library, detail=2), 'iron')) < len(iron)


def test_gate_house_triangle_budget(library) -> None:
    counts = [len(triangles(gate_mesh(library, detail=d))) for d in (0, 1, 2)]
    assert counts[0] < 25000
    assert counts[0] >= counts[1] > counts[2]
