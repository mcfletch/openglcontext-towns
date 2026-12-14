"""Street layouts that no town has: bridges a few metres apart, and slivers of block between roads."""
from __future__ import annotations

import numpy as np

from openglcontext_towns.streets import drop_crowded_bridges, remove_slivers


def line(ident: str, kind: str, *points: tuple[float, float], spacing: float = 3.0) -> tuple[str, str, np.ndarray]:
    pts = np.array(points, dtype='f8')
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.unique(np.append(np.arange(0.0, s[-1] + 1e-9, spacing), s[-1]))
    return ident, kind, np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def river(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (z > 40.0) & (z < 60.0)


def wet_vertices(lines) -> dict[str, int]:
    return {ident: int(river(pts[:, 0], pts[:, 1]).sum()) for ident, _kind, pts in lines}


def test_of_two_bridges_a_few_metres_apart_the_lesser_road_stops_at_the_bank() -> None:
    lines = [line('m1', 'main', (0, 0), (0, 100)), line('s1', 'street', (20, 0), (20, 100))]
    kept = drop_crowded_bridges(lines, river, 55.0)
    wet = wet_vertices(kept)
    assert wet['m1'] > 0                                                      # the main way still crosses
    assert all(count == 0 for ident, count in wet.items() if ident.startswith('s1'))   # the street's pieces are on the banks
    pieces = [pts for ident, _k, pts in kept if ident.startswith('s1')]
    assert len(pieces) == 2 and all(len(p) >= 2 for p in pieces)


def test_bridges_far_enough_apart_are_both_kept() -> None:
    lines = [line('m1', 'main', (0, 0), (0, 100)), line('s1', 'street', (120, 0), (120, 100))]
    assert all(count > 0 for count in wet_vertices(drop_crowded_bridges(lines, river, 55.0)).values())


def test_a_road_that_does_not_cross_water_is_left_alone() -> None:
    lines = [line('s1', 'street', (0, 0), (0, 30))]
    assert drop_crowded_bridges(lines, river, 55.0)[0][2].tolist() == lines[0][2].tolist()


def test_of_two_streets_ten_metres_apart_one_is_removed() -> None:
    lines = [line('s1', 'street', (-60, 0), (60, 0)), line('s2', 'street', (-60, 10), (60, 10)),
             line('m1', 'main', (-60, 0), (-60, 10)), line('m2', 'main', (60, 0), (60, 10))]
    kept = {ident for ident, _k, _p in remove_slivers(lines, keep=())}
    assert {'m1', 'm2'} <= kept and len(kept & {'s1', 's2'}) == 1


def test_streets_the_plan_draws_and_quays_are_not_removed() -> None:
    lines = [line('quay0l', 'street', (-60, 0), (60, 0)), line('s2', 'street', (-60, 12), (60, 12)),
             line('m1', 'main', (-60, 0), (-60, 12)), line('m2', 'main', (60, 0), (60, 12))]
    kept = {ident for ident, _k, _p in remove_slivers(lines, keep=('s2',))}
    assert {'quay0l', 's2', 'm1', 'm2'} <= kept


def test_blocks_wide_enough_to_build_on_are_kept() -> None:
    lines = [line('s1', 'street', (-60, 0), (60, 0)), line('s2', 'street', (-60, 50), (60, 50)),
             line('m1', 'main', (-60, 0), (-60, 50)), line('m2', 'main', (60, 0), (60, 50))]
    kept = remove_slivers(lines, keep=())
    assert len(kept) == 4


def arc(radius: float, degrees: float, centre=(0.0, 0.0)):
    angles = np.radians(np.linspace(0.0, degrees, int(degrees / 10) + 1))
    return [(centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)) for a in angles]


def dry(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.zeros(np.broadcast(x, z).shape, dtype=bool)


def test_a_ring_that_all_but_closes_is_closed() -> None:
    from openglcontext_towns.streets import regularise
    lines = [line('market-ring', 'street', *arc(25.0, 340.0), spacing=4.0)]
    ring = regularise(lines, boundary=np.array([[-500, -500], [500, -500], [500, 500], [-500, 500]], dtype='f8'), wet=dry)[0][2]
    assert np.allclose(ring[0], ring[-1])


def test_a_long_way_that_ends_near_its_own_start_is_not_a_ring_when_the_gap_is_wide() -> None:
    from openglcontext_towns.streets import regularise
    lines = [line('s1', 'street', *arc(25.0, 200.0), spacing=4.0)]
    way = regularise(lines, boundary=np.array([[-500, -500], [500, -500], [500, 500], [-500, 500]], dtype='f8'), wet=dry)[0][2]
    assert not np.allclose(way[0], way[-1])


def test_a_street_that_stops_short_of_a_ring_and_points_at_it_is_carried_to_it() -> None:
    from openglcontext_towns.streets import regularise
    ring = line('market-ring', 'street', *arc(25.0, 360.0), spacing=4.0)
    spoke = line('s1', 'street', (60, 0), (40, 0), spacing=4.0)               # ends 15 m short of the ring, heading at it
    out = {i: p for i, _k, p in regularise([ring, spoke], boundary=np.array([[-500, -500], [500, -500], [500, 500], [-500, 500]], dtype='f8'), wet=dry)}
    assert np.allclose(out['s1'][-1], (25.0, 0.0), atol=0.2)


def test_a_street_that_points_away_from_a_ring_is_left_where_it_is() -> None:
    from openglcontext_towns.streets import regularise
    ring = line('market-ring', 'street', *arc(25.0, 360.0), spacing=4.0)
    spoke = line('s1', 'street', (40, 0), (60, 0), spacing=4.0)
    out = {i: p for i, _k, p in regularise([ring, spoke], boundary=np.array([[-500, -500], [500, -500], [500, 500], [-500, 500]], dtype='f8'), wet=dry)}
    assert np.allclose(out['s1'][-1], (60.0, 0.0))


def test_an_extension_does_not_cross_water() -> None:
    from openglcontext_towns.streets import regularise
    ring = line('market-ring', 'street', *arc(25.0, 360.0), spacing=4.0)
    spoke = line('s1', 'street', (60, 0), (40, 0), spacing=4.0)
    wet = lambda x, z: (np.asarray(x) > 30.0) & (np.asarray(x) < 36.0)  # noqa: E731 - a river between the street's end and the ring
    out = {i: p for i, _k, p in regularise([ring, spoke], boundary=np.array([[-500, -500], [500, -500], [500, 500], [-500, 500]], dtype='f8'), wet=wet)}
    assert np.allclose(out['s1'][-1], (40.0, 0.0))


def test_an_end_joins_the_side_of_a_road_rather_than_the_end_of_another() -> None:
    """Two ways that stop near each other and near a quay: both are taken to the quay, not to each other."""
    from openglcontext_towns.streets import join_ways
    quay = line('quay0l', 'street', (-40, 0), (40, 0), spacing=4.0)
    first = line('m1', 'main', (0, -30), (0, 3.0))                  # stops 3 m short of the quay
    second = line('s1', 'street', (0.7, 3.2), (30, 3.2))             # starts 0.7 m from the end of the first
    joined = {i: p for i, _k, p in join_ways([quay, first, second], 9.0)}
    assert np.allclose(joined['m1'][-1], (0.0, 0.0), atol=1e-6)
    assert np.isclose(joined['s1'][0][1], 0.0, atol=1e-6)


def test_a_ring_is_closed_as_a_circle_not_with_a_straight_line() -> None:
    from openglcontext_towns.streets import regularise
    ring = regularise([line('market-ring', 'street', *arc(25.0, 330.0), spacing=4.0)],
                      boundary=np.array([[-500, -500], [500, -500], [500, 500], [-500, 500]], dtype='f8'), wet=dry)[0][2]
    assert np.allclose(ring[0], ring[-1])
    assert np.allclose(np.linalg.norm(ring, axis=1), 25.0, atol=0.1)                         # every vertex, the closing ones too, is on the circle
    angles = np.degrees(np.arctan2(ring[:, 1], ring[:, 0])) % 360.0
    assert ((angles > 335.0) & (angles < 359.0)).sum() >= 1                                  # and the gap has a vertex along its arc


def acute(angle: float):
    """A street arriving at the middle of a long street along z = 0 at ``angle`` degrees from it, with room to bend."""
    a = np.radians(angle)
    return [line('main', 'main', (-120, 0), (120, 0)), line('s1', 'street', (60 * np.cos(a), 60 * np.sin(a)), (0, 0), spacing=4.0)]


def squared(lines):
    from openglcontext_towns.streets import square_junctions
    return {i: p for i, _k, p in square_junctions(lines)}


def arrival(pts: np.ndarray) -> float:
    """The angle, degrees from the street it meets (the x axis), at which a way arrives at its last point."""
    d = pts[-1] - pts[-2]
    return float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]))))


def test_a_street_meeting_another_at_a_sharp_angle_is_bent_to_arrive_square() -> None:
    out = squared(acute(35.0))['s1']
    assert np.allclose(out[-1], (0.0, 0.0), atol=1e-6)                       # it still ends where it did
    assert arrival(out) > 75.0
    assert np.allclose(out[0], (60 * np.cos(np.radians(35.0)), 60 * np.sin(np.radians(35.0))))   # and starts where it did


def test_a_street_that_already_arrives_nearly_square_is_left_alone() -> None:
    lines = acute(80.0)
    assert np.allclose(squared(lines)['s1'], lines[1][2])


def test_a_street_too_short_to_bend_is_left_alone() -> None:
    a = np.radians(35.0)
    lines = [line('main', 'main', (-120, 0), (120, 0)), line('s1', 'street', (8 * np.cos(a), 8 * np.sin(a)), (0, 0), spacing=4.0)]
    assert np.allclose(squared(lines)['s1'], lines[1][2])


def test_a_street_running_close_beside_another_is_collapsed_into_it() -> None:
    from openglcontext_towns.streets import collapse_parallels
    lines = [line('s1', 'street', (-60, 0), (60, 0)), line('s2', 'street', (-50, 6), (40, 6)), line('s3', 'street', (0, -80), (0, 80))]
    out = {i: p for i, _k, p in collapse_parallels(lines)}
    assert 's1' in out and 's3' in out
    assert 's2' not in out or float(np.ptp(out['s2'][:, 0])) < 14.0         # the shorter is gone, or only a stub of it is left


def test_streets_far_enough_apart_are_both_kept() -> None:
    from openglcontext_towns.streets import collapse_parallels
    lines = [line('s1', 'street', (-60, 0), (60, 0)), line('s2', 'street', (-60, 30), (60, 30))]
    assert [ident for ident, _k, _p in collapse_parallels(lines)] == ['s1', 's2']


def test_ways_that_cross_are_not_collapsed_where_they_only_pass_one_another() -> None:
    from openglcontext_towns.streets import collapse_parallels
    lines = [line('s1', 'street', (-60, 0), (60, 0)), line('s2', 'street', (0, -60), (0, 60))]
    assert len(collapse_parallels(lines)) == 2


def test_a_quay_is_not_collapsed_into_a_street_beside_it() -> None:
    from openglcontext_towns.streets import collapse_parallels
    lines = [line('s1', 'main', (-60, 0), (60, 0)), line('quay0l', 'street', (-60, 5), (60, 5))]
    assert 'quay0l' in {i for i, _k, _p in collapse_parallels(lines)}


def test_a_wandering_way_is_straightened_and_keeps_its_ends_and_its_junctions() -> None:
    from openglcontext_towns.streets import straighten
    x = np.arange(-60.0, 61.0, 6.0)
    zigzag = np.stack([x, 1.2 * np.where(np.arange(len(x)) % 2 == 0, 1.0, -1.0)], axis=1)
    lines = [('s1', 'street', zigzag), line('s2', 'street', (zigzag[5][0], zigzag[5][1]), (zigzag[5][0], 80.0))]
    out = {i: p for i, _k, p in straighten(lines)}
    assert np.allclose(out['s1'][0], zigzag[0]) and np.allclose(out['s1'][-1], zigzag[-1])
    assert any(np.allclose(v, zigzag[5]) for v in out['s1'])                              # where s2 leaves it
    assert len(out['s1']) < len(zigzag) - 3


def test_a_ring_is_not_straightened() -> None:
    from openglcontext_towns.streets import straighten
    ring = line('market-ring', 'street', *arc(25.0, 360.0), spacing=4.0)
    assert len(straighten([ring])[0][2]) == len(ring[2])


def test_a_quay_is_not_straightened() -> None:
    from openglcontext_towns.streets import straighten
    x = np.arange(-60.0, 61.0, 6.0)
    quay = ('quay0l', 'street', np.stack([x, 1.2 * np.where(np.arange(len(x)) % 2 == 0, 1.0, -1.0)], axis=1))
    assert len(straighten([quay])[0][2]) == len(quay[2])


def test_straightening_that_would_put_a_way_in_the_water_is_not_done() -> None:
    from openglcontext_towns.streets import straighten
    # a way that bends round a pond: straightened, it would cut across it
    bend = ('s1', 'street', np.array([[0.0, 0.0], [10.0, 6.0], [20.0, 9.0], [30.0, 6.0], [40.0, 0.0]]))
    pond = lambda x, z: (np.asarray(x) > 12.0) & (np.asarray(x) < 28.0) & (np.asarray(z) < 7.5)  # noqa: E731 - the pond the way stays dry of
    assert len(straighten([bend], tolerance=4.0, wet=pond)[0][2]) == len(bend[2])
    assert len(straighten([bend], tolerance=4.0)[0][2]) < len(bend[2])


WALL = np.array([[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]])


def test_a_road_that_reaches_the_wall_without_a_gate_stops_short_of_it() -> None:
    from openglcontext_towns.streets import stand_off_wall
    lines = [line('s1', 'street', (0, 0), (0, 100)), line('s2', 'street', (-100, 50), (100, 50))]
    out, ends = stand_off_wall(lines, WALL, gates=[np.array([0.0, -100.0])])
    got = {i: p for i, _k, p in out}
    assert np.isclose(got['s1'][-1][1], 94.0, atol=0.3) and np.isclose(got['s1'][-1][0], 0.0, atol=0.3)    # 6 m short of the wall at y = 100
    assert len(ends) == 3                                                                                  # three roads reached it, without gates
    assert all(float(np.linalg.norm(point - np.clip(point, -100, 100))) < 1e-9 for point, _heading in ends)


def test_a_road_that_reaches_the_wall_at_a_gate_is_left_alone() -> None:
    from openglcontext_towns.streets import stand_off_wall
    lines = [line('s1', 'street', (0, 0), (0, 100))]
    out, ends = stand_off_wall(lines, WALL, gates=[np.array([0.0, 100.0])])
    assert np.allclose(out[0][2][-1], (0.0, 100.0)) and ends == []


def test_a_road_that_stays_inside_is_left_alone() -> None:
    from openglcontext_towns.streets import stand_off_wall
    lines = [line('s1', 'street', (0, 0), (0, 60))]
    out, ends = stand_off_wall(lines, WALL, gates=[])
    assert np.allclose(out[0][2], lines[0][2]) and ends == []


def wavering(ident: str, kind: str, amplitude: float, apart: float = 0.0):
    x = np.arange(-60.0, 61.0, 6.0)
    return ident, kind, np.stack([x, apart + amplitude * np.where(np.arange(len(x)) % 2 == 0, 1.0, -1.0)], axis=1)


def test_a_main_way_is_straightened_further_than_a_street_and_a_street_further_than_a_lane() -> None:
    from openglcontext_towns.streets import straighten
    lines = [wavering('m1', 'main', 3.0), wavering('s1', 'street', 3.0, 60.0), wavering('l1', 'lane', 3.0, 120.0)]
    kept = {i: len(p) for i, _k, p in straighten(lines)}
    assert kept['m1'] < kept['s1'] <= kept['l1']
    assert kept['m1'] <= 3                                                    # a main way of that wander is a straight line


def test_ways_named_chaotic_are_left_as_they_wander() -> None:
    from openglcontext_towns.streets import straighten
    lines = [wavering('s1', 'street', 1.5), wavering('s2', 'street', 1.5, 60.0)]
    kept = {i: len(p) for i, _k, p in straighten(lines, chaotic={'s2'})}
    assert kept['s1'] < kept['s2'] == len(lines[1][2])


def test_a_main_way_is_squared_at_angles_a_lane_is_left_at() -> None:
    from openglcontext_towns.streets import square_junctions
    a = np.radians(72.0)
    make = lambda kind: [line('main', 'main', (-120, 0), (120, 0)), line('x', kind, (60 * np.cos(a), 60 * np.sin(a)), (0, 0), spacing=4.0)]  # noqa: E731 - one road at a shallow angle
    squared_main = {i: p for i, _k, p in square_junctions(make('main'))}['x']
    squared_lane = {i: p for i, _k, p in square_junctions(make('lane'))}['x']
    assert arrival(squared_main) > 80.0 and arrival(squared_lane) < 75.0


def test_a_chaotic_way_is_not_squared() -> None:
    from openglcontext_towns.streets import square_junctions
    lines = acute(35.0)
    assert np.allclose({i: p for i, _k, p in square_junctions(lines, chaotic={'s1'})}['s1'], lines[1][2])


def turning(points: np.ndarray) -> float:
    """The heading change along a way, degrees for each 100 m."""
    d = np.diff(points, axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    change = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)
    return float(np.degrees(change).sum() / np.linalg.norm(d, axis=1).sum() * 100.0)


def test_a_chaotic_way_gets_bends_and_keeps_its_ends_and_junctions() -> None:
    from openglcontext_towns.streets import wobble
    lane = line('s2', 'street', (-60, 0), (60, 0), spacing=12.0)
    cross = line('x', 'street', (0, 0), (0, 80))
    out = {i: p for i, _k, p in wobble([lane, cross], {'s2'}, seed=4)}
    assert np.allclose(out['s2'][0], lane[2][0]) and np.allclose(out['s2'][-1], lane[2][-1])
    assert any(np.allclose(v, (0.0, 0.0)) for v in out['s2'])                       # where x leaves it
    assert float(np.abs(out['s2'][:, 1]).max()) <= 2.0 and turning(out["s2"]) > 25.0
    assert np.array_equal(out['x'], cross[2])                                       # a way that is not chaotic is as it was


def test_the_wobble_is_the_same_for_the_same_seed_and_differs_between_seeds() -> None:
    from openglcontext_towns.streets import wobble
    lane = line('s2', 'street', (-60, 0), (60, 0), spacing=12.0)
    first = wobble([lane], {'s2'}, seed=4)[0][2]
    assert np.array_equal(first, wobble([lane], {'s2'}, seed=4)[0][2])
    assert not np.array_equal(first, wobble([lane], {'s2'}, seed=5)[0][2])


def test_a_ring_and_a_quay_are_not_wobbled() -> None:
    from openglcontext_towns.streets import wobble
    ring = line('market-ring', 'street', *arc(25.0, 360.0), spacing=4.0)
    quay = line('quay0l', 'street', (-60, 0), (60, 0), spacing=12.0)
    out = wobble([ring, quay], {'market-ring', 'quay0l'}, seed=4)
    assert np.array_equal(out[0][2], ring[2]) and np.array_equal(out[1][2], quay[2])


def test_crowded_ground_keeps_more_of_a_ways_bends() -> None:
    from openglcontext_towns.streets import straighten
    lines = [wavering('s1', 'street', 2.5)]
    open_town = len(straighten(lines)[0][2])
    packed = len(straighten(lines, crowding=1.0)[0][2])
    assert packed > open_town


def test_a_crowded_town_keeps_blocks_too_thin_for_an_open_one() -> None:
    lines = [line('s1', 'street', (-60, 0), (60, 0)), line('s2', 'street', (-60, 11), (60, 11)),
             line('m1', 'main', (-60, 0), (-60, 11)), line('m2', 'main', (60, 0), (60, 11))]
    assert len(remove_slivers(lines, keep=())) == 3
    assert len(remove_slivers(lines, keep=(), crowding=1.0)) == 4
