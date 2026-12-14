"""The grown outline: an irregular closed ring that keeps every place inside by its margin, with one straight gate edge."""
from __future__ import annotations

import math

import numpy as np
import pytest

from openglcontext_towns.enclosure import grown_outline, offset_outline, outline_roughness
from openglcontext_towns.fortifications import palisade_pieces
from openglcontext_towns.geometry import area, distance_to_polyline, points_in_polygon, segment_intersection


def _places() -> tuple[np.ndarray, np.ndarray]:
    """Forty places in a lopsided cluster: a long arm to the south-east and a short one to the west, each with its own margin."""
    rng = np.random.default_rng(3)
    arm = np.stack([np.linspace(0.0, 40.0, 20), np.linspace(0.0, 50.0, 20)], axis=1) + rng.normal(0.0, 3.0, (20, 2))
    west = np.stack([np.linspace(0.0, -35.0, 12), np.linspace(0.0, 4.0, 12)], axis=1) + rng.normal(0.0, 3.0, (12, 2))
    core = rng.normal(0.0, 12.0, (8, 2))
    pts = np.vstack([arm, west, core])
    return pts, rng.uniform(10.0, 18.0, len(pts))


def _simple(ring: np.ndarray) -> bool:
    n = len(ring)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if segment_intersection(ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n]) is not None:
                return False
    return True


def _gate() -> tuple[float, float]:
    """A gate on the far south of the cluster, where the wall's outermost point is."""
    pts, margins = _places()
    k = int(np.argmax(pts[:, 1] + margins))
    return float(pts[k, 0]), float(pts[k, 1] + margins[k])


GATE = _gate()


@pytest.fixture(scope='module')
def ring() -> np.ndarray:
    pts, margins = _places()
    return grown_outline(pts, margins, gate=GATE, seed=5)


def test_every_place_is_inside_by_its_margin(ring: np.ndarray) -> None:
    pts, margins = _places()
    assert points_in_polygon(pts, ring).all()
    closed = np.vstack([ring, ring[:1]])
    assert (distance_to_polyline(pts, closed) >= margins - 1e-6).all()


def test_the_ring_is_counter_clockwise_simple_and_not_too_fine(ring: np.ndarray) -> None:
    assert area(ring) > 0.0
    assert _simple(ring)
    assert 12 <= len(ring) <= 80


def test_edge_zero_is_the_straight_gate_edge_centred_on_the_gate(ring: np.ndarray) -> None:
    assert np.allclose((ring[0] + ring[1]) / 2.0, GATE)
    assert np.isclose(np.linalg.norm(ring[0] - ring[1]), 18.0)
    assert ring[0][1] == pytest.approx(ring[1][1])
    pieces, towers = palisade_pieces(ring, 0, 5.6)
    gaps = [float(np.linalg.norm(b0 - a1)) for (_a0, b0), (a1, _b1) in zip(pieces, pieces[1:] + pieces[:1])]
    assert sum(g > 0.05 for g in gaps) == 1
    assert towers


def test_the_wall_does_not_stand_out_beyond_the_gate(ring: np.ndarray) -> None:
    assert ring[:, 1].max() <= GATE[1] + 1e-6
    assert ring[2:, 1].max() < GATE[1] - 0.2


def test_the_ring_is_not_an_oval(ring: np.ndarray) -> None:
    assert outline_roughness(ring) > 8.0
    centre = ring.mean(axis=0)
    radius = np.hypot(*(ring - centre).T)
    assert radius.max() - radius.min() > 25.0


def test_the_ring_is_the_same_for_the_same_seed_and_another_for_another() -> None:
    pts, margins = _places()
    a = grown_outline(pts, margins, gate=GATE, seed=5)
    b = grown_outline(pts, margins, gate=GATE, seed=5)
    c = grown_outline(pts, margins, gate=GATE, seed=6)
    assert np.array_equal(a, b)
    assert a.shape != c.shape or not np.allclose(a, c)


def test_more_roughness_gives_a_less_regular_ring() -> None:
    pts, margins = _places()
    smooth = grown_outline(pts, margins, gate=GATE, seed=5, roughness=0.0, bulges=0)
    rough = grown_outline(pts, margins, gate=GATE, seed=5, roughness=8.0, bulges=5)
    assert area(rough) > area(smooth)
    assert points_in_polygon(pts, rough).all()


def test_the_hull_weight_pulls_the_ring_toward_the_convex_hull() -> None:
    pts, margins = _places()
    tight = grown_outline(pts, margins, gate=GATE, seed=5, hull=0.0, roughness=0.0, bulges=0)
    hull = grown_outline(pts, margins, gate=GATE, seed=5, hull=1.0, roughness=0.0, bulges=0)
    assert area(hull) > area(tight)


def test_a_vertex_on_steep_ground_slides_out_to_gentler_ground() -> None:
    pts, margins = _places()

    def height(x: np.ndarray, z: np.ndarray) -> np.ndarray:
        # a steep bank 1 m high in 2 m along a line east of the cluster
        return np.clip(0.5 * (np.asarray(x) - 78.0), 0.0, 1.0) * 6.0

    flat = grown_outline(pts, margins, gate=GATE, seed=5)
    graded = grown_outline(pts, margins, gate=GATE, seed=5, height=height, slope_limit=0.35)

    def on_bank(r: np.ndarray) -> int:
        return int(((r[:, 0] > 77.0) & (r[:, 0] < 80.5)).sum())

    assert on_bank(graded) <= on_bank(flat)


def test_offset_outline_moves_every_vertex_out(ring: np.ndarray) -> None:
    wide = offset_outline(ring, 10.0)
    assert area(wide) > area(ring)
    assert points_in_polygon(ring, wide).all()
    closed = np.vstack([wide, wide[:1]])
    assert (distance_to_polyline(ring, closed) > 6.0).all()


def test_a_gate_on_any_side_gets_its_edge_across_its_outward_direction() -> None:
    pts, margins = _places()
    k = int(np.argmax(pts[:, 0] + margins))
    east = (float(pts[k, 0] + margins[k]), float(pts[k, 1]))
    ring = grown_outline(pts, margins, gate=east, outward=(1.0, 0.0), seed=2)
    assert np.allclose((ring[0] + ring[1]) / 2.0, east)
    edge = ring[1] - ring[0]
    assert abs(edge[0]) < 1e-6 and math.isclose(abs(edge[1]), 18.0)
    assert area(ring) > 0.0
