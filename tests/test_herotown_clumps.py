"""Tree clumps: their size, their mix, the gap between them and the share of the compass that has trees in it."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.herotown.clumps import SPECIES, clump_centres, direction_coverage, make_clumps


def _everywhere(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.hypot(x, z) < 560.0


def test_a_clump_has_five_to_ten_trees_of_mixed_kinds_and_sizes() -> None:
    centres = clump_centres((-560, -560, 560, 560), _everywhere, seed=3)
    clumps = make_clumps(centres, seed=3)
    assert len(clumps) > 20
    for c in clumps:
        assert 5 <= len(c.trees) <= 10
    assert all(len({t.species for t in c.trees}) >= 2 for c in clumps if len(c.trees) >= 7)
    heights = [t.height for c in clumps for t in c.trees]
    assert max(heights) - min(heights) > 5.0
    assert {t.species for c in clumps for t in c.trees} == set(SPECIES)


def test_trees_in_a_clump_do_not_touch() -> None:
    clumps = make_clumps(clump_centres((-300, -300, 300, 300), _everywhere, seed=4), seed=4)
    for c in clumps:
        for i, a in enumerate(c.trees):
            for b in c.trees[i + 1:]:
                assert math.hypot(a.dx - b.dx, a.dz - b.dz) >= 2.6 - 1e-9


def test_clumps_are_spaced_and_leave_no_wide_open_ground() -> None:
    centres = clump_centres((-400, -400, 400, 400), _everywhere, seed=5, spacing=78.0, max_gap=120.0)
    d = np.hypot(centres[:, None, 0] - centres[None, :, 0], centres[:, None, 1] - centres[None, :, 1])
    np.fill_diagonal(d, np.inf)
    nearest = d.min(axis=1)
    # almost all keep their spacing; the few the gap repair added may be closer
    assert (nearest >= 78.0 * 0.85 - 1e-6).mean() > 0.9
    gx, gz = np.meshgrid(np.arange(-400.0, 401.0, 20.0), np.arange(-400.0, 401.0, 20.0))
    ok = _everywhere(gx.ravel(), gz.ravel())
    pts = np.stack([gx.ravel()[ok], gz.ravel()[ok]], axis=1)
    gap = np.min(np.hypot(pts[:, None, 0] - centres[None, :, 0], pts[:, None, 1] - centres[None, :, 1]), axis=1)
    assert gap.max() <= 120.0 + 14.0


def test_almost_every_direction_has_trees() -> None:
    centres = clump_centres((-560, -560, 560, 560), lambda x, z: np.hypot(x, z) > 160.0, seed=6)
    clumps = make_clumps(centres, seed=6)
    for view in ((0.0, 0.0), (0.0, 120.0), (80.0, -60.0)):
        assert direction_coverage(view, clumps) >= 0.9


def test_coverage_of_no_clumps_is_zero() -> None:
    assert direction_coverage((0.0, 0.0), []) == 0.0
