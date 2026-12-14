"""The storeroom's glass-fronted cases: small cases of wood and brass for one wand, ring, pendant or dagger, and a freestanding vitrine for a crystal ball.

Each is a tray of oak with a bed of velvet, four brass posts, panes of glass on the top, front, back and sides, a brass plaque and a keyhole on the front rail. The item
stands on the velvet: :data:`CASE_BED` gives the height of the bed's top above each case's floor, and :data:`CASE_HOLDS` the item kinds that go in each.
"""
from __future__ import annotations

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, massing
from openglcontext_towns.heroes.furnishings_shop import piece, sphere

__all__ = ['CASE_BED', 'CASE_HOLDS', 'CASE_SIZES']

#: The width, height and depth of each case.
CASE_SIZES: dict[str, tuple[float, float, float]] = {
    'store_case_wand': (0.46, 0.14, 0.16),
    'store_case_ring': (0.2, 0.17, 0.2),
    'store_case_pendant': (0.22, 0.26, 0.17),
    'store_case_dagger': (0.6, 0.14, 0.2),
    'store_vitrine': (0.5, 1.3, 0.5),
}
#: The height of the top of the velvet above each case's floor, which is where the item in it stands.
CASE_BED: dict[str, float] = {'store_case_wand': 0.066, 'store_case_ring': 0.092, 'store_case_pendant': 0.07, 'store_case_dagger': 0.066, 'store_vitrine': 0.862}
#: The kinds of item that go in each case, one to a case.
CASE_HOLDS: dict[str, tuple[str, ...]] = {
    'store_case_wand': ('wand_oak', 'wand_bone'), 'store_case_ring': ('ring_gold', 'ring_jade'), 'store_case_pendant': ('amulet_eye', 'amulet_moon'),
    'store_case_dagger': ('dagger_curved',), 'store_vitrine': ('crystal_ball', 'orb_glass'),
}


def _glass(f: Frame, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> None:
    """The panes of a glass box: front, back, left, right and top."""
    if f.detail >= 1:
        f.quad('glass_clear', (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
        f.quad('glass_clear', (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0))
        return
    f.quad('glass_clear', (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
    f.quad('glass_clear', (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0))
    f.quad('glass_clear', (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))
    f.quad('glass_clear', (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1))
    f.quad('glass_clear', (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0))


def _frame_and_front(f: Frame, w: float, base: float, top: float, d: float) -> None:
    """Four brass posts, a brass cap round the top, the keyhole plate and the little plaque on the front rail."""
    post = 0.01
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            box(f, 'brass', (sx * (w / 2 - post) - post / 2, base, sz * (d / 2 - post) - post / 2), (sx * (w / 2 - post) + post / 2, top, sz * (d / 2 - post) + post / 2), grain=1)
    for z in (-1.0, 1.0):
        box(f, 'brass', (-w / 2, top - 0.008, z * (d / 2 - 0.01) - 0.005), (w / 2, top, z * (d / 2 - 0.01) + 0.005), grain=0)
    for x in (-1.0, 1.0):
        box(f, 'brass', (x * (w / 2 - 0.01) - 0.005, top - 0.008, -d / 2), (x * (w / 2 - 0.01) + 0.005, top, d / 2), grain=2)
    if f.detail == 0:
        box(f, 'brass', (w / 2 - 0.07, 0.006, d / 2 + 0.0), (w / 2 - 0.04, 0.034, d / 2 + 0.004), grain=1)
        box(f, 'plain_dark', (w / 2 - 0.0575, 0.012, d / 2 + 0.0035), (w / 2 - 0.0525, 0.028, d / 2 + 0.0045), grain=1)
        box(f, 'brass', (-0.05, 0.008, d / 2 + 0.0), (0.05, 0.03, d / 2 + 0.004), grain=0)
        box(f, 'plain_dark', (-0.04, 0.019, d / 2 + 0.0035), (0.04, 0.021, d / 2 + 0.0045), grain=0)


def _tray(f: Frame, w: float, d: float, bed: float) -> None:
    """The oak tray with a velvet bed on it."""
    box(f, 'oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, 0.04, d / 2), bevel=0.004, grain=0)
    box(f, 'velvet_wine', (-w / 2 + 0.014, 0.04, -d / 2 + 0.014), (w / 2 - 0.014, bed, d / 2 - 0.014), grain=0)


@piece('store_case_wand', CASE_SIZES['store_case_wand'], 'a long narrow case of oak and brass with a glass lid and front, a velvet bed, a brass plaque and a keyhole, for one wand')
def store_case_wand(f: Frame) -> None:
    w, h, d = CASE_SIZES['store_case_wand']
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    _tray(f, w, d, CASE_BED['store_case_wand'])
    _frame_and_front(f, w, 0.04, h, d)
    _glass(f, -w / 2, 0.04, -d / 2, w / 2, h, d / 2)


@piece('store_case_ring', CASE_SIZES['store_case_ring'], 'a small square case of oak and brass with a glass top and sides, a plump velvet cushion for one ring, a brass plaque and a keyhole')
def store_case_ring(f: Frame) -> None:
    w, h, d = CASE_SIZES['store_case_ring']
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    _tray(f, w, d, 0.052)
    sphere(f, 'velvet_midnight', (0.0, 0.056, 0.0), 0.05, 10, squash=0.7)
    _frame_and_front(f, w, 0.04, h, d)
    _glass(f, -w / 2, 0.04, -d / 2, w / 2, h, d / 2)


@piece('store_case_pendant', CASE_SIZES['store_case_pendant'], 'a tall small case of oak and brass with a glass lid and sides, a velvet block for one pendant to stand against, a brass plaque and a keyhole')
def store_case_pendant(f: Frame) -> None:
    w, h, d = CASE_SIZES['store_case_pendant']
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    _tray(f, w, d, 0.052)
    box(f, 'velvet_midnight', (-0.05, 0.052, -d / 2 + 0.02), (0.05, 0.07, 0.02), grain=0)
    box(f, 'velvet_midnight', (-0.05, 0.052, -d / 2 + 0.02), (0.05, 0.16, -d / 2 + 0.04), grain=0)
    _frame_and_front(f, w, 0.04, h, d)
    _glass(f, -w / 2, 0.04, -d / 2, w / 2, h, d / 2)


@piece('store_case_dagger', CASE_SIZES['store_case_dagger'], 'a long flat case of oak and brass with a glass lid, a velvet bed with two brass cradles for a dagger, a brass plaque and a keyhole')
def store_case_dagger(f: Frame) -> None:
    w, h, d = CASE_SIZES['store_case_dagger']
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    _tray(f, w, d, CASE_BED['store_case_dagger'])
    for x in (-0.15, 0.15):
        box(f, 'brass', (x - 0.012, 0.066, -0.035), (x + 0.012, 0.082, 0.035), grain=2)
    _frame_and_front(f, w, 0.04, h, d)
    _glass(f, -w / 2, 0.04, -d / 2, w / 2, h, d / 2)


@piece('store_vitrine', CASE_SIZES['store_vitrine'], 'a freestanding glass case on four turned legs, brass framed, with a velvet pad under a single crystal ball or orb, a brass plaque on its front rail and a lock')
def store_vitrine(f: Frame) -> None:
    w, h, d = CASE_SIZES['store_vitrine']
    leg = 0.8
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bar(f, 'oak_dark', (sx * (w / 2 - 0.04), 0.0, sz * (d / 2 - 0.04)), (sx * (w / 2 - 0.04), leg, sz * (d / 2 - 0.04)), 0.05, 0.05)
    box(f, 'oak_dark', (-w / 2, leg - 0.02, -d / 2), (w / 2, leg + 0.04, d / 2), bevel=0.006, grain=0)
    box(f, 'oak_mid', (-w / 2 + 0.03, 0.2, -d / 2 + 0.03), (w / 2 - 0.03, 0.23, d / 2 - 0.03), grain=0)
    box(f, 'velvet_wine', (-0.14, leg + 0.04, -0.14), (0.14, CASE_BED['store_vitrine'], 0.14), grain=0)
    _frame_and_front(f, w, leg + 0.04, h, d)
    _glass(f, -w / 2, leg + 0.04, -d / 2, w / 2, h, d / 2)
