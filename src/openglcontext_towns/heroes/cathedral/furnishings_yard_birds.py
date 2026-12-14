"""The poultry yard's birds: three hens, a rooster and a chick.

Each is a smooth body of ellipsoids and swept tubes under a drawn feather skin, standing on its feet at ``y = 0`` with its head toward +z. A hen is
0.42 m from beak to tail with a small upright comb and a short wattle, folded wings and a fan of tail feathers carried up behind. One of the
hens stands upright, one pecks at the ground and one stands with its head turned and a foot raised. The rooster is a third larger, with a tall
serrated comb, long wattles, a golden hackle and a tail of long sickle feathers.
"""
from __future__ import annotations

import math
from collections.abc import Callable

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.yard_sizes import YARD_SIZES
from openglcontext_towns.heroes.furnishings_workshop_shapes import rough
from openglcontext_towns.heroes.yard_shapes import Body

__all__ = ['draw_bird']


def _legs(b: Body, plumage: str, *, lift: bool = False, span: float = 0.036, height: float = 0.12) -> None:
    """Two feathered thighs, scaly shanks and four-toed feet; with ``lift`` the right foot is drawn up under the body."""
    for side in (-1.0, 1.0):
        raised = lift and side > 0
        foot_y = 0.075 if raised else 0.006
        b.ball(plumage, (0.0, height, side * (span + 0.012)), (0.05, 0.045, 0.028), count=8, rows=5)
        top = (0.005, height - 0.015, side * span)
        b.tube('hen_leg', [top, (0.012, (height + foot_y) / 2.0, side * span), (0.018 if not raised else 0.0, foot_y + 0.004, side * span)], [0.0075, 0.0065, 0.0075], count=5)
        if b.tier >= 2:
            continue
        toes = (-0.3, 0.0, 0.3) if b.tier == 0 else (0.0,)
        for angle in toes:
            tip = (0.018 + 0.05 * math.cos(angle), foot_y - 0.002, side * span + 0.05 * math.sin(angle))
            b.tube('hen_leg', [(0.018, foot_y + 0.003, side * span), tip], [0.0055, 0.0035], count=4)
        if b.tier == 0:
            b.tube('hen_leg', [(0.018, foot_y + 0.003, side * span), (-0.02, foot_y, side * span)], [0.005, 0.003], count=4)


def _head(b: Body, plumage: str, at: tuple[float, float], *, comb: int, wattle: float, turn: float = 0.0) -> None:
    """A head at ``(forward, up)``: skull, beak, eyes, a comb of ``comb`` points and a wattle ``wattle`` times the hen's."""
    fwd, up = at
    side = turn
    b.ball(plumage, (fwd, up, side), (0.034, 0.028, 0.024), count=10, rows=7)
    if b.tier >= 2:
        return
    b.cone('hen_beak', (fwd + 0.026, up - 0.002, side), (fwd + 0.062, up - 0.011, side), 0.011, count=7)
    b.ball('hen_beak', (fwd + 0.03, up - 0.012, side), (0.02, 0.005, 0.007), count=6, rows=3)
    for sign in (-1.0, 1.0):
        b.ball('bird_eye', (fwd + 0.012, up + 0.007, side + sign * 0.021), (0.0065, 0.0065, 0.0045), count=6, rows=4)
        b.ball('hen_comb', (fwd - 0.004, up - 0.006, side + sign * 0.0235), (0.012, 0.009, 0.003), count=6, rows=4)
    for k in range(comb):
        t = k / max(1, comb - 1)
        height = 0.014 + 0.008 * math.sin(math.pi * t) * wattle ** 0.5
        b.ball('hen_comb', (fwd - 0.02 + 0.04 * t, up + 0.022 + height / 2.0 - 0.004 * t, side), (0.0075, height, 0.0042), count=6, rows=4)
    b.ball('hen_comb', (fwd + 0.034, up - 0.026, side), (0.0065, 0.014 * wattle, 0.0046), count=6, rows=4)
    if wattle > 1.0:
        for sign in (-1.0, 1.0):
            b.ball('hen_comb', (fwd + 0.03, up - 0.026, side + sign * 0.007), (0.007, 0.018 * wattle, 0.0035), count=6, rows=4)


def _tail(b: Body, plumage: str, *, rooster: bool) -> None:
    """A fan of tail feathers carried up behind the body; the rooster adds long arching sickles."""
    count = 5 if b.tier == 0 else 3
    for k in range(count):
        t = (k - (count - 1) / 2.0) / ((count - 1) / 2.0)
        lean = 0.9 + 0.08 * abs(t) + (0.15 if rooster else 0.0)
        b.ball(plumage, (-0.165 - 0.01 * abs(t), 0.275 + (0.03 if rooster else 0.0) - 0.01 * abs(t), t * 0.022), (0.075 + (0.025 if rooster else 0.0), 0.034, 0.0065),
               count=8, rows=5, pitch=math.pi - lean, roll=t * 0.35)
    if rooster and b.tier < 2:
        for k, spread in enumerate((-0.03, 0.0, 0.03)):
            path = [(-0.15, 0.3, spread), (-0.2, 0.38 + 0.01 * k, spread * 1.4), (-0.27, 0.42, spread * 1.9), (-0.34, 0.38 - 0.02 * k, spread * 2.2), (-0.38, 0.29 - 0.03 * k, spread * 2.4)]
            b.tube('rooster_tail', path, [0.012, 0.015, 0.014, 0.01, 0.004], count=5)


def draw_bird(f: Frame, plumage: str, *, rooster: bool = False, pose: str = 'stand') -> None:
    """A hen or a rooster of the given ``plumage`` in one of three poses: ``stand``, ``peck`` or ``look``."""
    b = Body(f, scale=1.32 if rooster else 1.0)
    low = pose == 'peck'
    body_pitch = -0.55 if low else (0.1 if rooster else -0.12)
    b.ball(plumage, (-0.01, 0.2 if not low else 0.17, 0.0), (0.125, 0.09, 0.08), count=14, rows=9, pitch=body_pitch)
    b.ball(plumage, (0.06, 0.205 if not low else 0.15, 0.0), (0.075, 0.085, 0.07), count=10, rows=7, pitch=body_pitch)
    if b.tier >= 2:
        _head(b, plumage, (0.12, 0.34 if not low else 0.17), comb=0, wattle=1.0)
        _legs(b, plumage)
        return
    for side in (-1.0, 1.0):
        b.ball(plumage, (0.0, 0.205 if not low else 0.19, side * 0.074), (0.092, 0.055, 0.016), count=10, rows=6, pitch=body_pitch - 0.05, roll=side * 0.06)
        b.ball(plumage, (-0.065, 0.175 if not low else 0.17, side * 0.07), (0.075, 0.032, 0.012), count=8, rows=5, pitch=body_pitch + 0.2, roll=side * 0.05)
    _tail(b, plumage, rooster=rooster)
    if rooster:
        b.ball('rooster_gold', (0.075, 0.275, 0.0), (0.042, 0.05, 0.052), count=10, rows=6, pitch=0.3)
        b.ball('rooster_gold', (0.0, 0.262, 0.0), (0.085, 0.03, 0.066), count=10, rows=5, pitch=-0.1)
    neck_top = {'stand': (0.125, 0.345), 'look': (0.11, 0.345), 'peck': (0.185, 0.07)}[pose]
    if rooster:
        neck_top = (0.12, 0.37)
    path = [(0.08, 0.255 if not low else 0.19, 0.0), ((0.08 + neck_top[0]) / 2.0 + 0.01, (0.255 + neck_top[1]) / 2.0 if not low else 0.15, 0.0), (neck_top[0], neck_top[1] - 0.012, 0.0)]
    b.tube(plumage if not rooster else 'rooster_gold', path, [0.036, 0.029, 0.022], count=8)
    _head(b, plumage, neck_top, comb=6 if rooster else 4, wattle=2.0 if rooster else 1.0, turn=0.01 if pose == 'look' else 0.0)
    _legs(b, plumage, lift=pose == 'look', height=0.12)


def _builder(plumage: str, *, rooster: bool = False, pose: str = 'stand') -> Callable[[Frame], None]:
    def build(f: Frame) -> None:
        draw_bird(f, plumage, rooster=rooster, pose=pose)

    return build


for _name, _plumage, _pose, _notes in (
    ('yard_hen', 'hen_white', 'stand', 'a white hen standing upright, comb and wattle red, tail carried up'),
    ('yard_hen_brown', 'hen_brown', 'peck', 'a red-brown hen bent to peck at the ground'),
    ('yard_hen_speckled', 'hen_speckled', 'look', 'a speckled hen with a foot drawn up, one eye turned to the sky'),
):
    piece(_name, YARD_SIZES[_name], _notes, kind='hen', budget=3200, tags=('animal', 'poultry'))(_builder(_plumage, pose=_pose))

piece('yard_rooster', YARD_SIZES['yard_rooster'], 'a rooster with a tall serrated comb, long wattles, a golden hackle and a tail of arching sickle feathers',
      kind='rooster', budget=4200, tags=('animal', 'poultry'))(_builder('hen_brown', rooster=True))


@piece('yard_chick', YARD_SIZES['yard_chick'], 'a yellow chick with a round body, a short orange beak and thin legs', kind='chick', budget=900, tags=('animal', 'poultry'))
def chick(f: Frame) -> None:
    """A chick 0.1 m tall: a ball of down, a smaller ball for the head, a beak, black eyes and two thin legs."""
    if f.detail >= 2:
        rough(f, 'chick_down', (0.07, 0.1, 0.09), centre=(0.0, 0.0))
        return
    b = Body(f)
    b.ball('chick_down', (0.0, 0.05, 0.0), (0.04, 0.036, 0.034), count=10, rows=7)
    b.ball('chick_down', (0.04, 0.078, 0.0), (0.022, 0.022, 0.02), count=8, rows=6)
    b.cone('chick_beak', (0.058, 0.077, 0.0), (0.075, 0.072, 0.0), 0.006, count=5)
    for side in (-1.0, 1.0):
        b.ball('bird_eye', (0.052, 0.084, side * 0.014), (0.0035, 0.0035, 0.0035), count=5, rows=3)
        b.ball('chick_down', (0.0, 0.055, side * 0.034), (0.026, 0.014, 0.006), count=6, rows=4, roll=side * 0.2)
        b.tube('chick_beak', [(0.005, 0.02, side * 0.016), (0.008, 0.0, side * 0.016)], 0.0028, count=3)
    b.ball('chick_down', (-0.04, 0.062, 0.0), (0.012, 0.014, 0.008), count=6, rows=4, pitch=0.5)
